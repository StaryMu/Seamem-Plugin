"""Query-parallel execution with durable shared reservations and isolated workers."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Condition, RLock
from time import monotonic, time
import json
import os
from .semantic import CallFailure


@dataclass(frozen=True)
class ExecutionProfile:
    model: str = "gpt-5.4-mini"
    reasoning_effort: str = "medium"
    workers: int = 4
    completion_cap: int = 65536
    timeout_seconds: int = 600
    automatic_retries: int = 0
    compact_evidence_views: bool = True
    compact_reference_views: bool = False
    reader_input_reserve: int = 0  # Opt in at the execution boundary; includes input margin.
    # Conservative run ceilings, not a claim about actual provider billing.
    input_usd_per_million: float = 5.0
    output_usd_per_million: float = 25.0

    def cost(self, inputs, outputs):
        return (inputs * self.input_usd_per_million + outputs * self.output_usd_per_million) / 1e6


class BudgetUnavailable(CallFailure):
    """Capacity refusal stops new admission, never revokes existing Readers."""
    def __init__(self, details):
        super().__init__('shared_budget_exhausted', request_sent=False,
                         details={'admission_stop': True, **details})


class SharedBudget:
    """One process owns this ledger; each query owns a separate provider backend."""
    def __init__(self, path, *, max_calls, max_usd, max_input_tokens, max_output_tokens):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.changed = Condition(self.lock)
        self.calls = {}
        self.holds = {}
        self.max_calls, self.max_usd = max_calls, max_usd
        self.max_input, self.max_output = max_input_tokens, max_output_tokens
        with self.path.open('x', encoding='utf-8') as stream:
            stream.write(json.dumps({'event': 'opened', 'max_calls': max_calls,
                'max_usd': max_usd, 'max_input_tokens': max_input_tokens,
                'max_output_tokens': max_output_tokens}) + '\n')

    def _append(self, row):
        try:
            with self.path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, sort_keys=True) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
        except OSError as exc:
            raise CallFailure('ledger_integrity_error', global_stop=True) from exc

    def reserve(self, owner, inputs, outputs, cost, *, wait_seconds=0, protect=False):
        def fits(rows):
            return (sum(r['charged_usd'] for r in rows) + cost <= self.max_usd
                and sum(r['input_tokens'] for r in rows) + inputs <= self.max_input
                and sum(r['output_tokens'] for r in rows) + outputs <= self.max_output)
        deadline = monotonic() + wait_seconds
        with self.changed:
            while (not fits([*self.calls.values(), *self.holds.values()])
                   or len(self.calls) + len(self.holds) >= self.max_calls):
                # New admissions can wait for existing Readers to finish. Search
                # cannot wait on Reader holds: it may own one and must finalize
                # instead of deadlocking the worker that can release it.
                committed = [r for r in self.calls.values() if r['event'] != 'reserved']
                if not protect:
                    committed += list(self.holds.values())
                reclaimable = (any(r['event'] == 'reserved' for r in self.calls.values())
                               or protect and bool(self.holds))
                remaining = deadline - monotonic()
                committed_calls = len(self.calls) + (0 if protect else len(self.holds))
                if (committed_calls >= self.max_calls or not fits(committed)
                        or not reclaimable
                        or remaining <= 0):
                    details = {'budget_reason': 'shared_budget_exhausted',
                        'blocking': 'committed_budget' if committed_calls >= self.max_calls or not fits(committed)
                                    else 'reservation_pressure',
                        'wait_expired': bool(wait_seconds and remaining <= 0),
                        'requested': {'input_tokens': inputs, 'output_tokens': outputs, 'charged_usd': cost},
                        'occupied': self.summary(), 'max_usd': self.max_usd,
                        'max_calls': self.max_calls, 'max_input_tokens': self.max_input,
                        'max_output_tokens': self.max_output}
                    self._append({'event': 'reservation_rejected', 'owner': owner,
                                  'protect': protect, 'time': time(), **details})
                    raise BudgetUnavailable(details)
                # Wait for temporary reservation pressure, without a provider retry.
                self.changed.wait(timeout=remaining)
            ticket = ('reader:' + owner) if protect else str(len(self.calls) + 1)
            if protect and ticket in self.holds:
                raise ValueError('duplicate finalization reservation')
            row = {'event': 'protected' if protect else 'reserved', 'ticket': ticket, 'owner': owner,
                   'input_tokens': inputs, 'output_tokens': outputs, 'charged_usd': cost}
            self._append(row)
            (self.holds if protect else self.calls)[ticket] = row
            return ticket

    def activate(self, hold, owner, inputs, outputs, cost):
        """Atomically convert protected Reader capacity into its actual request."""
        with self.changed:
            before = self.holds[hold]
            if (inputs > before['input_tokens'] or outputs > before['output_tokens']
                    or cost > before['charged_usd']):
                raise ValueError('reader_request_exceeds_protected_capacity')
            ticket = str(len(self.calls) + 1)
            row = {'event': 'reserved', 'ticket': ticket, 'owner': owner,
                   'input_tokens': inputs, 'output_tokens': outputs, 'charged_usd': cost,
                   'consumed_hold': hold}
            self._append(row)
            del self.holds[hold]
            self.calls[ticket] = row
            self.changed.notify_all()
            return ticket

    def release(self, hold):
        """Only unsent protected capacity can be released, never uncertain calls."""
        with self.changed:
            if hold in self.holds:
                self._append({'event': 'released', 'hold': hold})
                del self.holds[hold]
                self.changed.notify_all()

    def settle(self, ticket, inputs, outputs, cost):
        with self.lock:
            before = self.calls[ticket]
            if before['event'] != 'reserved':
                raise ValueError('shared ticket already settled')
            row = {**before, 'event': 'settled', 'input_tokens': inputs,
                   'output_tokens': outputs, 'charged_usd': cost}
            self._append(row)
            self.calls[ticket] = row
            self.changed.notify_all()

    def abandon(self, ticket):
        """Retain unknown usage in full; do not wait for it to settle later."""
        with self.changed:
            before = self.calls[ticket]
            if before['event'] == 'reserved':
                row = {**before, 'event': 'uncertain'}
                self._append(row)
                self.calls[ticket] = row
                self.changed.notify_all()

    def cancel_unsent(self, ticket):
        """Only a transport-confirmed pre-dispatch failure may cancel a reservation."""
        with self.changed:
            before = self.calls[ticket]
            if before['event'] != 'reserved':
                raise ValueError('cannot cancel a dispatched or terminal call')
            row = {**before, 'event': 'cancelled', 'input_tokens': 0,
                   'output_tokens': 0, 'charged_usd': 0.0}
            self._append(row)
            self.calls[ticket] = row
            self.changed.notify_all()

    @classmethod
    def resume(cls, path, *, orphaned=False, **limits):
        """Resume an exclusively owned ledger; uncertain tickets remain charged.

        orphaned is allowed only after the caller proves the old writer is dead.
        Historical ledgers must first be copied to the new repair run.
        """
        path = Path(path)
        if not path.exists():
            return cls(path, **limits)
        rows = [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
        if not rows or rows[0] != {'event': 'opened', **limits}:
            raise ValueError('budget binding changed')
        self = object.__new__(cls)
        self.path, self.lock = path, RLock()
        self.changed = Condition(self.lock)
        self.calls, self.holds = {}, {}
        self.max_calls, self.max_usd = limits['max_calls'], limits['max_usd']
        self.max_input, self.max_output = limits['max_input_tokens'], limits['max_output_tokens']
        for row in rows[1:]:
            event = row['event']
            if event == 'reservation_rejected':
                continue  # A refused reservation creates no charge or ticket.
            if event == 'protected':
                if row['ticket'] in self.holds:
                    raise ValueError('duplicate reader hold')
                self.holds[row['ticket']] = row
            elif event == 'released':
                self.holds.pop(row['hold'], None)
            elif event in ('reserved', 'settled', 'uncertain', 'cancelled'):
                before = self.calls.get(row['ticket'])
                if (event == 'reserved' and before is not None or event != 'reserved'
                        and (before is None or before['event'] != 'reserved')):
                    raise ValueError('invalid ticket transition')
                if any(row[k] < 0 for k in ('input_tokens', 'output_tokens', 'charged_usd')):
                    raise ValueError('negative usage')
                self.calls[row['ticket']] = row
                self.holds.pop(row.get('consumed_hold'), None)
            else:
                raise ValueError('unknown shared ledger event')
        reserved = [k for k, v in self.calls.items() if v['event'] == 'reserved']
        if (reserved or self.holds) and not orphaned:
            raise RuntimeError('verify_previous_writer_before_resume')
        for ticket in reserved:
            self.abandon(ticket)
        for hold in tuple(self.holds):
            self.release(hold)
        return self

    def summary(self):
        with self.lock:
            return {'calls': len(self.calls),
                'pending_calls': sum(r['event'] == 'reserved' for r in self.calls.values()),
                'uncertain_calls': sum(r['event'] == 'uncertain' for r in self.calls.values()),
                'cancelled_unsent_calls': sum(r['event'] == 'cancelled' for r in self.calls.values()),
                'protected_readers': len(self.holds),
                'protected_usd': sum(r['charged_usd'] for r in self.holds.values()),
                **{k: sum(r[k] for r in self.calls.values())
                   for k in ('input_tokens', 'output_tokens', 'charged_usd')}}


def parallel_map(items, worker, *, workers=4):
    """Finish dispatched work and retain per-query errors; return in input order.

    Each worker must construct its own mutable adapter and provider backend.
    GEPA can call this for one evaluation batch; dependent iterations stay serial.
    """
    items = tuple(items)
    if type(workers) is not int or not 1 <= workers <= 16 or len(set(items)) != len(items):
        raise ValueError('invalid parallel work set')
    results = [None] * len(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(worker, item): index for index, item in enumerate(items)}
        for future in as_completed(tasks):
            index = tasks[future]
            try:
                results[index] = {'item': items[index], 'status': 'completed', 'result': future.result()}
            except Exception as exc:
                results[index] = {'item': items[index], 'status': 'failed',
                                  'error_type': type(exc).__name__}
    return results
