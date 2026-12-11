"""One query-owned residual allowance, charged at the actual wire boundary."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict

from .contracts import canonical_hash
from .semantic import SearchBudgetExhausted


_CURRENT = ContextVar('fusion_residual', default=None)


def current_residual():
    return _CURRENT.get()


@contextmanager
def residual_scope(controller):
    token = _CURRENT.set(controller)
    try:
        yield controller
    finally:
        _CURRENT.reset(token)


def semantic_state(ledger):
    """Do not count attempts, new reference IDs or renamed candidates as progress.

Candidate values and premises are model-assessed but exact-witness validated by
the existing ledger. They remain proposals, not correctness certificates.
"""
    rows = getattr(ledger, 'states', ())
    return {row.obligation_id: {
        'candidate_values': sorted(set(row.candidate_values)),
        'contradicted_values': sorted(set(row.contradicted_values)),
        'filled_slots': sorted(row.filled_slots),
        'missing_slots': sorted(row.missing_slots),
        'premises': sorted({(p.polarity, p.candidate_value) for p in row.premises}),
        'equivalences': sorted({tuple(sorted(e.values)) for e in row.equivalences}),
        'refs': {canonical_hash(asdict(ref)) for ref in (*row.supporting_refs, *row.contradicting_refs)},
    } for row in rows}


def prerequisite_signature(args, evidence):
    # Wording changes cannot create a correction opportunity. Exact anchors,
    # addresses and visible prerequisite material can justify one correction.
    substantive = {k: v for k, v in args.items() if k not in {'query', 'query_hint'}}
    return canonical_hash({'args': substantive,
                           'evidence': [asdict(ref) for ref in evidence]})


class ResidualController:
    def __init__(self, *, max_tokens, max_calls, first_reads, atomic_reserve_tokens=4096):
        self.max_tokens, self.max_calls = max_tokens, max_calls
        self.first_reads = first_reads
        self.atomic_reserve_tokens = atomic_reserve_tokens
        self.active = False
        self.tokens = self.calls = self.read_steps = self.raw_used = 0
        self.initial_raw_tokens = None
        self.no_progress = {}
        self.blocked = set()
        self.correction_used = False
        self.invalid_response_pending = False
        self.preparation_pending = set()
        self.events = []

    def activate(self):
        self.active = True

    def reserve(self, stage, inputs, outputs):
        if not self.active or stage not in {'plan', 'resolve'}:
            return None
        amount = inputs + outputs
        if self.calls >= self.max_calls or self.tokens + amount > self.max_tokens:
            self.events.append({'event': 'model_budget_stop', 'stage': stage,
                                'requested_reservation': amount, **self.summary()})
            raise SearchBudgetExhausted('residual_model_budget_exhausted')
        ticket = {'stage': stage, 'reserved': amount, 'settled': False}
        self.calls += 1
        self.tokens += amount
        self.events.append({'event': 'model_reserved', 'stage': stage,
                            'input_tokens': inputs, 'output_tokens': outputs})
        return ticket

    def settle(self, ticket, usage):
        if ticket is None or ticket['settled']:
            return
        actual = usage['prompt_tokens'] + usage['completion_tokens']
        ticket['settled'] = True
        self.tokens += actual - ticket['reserved']
        self.events.append({'event': 'model_settled', 'stage': ticket['stage'],
            'input_tokens': usage['prompt_tokens'], 'output_tokens': usage['completion_tokens']})
        # The backend independently enforces its per-request reservation.

    def cancel_unsent(self, ticket):
        if ticket is not None and not ticket['settled']:
            ticket['settled'] = True
            self.tokens -= ticket['reserved']
            self.calls -= 1
            self.events.append({'event': 'unsent_reservation_cancelled'})

    def read_limits(self, remaining_tokens, remaining_slots):
        if not self.active:
            return remaining_tokens, remaining_slots
        base = self.initial_raw_tokens or remaining_tokens
        raw_remaining = max(0, base + self.atomic_reserve_tokens - self.raw_used)
        token_limit = min(remaining_tokens, raw_remaining, max(1, base // (2 ** (self.read_steps + 1))))
        slots = min(remaining_slots, max(1, self.first_reads // (2 ** (self.read_steps + 1))))
        return token_limit, slots

    def atomic_allowance(self, remaining_tokens):
        if not self.active or self.initial_raw_tokens is None:
            return 0
        return min(remaining_tokens,
                   max(0, self.initial_raw_tokens + self.atomic_reserve_tokens - self.raw_used))

    def record_reads(self, tokens, *, initial=False):
        if initial and tokens:
            self.initial_raw_tokens = tokens
        elif self.active and tokens:
            if self.initial_raw_tokens is None:
                self.initial_raw_tokens = tokens
            self.raw_used += tokens
            self.read_steps += 1

    def allow_action(self, identity, signature, *, preparatory=False):
        if identity in self.blocked:
            return False
        if preparatory:
            if identity in self.preparation_pending:
                self.blocked.add(identity)
                self.events.append({'event': 'branch_stopped', 'obligation_id': identity,
                                    'reason': 'preparation_without_use'})
                return False
            # Reopening omitted data is preparation, not evidence of semantic
            # progress. Allow its subsequent substantive action to use it.
            self.preparation_pending.add(identity)
            self.events.append({'event': 'preparation_admitted', 'obligation_id': identity})
            return True
        self.preparation_pending.discard(identity)
        if self.invalid_response_pending:
            self.invalid_response_pending = False
            if self.correction_used:
                self.blocked.add(identity)
                return False
            self.correction_used = True
            self.events.append({'event': 'correction_admitted', 'reason': 'valid_action_after_invalid_response'})
        prior = self.no_progress.get(identity)
        if prior is None:
            return True
        if prior == signature or self.correction_used:
            self.blocked.add(identity)
            self.events.append({'event': 'branch_stopped', 'obligation_id': identity,
                                'reason': 'same_prerequisites' if prior == signature else 'correction_exhausted'})
            return False
        self.correction_used = True
        self.events.append({'event': 'correction_admitted', 'obligation_id': identity})
        return True

    def invalid_response(self, reason):
        self.events.append({'event': 'invalid_response', 'reason': reason})
        if self.invalid_response_pending or self.correction_used:
            raise SearchBudgetExhausted('residual_invalid_response_repeated')
        self.invalid_response_pending = True

    def record_progress(self, identity, signature, before, after):
        progress = False
        for key, new in after.items():
            old = before.get(key, {})
            slots_changed = bool(set(new['filled_slots']) - set(old.get('filled_slots', ())))
            equivalent = bool(set(map(tuple, new['equivalences'])) - set(map(tuple, old.get('equivalences', ()))))
            interpretation_changed = any(new[k] != old.get(k, [])
                for k in ('candidate_values', 'contradicted_values', 'premises'))
            new_witness = bool(new['refs'] - old.get('refs', set()))
            progress |= slots_changed or equivalent or interpretation_changed and new_witness
        if progress:
            self.no_progress.pop(identity, None)
        else:
            if identity in self.no_progress and self.correction_used:
                self.blocked.add(identity)
            self.no_progress[identity] = signature
        self.events.append({'event': 'semantic_progress', 'obligation_id': identity,
                            'progress': progress, 'correction_used': self.correction_used})

    def summary(self):
        return {'active': self.active, 'model_calls': self.calls,
                'charged_or_reserved_tokens': self.tokens,
                'remaining_model_tokens': max(0, self.max_tokens - self.tokens),
                'remaining_model_calls': max(0, self.max_calls - self.calls),
                'initial_raw_tokens': self.initial_raw_tokens,
                'atomic_reserve_tokens': self.atomic_reserve_tokens,
                'residual_raw_tokens': self.raw_used, 'read_steps': self.read_steps,
                'correction_used': self.correction_used,
                'blocked_obligations': sorted(self.blocked)}
