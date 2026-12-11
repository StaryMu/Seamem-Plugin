"""Bounded diagnostic transport with durable pre-call reservations and no retries."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from threading import RLock
from types import MappingProxyType
from typing import Callable, Mapping

from .semantic import CallFailure, SearchBudgetExhausted, SearchInterrupted
from .parallel_execution import BudgetUnavailable
from .failure_handling import failure_kind


MODEL = "gpt-5.4-mini"
REASONING_EFFORT = "medium"
STAGE_CAPS = {"plan": 4096, "observe": 16384, "relate": 8192, "answer": 4096}
RESOLVER_STAGE_CAPS = {**STAGE_CAPS, "resolve": 8192}
INPUT_USD_PER_MILLION = 0.75
OUTPUT_USD_PER_MILLION = 4.5


class DiagnosticStopped(CallFailure):
    pass


@dataclass(frozen=True)
class DiagnosticLimits:
    max_calls: int = 56
    max_input_tokens: int = 600000
    max_output_tokens: int = 655360
    max_estimated_usd: float = 5.0

    def __post_init__(self):
        for name, ceiling in (("max_calls", 56), ("max_input_tokens", 600000),
                              ("max_output_tokens", 4000000)):
            if type(getattr(self, name)) is not int or not 0 < getattr(self, name) <= ceiling:
                raise ValueError(f"{name} can only lower the diagnostic hard limit")
        if (not isinstance(self.max_estimated_usd, (int, float))
                or not 0 < self.max_estimated_usd <= 20.0):
            raise ValueError("max_estimated_usd can only lower the diagnostic hard limit")


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def compact_evidence_views(payload):
    """Replace provably identical evidence views, preserving the semantic payload."""
    canonical = payload.get("candidate_evidence")
    if not isinstance(canonical, list) or not canonical:
        return payload, False
    if not all(isinstance(item, dict) for item in canonical):
        return payload, False
    result = dict(payload)
    for name in ("evidence", "temporal_evidence"):
        value = payload.get(name)
        if (not isinstance(value, list) or len(value) != len(canonical)
                or not all(isinstance(item, dict) for item in value)):
            continue
        # Navigation fields may exist only in the canonical view. Infer an
        # exact projection, then verify every row before sharing its storage.
        omitted = sorted(set().union(*(set(source) - set(view)
                                      for source, view in zip(canonical, value))))
        reconstructed = [{k: v for k, v in item.items() if k not in omitted}
                         for item in canonical]
        if _json_bytes(value) == _json_bytes(reconstructed):
            result[name] = {"same_items_as": "candidate_evidence",
                            "omit_fields": omitted}
    return result, result != payload


def host_policy_wire_view(payload):
    """Keep proof conclusions/witnesses; reference host-only policy inventories.

    This creates a transport view, never mutating the sealed proof or the local
    semantic request. Policy rules expressed as scalars remain visible.
    """
    changed = False
    def visit(value):
        nonlocal changed
        if isinstance(value, Mapping):
            result = {k: visit(v) for k, v in value.items()}
            if {'proof_id', 'proof_sha256', 'capability', 'audit'} <= set(value):
                audit = value.get('audit')
                policy = audit.get('policy') if isinstance(audit, Mapping) else None
                params = policy.get('parameters') if isinstance(policy, Mapping) else None
                if isinstance(params, Mapping):
                    view = {}
                    for key, item in params.items():
                        if isinstance(item, (Mapping, list, tuple)):
                            view[key] = {'host_only_inventory': True, 'entry_count': len(item),
                                         'sha256': sha256(_json_bytes(item)).hexdigest()}
                            changed = True
                        else:
                            view[key] = item
                    result['audit']['policy']['parameters'] = view
            return result
        if isinstance(value, (list, tuple)):
            return [visit(item) for item in value]
        return value
    result = visit(payload)
    return (result if changed else payload), changed


def _cost(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * INPUT_USD_PER_MILLION + output_tokens * OUTPUT_USD_PER_MILLION) / 1_000_000


def _reject_non_json_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def _write_new(path: Path, body: bytes) -> str:
    with path.open("xb") as stream:
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(body).hexdigest()


def make_openai_transport(*, api_key: str, base_url: str, timeout_seconds: float = 180.0):
    """Credentials come only from the caller and never enter diagnostic artifacts."""
    if type(timeout_seconds) not in (int, float) or not 1 <= timeout_seconds <= 600:
        raise ValueError("timeout_seconds must be between 1 and 600")
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url, max_retries=0,
                    timeout=float(timeout_seconds))

    def transport(request: Mapping[str, object]) -> bytes:
        response = client.chat.completions.with_raw_response.create(**dict(request))
        try:
            return response.content
        finally:
            response.http_response.close()

    transport.close = client.close
    return transport


class DiagnosticBackend:
    residual_accounting_supported = True
    def __init__(self, run_dir: Path, identity: str,
                 transport: Callable[[Mapping[str, object]], Mapping[str, object] | str | bytes],
                 *, limits: DiagnosticLimits = DiagnosticLimits(),
                 stage_caps: Mapping[str, int] | None = None,
                 profile=None, shared_budget=None):
        if not isinstance(identity, str) or not identity.strip():
            raise ValueError("runner must provide a nonempty backend identity")
        caps = ({stage: profile.completion_cap for stage in RESOLVER_STAGE_CAPS}
                if profile is not None else STAGE_CAPS) if stage_caps is None else stage_caps
        if (not isinstance(caps, Mapping)
                or set(caps) not in (set(STAGE_CAPS), set(RESOLVER_STAGE_CAPS))
                or any(type(value) is not int or not 1 <= value <= 128000
                       for value in caps.values())):
            raise ValueError("stage_caps must use the base or resolver stage set with integer caps from 1 to 128000")
        # Freeze a copy so the ledger binding and subsequent reservations cannot
        # change when the caller updates its configuration dictionary.
        self.stage_caps = MappingProxyType(dict(caps))
        self.run_dir = Path(run_dir).resolve()
        self.profile, self.shared_budget = profile, shared_budget
        self.identity, self.transport, self.limits = identity, transport, limits
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.run_dir / "ledger.jsonl"
        self.lock_path = self.run_dir / "backend.lock"
        self._lock = RLock()
        self._closed = False
        self._stopped = False
        self._events = []
        self._reader_capacity = None
        self._reader_hold = None
        self._search_exhausted = False
        self._query_admitted = False
        # Exclusive process ownership prevents two writers from spending the
        # same remaining budget. An abandoned lock needs explicit inspection.
        try:
            _write_new(self.lock_path, _json_bytes({"identity": identity, "pid": os.getpid()}))
        except FileExistsError as exc:
            raise DiagnosticStopped("diagnostic directory already has an owner") from exc
        try:
            if self.ledger_path.exists():
                self._events = [json.loads(line) for line in self.ledger_path.read_text(
                    encoding="utf-8").splitlines() if line]
                if not self._events or self._events[0].get("binding") != self._binding():
                    raise DiagnosticStopped("existing diagnostic ledger has another binding")
                if (self.summary()["stopped"] or self.summary()["pending_calls"]
                        or self.summary()["uncertain_calls"]):
                    raise DiagnosticStopped("existing diagnostic ledger is stopped or uncertain")
            else:
                self._append({"event": "opened", "binding": self._binding()})
            (self.run_dir / "requests").mkdir(exist_ok=True)
            (self.run_dir / "responses").mkdir(exist_ok=True)
            import tiktoken
            self._encoding = tiktoken.get_encoding("o200k_base")
        except BaseException:
            self.lock_path.unlink()
            raise

    def _binding(self):
        if self.profile is not None:
            return {"identity": self.identity, "profile": asdict(self.profile),
                    "limits": asdict(self.limits), "stage_caps": dict(self.stage_caps),
                    "input_margin": 1.2,
                    "shared_budget": str(self.shared_budget.path) if self.shared_budget else None}
        return {"identity": self.identity, "model": MODEL, "reasoning_effort": REASONING_EFFORT,
                "limits": asdict(self.limits), "stage_caps": dict(self.stage_caps),
                "input_margin": 1.2, "input_usd_per_million": INPUT_USD_PER_MILLION,
                "output_usd_per_million": OUTPUT_USD_PER_MILLION}

    def _cost(self, inputs, outputs):
        return self.profile.cost(inputs, outputs) if self.profile else _cost(inputs, outputs)

    def _append(self, event):
        row = {**event, "recorded_at": datetime.now(timezone.utc).isoformat()}
        try:
            with self.ledger_path.open("ab") as stream:
                stream.write(_json_bytes(row) + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
        except OSError as exc:
            raise CallFailure('ledger_integrity_error', global_stop=True) from exc
        self._events.append(row)

    def summary(self):
        reservations = {row["call_id"]: row for row in self._events if row["event"] == "reserved"}
        known = {row["call_id"]: row["usage"] for row in self._events
                 if row["event"] in {"settled", "stopped", "search_interrupted"} and row.get("usage") is not None}
        pending = set(reservations) - set(known)
        terminal = {row['call_id'] for row in self._events
                    if row['event'] in {'stopped', 'search_interrupted'} and row.get('call_id')}
        cancelled = {row['call_id'] for row in self._events
                     if row.get('request_sent') is False and row.get('call_id')}
        pending -= cancelled
        uncertain = pending & terminal
        actual_input = sum(row["prompt_tokens"] for row in known.values())
        actual_output = sum(row["completion_tokens"] for row in known.values())
        reasoning_counts = []
        breakdown_complete = True
        for usage in known.values():
            details = usage.get("completion_tokens_details")
            reasoning = details.get("reasoning_tokens") if isinstance(details, Mapping) else None
            if type(reasoning) is not int or not 0 <= reasoning <= usage["completion_tokens"]:
                breakdown_complete = False
                break
            reasoning_counts.append(reasoning)
        actual_reasoning = sum(reasoning_counts) if breakdown_complete else None
        charged_input = actual_input + sum(reservations[key]["reserved_input_tokens"] for key in pending)
        charged_output = actual_output + sum(reservations[key]["reserved_output_tokens"] for key in pending)
        return {"identity": self.identity, "calls": len(reservations),
                "pending_calls": len(pending - uncertain), "uncertain_calls": len(uncertain),
                "cancelled_unsent_calls": len(cancelled), "actual_input_tokens": actual_input,
                "actual_output_tokens": actual_output,
                "actual_total_tokens": actual_input + actual_output,
                "actual_reasoning_tokens": actual_reasoning,
                "actual_non_reasoning_output_tokens": (actual_output - actual_reasoning
                                                       if breakdown_complete else None),
                "breakdown_complete": breakdown_complete,
                "charged_input_tokens": charged_input,
                "charged_output_tokens": charged_output,
                "estimated_usd_charged": self._cost(charged_input, charged_output),
                "stopped": self._stopped or any(row["event"] == "stopped" for row in self._events)}

    def _stop(self, reason, *, call_id=None, usage=None, **detail):
        stage = getattr(self, '_active_stage', None)
        global_stop = (detail.pop('global_stop', False)
                       or reason in {'usage_exceeded_reservation', 'ledger_integrity_error'}
                       or detail.get('http_status') in (401, 403))
        recoverable = (stage in {'plan', 'resolve'} and self._reader_capacity is not None
                       and not global_stop)
        self._stopped = not recoverable
        self._search_exhausted = self._search_exhausted or recoverable
        detail.setdefault('failure_kind', failure_kind({'reason': reason, **detail}))
        self._append({"event": "search_interrupted" if recoverable else "stopped",
                      "reason": reason, "call_id": call_id, "stage": stage,
                      "usage": usage, 'global_stop': global_stop, **detail})
        error = SearchInterrupted if recoverable else DiagnosticStopped
        raise error(reason, stage=stage, global_stop=global_stop,
                    request_sent=detail.get('request_sent', True), details=detail)

    def protect_answer(self, *, input_tokens: int):
        """Reserve one Reader call before search, including the input margin.

        The caller declares a maximum Reader input size. Oversize requests fail
        explicitly; neither evidence nor reasoning output is silently truncated.
        Call after any live construction work, before query execution.
        """
        with self._lock:
            if self._closed or self._stopped or self._reader_capacity is not None:
                raise DiagnosticStopped('cannot protect Reader on this backend')
            if type(input_tokens) is not int or input_tokens <= 0:
                raise ValueError('Reader input reservation must be positive')
            outputs = self.stage_caps['answer']
            capacity = (input_tokens, outputs, self._cost(input_tokens, outputs))
            if not self._fits(self.summary(), input_tokens, outputs, calls=1):
                self._stop('reader_admission_preflight')
            if self.shared_budget is not None:
                try:
                    self._reader_hold = self.shared_budget.reserve(
                        self.identity, *capacity, protect=True,
                        wait_seconds=self.profile.timeout_seconds if self.profile else 0)
                except BudgetUnavailable as exc:
                    self._stop('reader_admission_preflight', request_sent=False, **exc.details)
            self._reader_capacity = capacity
            self._query_admitted = True
            self._append({'event': 'reader_protected', 'input_tokens': input_tokens,
                          'output_tokens': outputs, 'estimated_usd': capacity[2],
                          'shared_hold': self._reader_hold})

    def _fits(self, current, inputs, outputs, *, calls):
        total_input = current['charged_input_tokens'] + inputs
        total_output = current['charged_output_tokens'] + outputs
        return (current['calls'] + calls <= self.limits.max_calls
                and total_input <= self.limits.max_input_tokens
                and total_output <= self.limits.max_output_tokens
                and self._cost(total_input, total_output) <= self.limits.max_estimated_usd)

    def _preflight_failure(self, stage, reason):
        if self._reader_capacity is not None and stage in {'plan', 'resolve'}:
            self._search_exhausted = True
            self._append({'event': 'search_bounded', 'reason': reason, 'stage': stage})
            raise SearchBudgetExhausted(reason)
        self._stop(reason)

    def invoke(self, operation: str, payload: Mapping[str, object]) -> Mapping[str, object]:
        with self._lock:
            if self._closed or self._stopped:
                raise DiagnosticStopped("diagnostic backend is closed or stopped")
            if (not isinstance(payload, Mapping) or set(payload) != {"stage", "instruction", "payload"}
                    or payload.get("stage") not in self.stage_caps
                    or operation != "fusion_" + payload["stage"]
                    or not isinstance(payload["instruction"], str)
                    or not isinstance(payload["payload"], Mapping)):
                raise ValueError("diagnostic operation must contain one matching SemanticRequest")
            stage = payload["stage"]
            self._active_stage = stage
            if (stage == 'plan' and not self._query_admitted and self.profile is not None
                    and self.profile.reader_input_reserve):
                self.protect_answer(input_tokens=self.profile.reader_input_reserve)
            if self._search_exhausted and stage != 'answer':
                self._preflight_failure(stage, 'search_already_bounded')
            wire_payload, compacted = (compact_evidence_views(payload["payload"])
                if self.profile is not None and self.profile.compact_evidence_views
                else (payload["payload"], False))
            wire_payload, policy_view = host_policy_wire_view(wire_payload)
            view_instruction = (
                "\nAn evidence view with same_items_as refers to that named evidence array "
                "in the payload, in the same order; omit_fields only removes the listed "
                "fields. Read the referenced original text and provenance; no evidence is omitted."
                if compacted else "")
            if policy_view:
                view_instruction += (
                    '\nPolicy parameters marked host_only_inventory are local verification '
                    'inventories referenced by digest, not answer evidence. The host retains '
                    'the original sealed proof. Use the supplied proof status, conclusion, '
                    'witnesses and policy mode; do not infer omitted inventory contents.')
            request = {
                "model": self.profile.model if self.profile else MODEL,
                "reasoning_effort": self.profile.reasoning_effort if self.profile else REASONING_EFFORT,
                "response_format": {"type": "json_object"},
                "max_completion_tokens": self.stage_caps[stage],
                "messages": [
                    {"role": "system", "content": payload["instruction"] + view_instruction + "\nReturn one JSON object."},
                    {"role": "user", "content": _json_bytes({"stage": stage, "payload": wire_payload}).decode("utf-8")},
                ],
            }
            if self.profile is not None and self.profile.compact_reference_views and stage == 'plan':
                from .wire_reference_view import compact_request
                request = compact_request(request, self._encoding)
            # Include role/format overhead, then reserve a 20% input margin.
            input_estimate = 3 + sum(4 + len(self._encoding.encode(message["role"]))
                + len(self._encoding.encode(message["content"], disallowed_special=()))
                for message in request["messages"])
            reserved_input = math.ceil(input_estimate * 1.2)
            reserved_output = self.stage_caps[stage]
            if request['model'] in {'gpt-5.4-mini', 'gpt-5-mini'} and reserved_input > 272000:
                self._preflight_failure(stage, 'context_window_preflight')
            current = self.summary()
            protected = self._reader_capacity if stage != 'answer' else None
            if not self._fits(current,
                    reserved_input + (protected[0] if protected else 0),
                    reserved_output + (protected[1] if protected else 0),
                    calls=2 if protected else 1):
                self._preflight_failure(stage, 'hard_budget_preflight')
            if stage == 'answer' and self._reader_capacity is not None:
                if reserved_input > self._reader_capacity[0]:
                    self._stop('reader_request_exceeds_protected_capacity')
            call_id = f"call-{current['calls'] + 1:04d}"
            from .residual import current_residual
            residual = current_residual()
            residual_ticket = (residual.reserve(stage, reserved_input, reserved_output)
                               if residual is not None else None)
            ticket = None
            if self.shared_budget is not None:
                try:
                    if stage == 'answer' and self._reader_hold is not None:
                        ticket = self.shared_budget.activate(self._reader_hold,
                            self.identity + ':' + call_id, reserved_input, reserved_output,
                            self._cost(reserved_input, reserved_output))
                        self._reader_hold = None
                    else:
                        ticket = self.shared_budget.reserve(self.identity + ':' + call_id,
                            reserved_input, reserved_output, self._cost(reserved_input, reserved_output),
                            wait_seconds=self.profile.timeout_seconds if self.profile else 0)
                except BudgetUnavailable as exc:
                    if residual is not None:
                        residual.cancel_unsent(residual_ticket)
                    if stage in {'plan', 'resolve'} and self._reader_capacity is not None:
                        self._preflight_failure(stage, 'shared_budget_preflight')
                    self._stop('shared_budget_preflight', request_sent=False, **exc.details)
            if stage == 'answer':
                self._reader_capacity = None
            request_hash = _write_new(self.run_dir / "requests" / f"{call_id}.json",
                                      _json_bytes({"operation": operation, "semantic_request": payload,
                                                   "provider_request": request}))
            self._append({"event": "reserved", "call_id": call_id, "operation": operation,
                          "stage": stage, "request_sha256": request_hash,
                          "reserved_input_tokens": reserved_input,
                          "reserved_output_tokens": reserved_output,
                          "reserved_estimated_usd": self._cost(reserved_input, reserved_output),
                          **({"shared_ticket": ticket} if ticket is not None else {})})
            # Once reserved, every failure leaves a durable stop or an unresolved
            # reservation. Neither may be retried by reopening the same run.
            try:
                response = self.transport(request)
            except BaseException as exc:
                if residual is not None and isinstance(exc, CallFailure) and not exc.request_sent:
                    residual.cancel_unsent(residual_ticket)
                if ticket is not None:
                    if isinstance(exc, CallFailure) and not exc.request_sent:
                        self.shared_budget.cancel_unsent(ticket)
                    else:
                        self.shared_budget.abandon(ticket)
                if not isinstance(exc, Exception):
                    raise
                response = getattr(exc, "response", None)
                body = getattr(response, "content", None)
                raw_hash = (_write_new(self.run_dir / "responses" / f"{call_id}.raw", body)
                            if isinstance(body, bytes) else None)
                self._stop("transport_exception", call_id=call_id,
                           error_type=type(exc).__name__, response_sha256=raw_hash,
                           failure_kind=failure_kind(exc),
                           execution_reason=str(exc) if isinstance(exc, CallFailure) else None,
                           http_status=getattr(exc, 'status_code', None),
                           request_sent=getattr(exc, 'request_sent', True),
                           global_stop=getattr(exc, 'global_stop', False))
            try:
                body = response if isinstance(response, bytes) else (
                    response.encode("utf-8") if isinstance(response, str) else _json_bytes(response))
                response_hash = _write_new(self.run_dir / "responses" / f"{call_id}.raw", body)
                try:
                    decoded = json.loads(body, parse_constant=_reject_non_json_constant)
                except (ValueError, UnicodeError):
                    self._stop("invalid_response_json", call_id=call_id, response_sha256=response_hash)
                usage = decoded.get("usage") if isinstance(decoded, Mapping) else None
                if (not isinstance(usage, Mapping)
                        or any(type(usage.get(name)) is not int or usage[name] < 0
                               for name in ("prompt_tokens", "completion_tokens"))):
                    self._stop("unknown_usage", call_id=call_id, response_sha256=response_hash)
                usage = dict(usage)
                if residual is not None:
                    residual.settle(residual_ticket, usage)
                if ticket is not None:
                    self.shared_budget.settle(ticket, usage["prompt_tokens"], usage["completion_tokens"],
                        self._cost(usage["prompt_tokens"], usage["completion_tokens"]))
                if (usage["prompt_tokens"] > reserved_input or usage["completion_tokens"] > reserved_output):
                    self._stop("usage_exceeded_reservation", call_id=call_id, usage=usage,
                               response_sha256=response_hash)
                choices = decoded.get("choices")
                if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], Mapping):
                    self._stop("invalid_response_choice", call_id=call_id, usage=usage,
                               response_sha256=response_hash)
                choice = choices[0]
                if choice.get('finish_reason') == 'content_filter':
                    self._stop('content_filtered', call_id=call_id, usage=usage,
                               response_sha256=response_hash)
                if isinstance(choice.get('message'), Mapping) and choice['message'].get('refusal'):
                    self._stop('provider_refusal', call_id=call_id, usage=usage,
                               response_sha256=response_hash)
                if choice.get("finish_reason") != "stop":
                    details = usage.get("completion_tokens_details") or {}
                    message = choice.get("message") or {}
                    if (choice.get("finish_reason") == "length" and not message.get("content")
                            and usage["completion_tokens"] > 0
                            and details.get("reasoning_tokens") == usage["completion_tokens"]):
                        limit_reached = usage['completion_tokens'] >= reserved_output
                        self._stop("reasoning_budget_exhausted" if limit_reached
                                   else "provider_ended_before_completion_limit",
                                   call_id=call_id, usage=usage, response_sha256=response_hash,
                                   requested_completion_tokens=reserved_output,
                                   requested_limit_reached=limit_reached,
                                   finish_reason=choice.get('finish_reason'))
                    self._stop("response_truncated" if choice.get("finish_reason") == "length"
                               else "unexpected_finish_reason", call_id=call_id, usage=usage,
                               response_sha256=response_hash)
                message = choice.get("message")
                try:
                    content = message.get("content") if isinstance(message, Mapping) else None
                    parsed = json.loads(content, parse_constant=_reject_non_json_constant) if isinstance(content, str) else None
                    if not isinstance(parsed, dict):
                        raise ValueError("response must contain a JSON object")
                except ValueError:
                    self._stop("invalid_content_json", call_id=call_id, usage=usage,
                               response_sha256=response_hash)
                parsed_hash = _write_new(self.run_dir / "responses" / f"{call_id}.parsed.json", _json_bytes(parsed))
                self._append({"event": "settled", "call_id": call_id, "usage": usage,
                              "response_sha256": response_hash, "parsed_sha256": parsed_hash,
                              "estimated_usd": self._cost(usage["prompt_tokens"], usage["completion_tokens"]),
                              "finish_reason": "stop"})
                return parsed
            except BaseException as exc:
                # This also covers interrupted or failed artifact writes.
                if ticket is not None:
                    self.shared_budget.abandon(ticket)
                if not isinstance(exc, SearchInterrupted):
                    self._stopped = True
                raise

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._reader_hold is not None:
                self.shared_budget.release(self._reader_hold)
                self._reader_hold = None
            self.lock_path.unlink()
            close_transport = getattr(self.transport, "close", None)
            if close_transport is not None:
                close_transport()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
