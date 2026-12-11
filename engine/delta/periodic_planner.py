"""Minimal periodic full view for Planner and optional settlement calls.

The host retains the complete request. Intermediate ordinary Planner calls
contain newly added evidence and current supporting, contradicting, or pending
witnesses.  An independent settlement ablation can omit bodies that are neither
pending nor current witnesses.  No model call, reread protocol, evidence index,
or new action schema is added.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace

from .backend import canonical
from .controller import BODY_FIELDS, REF_FIELDS, evidence_key


DELTA_INSTRUCTION = (
    "\nThis intermediate planning turn shows evidence added since the previous "
    "planning turn. The structured obligation state records earlier conclusions. "
    "The host retains all exact evidence bodies and restores them on scheduled "
    "full-review turns. An omitted body is not absent from host memory."
)

SETTLEMENT_INSTRUCTION = (
    "\nThis intermediate settlement turn shows evidence added since the previous "
    "settlement turn. Earlier evidence remains recorded by reference and structured "
    "assessment; the host restores every exact body on scheduled full-review turns."
)


def _refs_in(value):
    if isinstance(value, Mapping):
        nested = value.get("ref")
        if isinstance(nested, Mapping) and all(field in nested for field in REF_FIELDS):
            yield nested
        elif all(field in value for field in REF_FIELDS):
            yield value
        else:
            for child in value.values():
                yield from _refs_in(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _refs_in(child)


def _required_refs(payload):
    state = payload.get("progressive_control")
    if not isinstance(state, Mapping):
        return ()
    values = []
    for row in state.get("states", ()):
        if not isinstance(row, Mapping):
            continue
        for field in ("supporting_refs", "contradicting_refs", "pending_refs"):
            values.extend(_refs_in(row.get(field, ())))
    return tuple(values)


def _filter_body_fields(payload, selected_keys):
    result = deepcopy(payload)
    for field in BODY_FIELDS:
        rows = result.get(field)
        if not isinstance(rows, (list, tuple)):
            continue
        filtered = [row for row in rows if evidence_key(row) in selected_keys]
        result[field] = tuple(filtered) if isinstance(rows, tuple) else filtered
    return result


def _needs_relation_contract(payload):
    state = payload.get("progressive_control")
    if not isinstance(state, Mapping):
        return True
    contract = state.get("contract")
    if not isinstance(contract, Mapping):
        return True
    obligations = contract.get("obligations")
    if not isinstance(obligations, (list, tuple)):
        return True
    for obligation in obligations:
        if not isinstance(obligation, Mapping):
            return True
        operators = obligation.get("required_operators", ())
        if isinstance(operators, (list, tuple)) and "relation" in operators:
            return True
    return False


def _has_prior_support(payload):
    deficits = payload.get("deficits")
    if not isinstance(deficits, (list, tuple)):
        return False
    essential = [row for row in deficits
                 if isinstance(row, Mapping) and row.get("essential", True)]
    return bool(essential) and all(
        row.get("support_level") not in (None, "unsupported")
        for row in essential
    )


class PeriodicPlannerBackend:
    """One-for-one request adapter; it never introduces another completion."""

    def __init__(self, backend, *, full_interval=3, compact_settlement=False,
                 retain_active_witnesses=True, history_window=None,
                 omit_unused_relation_contract=False,
                 require_prior_support=False,
                 receipt=None, token_counter=None):
        if type(full_interval) is not int or full_interval < 2:
            raise ValueError("full_interval must be an integer of at least two")
        self.backend = backend
        self.full_interval = full_interval
        self.compact_settlement = bool(compact_settlement)
        self.retain_active_witnesses = bool(retain_active_witnesses)
        if history_window is not None and (
                type(history_window) is not int or history_window < 0):
            raise ValueError("history_window must be a nonnegative integer or None")
        self.history_window = history_window
        self.omit_unused_relation_contract = bool(omit_unused_relation_contract)
        self.require_prior_support = bool(require_prior_support)
        self.receipt = receipt or (lambda _row: None)
        self.token_counter = token_counter
        self.ordinary_count = 0
        self.settlement_count = 0
        # Planner and settlement observe different moments in the host loop.
        # Keep separate cursors so evidence first seen by settlement remains
        # "new" for the following ordinary planning turn as well.
        self.planner_rows = {}
        self.settlement_rows = {}

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def tokens(self, request):
        if self.token_counter is None:
            from .wire_cost import request_tokens
            self.token_counter = request_tokens
        return self.token_counter(request)

    def _full(self, request, reason):
        return request, "full", reason

    def _smaller_view(self, request, candidate_payload, instruction, *, reason):
        candidate = replace(
            request,
            payload=candidate_payload,
            instruction=request.instruction + instruction,
        )
        full_tokens = self.tokens(request)
        delta_tokens = self.tokens(candidate)
        if delta_tokens >= full_tokens:
            return self._full(request, "wire_not_smaller")
        self.receipt({
            "event": "periodic_view_gate",
            "ordinary_count": self.ordinary_count,
            "mode": "delta",
            "reason": reason,
            "full_tokens": full_tokens,
            "delta_tokens": delta_tokens,
            "available_evidence": len(request.payload.get("candidate_evidence", ())),
            "delivered_evidence": len(candidate_payload.get("candidate_evidence", ())),
        })
        return candidate, "delta", reason

    def prepare(self, request):
        if request.stage != "plan":
            return self._full(request, "non_plan")
        payload = request.payload
        if payload.get("control_phase") == "settle":
            if not self.compact_settlement:
                return self._full(request, "settlement_unchanged")
            rows = payload.get("candidate_evidence")
            if not isinstance(rows, (list, tuple)) or not all(isinstance(row, Mapping) for row in rows):
                return self._full(request, "unsupported_evidence_schema")
            self.settlement_count += 1
            current = {evidence_key(row): canonical(row) for row in rows}
            changed = {key for key, value in current.items()
                       if self.settlement_rows.get(key) != value}
            removed = set(self.settlement_rows) - set(current)
            self.settlement_rows = current
            if self.settlement_count == 1:
                return self._full(request, "settlement_initial")
            if payload.get("rounds_left") == 1:
                return self._full(request, "settlement_final")
            if removed:
                return self._full(request, "settlement_evidence_removed")
            if (self.settlement_count - 1) % self.full_interval == 0:
                return self._full(request, "settlement_periodic")
            required = ({evidence_key(ref) for ref in _required_refs(payload)}
                        if self.retain_active_witnesses else set())
            # Newly acquired rows are not yet present in progressive_control:
            # that ledger is exactly what this settlement call is about to
            # update.  Dropping them here caused the earlier 30 -> 20 failure.
            selected = changed | required
            candidate_payload = _filter_body_fields(payload, selected)
            return self._smaller_view(
                request,
                candidate_payload,
                SETTLEMENT_INSTRUCTION,
                reason="settlement_new_and_active_witnesses",
            )
        rows = payload.get("candidate_evidence")
        if not isinstance(rows, (list, tuple)) or not all(isinstance(row, Mapping) for row in rows):
            return self._full(request, "unsupported_evidence_schema")

        self.ordinary_count += 1

        current = {evidence_key(row): canonical(row) for row in rows}
        changed = {key for key, value in current.items()
                   if self.planner_rows.get(key) != value}
        removed = set(self.planner_rows) - set(current)
        self.planner_rows = current

        if self.ordinary_count == 1:
            return self._full(request, "initial")
        if payload.get("rounds_left") == 1:
            return self._full(request, "final")
        if removed:
            return self._full(request, "evidence_removed")
        if (self.ordinary_count - 1) % self.full_interval == 0:
            return self._full(request, "periodic")
        if self.require_prior_support and not _has_prior_support(payload):
            return self._full(request, "awaiting_prior_support")

        required = ({evidence_key(ref) for ref in _required_refs(payload)}
                    if self.retain_active_witnesses else set())
        selected = changed | required
        candidate_payload = _filter_body_fields(payload, selected)
        history = candidate_payload.get("previous_steps")
        if self.history_window is not None and isinstance(history, (list, tuple)):
            window = history[-self.history_window:] if self.history_window else []
            candidate_payload["previous_steps"] = (
                tuple(window) if isinstance(history, tuple) else list(window)
            )
        if (self.omit_unused_relation_contract
                and not _needs_relation_contract(candidate_payload)):
            candidate_payload.pop("relation_proof_contract", None)
        return self._smaller_view(
            request,
            candidate_payload,
            DELTA_INSTRUCTION,
            reason="planner_intermediate",
        )

    def complete(self, request):
        outgoing, mode, reason = self.prepare(request)
        self.receipt({
            "event": "periodic_view_entered",
            "ordinary_count": self.ordinary_count,
            "stage": request.stage,
            "mode": mode,
            "reason": reason,
        })
        return self.backend.complete(outgoing)
