"""Periodic Settlement view that materializes each pending body once.

The Host keeps every evidence row and the native obligation ledger.  Between
full calibration turns, only newly materialized pending evidence plus current
supporting or contradicting witnesses carries body text.  Older unresolved
pending refs remain in structured state and return on the next full turn.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy

from .backend import canonical
from .controller import evidence_key
from .periodic_planner import PeriodicPlannerBackend, _filter_body_fields, _refs_in


PENDING_ONCE_INSTRUCTION = (
    "\nThis intermediate settlement turn materializes only pending evidence first "
    "seen since the previous settlement view. Older unresolved evidence remains in "
    "the Host ledger by reference and returns on the next scheduled full calibration. "
    "Every contribution, equivalence, or dismissal in this response must cite at "
    "least one handle listed in pending_evidence. Do not reassess old conclusions "
    "without newly materialized pending evidence."
)


def _active_nonpending_keys(payload):
    progressive = payload.get("progressive_control")
    if not isinstance(progressive, Mapping):
        return set()
    keys = set()
    for state in progressive.get("states", ()):
        if not isinstance(state, Mapping):
            continue
        for field in ("supporting_refs", "contradicting_refs"):
            keys.update(evidence_key(ref) for ref in _refs_in(state.get(field, ())))
    return keys


def _pending_handles(payload):
    result = set()
    for row in payload.get("pending_evidence", ()):
        if not isinstance(row, Mapping):
            continue
        handles = row.get("handles", ())
        if isinstance(handles, (list, tuple)):
            result.update(handle for handle in handles if isinstance(handle, str))
    return result


def _filter_pending_rows(payload, allowed_handles):
    result = deepcopy(payload)
    pending = []
    for row in result.get("pending_evidence", ()):
        if not isinstance(row, Mapping):
            continue
        handles = [handle for handle in row.get("handles", ()) if handle in allowed_handles]
        if handles:
            value = dict(row)
            value["handles"] = handles
            pending.append(value)
    result["pending_evidence"] = pending
    return result


class PendingOnceSettlementBackend(PeriodicPlannerBackend):
    """Use native Planner policy and a one-materialization pending evidence view."""

    def prepare(self, request):
        payload = request.payload
        if (request.stage != "plan" or payload.get("control_phase") != "settle"):
            return super().prepare(request)
        rows = payload.get("candidate_evidence")
        if (not isinstance(rows, (list, tuple))
                or not all(isinstance(row, Mapping) for row in rows)):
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
        if payload.get("tool_application") is not None:
            return self._full(request, "settlement_tool_application")
        if (self.settlement_count - 1) % self.full_interval == 0:
            return self._full(request, "settlement_periodic")

        handle_to_key = {
            row.get("handle"): evidence_key(row)
            for row in rows if isinstance(row.get("handle"), str)
        }
        new_pending = {
            handle for handle in _pending_handles(payload)
            if handle_to_key.get(handle) in changed
        }
        selected = changed | _active_nonpending_keys(payload)
        candidate_payload = _filter_body_fields(payload, selected)
        candidate_payload = _filter_pending_rows(candidate_payload, new_pending)
        return self._smaller_view(
            request,
            candidate_payload,
            PENDING_ONCE_INSTRUCTION,
            reason="settlement_new_pending_once",
        )

    def complete(self, request):
        outgoing, mode, reason = self.prepare(request)
        self.receipt({
            "event": "periodic_view_entered",
            "ordinary_count": self.ordinary_count,
            "settlement_count": self.settlement_count,
            "stage": request.stage,
            "mode": mode,
            "reason": reason,
        })
        response = self.backend.complete(outgoing)
        if (mode != "delta" or request.payload.get("control_phase") != "settle"
                or not isinstance(response, Mapping)):
            return response

        allowed = _pending_handles(outgoing.payload)
        visible = {row.get("handle") for row in outgoing.payload.get("candidate_evidence", ())
                   if isinstance(row, Mapping) and isinstance(row.get("handle"), str)}
        tool_assessment = (request.payload.get("tool_application") is not None
                           or request.payload.get("assessment_trigger") == "finish_recovery")
        filtered = dict(response)
        dropped = 0
        delivery_errors = []
        for field in ("contributions", "equivalences", "dismissals"):
            rows = response.get(field, ())
            if not isinstance(rows, list):
                continue
            kept = []
            for index, row in enumerate(rows):
                witnesses = row.get("witnesses", ()) if isinstance(row, Mapping) else ()
                if (isinstance(witnesses, list) and witnesses
                        and all(isinstance(handle, str) for handle in witnesses)
                        and set(witnesses).issubset(visible)
                        and (tool_assessment or set(witnesses) & allowed)):
                    kept.append(row)
                else:
                    dropped += 1
                    delivery_errors.append(f"{field}_{index}:witnesses outside delivered assessment scope or invalid")
            filtered[field] = kept
        filtered["delivery_errors"] = delivery_errors
        self.receipt({
            "event": "pending_once_response_filter",
            "allowed_pending_handles": len(allowed),
            "dropped_rows": dropped,
        })
        return filtered
