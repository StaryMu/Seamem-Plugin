"""Short residual evidence handoffs backed by a Host-owned topology cursor.

The first model request is unchanged. After Owner retrieval begins, evidence
bodies are tracked across Settlement and Planner phases. Unaccepted pending
evidence remains assessable on later settlement calls. Later
requests carry only new bodies, current supporting or contradicting witnesses,
and a small cursor record supplied by ``TopologyOwnerGate``. There is no fixed
every-N-round full view and lack of support alone never restores one.

This adapter reduces delivery size only. It does not skip model calls.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy

from .backend import canonical
from .controller import evidence_key
from .pending_once_settlement import (
    PendingOnceSettlementBackend,
    _active_nonpending_keys,
    _filter_pending_rows,
    _pending_handles,
)
from .periodic_planner import (
    _filter_body_fields,
    _needs_relation_contract,
)


RESIDUAL_TOPOLOGY_INSTRUCTION = (
    "\nThis is a residual topology handoff. Evidence bodies shown here are newly "
    "read, still pending assessment, or current supporting/contradicting witnesses. Earlier bodies remain "
    "in Host memory and their accepted state remains in progressive_control. Use "
    "topology_cursor to continue the current Owner path; do not treat omitted old "
    "bodies as absent evidence."
)


class ResidualTopologyBackend(PendingOnceSettlementBackend):
    """Share one evidence-delivery cursor across Planner and Settlement."""

    def __init__(self, backend, *, owner_cursor=None, **kwargs):
        super().__init__(backend, compact_settlement=True, **kwargs)
        self.owner_cursor = owner_cursor
        self.shared_rows = {}

    def _cursor_payload(self, rows, changed, selected):
        owner_state = {}
        if self.owner_cursor is not None:
            getter = getattr(self.owner_cursor, "cursor_payload", None)
            if callable(getter):
                value = getter()
                if isinstance(value, Mapping):
                    owner_state = dict(value)
        by_key = {evidence_key(row): row for row in rows}
        return {
            "owner": owner_state,
            "seen_evidence_count": len(rows),
            "new_evidence_handles": [
                by_key[key].get("handle") for key in by_key
                if key in changed and isinstance(by_key[key].get("handle"), str)
            ],
            "delivered_evidence_count": len(selected),
        }

    def _delta(self, request, rows, changed, selected, *, reason, pending=None):
        payload = _filter_body_fields(request.payload, selected)
        if pending is not None:
            payload = _filter_pending_rows(payload, pending)
        payload["topology_cursor"] = self._cursor_payload(rows, changed, selected)
        return self._smaller_view(
            request,
            payload,
            RESIDUAL_TOPOLOGY_INSTRUCTION,
            reason=reason,
        )

    def prepare(self, request):
        if request.stage != "plan":
            return self._full(request, "non_plan")
        payload = request.payload
        rows = payload.get("candidate_evidence")
        if (not isinstance(rows, (list, tuple))
                or not all(isinstance(row, Mapping) for row in rows)):
            return self._full(request, "unsupported_evidence_schema")

        current = {evidence_key(row): canonical(row) for row in rows}
        changed = {
            key for key, value in current.items()
            if self.shared_rows.get(key) != value
        }
        # Requests are views over the Host corpus, not the corpus itself.  A
        # row absent from a later Planner/Settlement request was usually
        # filtered by the current phase; it does not mean that evidence was
        # deleted.  Keep a cumulative delivery catalog and resend only when a
        # row is new or its canonical contents changed.
        self.shared_rows.update(current)
        if payload.get("topology_global_review_required") is True:
            return self._full(request, "explicit_global_review")

        if payload.get("control_phase") == "settle":
            self.settlement_count += 1
            handle_to_key = {
                row.get("handle"): evidence_key(row)
                for row in rows if isinstance(row.get("handle"), str)
            }
            current_pending = {
                handle for handle in _pending_handles(payload)
                if handle in handle_to_key
            }
            if payload.get("tool_application") is None:
                # Delivery is not acknowledgement. The native ledger is the
                # authority: rejected or omitted pending evidence must remain
                # assessable, including contract-lock and finish recovery.
                allowed_pending = current_pending
                selected = changed | {handle_to_key[h] for h in current_pending}
                if payload.get("assessment_trigger") == "finish_recovery":
                    selected |= _active_nonpending_keys(payload)
            else:
                # A requested synthesis/retry is a real new signal.  This is a
                # separate stateless model call, so rematerialize only the refs
                # involved in the current application plus active witnesses.
                allowed_pending = current_pending
                pending_keys = {
                    handle_to_key[handle] for handle in current_pending
                }
                selected = pending_keys | changed
                selected |= _active_nonpending_keys(payload)
            return self._delta(
                request, rows, changed, selected,
                pending=allowed_pending,
                reason="residual_settlement_new_and_active",
            )

        self.ordinary_count += 1
        if self.ordinary_count == 1 and self.settlement_count == 0:
            return self._full(request, "initial_planner")
        # Planner consumes the compact obligation ledger and topology cursor.
        # Raw bodies are included only if this is the first request that sees
        # them; bodies already settled by the preceding call are not repeated.
        selected = changed
        outgoing, mode, reason = self._delta(
            request, rows, changed, selected,
            reason="residual_planner_new_and_active",
        )
        if mode != "delta":
            return outgoing, mode, reason
        candidate_payload = deepcopy(outgoing.payload)
        history = candidate_payload.get("previous_steps")
        if self.history_window is not None and isinstance(history, (list, tuple)):
            window = history[-self.history_window:] if self.history_window else []
            candidate_payload["previous_steps"] = (
                tuple(window) if isinstance(history, tuple) else list(window)
            )
        if (self.omit_unused_relation_contract
                and not _needs_relation_contract(candidate_payload)):
            candidate_payload.pop("relation_proof_contract", None)
        if candidate_payload == outgoing.payload:
            return outgoing, mode, reason
        return self._smaller_view(
            request,
            candidate_payload,
            RESIDUAL_TOPOLOGY_INSTRUCTION,
            reason="residual_planner_new_and_active",
        )
