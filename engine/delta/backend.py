"""Per-query semantic backend adapter; every send uses the parent's accounting.

Settlement remains full in this first runtime integration: pending witnesses
alone do not establish the full support/contradiction dependency closure.
Only action planning is eligible for delta delivery.
"""
from copy import deepcopy
from dataclasses import replace
import json

from .controller import AdaptiveDeltaController, DeltaConfig, evidence_key


DELTA_INSTRUCTION = (
    '\nThis planning view contains only changed evidence bodies. The complete '
    'evidence_index describes locally retained evidence, not proof of its content. '
    'Use the current obligation state without assuming omitted evidence is absent. '
    'If you need old bodies or a global recheck, return {"delta_review_full":true}; '
    'the host will send the complete original view before accepting an action. '
    'Otherwise return the original action schema.'
)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


class DeltaBackend:
    """One instance per query, placed outside the unchanged 006 backend.

    The original request is kept for full review; receipts stay host-side.
    At most one review call is added per delta action proposal. Exceptions from
    the wrapped accounting backend propagate without retries or duplicate sends.
    """

    def __init__(self, backend, *, enabled=True, receipt=None):
        self.backend = backend
        self.enabled = enabled
        self.receipt = receipt or (lambda row: None)
        self.controller = AdaptiveDeltaController(DeltaConfig(calibration_interval=3))
        self.previous = None
        self.rows = {}
        self.sequence = 0
        self.force_full = False

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def _send(self, request, mode, reason):
        # Persist intent before entering the accounted backend, then completion.
        self.sequence += 1
        event = dict(sequence=self.sequence, stage=request.stage, mode=mode, reason=reason)
        self.receipt({**event, 'event': 'delivery_entered'})
        result = self.backend.complete(request)
        self.receipt({**event, 'event': 'delivery_returned'})
        return result

    def complete(self, request):
        if not self.enabled or request.stage != 'plan':
            return self._send(request, 'full', 'disabled' if not self.enabled else 'non_plan')
        payload = request.payload
        if payload.get('control_phase') == 'settle':
            return self._send(request, 'full', 'settlement_dependency_closure')
        rows = payload.get('candidate_evidence', [])
        if not isinstance(rows, (list, tuple)) or not all(isinstance(row, dict) for row in rows):
            self.force_full = True
            return self._send(request, 'full', 'unsupported_evidence_schema')
        current = {evidence_key(row): canonical(row) for row in rows}
        changed = [row for row in rows if self.rows.get(evidence_key(row)) != canonical(row)]
        # Structured state changes are conservatively global risk; an absent
        # contract/state is not permission to infer coverage from local text.
        signals = {}
        previous = self.previous
        if previous is not None:
            for field, flag in (
                ('relations', 'new_relation'), ('visible_claims', 'new_entity'),
                ('verified_proofs', 'new_relation'), ('state_proofs', 'new_time'),
                ('derived_units', 'new_relation'),
            ):
                if canonical(payload.get(field)) != canonical(previous.get(field)):
                    signals[flag] = True
            if set(self.rows) - set(current):
                signals['ledger_invalid'] = True
        state = payload.get('progressive_control')
        if not isinstance(state, dict):
            signals['ledger_invalid'] = True
        # Until the exact locked-contract schema is supplied, inspect the full
        # structured state for global operators and contested support.
        state_text = canonical(state).lower()
        if any('"' + word + '"' in state_text for word in (
            'all', 'many', 'count', 'aggregate', 'temporal', 'state', 'contested', 'conflict'
        )):
            signals['exhaustive'] = True
        if self.force_full:
            signals['recovery_failed'] = True
        round_index = 0 if self.controller.last_decision is None else self.controller.last_decision.round_index + 1
        decision, view = self.controller.prepare(
            payload, round_index=round_index, current_rows=changed, all_rows=rows,
            signals=signals, is_final=payload.get('rounds_left') == 1,
        )
        # Unresolved global obligations require full on every observation, not
        # only when the risk flag first appears.
        full = decision.mode == 'full' or bool(signals)
        self.previous, self.rows = deepcopy(payload), current
        self.force_full = False
        if full:
            response = self._send(request, 'full', decision.reason if decision.mode == 'full' else 'persistent_risk')
        else:
            body = deepcopy(view.payload)
            body.pop('delta_control', None)  # audit receipt is not model evidence
            response = self._send(replace(request, payload=body,
                instruction=request.instruction + DELTA_INSTRUCTION), 'delta', decision.reason)
        action = response.get('action', {}) if isinstance(response, dict) else {}
        wants_review = isinstance(response, dict) and response.get('delta_review_full') is True
        finishing = isinstance(action, dict) and action.get('tool') in {'finish', 'request_finish'}
        if not full and (wants_review or finishing):
            response = self._send(request, 'full', 'requested_review' if wants_review else 'finish_review')
            self.force_full = True
        return response
