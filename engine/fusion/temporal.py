"""Optional temporal grounding tool over already admitted exact evidence."""
from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
import re
import warnings
from typing import Mapping, Sequence

from .contracts import (DerivedUnit, ReadEvidence, Snapshot, ToolResult, VerifiedProof,
                        canonical_hash, text_hash)
from .obligations import EvidenceObligation
from .proofs import seal_proof, proof_sha256
from .semantic import SemanticBackend, SemanticRequest


TEMPORAL_RELATIONS = frozenset({"at", "before", "after", "overlaps", "interval"})
VERIFIED_TEMPORAL_RELATIONS = frozenset({
    "declared_ordinal", "at", "before", "after", "interval", "relative_offset",
})

TEMPORAL_INSTRUCTION = """Ground temporal expressions only from the supplied exact evidence
and source-declared anchors. Return JSON {conclusions:[{relation,normalized_value,
witnesses:[evidence handles],anchor_ids:[]}]}. relation is at, before, after, overlaps,
or interval. normalized_value is a concise value or comparison target. Use only listed
handles and anchor IDs. If a relative expression lacks a sufficient anchor, omit it.
Do not infer supersession, current/stale state, or facts outside the evidence."""


class TemporalGroundingTool:
    def __init__(self, backend: SemanticBackend) -> None:
        self.backend = backend

    def execute(self, question: str, obligation: EvidenceObligation,
                evidence: Sequence[ReadEvidence]) -> ToolResult:
        evidence = tuple(evidence)
        if not evidence:
            return ToolResult(unresolved=("temporal_evidence_required",),
                              reason="no_visible_evidence")
        handles = {f"e{index}": item for index, item in enumerate(evidence)}
        anchors = {}
        for item in evidence:
            for anchor in item.declared_metadata.anchors:
                anchors[anchor.anchor_id] = anchor
        response = self.backend.complete(SemanticRequest(
            "resolve", TEMPORAL_INSTRUCTION,
            {"question": question, "obligation": asdict(obligation),
             "evidence": [{"handle": handle, **asdict(item)} for handle, item in handles.items()],
             "declared_anchors": [asdict(anchors[key]) for key in sorted(anchors)],
             "capability": "temporal_grounding"},
        ))
        rows = response.get("conclusions", []) if isinstance(response, Mapping) else []
        if not isinstance(rows, list):
            rows = []
        units, unresolved = [], []
        for number, row in enumerate(rows):
            try:
                if not isinstance(row, Mapping) or set(row) - {
                        "relation", "normalized_value", "witnesses", "anchor_ids"}:
                    raise ValueError("unsupported temporal conclusion fields")
                relation = row["relation"]
                value = row["normalized_value"]
                witness_handles = row["witnesses"]
                anchor_ids = row.get("anchor_ids", [])
                if (relation not in TEMPORAL_RELATIONS
                        or not isinstance(value, str) or not value.strip()
                        or not isinstance(witness_handles, list) or not witness_handles
                        or any(handle not in handles for handle in witness_handles)
                        or not isinstance(anchor_ids, list)
                        or any(anchor_id not in anchors for anchor_id in anchor_ids)):
                    raise ValueError("temporal conclusion is not bound to admitted inputs")
                refs = tuple(dict.fromkeys(handles[handle].ref for handle in witness_handles))
                conclusion = {"relation": relation, "normalized_value": value}
                identity = canonical_hash({
                    "capability": "temporal_grounding", "conclusion": conclusion,
                    "witness_refs": [asdict(ref) for ref in refs],
                    "anchor_ids": anchor_ids,
                })
                units.append(DerivedUnit(
                    "derived:" + identity, "temporal_grounding", conclusion, refs,
                    tuple(dict.fromkeys(anchor_ids)), "llm_tool_proposal"))
            except (KeyError, TypeError, ValueError) as exc:
                unresolved.append(f"temporal_conclusion_{number}:{exc}")
        reason = "complete" if units and not unresolved else ("partial" if units else "no_grounding")
        return ToolResult(
            unresolved=tuple(unresolved or (() if units else ("temporal_grounding_open",))),
            cost={"resolver_calls": 1, "derived_units": len(units)}, reason=reason,
            derived_units=tuple(units),
        )


def _declared_datetime(raw: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith("Z") else raw)
    except ValueError as exc:
        # Named months avoid the day/month ambiguity of numeric date formats.
        # Two defaults detect missing date components without consulting today.
        months = r'January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec'
        if not re.search(rf'\b({months})\b', raw, re.I) or not re.search(r'\b\d{4}\b', raw):
            raise ValueError('anchor_requires_complete_unambiguous_date') from exc
        try:
            from dateutil.parser import parse
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                parsed = parse(raw, default=datetime(2000, 1, 1), fuzzy=False)
                alternate = parse(raw, default=datetime(2004, 7, 17), fuzzy=False)
            if parsed != alternate:
                raise ValueError('anchor_date_is_incomplete')
        except (ImportError, Warning, OverflowError) as error:
            raise ValueError('anchor_normalization_unavailable') from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _parse_temporal_value(value: str) -> tuple[str, float, str]:
    raw = value.strip()
    if re.fullmatch(r"\d+", raw):
        return "ordinal", float(int(raw)), str(int(raw))
    parsed = _declared_datetime(raw)
    parsed = parsed.astimezone(timezone.utc)
    return "time", parsed.timestamp(), parsed.isoformat().replace("+00:00", "Z")


def _interpret_relative(expression, anchor):
    """Execute an LLM-selected operation; semantic interpretation stays provisional."""
    if (not isinstance(expression, Mapping)
            or set(expression) - {'operation', 'unit', 'offset', 'week_start'}
            or not isinstance(expression.get('operation'), str)
            or not isinstance(expression.get('unit'), str)
            or type(expression.get('offset')) is not int):
        raise ValueError('relative_expression_shape')
    operation, unit, offset = (expression.get('operation'), expression.get('unit'), expression['offset'])
    base = _declared_datetime(anchor)
    if operation == 'duration' and unit in {'second', 'minute', 'hour', 'day', 'week'}:
        if 'week_start' in expression:
            raise ValueError('week_start_requires_calendar_week')
        value = base + timedelta(seconds=offset * {'second': 1, 'minute': 60,
            'hour': 3600, 'day': 86400, 'week': 604800}[unit])
        return {'operator': 'at', 'value': value.isoformat(), 'domain': 'time'}
    if operation != 'calendar_period' or unit not in {'day', 'week', 'month', 'year'}:
        raise ValueError('unsupported_relative_operation')
    start = base.replace(hour=0, minute=0, second=0, microsecond=0)
    if unit == 'week':
        first = expression.get('week_start')
        if type(first) is not int or not 0 <= first <= 6:
            raise ValueError('calendar_week_requires_explicit_week_start_0_monday_6_sunday')
        start += timedelta(days=offset * 7 - (start.weekday() - first) % 7)
        end = start + timedelta(days=7)
    else:
        if 'week_start' in expression:
            raise ValueError('week_start_requires_calendar_week')
        if unit == 'day':
            start += timedelta(days=offset)
            end = start + timedelta(days=1)
        else:
            index = base.year * 12 + (base.month - 1 if unit == 'month' else 0)
            index += offset * (1 if unit == 'month' else 12)
            start = start.replace(year=index // 12, month=index % 12 + 1, day=1)
            end_index = index + (1 if unit == 'month' else 12)
            end = start.replace(year=end_index // 12, month=end_index % 12 + 1)
    return {'operator': 'interval', 'start': start.isoformat(), 'end': end.isoformat(),
            'end_exclusive': True, 'domain': 'time'}


def _unavailable_temporal_proof(
    question: str, snapshot_hash: str, proposal: Mapping[str, object], reason: str,
) -> VerifiedProof:
    seed = {
        "capability": "temporal_constraints",
        "snapshot_hash": snapshot_hash,
        "question_sha256": text_hash(question),
        "proposal": dict(proposal),
    }
    return seal_proof(VerifiedProof(
        proof_id="proof:" + canonical_hash(seed)[:24],
        capability="temporal_constraints",
        snapshot_hash=snapshot_hash,
        question_sha256=text_hash(question),
        status="unavailable",
        conclusion={"disposition": "unavailable"},
        witness_refs=(),
        audit={"proposal": dict(proposal), "reason": reason},
    ))


def ground_temporal_constraint(
    question: str,
    snapshot_hash: str,
    evidence: Sequence[ReadEvidence],
    proposal: Mapping[str, object],
) -> VerifiedProof:
    """Replay one model proposal against exact evidence and declared anchors."""
    if not isinstance(question, str) or not question.strip() or not snapshot_hash:
        raise ValueError("temporal verification requires question and snapshot identity")
    if (not isinstance(proposal, Mapping)
            or not {'relation', 'cue', 'anchor_ids'} <= set(proposal)
            or set(proposal) - {"relation", "cue", "anchor_ids", "expression"}):
        return _unavailable_temporal_proof(
            question, snapshot_hash, proposal if isinstance(proposal, Mapping) else {},
            "proposal_fields")
    relation, cue, anchor_ids = (
        proposal.get("relation"), proposal.get("cue"), proposal.get("anchor_ids"))
    if (not isinstance(relation, str) or relation not in VERIFIED_TEMPORAL_RELATIONS or not isinstance(cue, Mapping)
            or not {'handle', 'surface', 'start', 'end'} <= set(cue)
            or set(cue) - {"handle", "surface", "start", "end", "coordinate_system"}
            or not isinstance(cue.get('handle'), str)
            or not isinstance(anchor_ids, list)
            or any(not isinstance(value, str) or not value for value in anchor_ids)):
        return _unavailable_temporal_proof(question, snapshot_hash, proposal, "proposal_shape")
    handles = {f"e{index}": row for index, row in enumerate(evidence)}
    item = handles.get(cue.get("handle"))
    surface, start, end = cue.get("surface"), cue.get("start"), cue.get("end")
    coordinates = cue.get('coordinate_system', 'evidence')
    if not isinstance(coordinates, str) or coordinates not in {'evidence', 'source'}:
        return _unavailable_temporal_proof(question, snapshot_hash, proposal, 'cue_coordinate_system')
    if coordinates == 'source' and item is not None and type(start) is int and type(end) is int:
        start, end = start - item.ref.start, end - item.ref.start
    if (item is None or not isinstance(surface, str) or not surface
            or type(start) is not int or type(end) is not int
            or not 0 <= start < end <= len(item.text)
            or item.text[start:end] != surface):
        return _unavailable_temporal_proof(question, snapshot_hash, proposal, "cue_not_exact")
    anchors = {
        anchor.anchor_id: anchor
        for row in evidence for anchor in row.declared_metadata.anchors
    }
    if len(set(anchor_ids)) != len(anchor_ids) or any(key not in anchors for key in anchor_ids):
        return _unavailable_temporal_proof(question, snapshot_hash, proposal, "anchor_identity")
    try:
        if 'expression' in proposal and relation != 'relative_offset':
            raise ValueError('expression_requires_relative_offset')
        kinds = [anchors[key].kind.casefold() for key in anchor_ids]
        if relation == "declared_ordinal" and any(
                "ordinal" not in kind for kind in kinds):
            raise ValueError("declared ordinal requires ordinal anchor authority")
        if relation != "declared_ordinal" and any(
                not any(token in kind for token in (
                    "time", "date", "ordinal", "temporal"))
                for kind in kinds):
            raise ValueError("temporal relation requires temporal anchor authority")
        values = [_parse_temporal_value(anchors[key].value) for key in anchor_ids]
        normalized: dict[str, object]
        selection_target: object | None = None
        if relation == "declared_ordinal":
            if len(values) != 1 or values[0][0] != "ordinal":
                raise ValueError("declared ordinal requires one ordinal anchor")
            selection_target = int(values[0][1])
            normalized = {"operator": "at", "value": selection_target, "domain": "ordinal"}
        elif relation == "at":
            if len(values) != 1:
                raise ValueError("at requires one declared anchor")
            selection_target = int(values[0][1]) if values[0][0] == "ordinal" else values[0][2]
            normalized = {
                "operator": "at", "value": selection_target, "domain": values[0][0],
            }
        elif relation in {"before", "after"}:
            if len(values) != 1:
                raise ValueError("before/after requires one declared anchor")
            if not re.search(rf"(?<!\w){relation}(?!\w)", surface, flags=re.IGNORECASE):
                raise ValueError("ordering direction is not present in exact cue")
            selection_target = int(values[0][1]) if values[0][0] == "ordinal" else values[0][2]
            normalized = {
                "operator": relation, "value": selection_target, "domain": values[0][0],
            }
        elif relation == "interval":
            if len(values) != 2 or values[0][0] != values[1][0] or values[0][1] >= values[1][1]:
                raise ValueError("interval requires two ordered anchors in one domain")
            start_value = int(values[0][1]) if values[0][0] == "ordinal" else values[0][2]
            end_value = int(values[1][1]) if values[1][0] == "ordinal" else values[1][2]
            normalized = {
                "operator": "interval", "start": start_value, "end": end_value,
                "domain": values[0][0],
            }
        else:
            if len(values) != 1 or values[0][0] != "time":
                raise ValueError("relative offset requires one date/time anchor")
            match = re.fullmatch(
                r"\s*(\d+)\s+(second|minute|hour|day|week)s?\s+(before|after)\s*",
                surface, flags=re.IGNORECASE)
            if 'expression' in proposal:
                normalized = _interpret_relative(proposal['expression'], anchors[anchor_ids[0]].value)
            elif match is None:
                raise ValueError("relative offset cue is unsupported")
            else:
                amount = int(match.group(1))
                seconds = amount * {
                    "second": 1, "minute": 60, "hour": 3600,
                    "day": 86400, "week": 604800,
                }[match.group(2).casefold()]
                direction = -1 if match.group(3).casefold() == "before" else 1
                resolved = datetime.fromtimestamp(
                    values[0][1], tz=timezone.utc) + timedelta(seconds=direction * seconds)
                selection_target = resolved.isoformat().replace("+00:00", "Z")
                normalized = {
                    "operator": "at", "value": selection_target, "domain": "time",
                    "relative": {
                        "amount": amount, "unit": match.group(2).casefold(),
                        "direction": match.group(3).casefold(), "anchor_id": anchor_ids[0],
                    },
                }
    except (ValueError, OverflowError) as exc:
        return _unavailable_temporal_proof(question, snapshot_hash, proposal, str(exc))
    conclusion: dict[str, object] = {
        "constraint": normalized,
        "anchor_ids": tuple(anchor_ids),
    }
    if selection_target is not None:
        conclusion["selection_target"] = selection_target
    seed = {
        "capability": "temporal_constraints",
        "snapshot_hash": snapshot_hash,
        "question_sha256": text_hash(question),
        "proposal": dict(proposal),
        "conclusion": conclusion,
    }
    return seal_proof(VerifiedProof(
        proof_id="proof:" + canonical_hash(seed)[:24],
        capability="temporal_constraints",
        snapshot_hash=snapshot_hash,
        question_sha256=text_hash(question),
        status="provisional" if 'expression' in proposal else "certified",
        conclusion=conclusion,
        witness_refs=tuple(dict.fromkeys((item.ref, *(row.ref for row in evidence
            if any(anchor.anchor_id in anchor_ids for anchor in row.declared_metadata.anchors))))),
        audit={
            "proposal": dict(proposal),
            "exact_cue": dict(cue),
            "declared_anchors": [asdict(anchors[key]) for key in anchor_ids],
        },
    ))


def verify_temporal_constraint_proof(
    proof: VerifiedProof,
    snapshot: Snapshot,
    question: str,
    evidence: Sequence[ReadEvidence],
) -> bool:
    """Replay a deterministic temporal proposal against packet evidence."""
    if proof.capability != "temporal_constraints":
        return False
    proposal = proof.audit.get("proposal")
    if not isinstance(proposal, Mapping):
        return False
    try:
        replay = ground_temporal_constraint(
            question, snapshot.snapshot_hash, evidence, proposal)
    except (KeyError, TypeError, ValueError):
        return False
    if canonical_hash(asdict(replay)) == canonical_hash(asdict(proof)):
        return True
    # A later read may add witnesses carrying the same declared anchor. The
    # original sealed proof remains valid on its original support scope; require
    # every semantic field to replay identically, not just its final answer.
    if (proof.status not in {'certified', 'provisional'} or replay.status != proof.status
            or proof.proof_sha256 != proof_sha256(proof)
            or not set(proof.witness_refs).issubset(replay.witness_refs)):
        return False
    handles = {f'e{index}': row for index, row in enumerate(evidence)}
    cue = proposal.get('cue', {})
    item = handles.get(cue.get('handle')) if isinstance(cue, Mapping) else None
    if item is None or item.ref not in proof.witness_refs:
        return False
    original_anchors = {
        anchor.anchor_id for row in evidence if row.ref in proof.witness_refs
        for anchor in row.declared_metadata.anchors
    }
    if not set(proposal.get('anchor_ids', ())).issubset(original_anchors):
        return False
    scoped_replay = seal_proof(replace(
        replay, witness_refs=proof.witness_refs, proof_sha256=''))
    return canonical_hash(asdict(scoped_replay)) == canonical_hash(asdict(proof))


__all__ = [
    "TEMPORAL_RELATIONS", "VERIFIED_TEMPORAL_RELATIONS", "TemporalGroundingTool",
    "ground_temporal_constraint", "verify_temporal_constraint_proof",
]
