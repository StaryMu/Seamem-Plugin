"""AR-P001 zero-provider profile, oracle-side witness, and pressure census.

The profiler intentionally measures the *unreduced* D009 non-root span set.
It does not implement Owner, Family, routing, retrieval, Reader, or Judge
behavior.  Query-side oracle metadata is consumed only after each context has
been built through the query-blind D009 surface.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil
import re
from statistics import median
from typing import Iterable, Mapping, Sequence

from shared_foundation.canonical import canonical_sha256, reject_forbidden_keys

from .ar_p001_dataset import (
    ARContextRecord,
    ARDatasetSnapshot,
    ARQueryIdentity,
    ARQueryRecord,
    DATASET_NAME,
    DATASET_REVISION,
    MICROSET_SALT,
    SOURCE_SPECS,
)
from .contracts import ObservationContext, SourceAddress, sha256_text
from .span_substrate import RawSpanNode, RawSpanSubstrate, RawSpanSubstrateBuilder


P001_ID = "AR-P001"
EVIDENCE_CLASS = "structural_zero_provider_non_causal"
FORBIDDEN_ARTIFACT_FIELDS = frozenset(
    {
        "query",
        "question",
        "questions",
        "answer",
        "answers",
        "reference_answers",
        "gold",
        "gold_answers",
        "context",
        "raw_text",
        "content",
        "previous_event",
        "previous_events",
        "haystack_sessions",
    }
)
LONGMEM_MICROSET_QUOTAS = {
    "knowledge-update": 1,
    "multi-session": 2,
    "single-session-assistant": 1,
    "single-session-preference": 1,
    "single-session-user": 1,
    "temporal-reasoning": 2,
}


Range = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Addressability:
    unit_count: int
    exact_addressable_unit_count: int
    case_insensitive_only_unit_count: int
    ranges: tuple[Range, ...]
    unit_text_hashes_sha256: str

    @property
    def raw_addressable_unit_count(self) -> int:
        return (
            self.exact_addressable_unit_count
            + self.case_insensitive_only_unit_count
        )

    def public_row(self) -> dict[str, object]:
        return {
            "unit_count": self.unit_count,
            "exact_addressable_unit_count": self.exact_addressable_unit_count,
            "case_insensitive_only_unit_count": (
                self.case_insensitive_only_unit_count
            ),
            "raw_addressable_unit_count": self.raw_addressable_unit_count,
            "raw_addressable_range_count": len(self.ranges),
            "unit_text_hashes_sha256": self.unit_text_hashes_sha256,
        }


@dataclass(frozen=True, slots=True)
class BuiltContext:
    record: ARContextRecord
    substrate: RawSpanSubstrate
    candidates: tuple[RawSpanNode, ...]
    public_summary: dict[str, object]


@dataclass(frozen=True, slots=True)
class ARP001Profile:
    full_diagnostics: dict[str, object]
    aggregate_profile: dict[str, object]
    microset_manifest: dict[str, object]


def _all_occurrences(haystack: str, needle: str) -> tuple[Range, ...]:
    rows: list[Range] = []
    cursor = 0
    while True:
        start = haystack.find(needle, cursor)
        if start < 0:
            return tuple(rows)
        rows.append((start, start + len(needle)))
        cursor = start + max(1, len(needle))


def _case_insensitive_occurrences(haystack: str, needle: str) -> tuple[Range, ...]:
    return tuple(
        (match.start(), match.end())
        for match in re.finditer(re.escape(needle), haystack, flags=re.IGNORECASE)
    )


def locate_units(raw_text: str, units: Sequence[str]) -> Addressability:
    """Locate evaluation-side oracle units without emitting their text."""

    exact_count = 0
    case_insensitive_only_count = 0
    ranges: set[Range] = set()
    unit_hashes: list[str] = []
    for unit in units:
        if type(unit) is not str or not unit.strip():
            raise ValueError("oracle witness units must be non-empty strings")
        unit_hashes.append(sha256_text(unit))
        located = _all_occurrences(raw_text, unit)
        if located:
            exact_count += 1
        else:
            located = _case_insensitive_occurrences(raw_text, unit)
            if located:
                case_insensitive_only_count += 1
        ranges.update(located)
    return Addressability(
        unit_count=len(units),
        exact_addressable_unit_count=exact_count,
        case_insensitive_only_unit_count=case_insensitive_only_count,
        ranges=tuple(sorted(ranges)),
        unit_text_hashes_sha256=canonical_sha256(unit_hashes),
    )


def _longmem_declared_witness_units(raw: object | None) -> tuple[str, ...]:
    if type(raw) is not list:
        raise ValueError("LongMemEval haystack_sessions must be a query-side list")
    units: list[str] = []
    for session in raw:
        if type(session) is not list:
            raise ValueError("LongMemEval session must be a list of turns")
        for turn in session:
            if not isinstance(turn, Mapping):
                raise ValueError("LongMemEval turn must be a mapping")
            content = turn.get("content")
            has_answer = turn.get("has_answer")
            role = turn.get("role")
            if type(content) is not str or type(has_answer) is not bool:
                raise ValueError("LongMemEval turn content/has_answer is invalid")
            if type(role) is not str or not role.strip():
                raise ValueError("LongMemEval turn role is invalid")
            if has_answer:
                if not content.strip():
                    raise ValueError("LongMemEval answer-bearing turn is empty")
                units.append(content)
    return tuple(units)


def _oracle_units(query: ARQueryRecord) -> tuple[str, tuple[str, ...]]:
    if query.identity.task in {"QA1", "QA2"}:
        return "literal_reference_alias", query.reference_answers
    if query.identity.task == "LongMemEval":
        return (
            "source_declared_has_answer_turn",
            _longmem_declared_witness_units(query.haystack_sessions),
        )
    if query.identity.task == "EventQA":
        if query.previous_event is None:
            raise ValueError("EventQA previous-event anchor is missing")
        return "query_side_previous_event_anchor", (query.previous_event,)
    raise ValueError("unknown AR task")


def _pressure(
    candidates: tuple[RawSpanNode, ...],
    ranges: tuple[Range, ...],
) -> dict[str, object]:
    covering: set[str] = set()
    overlapping: set[str] = set()
    smallest_covering: int | None = None
    for span in candidates:
        span_length = span.char_end - span.char_start
        for start, end in ranges:
            if span.char_start <= start and end <= span.char_end:
                covering.add(span.span_id)
                if smallest_covering is None or span_length < smallest_covering:
                    smallest_covering = span_length
            if span.char_start < end and start < span.char_end:
                overlapping.add(span.span_id)
    return {
        "flat_nonroot_candidate_count": len(candidates),
        "raw_addressable_witness_range_count": len(ranges),
        "covering_candidate_count": len(covering),
        "overlapping_candidate_count": len(overlapping),
        "smallest_covering_candidate_chars": smallest_covering,
        "candidate_reduction_applied": False,
    }


def _build_context(record: ARContextRecord) -> BuiltContext:
    """Build D009 from raw context only, before any query-side operation."""

    safe_task = record.spec.task.casefold().replace("eval", "")
    source_id = f"ar-p001-{safe_task}-{record.context_index:02d}"
    observation = ObservationContext(
        observation_id=f"observation-{source_id}",
        address=SourceAddress(
            source_id=source_id,
            source_version=1,
            char_start=0,
            char_end=len(record.context),
            text_sha256=sha256_text(record.context),
        ),
        sequence=record.context_index,
        raw_text=record.context,
        source_declared_metadata=record.source_declared_metadata,
    )
    substrate = RawSpanSubstrateBuilder().build(observation)
    if substrate.materialize(substrate.root_span_id) != record.context:
        raise RuntimeError("D009 root materialization changed the source")
    exact_span_count = sum(
        sha256_text(record.context[row.char_start : row.char_end])
        == row.text_sha256
        for row in substrate.spans
    )
    if exact_span_count != len(substrate.spans):
        raise RuntimeError("D009 span materialization/hash census failed")
    candidates = tuple(
        row for row in substrate.spans if row.span_id != substrate.root_span_id
    )
    kind_counts = dict(substrate.receipt.span_kind_counts)
    public_summary = {
        "task": record.spec.task,
        "source": record.spec.source,
        "context_index": record.context_index,
        "context_sha256": record.context_sha256,
        "context_chars": len(record.context),
        "structure_sha256": substrate.structure_sha256,
        "root_span_id": substrate.root_span_id,
        "total_span_count": len(substrate.spans),
        "flat_nonroot_candidate_count": len(candidates),
        "span_kind_counts": kind_counts,
        "exact_materialization_validated_span_count": exact_span_count,
        "query_count": len(record.queries),
        "query_blind_build": substrate.receipt.query_blind,
        "provider_call_count": substrate.receipt.provider_call_count,
        "network_call_count": substrate.receipt.network_call_count,
        "query_specific_metadata_admitted_to_construction": False,
        "source_declared_boundary_count": len(
            record.source_declared_metadata.boundaries
        ),
        "source_declared_session_span_count": len(
            substrate.spans_of_kind("session")
        ),
        "source_declared_turn_span_count": len(substrate.spans_of_kind("turn")),
        "spans_with_declared_time_count": sum(
            row.declared_time is not None for row in substrate.spans
        ),
        "spans_with_declared_role_count": sum(
            row.declared_role is not None for row in substrate.spans
        ),
    }
    return BuiltContext(record, substrate, candidates, public_summary)


def _query_diagnostic(built: BuiltContext, query: ARQueryRecord) -> dict[str, object]:
    oracle_kind, oracle_units = _oracle_units(query)
    oracle = locate_units(built.record.context, oracle_units)
    references = locate_units(built.record.context, query.reference_answers)
    identity = query.identity.public_manifest_row()
    row = {
        **identity,
        "oracle_kind": oracle_kind,
        "oracle_addressability": oracle.public_row(),
        "literal_reference_addressability": references.public_row(),
        "candidate_pressure": _pressure(built.candidates, oracle.ranges),
        "question_type": query.question_type,
        "question_date_present": query.question_date is not None,
        "query_side_oracle_used_only_for_evaluation": True,
        "provider_call_count": 0,
        "network_call_count": 0,
        "reader_call_count": 0,
        "judge_call_count": 0,
    }
    reject_forbidden_keys(
        row,
        FORBIDDEN_ARTIFACT_FIELDS,
        context="AR-P001 query diagnostic",
    )
    return row


def _distribution(values: Iterable[int]) -> dict[str, int | float]:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("distribution requires at least one value")
    return {
        "min": ordered[0],
        "median": median(ordered),
        "p95_nearest_rank": ordered[ceil(0.95 * len(ordered)) - 1],
        "max": ordered[-1],
    }


def _span_kind_count_totals(
    contexts: Sequence[Mapping[str, object]],
) -> dict[str, int]:
    totals: Counter[str] = Counter()
    for context in contexts:
        totals.update(
            {
                str(kind): int(count)
                for kind, count in context["span_kind_counts"].items()
            }
        )
    return dict(sorted(totals.items()))


def _task_summary(
    task: str,
    rows: list[dict[str, object]],
    contexts: list[dict[str, object]],
) -> dict[str, object]:
    oracle_kinds = Counter(str(row["oracle_kind"]) for row in rows)
    question_types = Counter(
        str(row["question_type"])
        for row in rows
        if row["question_type"] is not None
    )
    oracle_addressable = [
        int(row["oracle_addressability"]["raw_addressable_range_count"]) > 0
        for row in rows
    ]
    reference_addressable = [
        int(row["literal_reference_addressability"]["raw_addressable_range_count"])
        > 0
        for row in rows
    ]
    pressure = [row["candidate_pressure"] for row in rows]
    return {
        "task": task,
        "query_count": len(rows),
        "context_count": len(contexts),
        "oracle_kind_counts": dict(sorted(oracle_kinds.items())),
        "question_type_counts": dict(sorted(question_types.items())),
        "queries_with_raw_addressable_oracle_witness": sum(oracle_addressable),
        "queries_without_raw_addressable_oracle_witness": (
            len(rows) - sum(oracle_addressable)
        ),
        "queries_with_literal_reference_in_raw_context": sum(reference_addressable),
        "queries_without_literal_reference_in_raw_context": (
            len(rows) - sum(reference_addressable)
        ),
        "context_chars": _distribution(
            int(context["context_chars"]) for context in contexts
        ),
        "source_declared_boundary_count": _distribution(
            int(context["source_declared_boundary_count"])
            for context in contexts
        ),
        "span_kind_count_totals": _span_kind_count_totals(contexts),
        "flat_nonroot_candidate_count": _distribution(
            int(row["flat_nonroot_candidate_count"]) for row in pressure
        ),
        "covering_candidate_count": _distribution(
            int(row["covering_candidate_count"]) for row in pressure
        ),
        "overlapping_candidate_count": _distribution(
            int(row["overlapping_candidate_count"]) for row in pressure
        ),
    }


def _ranked(queries: Iterable[ARQueryRecord]) -> list[ARQueryRecord]:
    return sorted(
        queries,
        key=lambda row: (
            row.identity.selection_rank_sha256,
            row.identity.identity_sha256,
        ),
    )


def _microset_row(query: ARQueryRecord, *, stratum: str) -> dict[str, object]:
    return {**query.identity.public_manifest_row(), "selection_stratum": stratum}


def select_outcome_blind_microset(
    queries: Sequence[ARQueryRecord],
) -> dict[str, object]:
    by_task: dict[str, list[ARQueryRecord]] = defaultdict(list)
    for query in queries:
        by_task[query.identity.task].append(query)

    selected: list[dict[str, object]] = []
    for task in ("QA1", "QA2"):
        rows = _ranked(by_task[task])[:8]
        if len(rows) != 8:
            raise ValueError(f"{task} microset stratum is incomplete")
        selected.extend(_microset_row(row, stratum=task) for row in rows)

    longmem_by_type: dict[str, list[ARQueryRecord]] = defaultdict(list)
    for query in by_task["LongMemEval"]:
        if query.question_type is None:
            raise ValueError("LongMemEval question type is missing")
        longmem_by_type[query.question_type].append(query)
    if set(longmem_by_type) != set(LONGMEM_MICROSET_QUOTAS):
        raise ValueError("LongMemEval question-type universe changed")
    for question_type, quota in sorted(LONGMEM_MICROSET_QUOTAS.items()):
        rows = _ranked(longmem_by_type[question_type])[:quota]
        if len(rows) != quota:
            raise ValueError("LongMemEval microset quota is incomplete")
        selected.extend(
            _microset_row(row, stratum=f"LongMemEval:{question_type}")
            for row in rows
        )

    event_by_context: dict[str, list[ARQueryRecord]] = defaultdict(list)
    for query in by_task["EventQA"]:
        event_by_context[query.identity.context_sha256].append(query)
    if len(event_by_context) != 5:
        raise ValueError("EventQA context universe changed")
    ordered_contexts = sorted(
        event_by_context,
        key=lambda value: (
            canonical_sha256(
                {"salt": MICROSET_SALT, "event_context_sha256": value}
            ),
            value,
        ),
    )
    event_quotas = (2, 2, 2, 1, 1)
    for context_rank, (context_sha256, quota) in enumerate(
        zip(ordered_contexts, event_quotas)
    ):
        rows = _ranked(event_by_context[context_sha256])[:quota]
        if len(rows) != quota:
            raise ValueError("EventQA microset context quota is incomplete")
        selected.extend(
            _microset_row(row, stratum=f"EventQA:context-rank-{context_rank}")
            for row in rows
        )

    if len(selected) != 32 or len(
        {str(row["identity_sha256"]) for row in selected}
    ) != 32:
        raise ValueError("AR-P001 microset must contain 32 unique queries")
    task_counts = Counter(str(row["task"]) for row in selected)
    if task_counts != Counter({"QA1": 8, "QA2": 8, "LongMemEval": 8, "EventQA": 8}):
        raise ValueError("AR-P001 microset task quotas do not close")
    manifest = {
        "schema_id": "seamem_ar_p001_microset_manifest_v1",
        "profile_id": P001_ID,
        "dataset_name": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "selection_salt": MICROSET_SALT,
        "selection_policy": {
            "outcome_blind": True,
            "total_query_count": 32,
            "task_quotas": {
                "QA1": 8,
                "QA2": 8,
                "LongMemEval": 8,
                "EventQA": 8,
            },
            "longmemeval_question_type_quotas": dict(
                sorted(LONGMEM_MICROSET_QUOTAS.items())
            ),
            "eventqa_context_quotas_by_salted_context_rank": list(event_quotas),
            "selection_inputs": [
                "dataset_revision",
                "task",
                "source",
                "context_index",
                "query_index",
                "qa_pair_id",
                "context_sha256",
                "LongMemEval question_type only for fixed stratification",
            ],
            "excluded_selection_inputs": [
                "question text",
                "reference answer text",
                "oracle witness addressability",
                "candidate-pressure diagnostics",
                "Reader output",
                "Judge output",
                "benchmark score",
            ],
        },
        "membership_sha256": canonical_sha256(selected),
        "rows": selected,
        "provider_call_count": 0,
        "network_call_count": 0,
        "reader_call_count": 0,
        "judge_call_count": 0,
        "claim_boundary": (
            "The fixed microset is an outcome-blind diagnostic membership only; "
            "it is not an accuracy sample or a formal benchmark result."
        ),
    }
    reject_forbidden_keys(
        manifest,
        FORBIDDEN_ARTIFACT_FIELDS,
        context="AR-P001 microset manifest",
    )
    return manifest


def build_ar_p001_profile(snapshot: ARDatasetSnapshot) -> ARP001Profile:
    contexts = snapshot.contexts()
    built_contexts = tuple(_build_context(context) for context in contexts)
    diagnostics: list[dict[str, object]] = []
    context_summaries: list[dict[str, object]] = []
    for built in built_contexts:
        context_summaries.append(built.public_summary)
        diagnostics.extend(
            _query_diagnostic(built, query) for query in built.record.queries
        )
    if len(diagnostics) != 1000:
        raise RuntimeError("AR-P001 diagnostic census did not close at 1000 queries")

    full_diagnostics = {
        "schema_id": "seamem_ar_p001_full_diagnostics_v1",
        "profile_id": P001_ID,
        "dataset_name": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "data_file_sha256": snapshot.data_file_sha256,
        "evidence_class": EVIDENCE_CLASS,
        "context_count": len(contexts),
        "query_count": len(diagnostics),
        "contexts": context_summaries,
        "rows": diagnostics,
        "external_execution": {
            "provider_calls": 0,
            "network_calls": 0,
            "reader_calls": 0,
            "judge_calls": 0,
        },
        "claim_boundary": (
            "These rows measure oracle-side raw addressability and the unreduced "
            "D009 flat candidate set. They do not measure retrieval recall, "
            "answer accuracy, or candidate-pressure reduction."
        ),
    }

    rows_by_task: dict[str, list[dict[str, object]]] = defaultdict(list)
    contexts_by_task: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in diagnostics:
        rows_by_task[str(row["task"])].append(row)
    for row in context_summaries:
        contexts_by_task[str(row["task"])].append(row)
    task_summaries = [
        _task_summary(
            spec.task,
            rows_by_task[spec.task],
            contexts_by_task[spec.task],
        )
        for spec in SOURCE_SPECS
    ]
    aggregate_profile = {
        "schema_id": "seamem_ar_p001_aggregate_profile_v1",
        "profile_id": P001_ID,
        "dataset_name": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "data_file_sha256": snapshot.data_file_sha256,
        "evidence_class": EVIDENCE_CLASS,
        "context_count": len(contexts),
        "query_count": len(diagnostics),
        "task_summaries": task_summaries,
        "construction_totals": {
            "total_span_count": sum(
                int(row["total_span_count"]) for row in context_summaries
            ),
            "flat_nonroot_candidate_count_across_contexts": sum(
                int(row["flat_nonroot_candidate_count"])
                for row in context_summaries
            ),
            "exact_materialization_validated_span_count": sum(
                int(row["exact_materialization_validated_span_count"])
                for row in context_summaries
            ),
            "query_blind_context_build_count": sum(
                bool(row["query_blind_build"]) for row in context_summaries
            ),
            "query_specific_metadata_admitted_to_construction_count": sum(
                bool(row["query_specific_metadata_admitted_to_construction"])
                for row in context_summaries
            ),
            "source_declared_boundary_count": sum(
                int(row["source_declared_boundary_count"])
                for row in context_summaries
            ),
        },
        "external_execution": {
            "provider_calls": 0,
            "network_calls": 0,
            "reader_calls": 0,
            "judge_calls": 0,
        },
        "interpretation_boundary": {
            "flat_candidate_pressure_is_control": True,
            "owner_family_reduction_implemented": False,
            "retrieval_recall_measured": False,
            "answer_accuracy_measured": False,
            "benchmark_claim_authorized": False,
        },
        "claim_boundary": (
            "AR-P001 is an offline structural profile. It identifies addressability "
            "and candidate-pressure conditions but cannot establish a mechanism win."
        ),
    }
    microset = select_outcome_blind_microset(snapshot.queries())
    for name, payload in (
        ("full diagnostics", full_diagnostics),
        ("aggregate profile", aggregate_profile),
        ("microset", microset),
    ):
        reject_forbidden_keys(
            payload,
            FORBIDDEN_ARTIFACT_FIELDS,
            context=f"AR-P001 {name}",
        )
    return ARP001Profile(full_diagnostics, aggregate_profile, microset)
