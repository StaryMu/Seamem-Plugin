"""AR-P002 claim bridge: falsifiable telemetry and boundary feasibility.

AR-P002 does not implement Owner routing, Family construction, retrieval, a
Reader, or a Judge.  It binds the fixed AR-P001 microset to three narrower
objects:

* a four-arm causal contract for the Owner/Family claim;
* an evaluation-side witness taxonomy that never enters topology construction;
* query-blind candidate-atom boundary profiles over the frozen D009 substrate.

The candidate atoms in this module are structural proposals only.  They are
not D010 Owners and contain no summaries, routing keys, semantic memberships,
or query-derived fields.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from math import ceil
from statistics import median
from typing import Iterable, Mapping, Sequence

from shared_foundation.canonical import (
    canonical_sha256,
    reject_forbidden_keys,
    require_identifier,
    require_sha256,
)

from .ar_p001_dataset import (
    ARDatasetSnapshot,
    ARQueryRecord,
    DATASET_NAME,
    DATASET_REVISION,
)
from .ar_p001_profile import (
    FORBIDDEN_ARTIFACT_FIELDS as P001_FORBIDDEN_ARTIFACT_FIELDS,
    _build_context,
    _oracle_units,
    locate_units,
)
from .contracts import sha256_text
from .span_substrate import RawSpanNode, RawSpanSubstrate


P002_ID = "AR-P002"
EVIDENCE_CLASS = "structural_zero_provider_claim_bridge_non_causal"
P001_IMPLEMENTATION_COMMIT = "2a9c9749cd296ace8be4b41c7e70747e364ddb83"
P001_MICROSET_ARTIFACT_SHA256 = (
    "786ec1bcc04169909c4b5a83e2f06ff6abb1d578fc115bc2b7ebd6fea4d3d5ab"
)
P001_MICROSET_MEMBERSHIP_SHA256 = (
    "76d8987d83ed95477cbcb0e099cf729dee13504d9c89815dc029d743210af4f3"
)

REQUIRED_CLAIM_ARMS = (
    "flat",
    "owner_only",
    "flat_plus_family",
    "owner_plus_family",
)
OPTIONAL_NEGATIVE_CONTROL_ARMS = ("owner_plus_shuffled_family",)
ALL_CLAIM_ARMS = frozenset(
    (*REQUIRED_CLAIM_ARMS, *OPTIONAL_NEGATIVE_CONTROL_ARMS)
)
WITNESS_CLASSES = (
    "raw_exact",
    "source_declared_but_nonverbatim",
    "semantic_anchor",
    "currently_unscorable",
)
SENTENCE_BLOCK_SIZES = (8, 16, 32, 64)
PARAGRAPH_STRATEGY = "d009_paragraph"
DECLARED_BOUNDARY_STRATEGY = "source_declared_session_or_turn"
BLOCK_STRATEGIES = {
    f"contiguous_sentence_block_{size:02d}": size
    for size in SENTENCE_BLOCK_SIZES
}
OWNER_ATOM_STRATEGIES = (
    PARAGRAPH_STRATEGY,
    *BLOCK_STRATEGIES,
    DECLARED_BOUNDARY_STRATEGY,
)

P002_FORBIDDEN_ARTIFACT_FIELDS = frozenset(
    {
        *P001_FORBIDDEN_ARTIFACT_FIELDS,
        "anchor_text",
        "member_text",
        "oracle_units",
        "unit_text",
        "witness_text",
    }
)

_MICROSET_TOP_LEVEL_FIELDS = frozenset(
    {
        "schema_id",
        "profile_id",
        "dataset_name",
        "dataset_revision",
        "selection_salt",
        "selection_policy",
        "membership_sha256",
        "rows",
        "provider_call_count",
        "network_call_count",
        "reader_call_count",
        "judge_call_count",
        "claim_boundary",
    }
)
_MICROSET_ROW_FIELDS = frozenset(
    {
        "task",
        "source",
        "context_index",
        "query_index",
        "qa_pair_id_sha256",
        "context_sha256",
        "identity_sha256",
        "selection_rank_sha256",
        "selection_stratum",
    }
)


def _nonnegative_exact_integer(value: object, *, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a non-negative exact integer")
    return value


@dataclass(frozen=True, slots=True)
class ActiveReadBudget:
    """The three arm-comparable active-read caps.

    Candidate identities examined before an exact read are deliberately
    telemetry, not a hidden cap: reducing that pressure is what the claim must
    demonstrate.  Exact materialization, bytes, and evidence tokens are the
    matched downstream budget.
    """

    budget_id: str
    max_exact_spans_materialized: int
    max_raw_bytes_read: int
    max_evidence_tokens_read: int

    def __post_init__(self) -> None:
        require_identifier(self.budget_id, field="budget_id")
        for field in (
            "max_exact_spans_materialized",
            "max_raw_bytes_read",
            "max_evidence_tokens_read",
        ):
            _nonnegative_exact_integer(getattr(self, field), field=field)

    def public_row(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CandidatePressureVector:
    """Stagewise counts of identities actually exposed or read.

    Returned top-k is intentionally absent: a fixed output width does not say
    how many candidates were scored or enumerated to produce that output.
    """

    unique_candidate_ids_exposed: int
    candidate_exposure_events: int
    owner_descriptors_scored: int
    owner_local_spans_enumerated: int
    seed_count: int
    family_ids_examined: int
    family_added_spans: int
    exact_spans_materialized: int
    raw_bytes_read: int
    evidence_tokens_read: int

    def __post_init__(self) -> None:
        for field in self.__dataclass_fields__:
            _nonnegative_exact_integer(getattr(self, field), field=field)
        if self.unique_candidate_ids_exposed > self.candidate_exposure_events:
            raise ValueError(
                "unique candidate identities cannot exceed exposure events"
            )

    def public_row(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class WitnessClosureVector:
    """Closure counts kept separate by witness semantics."""

    raw_exact_ranges_eligible: int
    raw_exact_ranges_closed: int
    source_declared_queries_eligible: int
    source_declared_queries_closed: int
    semantic_anchor_queries_eligible: int
    semantic_anchor_queries_closed: int
    currently_unscorable_queries: int

    def __post_init__(self) -> None:
        for field in self.__dataclass_fields__:
            _nonnegative_exact_integer(getattr(self, field), field=field)
        for closed, eligible in (
            (self.raw_exact_ranges_closed, self.raw_exact_ranges_eligible),
            (
                self.source_declared_queries_closed,
                self.source_declared_queries_eligible,
            ),
            (
                self.semantic_anchor_queries_closed,
                self.semantic_anchor_queries_eligible,
            ),
        ):
            if closed > eligible:
                raise ValueError("closed witnesses cannot exceed eligible witnesses")

    def public_row(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ClaimArmObservation:
    """Future mechanism observation accepted by the locked four-arm interface."""

    arm: str
    microset_membership_sha256: str
    active_read_budget: ActiveReadBudget
    pressure: CandidatePressureVector
    closure: WitnessClosureVector

    def __post_init__(self) -> None:
        if self.arm not in ALL_CLAIM_ARMS:
            raise ValueError("unknown claim arm")
        require_sha256(
            self.microset_membership_sha256,
            field="microset_membership_sha256",
        )

    def public_row(self) -> dict[str, object]:
        return {
            "arm": self.arm,
            "microset_membership_sha256": self.microset_membership_sha256,
            "active_read_budget": self.active_read_budget.public_row(),
            "pressure": self.pressure.public_row(),
            "closure": self.closure.public_row(),
        }


def validate_claim_arm_observations(
    observations: Sequence[ClaimArmObservation],
) -> tuple[ClaimArmObservation, ...]:
    """Require one matched observation for every causal arm.

    This validates comparability only.  It intentionally does not compute a
    claim win because numerical stability and non-inferiority thresholds must
    be preregistered before mechanism execution.
    """

    rows = tuple(observations)
    by_arm = {row.arm: row for row in rows}
    if len(by_arm) != len(rows):
        raise ValueError("claim arm observations must be unique")
    if not set(REQUIRED_CLAIM_ARMS).issubset(by_arm):
        raise ValueError("required four-arm claim observations are incomplete")
    memberships = {row.microset_membership_sha256 for row in rows}
    budgets = {canonical_sha256(row.active_read_budget.public_row()) for row in rows}
    if len(memberships) != 1 or len(budgets) != 1:
        raise ValueError("claim arms do not share one microset and active-read budget")
    return tuple(sorted(rows, key=lambda row: row.arm))


@dataclass(frozen=True, slots=True)
class OwnerAtomCandidate:
    """One exclusive, query-blind structural atom proposal."""

    atom_id: str
    strategy_id: str
    source_id: str
    source_version: int
    char_start: int
    char_end: int
    text_sha256: str
    member_kind: str
    member_span_ids: tuple[str, ...]
    source_container_span_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.atom_id.startswith("owner-atom-candidate-"):
            raise ValueError("Owner atom candidate ID is invalid")
        if self.strategy_id not in OWNER_ATOM_STRATEGIES:
            raise ValueError("Owner atom candidate strategy is invalid")
        require_identifier(self.source_id, field="source_id")
        if type(self.source_version) is not int or self.source_version < 1:
            raise ValueError("source_version must be a positive exact integer")
        if self.char_start < 0 or self.char_end <= self.char_start:
            raise ValueError("Owner atom candidate range is invalid")
        require_sha256(self.text_sha256, field="text_sha256")
        if self.member_kind not in {"sentence", "session", "turn"}:
            raise ValueError("Owner atom candidate member kind is invalid")
        if not self.member_span_ids or len(set(self.member_span_ids)) != len(
            self.member_span_ids
        ):
            raise ValueError("Owner atom candidate members must be unique")
        if len(set(self.source_container_span_ids)) != len(
            self.source_container_span_ids
        ):
            raise ValueError("Owner atom source containers must be unique")

    @property
    def chars(self) -> int:
        return self.char_end - self.char_start

    def binding_row(self) -> dict[str, object]:
        return {
            "atom_id": self.atom_id,
            "strategy_id": self.strategy_id,
            "source_id": self.source_id,
            "source_version": self.source_version,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "text_sha256": self.text_sha256,
            "member_kind": self.member_kind,
            "member_span_ids": list(self.member_span_ids),
            "source_container_span_ids": list(self.source_container_span_ids),
        }


def _ordered(nodes: Iterable[RawSpanNode]) -> tuple[RawSpanNode, ...]:
    return tuple(
        sorted(nodes, key=lambda row: (row.char_start, row.char_end, row.span_id))
    )


def _make_atom(
    substrate: RawSpanSubstrate,
    *,
    strategy_id: str,
    member_kind: str,
    members: Sequence[RawSpanNode],
    char_start: int,
    char_end: int,
    containers: Sequence[str],
) -> OwnerAtomCandidate:
    member_ids = tuple(row.span_id for row in members)
    container_ids = tuple(dict.fromkeys(containers))
    seed = {
        "structure_sha256": substrate.structure_sha256,
        "strategy_id": strategy_id,
        "char_start": char_start,
        "char_end": char_end,
        "member_kind": member_kind,
        "member_span_ids": member_ids,
        "source_container_span_ids": container_ids,
    }
    return OwnerAtomCandidate(
        atom_id=f"owner-atom-candidate-{canonical_sha256(seed)[:24]}",
        strategy_id=strategy_id,
        source_id=substrate.source.source_id,
        source_version=substrate.source.source_version,
        char_start=char_start,
        char_end=char_end,
        text_sha256=sha256_text(substrate.source.raw_text[char_start:char_end]),
        member_kind=member_kind,
        member_span_ids=member_ids,
        source_container_span_ids=container_ids,
    )


def _paragraph_atoms(substrate: RawSpanSubstrate) -> tuple[OwnerAtomCandidate, ...]:
    paragraphs = _ordered(substrate.spans_of_kind("paragraph"))
    sentences_by_parent: dict[str, list[RawSpanNode]] = defaultdict(list)
    for sentence in substrate.spans_of_kind("sentence"):
        if sentence.parent_span_id is None:
            raise ValueError("D009 sentence lost its paragraph parent")
        sentences_by_parent[sentence.parent_span_id].append(sentence)
    rows: list[OwnerAtomCandidate] = []
    for paragraph in paragraphs:
        members = _ordered(sentences_by_parent.get(paragraph.span_id, ()))
        if not members:
            raise ValueError("D009 paragraph has no sentence members")
        rows.append(
            _make_atom(
                substrate,
                strategy_id=PARAGRAPH_STRATEGY,
                member_kind="sentence",
                members=members,
                char_start=paragraph.char_start,
                char_end=paragraph.char_end,
                containers=(paragraph.span_id,),
            )
        )
    return tuple(rows)


def _sentence_block_atoms(
    substrate: RawSpanSubstrate,
    *,
    strategy_id: str,
    block_size: int,
) -> tuple[OwnerAtomCandidate, ...]:
    sentences = _ordered(substrate.spans_of_kind("sentence"))
    rows: list[OwnerAtomCandidate] = []
    for start in range(0, len(sentences), block_size):
        members = sentences[start : start + block_size]
        containers = tuple(
            row.parent_span_id
            for row in members
            if row.parent_span_id is not None
        )
        rows.append(
            _make_atom(
                substrate,
                strategy_id=strategy_id,
                member_kind="sentence",
                members=members,
                char_start=members[0].char_start,
                char_end=members[-1].char_end,
                containers=containers,
            )
        )
    return tuple(rows)


def _declared_boundary_atoms(
    substrate: RawSpanSubstrate,
) -> tuple[OwnerAtomCandidate, ...]:
    turns = _ordered(
        row
        for row in substrate.spans_of_kind("turn")
        if row.origin == "source_declared"
    )
    sessions = _ordered(
        row
        for row in substrate.spans_of_kind("session")
        if row.origin == "source_declared"
    )
    members = turns or sessions
    if not members:
        return ()
    member_kind = "turn" if turns else "session"
    return tuple(
        _make_atom(
            substrate,
            strategy_id=DECLARED_BOUNDARY_STRATEGY,
            member_kind=member_kind,
            members=(row,),
            char_start=row.char_start,
            char_end=row.char_end,
            containers=(row.parent_span_id,) if row.parent_span_id else (),
        )
        for row in members
    )


def build_owner_atom_candidates(
    substrate: RawSpanSubstrate,
    strategy_id: str,
) -> tuple[OwnerAtomCandidate, ...]:
    """Build structural candidates without accepting a query or oracle label."""

    if strategy_id == PARAGRAPH_STRATEGY:
        return _paragraph_atoms(substrate)
    if strategy_id in BLOCK_STRATEGIES:
        return _sentence_block_atoms(
            substrate,
            strategy_id=strategy_id,
            block_size=BLOCK_STRATEGIES[strategy_id],
        )
    if strategy_id == DECLARED_BOUNDARY_STRATEGY:
        return _declared_boundary_atoms(substrate)
    raise ValueError("unknown Owner atom candidate strategy")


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


def _eligible_members(
    substrate: RawSpanSubstrate,
    strategy_id: str,
) -> tuple[RawSpanNode, ...]:
    if strategy_id == DECLARED_BOUNDARY_STRATEGY:
        turns = _ordered(
            row
            for row in substrate.spans_of_kind("turn")
            if row.origin == "source_declared"
        )
        if turns:
            return turns
        return _ordered(
            row
            for row in substrate.spans_of_kind("session")
            if row.origin == "source_declared"
        )
    return _ordered(substrate.spans_of_kind("sentence"))


def profile_atom_inventory(
    substrate: RawSpanSubstrate,
    strategy_id: str,
    atoms: Sequence[OwnerAtomCandidate],
) -> dict[str, object]:
    """Validate exclusive membership and emit a text-free inventory summary."""

    rows = tuple(atoms)
    eligible = _eligible_members(substrate, strategy_id)
    if not rows:
        if eligible:
            raise ValueError("available atom strategy produced no candidates")
        unavailable_reason = (
            "no_query_blind_source_declared_session_or_turn"
            if strategy_id == DECLARED_BOUNDARY_STRATEGY
            else "no_d009_sentence_members_for_strategy"
        )
        return {
            "strategy_id": strategy_id,
            "status": "unavailable",
            "unavailable_reason": unavailable_reason,
            "candidate_atom_count": 0,
            "member_span_kind": None,
            "eligible_member_span_count": 0,
            "assigned_member_span_count": 0,
            "all_eligible_members_assigned_once": False,
            "source_chars_covered_by_atom_ranges": 0,
            "source_char_coverage_ratio": 0.0,
            "atom_inventory_sha256": None,
            "atom_chars": None,
            "atom_member_counts": None,
        }

    if any(row.strategy_id != strategy_id for row in rows):
        raise ValueError("atom inventory mixes strategies")
    if len({row.atom_id for row in rows}) != len(rows):
        raise ValueError("atom inventory contains duplicate identities")
    ordered_atoms = tuple(
        sorted(rows, key=lambda row: (row.char_start, row.char_end, row.atom_id))
    )
    for left, right in zip(ordered_atoms, ordered_atoms[1:]):
        if left.char_end > right.char_start:
            raise ValueError("exclusive Owner atom candidates overlap")
    assigned = Counter(
        member_id for row in ordered_atoms for member_id in row.member_span_ids
    )
    eligible_ids = {row.span_id for row in eligible}
    assignment_closed = (
        set(assigned) == eligible_ids and all(count == 1 for count in assigned.values())
    )
    if not assignment_closed:
        raise ValueError("Owner atom candidate member assignment does not close")
    for row in ordered_atoms:
        if (
            row.source_id != substrate.source.source_id
            or row.source_version != substrate.source.source_version
            or row.char_end > len(substrate.source.raw_text)
            or row.text_sha256
            != sha256_text(substrate.source.raw_text[row.char_start : row.char_end])
        ):
            raise ValueError("Owner atom candidate lost exact source binding")

    chars_covered = sum(row.chars for row in ordered_atoms)
    return {
        "strategy_id": strategy_id,
        "status": "available",
        "unavailable_reason": None,
        "candidate_atom_count": len(ordered_atoms),
        "member_span_kind": ordered_atoms[0].member_kind,
        "eligible_member_span_count": len(eligible),
        "assigned_member_span_count": sum(assigned.values()),
        "all_eligible_members_assigned_once": True,
        "source_chars_covered_by_atom_ranges": chars_covered,
        "source_char_coverage_ratio": round(
            chars_covered / len(substrate.source.raw_text), 6
        ),
        "atom_inventory_sha256": canonical_sha256(
            [row.binding_row() for row in ordered_atoms]
        ),
        "atom_chars": _distribution(row.chars for row in ordered_atoms),
        "atom_member_counts": _distribution(
            len(row.member_span_ids) for row in ordered_atoms
        ),
    }


@dataclass(frozen=True, slots=True)
class WitnessAssessment:
    witness_class: str
    witness_basis: str
    oracle_kind: str
    declared_witness_unit_count: int
    raw_addressable_unit_count: int
    raw_addressable_range_count: int
    raw_addressability_completeness: str
    ranges: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if self.witness_class not in WITNESS_CLASSES:
            raise ValueError("unknown witness class")
        for field in (
            "declared_witness_unit_count",
            "raw_addressable_unit_count",
            "raw_addressable_range_count",
        ):
            _nonnegative_exact_integer(getattr(self, field), field=field)
        if self.raw_addressable_range_count != len(self.ranges):
            raise ValueError("witness range count does not close")
        if self.raw_addressable_unit_count > self.declared_witness_unit_count:
            raise ValueError("raw-addressable units exceed declared units")
        if self.raw_addressability_completeness not in {
            "no_declared_units",
            "none",
            "partial",
            "full",
        }:
            raise ValueError("unknown raw addressability completeness")

    def public_row(self) -> dict[str, object]:
        return {
            "witness_class": self.witness_class,
            "witness_basis": self.witness_basis,
            "oracle_kind": self.oracle_kind,
            "declared_witness_unit_count": self.declared_witness_unit_count,
            "raw_addressable_unit_count": self.raw_addressable_unit_count,
            "raw_addressable_range_count": self.raw_addressable_range_count,
            "raw_addressability_completeness": (
                self.raw_addressability_completeness
            ),
        }


def assess_witness(query: ARQueryRecord, raw_source: str) -> WitnessAssessment:
    """Classify one evaluation-side witness after query-blind construction."""

    oracle_kind, units = _oracle_units(query)
    addressability = locate_units(raw_source, units)
    if addressability.unit_count == 0:
        completeness = "no_declared_units"
    elif addressability.raw_addressable_unit_count == 0:
        completeness = "none"
    elif addressability.raw_addressable_unit_count == addressability.unit_count:
        completeness = "full"
    else:
        completeness = "partial"

    task = query.identity.task
    if task == "EventQA":
        witness_class = "semantic_anchor"
        basis = "query_side_previous_event_requires_semantic_evaluation"
    elif addressability.ranges:
        witness_class = "raw_exact"
        basis = "at_least_one_declared_unit_has_an_exact_raw_range"
    elif task == "LongMemEval" and addressability.unit_count:
        witness_class = "source_declared_but_nonverbatim"
        basis = "has_answer_turn_exists_but_has_no_literal_raw_range"
    else:
        witness_class = "currently_unscorable"
        basis = "strict_evaluator_witness_is_unavailable"

    return WitnessAssessment(
        witness_class=witness_class,
        witness_basis=basis,
        oracle_kind=oracle_kind,
        declared_witness_unit_count=addressability.unit_count,
        raw_addressable_unit_count=addressability.raw_addressable_unit_count,
        raw_addressable_range_count=len(addressability.ranges),
        raw_addressability_completeness=completeness,
        ranges=addressability.ranges,
    )


def validate_p001_microset_manifest(
    manifest: Mapping[str, object],
) -> tuple[Mapping[str, object], ...]:
    if set(manifest) != set(_MICROSET_TOP_LEVEL_FIELDS):
        raise ValueError("P001 microset manifest schema changed")
    if (
        manifest.get("schema_id")
        != "seamem_ar_p001_microset_manifest_v1"
        or manifest.get("profile_id") != "AR-P001"
        or manifest.get("dataset_name") != DATASET_NAME
        or manifest.get("dataset_revision") != DATASET_REVISION
        or manifest.get("membership_sha256")
        != P001_MICROSET_MEMBERSHIP_SHA256
    ):
        raise ValueError("P001 microset manifest binding changed")
    rows = manifest.get("rows")
    if type(rows) is not list or len(rows) != 32:
        raise ValueError("P001 microset manifest must contain 32 rows")
    typed_rows: list[Mapping[str, object]] = []
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != set(_MICROSET_ROW_FIELDS):
            raise ValueError("P001 microset row schema changed")
        typed_rows.append(row)
    if canonical_sha256(typed_rows) != P001_MICROSET_MEMBERSHIP_SHA256:
        raise ValueError("P001 microset membership hash mismatch")
    if len({row["identity_sha256"] for row in typed_rows}) != 32:
        raise ValueError("P001 microset identities are not unique")
    reject_forbidden_keys(
        manifest,
        P002_FORBIDDEN_ARTIFACT_FIELDS,
        context="P002 input microset manifest",
    )
    return tuple(typed_rows)


def _selected_queries(
    snapshot: ARDatasetSnapshot,
    rows: Sequence[Mapping[str, object]],
) -> tuple[tuple[ARQueryRecord, Mapping[str, object]], ...]:
    by_identity = {
        query.identity.identity_sha256: query for query in snapshot.queries()
    }
    selected: list[tuple[ARQueryRecord, Mapping[str, object]]] = []
    for row in rows:
        query = by_identity.get(str(row["identity_sha256"]))
        if query is None:
            raise ValueError("P001 microset identity is absent from locked snapshot")
        for key, value in query.identity.public_manifest_row().items():
            if row.get(key) != value:
                raise ValueError("P001 microset row does not bind its query identity")
        selected.append((query, row))
    return tuple(selected)


def _range_feasibility(
    atoms: Sequence[OwnerAtomCandidate],
    inventory: Mapping[str, object],
    assessment: WitnessAssessment,
) -> dict[str, object]:
    available = inventory["status"] == "available"
    applicable = assessment.witness_class == "raw_exact"
    if not available or not applicable:
        return {
            "strategy_id": inventory["strategy_id"],
            "strategy_available": available,
            "candidate_atom_count": inventory["candidate_atom_count"],
            "raw_range_evaluation_applicable": applicable,
            "raw_witness_range_count": assessment.raw_addressable_range_count,
            "single_atom_covered_range_count": None,
            "boundary_uncontained_range_count": None,
            "all_raw_ranges_single_atom_covered": None,
            "smallest_covering_atom_chars": None,
        }

    covered = 0
    covering_sizes: list[int] = []
    for start, end in assessment.ranges:
        covering = [
            row for row in atoms if row.char_start <= start and end <= row.char_end
        ]
        if len(covering) > 1:
            raise ValueError("exclusive atom inventory multiply covers one range")
        if covering:
            covered += 1
            covering_sizes.append(covering[0].chars)
    return {
        "strategy_id": inventory["strategy_id"],
        "strategy_available": True,
        "candidate_atom_count": inventory["candidate_atom_count"],
        "raw_range_evaluation_applicable": True,
        "raw_witness_range_count": assessment.raw_addressable_range_count,
        "single_atom_covered_range_count": covered,
        "boundary_uncontained_range_count": (
            assessment.raw_addressable_range_count - covered
        ),
        "all_raw_ranges_single_atom_covered": (
            covered == assessment.raw_addressable_range_count
        ),
        "smallest_covering_atom_chars": (
            min(covering_sizes) if covering_sizes else None
        ),
    }


def _task_witness_summaries(
    rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    by_task: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        by_task[str(row["task"])].append(row)
    summaries: list[dict[str, object]] = []
    for task in ("QA1", "QA2", "LongMemEval", "EventQA"):
        task_rows = by_task[task]
        classes = Counter(
            str(row["witness"]["witness_class"]) for row in task_rows
        )
        completeness = Counter(
            str(row["witness"]["raw_addressability_completeness"])
            for row in task_rows
        )
        summaries.append(
            {
                "task": task,
                "query_count": len(task_rows),
                "witness_class_counts": dict(sorted(classes.items())),
                "raw_addressability_completeness_counts": dict(
                    sorted(completeness.items())
                ),
                "declared_witness_unit_count": sum(
                    int(row["witness"]["declared_witness_unit_count"])
                    for row in task_rows
                ),
                "raw_addressable_unit_count": sum(
                    int(row["witness"]["raw_addressable_unit_count"])
                    for row in task_rows
                ),
                "raw_addressable_range_count": sum(
                    int(row["witness"]["raw_addressable_range_count"])
                    for row in task_rows
                ),
            }
        )
    return summaries


def _context_geometry_summaries(
    contexts: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    by_task: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in contexts:
        by_task[str(row["task"])].append(row)
    summaries: list[dict[str, object]] = []
    for task in ("QA1", "QA2", "LongMemEval", "EventQA"):
        rows = by_task[task]
        summaries.append(
            {
                "task": task,
                "selected_context_count": len(rows),
                "d009_paragraph_span_count": _distribution(
                    int(row["d009_geometry"]["paragraph_span_count"])
                    for row in rows
                ),
                "d009_sentence_span_count": _distribution(
                    int(row["d009_geometry"]["sentence_span_count"])
                    for row in rows
                ),
                "d009_source_declared_session_span_count": _distribution(
                    int(row["d009_geometry"]["source_declared_session_span_count"])
                    for row in rows
                ),
                "d009_source_declared_turn_span_count": _distribution(
                    int(row["d009_geometry"]["source_declared_turn_span_count"])
                    for row in rows
                ),
                "d009_flat_nonroot_candidate_count": _distribution(
                    int(row["d009_geometry"]["flat_nonroot_candidate_count"])
                    for row in rows
                ),
            }
        )
    return summaries


def _strategy_task_summaries(
    contexts: Sequence[Mapping[str, object]],
    rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for strategy_id in OWNER_ATOM_STRATEGIES:
        for task in ("QA1", "QA2", "LongMemEval", "EventQA"):
            context_inventories = [
                inventory
                for context in contexts
                if context["task"] == task
                for inventory in context["strategy_inventories"]
                if inventory["strategy_id"] == strategy_id
            ]
            available_inventories = [
                row for row in context_inventories if row["status"] == "available"
            ]
            task_query_rows = [row for row in rows if row["task"] == task]
            raw_exact_rows = [
                row
                for row in task_query_rows
                if row["witness"]["witness_class"] == "raw_exact"
            ]
            feasibility_rows = [
                next(
                    item
                    for item in row["strategy_feasibility"]
                    if item["strategy_id"] == strategy_id
                )
                for row in raw_exact_rows
            ]
            applicable_rows = [
                row
                for row in feasibility_rows
                if row["strategy_available"]
                and row["raw_range_evaluation_applicable"]
            ]
            results.append(
                {
                    "strategy_id": strategy_id,
                    "task": task,
                    "selected_context_count": len(context_inventories),
                    "available_context_count": len(available_inventories),
                    "candidate_atom_count": (
                        _distribution(
                            int(row["candidate_atom_count"])
                            for row in available_inventories
                        )
                        if available_inventories
                        else None
                    ),
                    "raw_exact_query_count": len(raw_exact_rows),
                    "raw_exact_query_count_with_available_strategy": len(
                        applicable_rows
                    ),
                    "raw_exact_queries_all_ranges_single_atom_covered": sum(
                        row["all_raw_ranges_single_atom_covered"] is True
                        for row in applicable_rows
                    ),
                    "raw_exact_witness_range_count": sum(
                        int(row["raw_witness_range_count"])
                        for row in applicable_rows
                    ),
                    "single_atom_covered_range_count": sum(
                        int(row["single_atom_covered_range_count"])
                        for row in applicable_rows
                    ),
                    "boundary_uncontained_range_count": sum(
                        int(row["boundary_uncontained_range_count"])
                        for row in applicable_rows
                    ),
                }
            )
    return results


def _claim_bridge_profile(
    *,
    microset_count: int,
    selected_context_count: int,
) -> dict[str, object]:
    pressure_fields = list(CandidatePressureVector.__dataclass_fields__)
    closure_fields = list(WitnessClosureVector.__dataclass_fields__)
    return {
        "schema_id": "seamem_ar_p002_claim_bridge_profile_v1",
        "profile_id": P002_ID,
        "operational_claim": {
            "primary": (
                "Under one matched active-read budget, an exclusive hierarchical "
                "Owner topology must lower initial candidate pressure; seed-activated "
                "overlapping Family expansion must restore cross-owner evidence "
                "closure lost by that partition; Owner plus Family must remain "
                "bounded below Flat on the preregistered primary pressure axis."
            ),
            "family_role_correction": (
                "Family is an overlap-based closure mechanism and usually adds "
                "candidates; it is not independently presumed to reduce pressure."
            ),
            "activation_policy": (
                "Family activation is query-conditional; a valid dual-topology "
                "system need not activate Family for every query."
            ),
        },
        "topology_roles": {
            "owner": "exclusive hierarchy for initial pressure reduction",
            "family": "orthogonal overlap activated from routed seeds for closure",
        },
        "causal_order": [
            "owner_routing",
            "seed_selection",
            "family_expansion",
            "addressed_exact_reads",
        ],
        "required_ablation_arms": list(REQUIRED_CLAIM_ARMS),
        "optional_negative_control_arms": list(
            OPTIONAL_NEGATIVE_CONTROL_ARMS
        ),
        "telemetry_interface": {
            "candidate_pressure_definition": (
                "actual unique identities and exposure events scored, enumerated, "
                "expanded, materialized, or read at each stage"
            ),
            "returned_top_k_is_candidate_pressure": False,
            "candidate_pressure_vector_fields": pressure_fields,
            "witness_closure_vector_fields": closure_fields,
            "no_collapsed_pressure_score_in_p002": True,
        },
        "matched_budget_contract": {
            "same_microset_membership_required": True,
            "same_exact_span_cap_required": True,
            "same_raw_byte_cap_required": True,
            "same_evidence_token_cap_required": True,
            "candidate_exposure_counts_are_measured_outcomes": True,
        },
        "decision_boundary": {
            "status": "not_evaluated",
            "support_requires": [
                "Owner-only exposes fewer candidate identities than Flat",
                "Owner-plus-Family remains below Flat on the preregistered primary pressure axis",
                "Family restores closure over Owner-only on a preregistered cross-owner-eligible slice",
                "Owner-by-Family closure interaction has the preregistered positive sign",
                "Owner-plus-Family satisfies the preregistered closure non-inferiority or improvement bound versus Flat",
                "all signs remain stable across preregistered AR strata",
            ],
            "fail_or_downgrade_if": [
                "Owner does not reduce actual candidate exposure",
                "Family adds pressure without restoring cross-owner closure",
                "Owner-plus-Family is not pressure-bounded below Flat",
                "the apparent effect depends on unequal active-read budgets",
                "the effect depends on query-side oracle leakage",
                "lexical retention is used as the EventQA semantic-closure result",
            ],
            "numerical_stability_thresholds_locked": False,
            "closure_noninferiority_tolerance_locked": False,
            "threshold_lock_required_before_claim_execution": True,
        },
        "p002_execution_scope": {
            "microset_count": microset_count,
            "selected_context_count": selected_context_count,
            "claim_arms_executed": [],
            "owner_atom_boundary_feasibility_profiled": True,
            "owner_routing_implemented": False,
            "family_topology_implemented": False,
            "retrieval_implemented": False,
        },
        "external_execution": {
            "provider_calls": 0,
            "network_calls": 0,
            "reader_calls": 0,
            "judge_calls": 0,
        },
        "claim_boundary": (
            "AR-P002 operationalizes a future causal test. It does not execute "
            "any arm or establish candidate-pressure reduction, closure, retrieval "
            "recall, answer accuracy, or benchmark improvement."
        ),
    }


@dataclass(frozen=True, slots=True)
class ARP002Profile:
    raw_diagnostics: dict[str, object]
    claim_bridge_profile: dict[str, object]
    witness_taxonomy_profile: dict[str, object]
    owner_atom_feasibility: dict[str, object]


def build_ar_p002_profile(
    snapshot: ARDatasetSnapshot,
    microset_manifest: Mapping[str, object],
) -> ARP002Profile:
    manifest_rows = validate_p001_microset_manifest(microset_manifest)
    selected = _selected_queries(snapshot, manifest_rows)

    selected_context_keys = {
        (
            query.identity.task,
            query.identity.source,
            query.identity.context_index,
            query.identity.context_sha256,
        )
        for query, _ in selected
    }
    context_records = [
        context
        for context in snapshot.contexts()
        if (
            context.spec.task,
            context.spec.source,
            context.context_index,
            context.context_sha256,
        )
        in selected_context_keys
    ]
    if len(context_records) != len(selected_context_keys):
        raise RuntimeError("P002 selected context census does not close")

    # All D009 substrates and atom inventories are complete before any query or
    # evaluation-side witness is examined below.
    built_by_key: dict[
        tuple[str, str, int, str],
        tuple[object, dict[str, tuple[OwnerAtomCandidate, ...]], dict[str, dict[str, object]]],
    ] = {}
    context_profiles: list[dict[str, object]] = []
    for context in context_records:
        built = _build_context(context)
        atoms_by_strategy: dict[str, tuple[OwnerAtomCandidate, ...]] = {}
        inventories: dict[str, dict[str, object]] = {}
        for strategy_id in OWNER_ATOM_STRATEGIES:
            atoms = build_owner_atom_candidates(built.substrate, strategy_id)
            inventory = profile_atom_inventory(
                built.substrate,
                strategy_id,
                atoms,
            )
            atoms_by_strategy[strategy_id] = atoms
            inventories[strategy_id] = inventory
        key = (
            context.spec.task,
            context.spec.source,
            context.context_index,
            context.context_sha256,
        )
        built_by_key[key] = (built, atoms_by_strategy, inventories)
        context_profiles.append(
            {
                "task": context.spec.task,
                "source": context.spec.source,
                "context_index": context.context_index,
                "context_sha256": context.context_sha256,
                "structure_sha256": built.substrate.structure_sha256,
                "d009_geometry": {
                    "paragraph_span_count": len(
                        built.substrate.spans_of_kind("paragraph")
                    ),
                    "sentence_span_count": len(
                        built.substrate.spans_of_kind("sentence")
                    ),
                    "source_declared_session_span_count": sum(
                        row.origin == "source_declared"
                        for row in built.substrate.spans_of_kind("session")
                    ),
                    "source_declared_turn_span_count": sum(
                        row.origin == "source_declared"
                        for row in built.substrate.spans_of_kind("turn")
                    ),
                    "flat_nonroot_candidate_count": len(built.candidates),
                },
                "strategy_inventories": [
                    inventories[strategy_id]
                    for strategy_id in OWNER_ATOM_STRATEGIES
                ],
            }
        )

    diagnostic_rows: list[dict[str, object]] = []
    for query, manifest_row in selected:
        key = (
            query.identity.task,
            query.identity.source,
            query.identity.context_index,
            query.identity.context_sha256,
        )
        built, atoms_by_strategy, inventories = built_by_key[key]
        assessment = assess_witness(query, built.record.context)
        diagnostic_rows.append(
            {
                **query.identity.public_manifest_row(),
                "selection_stratum": manifest_row["selection_stratum"],
                "question_type": query.question_type,
                "question_date_present": query.question_date is not None,
                "witness": assessment.public_row(),
                "strategy_feasibility": [
                    _range_feasibility(
                        atoms_by_strategy[strategy_id],
                        inventories[strategy_id],
                        assessment,
                    )
                    for strategy_id in OWNER_ATOM_STRATEGIES
                ],
                "query_side_metadata_used_only_after_atom_construction": True,
            }
        )

    if len(diagnostic_rows) != 32:
        raise RuntimeError("P002 microset diagnostic census did not close")
    context_profiles.sort(
        key=lambda row: (str(row["task"]), int(row["context_index"]))
    )

    p001_binding = {
        "implementation_commit": P001_IMPLEMENTATION_COMMIT,
        "microset_artifact_sha256": P001_MICROSET_ARTIFACT_SHA256,
        "microset_membership_sha256": P001_MICROSET_MEMBERSHIP_SHA256,
    }
    external_execution = {
        "provider_calls": 0,
        "network_calls": 0,
        "reader_calls": 0,
        "judge_calls": 0,
    }
    raw_diagnostics = {
        "schema_id": "seamem_ar_p002_raw_diagnostics_v1",
        "profile_id": P002_ID,
        "dataset_name": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "data_file_sha256": snapshot.data_file_sha256,
        "evidence_class": EVIDENCE_CLASS,
        "p001_binding": p001_binding,
        "microset_count": len(diagnostic_rows),
        "selected_context_count": len(context_profiles),
        "context_profiles": context_profiles,
        "rows": diagnostic_rows,
        "external_execution": external_execution,
        "claim_boundary": (
            "Per-query rows contain identity-only metadata, evaluator-side witness "
            "classes, and structural boundary coverage. They contain no raw query, "
            "witness, source, or generated response text."
        ),
    }
    witness_taxonomy_profile = {
        "schema_id": "seamem_ar_p002_witness_taxonomy_profile_v1",
        "profile_id": P002_ID,
        "dataset_name": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "data_file_sha256": snapshot.data_file_sha256,
        "p001_binding": p001_binding,
        "microset_count": len(diagnostic_rows),
        "taxonomy": {
            "raw_exact": (
                "At least one strict evaluator witness unit has an exact raw-source "
                "range; full versus partial unit addressability remains separate."
            ),
            "source_declared_but_nonverbatim": (
                "A LongMemEval has_answer turn exists in query-side dataset metadata "
                "but no declared unit has a literal raw-source range."
            ),
            "semantic_anchor": (
                "EventQA supplies a previous-event semantic target; lexical presence "
                "is neither required nor sufficient for closure."
            ),
            "currently_unscorable": (
                "The strict offline evaluator has no usable witness unit or range."
            ),
        },
        "task_summaries": _task_witness_summaries(diagnostic_rows),
        "construction_boundary": {
            "taxonomy_assigned_after_query_blind_atom_construction": True,
            "query_side_haystack_sessions_admitted_to_topology": False,
            "query_side_previous_event_admitted_to_topology": False,
        },
        "external_execution": external_execution,
        "interpretation_boundary": {
            "raw_exact_is_complete_multihop_closure": False,
            "semantic_anchor_is_lexically_scorable": False,
            "witness_class_is_retrieval_success": False,
        },
        "claim_boundary": (
            "This taxonomy states what can be scored offline. It does not measure "
            "retrieval, semantic closure, or answer correctness."
        ),
    }
    owner_atom_feasibility = {
        "schema_id": "seamem_ar_p002_owner_atom_feasibility_v1",
        "profile_id": P002_ID,
        "dataset_name": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "data_file_sha256": snapshot.data_file_sha256,
        "p001_binding": p001_binding,
        "microset_count": len(diagnostic_rows),
        "selected_context_count": len(context_profiles),
        "strategy_definitions": {
            PARAGRAPH_STRATEGY: (
                "one exclusive candidate atom per existing D009 paragraph"
            ),
            **{
                strategy_id: (
                    f"chronological query-blind D009 sentence blocks of at most {size}"
                )
                for strategy_id, size in BLOCK_STRATEGIES.items()
            },
            DECLARED_BOUNDARY_STRATEGY: (
                "source-declared turns, otherwise sessions; unavailable when the "
                "query-blind source declares neither"
            ),
        },
        "selected_context_profiles": context_profiles,
        "context_geometry_by_task": _context_geometry_summaries(
            context_profiles
        ),
        "strategy_task_summaries": _strategy_task_summaries(
            context_profiles,
            diagnostic_rows,
        ),
        "source_declared_boundary_availability": {
            "selected_context_count": len(context_profiles),
            "contexts_with_query_blind_declared_session_or_turn": sum(
                any(
                    inventory["strategy_id"] == DECLARED_BOUNDARY_STRATEGY
                    and inventory["status"] == "available"
                    for inventory in context["strategy_inventories"]
                )
                for context in context_profiles
            ),
            "query_specific_longmem_boundaries_admitted": False,
        },
        "external_execution": external_execution,
        "interpretation_boundary": {
            "candidate_atoms_are_d010_owners": False,
            "semantic_owner_descriptions_built": False,
            "owner_routing_measured": False,
            "family_membership_built": False,
            "single_atom_raw_range_coverage_is_retrieval_recall": False,
        },
        "claim_boundary": (
            "This profile tests exclusive structural boundary granularity only. "
            "It cannot establish that an Owner can be routed, that a Family can "
            "restore closure, or that candidate pressure is reduced at runtime."
        ),
    }
    claim_bridge_profile = _claim_bridge_profile(
        microset_count=len(diagnostic_rows),
        selected_context_count=len(context_profiles),
    )

    for name, payload in (
        ("raw diagnostics", raw_diagnostics),
        ("claim bridge profile", claim_bridge_profile),
        ("witness taxonomy profile", witness_taxonomy_profile),
        ("Owner atom feasibility", owner_atom_feasibility),
    ):
        reject_forbidden_keys(
            payload,
            P002_FORBIDDEN_ARTIFACT_FIELDS,
            context=f"AR-P002 {name}",
        )
    return ARP002Profile(
        raw_diagnostics=raw_diagnostics,
        claim_bridge_profile=claim_bridge_profile,
        witness_taxonomy_profile=witness_taxonomy_profile,
        owner_atom_feasibility=owner_atom_feasibility,
    )
