"""Fixed-microset AR-P003 semantic Owner pressure and witness microprobe.

Every selected context is first compiled into exact semantic leaves and one
query-blind exclusive Owner hierarchy.  Only after all nine context plans are
closed may the fixed AR-P001 queries route through those plans.  Evaluator-side
witness metadata is assessed after routing and can never affect construction or
route selection.

This is an Owner-only structural probe.  It does not build Family membership,
materialize evidence for a Reader, generate answers, call a Judge, or establish
the four-arm dual-topology claim.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

from shared_foundation.canonical import (
    canonical_sha256,
    reject_forbidden_keys,
)

from .ar_p001_dataset import (
    ARContextRecord,
    ARDatasetSnapshot,
    ARQueryRecord,
    DATASET_NAME,
    DATASET_REVISION,
)
from .ar_p001_profile import BuiltContext, _build_context
from .ar_p002_claim_bridge import (
    P001_IMPLEMENTATION_COMMIT,
    P001_MICROSET_ARTIFACT_SHA256,
    P001_MICROSET_MEMBERSHIP_SHA256,
    P002_FORBIDDEN_ARTIFACT_FIELDS,
    WitnessAssessment,
    _selected_queries,
    assess_witness,
    validate_p001_microset_manifest,
)
from .ar_p003_semantic_owner import (
    EVIDENCE_CLASS,
    P003_ID,
    OwnerRouteObservation,
    SemanticLeafConfig,
    SemanticLeafUnit,
    SemanticOwnerHierarchy,
    SparseSemanticOwnerConfig,
    build_semantic_leaf_units,
    build_sparse_semantic_owner_hierarchy,
    distribution,
    hierarchy_public_profile,
    route_sparse_semantic_owners,
)


P003_ROUTE_CHILD_WIDTH = 1
P003_LEAF_CONFIG = SemanticLeafConfig()
P003_OWNER_CONFIG = SparseSemanticOwnerConfig()

P003_FORBIDDEN_ARTIFACT_FIELDS = frozenset(
    {
        *P002_FORBIDDEN_ARTIFACT_FIELDS,
        "centroid",
        "feature_names",
        "query_vector",
        "routing_terms",
        "semantic_text",
        "witness_ranges",
    }
)

RAW_EXACT_PROXY = "raw_exact_proxy"
RAW_OCCURRENCE_GEOMETRY_ONLY = "raw_occurrence_geometry_only"
SEMANTIC_ANCHOR_NOT_SCORABLE = "semantic_anchor_not_offline_scorable"
NONVERBATIM_NOT_SCORABLE = "source_declared_nonverbatim_not_range_scorable"
NO_OFFLINE_WITNESS = "no_offline_scorable_witness"
WITNESS_ROUTE_STATUSES = frozenset(
    {
        RAW_EXACT_PROXY,
        RAW_OCCURRENCE_GEOMETRY_ONLY,
        SEMANTIC_ANCHOR_NOT_SCORABLE,
        NONVERBATIM_NOT_SCORABLE,
        NO_OFFLINE_WITNESS,
    }
)


@dataclass(frozen=True, slots=True)
class OwnerPressureObservation:
    """Keep each pressure stage separate; no collapsed pressure score."""

    d009_flat_nonroot_candidate_count: int
    flat_semantic_leaf_candidate_count: int
    owner_visit_count: int
    child_descriptor_exposure_events: int
    unique_child_descriptors_exposed: int
    local_leaf_units_exposed: int

    def __post_init__(self) -> None:
        for field in self.__dataclass_fields__:
            value = getattr(self, field)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field} must be a non-negative exact integer")
        if self.flat_semantic_leaf_candidate_count < 1:
            raise ValueError("semantic Owner pressure requires at least one leaf")
        if self.local_leaf_units_exposed > self.flat_semantic_leaf_candidate_count:
            raise ValueError("Owner route exposed more leaves than the flat inventory")
        if (
            self.unique_child_descriptors_exposed
            > self.child_descriptor_exposure_events
        ):
            raise ValueError("unique descriptors exceed descriptor exposure events")

    def public_row(self) -> dict[str, object]:
        return {
            **asdict(self),
            "local_leaf_exposure_ratio": round(
                self.local_leaf_units_exposed
                / self.flat_semantic_leaf_candidate_count,
                6,
            ),
            "collapsed_pressure_score_defined": False,
        }


@dataclass(frozen=True, slots=True)
class RawRangeRouteObservation:
    """Offline range geometry, never promoted to semantic retrieval recall."""

    status: str
    raw_range_count: int
    leaf_coverable_range_count: int
    routed_closed_range_count: int
    unique_covering_leaf_count: int
    routed_covering_leaf_count: int

    def __post_init__(self) -> None:
        if self.status not in WITNESS_ROUTE_STATUSES:
            raise ValueError("unknown raw-range route status")
        for field in (
            "raw_range_count",
            "leaf_coverable_range_count",
            "routed_closed_range_count",
            "unique_covering_leaf_count",
            "routed_covering_leaf_count",
        ):
            value = getattr(self, field)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field} must be a non-negative exact integer")
        if not (
            self.routed_closed_range_count
            <= self.leaf_coverable_range_count
            <= self.raw_range_count
        ):
            raise ValueError("raw range closure counts are inconsistent")
        if self.routed_covering_leaf_count > self.unique_covering_leaf_count:
            raise ValueError("routed witness leaves exceed covering leaves")

    def public_row(self) -> dict[str, object]:
        applicable = self.raw_range_count > 0 and self.status in {
            RAW_EXACT_PROXY,
            RAW_OCCURRENCE_GEOMETRY_ONLY,
        }
        return {
            **asdict(self),
            "any_raw_range_routed": (
                self.routed_closed_range_count > 0 if applicable else None
            ),
            "all_raw_ranges_routed": (
                self.routed_closed_range_count == self.raw_range_count
                if applicable
                else None
            ),
            "semantic_closure_claimable": False,
        }


@dataclass(frozen=True, slots=True)
class BuiltOwnerContext:
    built: BuiltContext
    hierarchy: SemanticOwnerHierarchy
    public_profile: dict[str, object]


@dataclass(frozen=True, slots=True)
class ARP003Profile:
    raw_diagnostics: dict[str, object]
    semantic_owner_profile: dict[str, object]
    witness_route_profile: dict[str, object]
    probe_contract: dict[str, object]


def _context_key_from_query(query: ARQueryRecord) -> tuple[str, str, int, str]:
    identity = query.identity
    return (
        identity.task,
        identity.source,
        identity.context_index,
        identity.context_sha256,
    )


def _context_key_from_built(built: BuiltContext) -> tuple[str, str, int, str]:
    record = built.record
    return (
        record.spec.task,
        record.spec.source,
        record.context_index,
        record.context_sha256,
    )


def _build_owner_context(record: ARContextRecord) -> BuiltOwnerContext:
    """Compile D009, leaves, and Owner hierarchy without query-side values."""

    built = _build_context(record)
    units = build_semantic_leaf_units(built.substrate, P003_LEAF_CONFIG)
    hierarchy = build_sparse_semantic_owner_hierarchy(units, P003_OWNER_CONFIG)
    public_profile = {
        "task": built.record.spec.task,
        "source": built.record.spec.source,
        "context_index": built.record.context_index,
        "context_sha256": built.record.context_sha256,
        "structure_sha256": built.substrate.structure_sha256,
        "d009_flat_nonroot_candidate_count": len(built.candidates),
        "hierarchy": hierarchy_public_profile(hierarchy),
        "construction_boundary": {
            "query_blind": True,
            "query_specific_metadata_admitted": False,
            "timestamp_used_as_partition_axis": False,
            "family_membership_admitted": False,
        },
    }
    return BuiltOwnerContext(built, hierarchy, public_profile)


def _covering_leaf_ids(
    units: Sequence[SemanticLeafUnit],
    ranges: Sequence[tuple[int, int]],
) -> tuple[str | None, ...]:
    """Bind non-overlapping exact leaves to ranges in logarithmic time."""

    ordered = tuple(sorted(units, key=lambda row: (row.char_start, row.char_end)))
    starts = tuple(row.char_start for row in ordered)
    covering: list[str | None] = []
    for start, end in ranges:
        index = bisect_right(starts, start) - 1
        if index >= 0 and ordered[index].char_start <= start < end <= ordered[index].char_end:
            covering.append(ordered[index].unit_id)
        else:
            covering.append(None)
    return tuple(covering)


def _range_route_observation(
    *,
    query: ARQueryRecord,
    assessment: WitnessAssessment,
    units: Sequence[SemanticLeafUnit],
    route: OwnerRouteObservation,
) -> RawRangeRouteObservation:
    if assessment.witness_class == "semantic_anchor":
        return RawRangeRouteObservation(SEMANTIC_ANCHOR_NOT_SCORABLE, 0, 0, 0, 0, 0)
    if assessment.witness_class == "source_declared_but_nonverbatim":
        return RawRangeRouteObservation(NONVERBATIM_NOT_SCORABLE, 0, 0, 0, 0, 0)
    if assessment.witness_class != "raw_exact":
        return RawRangeRouteObservation(NO_OFFLINE_WITNESS, 0, 0, 0, 0, 0)

    covering = _covering_leaf_ids(units, assessment.ranges)
    covering_ids = {unit_id for unit_id in covering if unit_id is not None}
    exposed = set(route.exposed_unit_ids)
    closed = tuple(unit_id for unit_id in covering if unit_id in exposed)
    status = (
        RAW_OCCURRENCE_GEOMETRY_ONLY
        if query.identity.task == "QA2"
        else RAW_EXACT_PROXY
    )
    return RawRangeRouteObservation(
        status=status,
        raw_range_count=len(assessment.ranges),
        leaf_coverable_range_count=sum(unit_id is not None for unit_id in covering),
        routed_closed_range_count=len(closed),
        unique_covering_leaf_count=len(covering_ids),
        routed_covering_leaf_count=len(set(closed)),
    )


def _pressure_observation(
    context: BuiltOwnerContext,
    route: OwnerRouteObservation,
) -> OwnerPressureObservation:
    return OwnerPressureObservation(
        d009_flat_nonroot_candidate_count=len(context.built.candidates),
        flat_semantic_leaf_candidate_count=len(context.hierarchy.units),
        owner_visit_count=route.owner_visit_count,
        child_descriptor_exposure_events=(
            route.child_descriptor_exposure_events
        ),
        unique_child_descriptors_exposed=(
            route.unique_child_descriptors_exposed
        ),
        local_leaf_units_exposed=route.local_unit_candidate_count,
    )


def _summary(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    pressures = [row["pressure"] for row in rows]
    witnesses = [row["raw_range_route"] for row in rows]
    if not all(isinstance(row, Mapping) for row in (*pressures, *witnesses)):
        raise ValueError("P003 diagnostic summary received invalid rows")
    typed_pressures = [row for row in pressures if isinstance(row, Mapping)]
    typed_witnesses = [row for row in witnesses if isinstance(row, Mapping)]
    applicable = [
        row
        for row in typed_witnesses
        if row["status"] in {RAW_EXACT_PROXY, RAW_OCCURRENCE_GEOMETRY_ONLY}
    ]
    return {
        "query_count": len(rows),
        "pressure_components": {
            "d009_flat_nonroot_candidate_count": distribution(
                int(row["d009_flat_nonroot_candidate_count"])
                for row in typed_pressures
            ),
            "flat_semantic_leaf_candidate_count": distribution(
                int(row["flat_semantic_leaf_candidate_count"])
                for row in typed_pressures
            ),
            "owner_visit_count": distribution(
                int(row["owner_visit_count"]) for row in typed_pressures
            ),
            "child_descriptor_exposure_events": distribution(
                int(row["child_descriptor_exposure_events"])
                for row in typed_pressures
            ),
            "unique_child_descriptors_exposed": distribution(
                int(row["unique_child_descriptors_exposed"])
                for row in typed_pressures
            ),
            "local_leaf_units_exposed": distribution(
                int(row["local_leaf_units_exposed"])
                for row in typed_pressures
            ),
            "local_leaf_exposure_ratio": distribution(
                float(row["local_leaf_exposure_ratio"])
                for row in typed_pressures
            ),
            "collapsed_pressure_score_defined": False,
        },
        "queries_with_strict_local_leaf_reduction": sum(
            int(row["local_leaf_units_exposed"])
            < int(row["flat_semantic_leaf_candidate_count"])
            for row in typed_pressures
        ),
        "queries_with_positive_signal_owner_descent": sum(
            int(row["owner_visit_count"]) > 1 for row in typed_pressures
        ),
        "route_stop_reason_counts": dict(
            sorted(Counter(str(row["route_stop_reason"]) for row in rows).items())
        ),
        "raw_range_route_status_counts": dict(
            sorted(Counter(str(row["status"]) for row in typed_witnesses).items())
        ),
        "raw_range_geometry": {
            "applicable_query_count": len(applicable),
            "raw_range_count": sum(int(row["raw_range_count"]) for row in applicable),
            "leaf_coverable_range_count": sum(
                int(row["leaf_coverable_range_count"]) for row in applicable
            ),
            "routed_closed_range_count": sum(
                int(row["routed_closed_range_count"]) for row in applicable
            ),
            "queries_with_any_raw_range_routed": sum(
                bool(row["any_raw_range_routed"]) for row in applicable
            ),
            "queries_with_all_raw_ranges_routed": sum(
                bool(row["all_raw_ranges_routed"]) for row in applicable
            ),
            "semantic_closure_claimable": False,
        },
    }


def _task_summaries(
    rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    by_task: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        by_task[str(row["task"])].append(row)
    return [
        {"task": task, **_summary(by_task[task])}
        for task in ("QA1", "QA2", "LongMemEval", "EventQA")
    ]


def _probe_contract() -> dict[str, object]:
    return {
        "schema_id": "seamem_ar_p003_probe_contract_v1",
        "profile_id": P003_ID,
        "lineage": "SeaMem",
        "research_track": "SeaMem",
        "expert_id": "ar-expert-001",
        "mechanism_scope": {
            "semantic_leaf_compiler": "implemented",
            "exclusive_semantic_owner_hierarchy": "partial_d010_prototype",
            "parent_residual": "implemented",
            "owner_routing": "owner_only_microprobe",
            "family_topology": "not_implemented",
            "addressed_exact_reads": "not_implemented",
            "reader": "not_called",
            "judge": "not_called",
        },
        "fixed_configuration": {
            "leaf": asdict(P003_LEAF_CONFIG),
            "owner": asdict(P003_OWNER_CONFIG),
            "route": {
                "max_owner_visits": P003_OWNER_CONFIG.query_owner_visit_budget,
                "max_child_routes_per_owner": P003_ROUTE_CHILD_WIDTH,
                "requires_positive_child_similarity": True,
            },
        },
        "causal_order": [
            "build_all_selected_d009_substrates",
            "compile_query_blind_exact_leaves",
            "build_query_blind_exclusive_semantic_owner_hierarchies",
            "route_fixed_microset_query_through_owner_descriptors",
            "enumerate_owner_local_leaf_candidates",
            "assess_evaluator_side_witness_geometry",
        ],
        "construction_inputs": {
            "raw_source": True,
            "source_declared_role": "provenance_only",
            "source_declared_time": "provenance_only",
            "query_admitted": False,
            "task_label": False,
            "question_type": False,
            "reference_answer": False,
            "witness": False,
        },
        "routing_inputs": {
            "query_text": True,
            "question_type": False,
            "question_date": False,
            "reference_answer": False,
            "witness": False,
            "task_specific_branch": False,
        },
        "telemetry": {
            "owner_visit_count": True,
            "child_descriptor_exposure_events": True,
            "unique_child_descriptors_exposed": True,
            "local_leaf_units_exposed": True,
            "flat_semantic_leaf_candidate_count": True,
            "collapsed_pressure_score_defined": False,
        },
        "witness_boundary": {
            "qa1_raw_exact": "offline_range_proxy_only",
            "qa2_raw_exact": "repeated_raw_occurrence_geometry_only",
            "longmemeval_raw_exact": "offline_range_proxy_only",
            "eventqa_semantic_anchor": "not_offline_scorable",
            "raw_range_routing_is_semantic_closure": False,
        },
        "decision_boundary": {
            "owner_prototype_can_be_rejected_on_no_pressure_relief": True,
            "owner_prototype_can_be_rejected_on_no_raw_proxy_routing": True,
            "family_need_can_be_diagnosed": True,
            "dual_topology_claim_can_be_established": False,
            "benchmark_improvement_can_be_established": False,
        },
        "external_execution": {
            "provider_calls": 0,
            "network_calls": 0,
            "reader_calls": 0,
            "judge_calls": 0,
        },
        "claim_boundary": (
            "AR-P003 is a fixed-32, Owner-only, zero-provider microprobe. It can "
            "measure stagewise structural pressure and limited raw-range routing "
            "geometry, but it cannot establish Family closure, retrieval recall, "
            "answer accuracy, the four-arm claim, retain, promotion, MainResult, "
            "or formal benchmark status."
        ),
    }


def build_ar_p003_profile(
    snapshot: ARDatasetSnapshot,
    microset_manifest: Mapping[str, object],
) -> ARP003Profile:
    manifest_rows = validate_p001_microset_manifest(microset_manifest)
    selected = _selected_queries(snapshot, manifest_rows)
    selected_context_keys = {_context_key_from_query(query) for query, _ in selected}
    context_records = [
        record
        for record in snapshot.contexts()
        if (
            record.spec.task,
            record.spec.source,
            record.context_index,
            record.context_sha256,
        )
        in selected_context_keys
    ]
    if len(context_records) != len(selected_context_keys):
        raise RuntimeError("P003 selected context census does not close")

    # This loop must close for every selected context before the first access to
    # query.question or any evaluator-side witness metadata below.
    built_by_key: dict[tuple[str, str, int, str], BuiltOwnerContext] = {}
    context_profiles: list[dict[str, object]] = []
    for record in context_records:
        context = _build_owner_context(record)
        key = _context_key_from_built(context.built)
        built_by_key[key] = context
        context_profiles.append(context.public_profile)
    if set(built_by_key) != selected_context_keys:
        raise RuntimeError("P003 query-blind Owner plans do not close")
    context_profiles.sort(
        key=lambda row: (str(row["task"]), int(row["context_index"]))
    )
    construction_plan_set_sha256 = canonical_sha256(
        [
            {
                "task": row["task"],
                "source": row["source"],
                "context_index": row["context_index"],
                "context_sha256": row["context_sha256"],
                "owner_plan_sha256": row["hierarchy"]["plan_sha256"],
            }
            for row in context_profiles
        ]
    )

    diagnostic_rows: list[dict[str, object]] = []
    for query, manifest_row in selected:
        context = built_by_key[_context_key_from_query(query)]
        route = route_sparse_semantic_owners(
            context.hierarchy,
            query.question,
            max_owner_visits=P003_OWNER_CONFIG.query_owner_visit_budget,
            max_child_routes_per_owner=P003_ROUTE_CHILD_WIDTH,
        )
        pressure = _pressure_observation(context, route)

        # Evaluation-only witness fields are deliberately first touched after
        # both construction and this query's route have completed.
        assessment = assess_witness(query, context.built.record.context)
        range_route = _range_route_observation(
            query=query,
            assessment=assessment,
            units=context.hierarchy.units,
            route=route,
        )
        route_row = route.public_row()
        diagnostic_rows.append(
            {
                **query.identity.public_manifest_row(),
                "selection_stratum": manifest_row["selection_stratum"],
                "owner_plan_sha256": context.hierarchy.plan_sha256,
                "route": route_row,
                "route_signature_sha256": canonical_sha256(route_row),
                "route_stop_reason": route.stop_reason,
                "pressure": pressure.public_row(),
                "witness": assessment.public_row(),
                "raw_range_route": range_route.public_row(),
                "query_type_used_for_routing": False,
                "question_date_used_for_routing": False,
                "witness_used_for_routing": False,
                "witness_assessed_after_route": True,
            }
        )
    if len(diagnostic_rows) != 32:
        raise RuntimeError("P003 fixed microset diagnostic census did not close")

    task_summaries = _task_summaries(diagnostic_rows)
    overall_summary = _summary(diagnostic_rows)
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
    construction_binding = {
        "selected_context_count": len(context_profiles),
        "all_contexts_built_before_first_query_route": True,
        "construction_plan_set_sha256": construction_plan_set_sha256,
        "leaf_config": asdict(P003_LEAF_CONFIG),
        "owner_config": asdict(P003_OWNER_CONFIG),
        "route_child_width": P003_ROUTE_CHILD_WIDTH,
    }
    raw_diagnostics = {
        "schema_id": "seamem_ar_p003_raw_diagnostics_v1",
        "profile_id": P003_ID,
        "dataset_name": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "data_file_sha256": snapshot.data_file_sha256,
        "evidence_class": EVIDENCE_CLASS,
        "p001_binding": p001_binding,
        "construction_binding": construction_binding,
        "microset_count": len(diagnostic_rows),
        "selected_context_count": len(context_profiles),
        "context_profiles": context_profiles,
        "rows": diagnostic_rows,
        "external_execution": external_execution,
        "claim_boundary": (
            "Rows contain identity hashes, text-free route identities, stagewise "
            "pressure, and evaluator-side witness geometry only."
        ),
    }
    semantic_owner_profile = {
        "schema_id": "seamem_ar_p003_semantic_owner_profile_v1",
        "profile_id": P003_ID,
        "dataset_name": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "data_file_sha256": snapshot.data_file_sha256,
        "evidence_class": EVIDENCE_CLASS,
        "p001_binding": p001_binding,
        "construction_binding": construction_binding,
        "context_profiles": context_profiles,
        "task_summaries": task_summaries,
        "overall_summary": overall_summary,
        "mechanism_status": {
            "semantic_owner_hierarchy": "implemented_microprobe",
            "d010": "partial_owner_prototype_not_frozen_d010",
            "family_topology": "not_implemented",
            "reader_or_judge": "not_called",
        },
        "interpretation_boundary": {
            "local_leaf_reduction_is_total_candidate_pressure": False,
            "descriptor_and_local_pressure_collapsed": False,
            "raw_range_routing_is_retrieval_recall": False,
            "raw_range_routing_is_semantic_closure": False,
            "four_arm_claim_executed": False,
            "benchmark_score_generated": False,
        },
        "external_execution": external_execution,
        "claim_boundary": (
            "This profile reports an Owner-only structural route. Family closure "
            "and benchmark performance remain unevaluated."
        ),
    }
    witness_route_profile = {
        "schema_id": "seamem_ar_p003_witness_route_profile_v1",
        "profile_id": P003_ID,
        "dataset_name": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "data_file_sha256": snapshot.data_file_sha256,
        "p001_binding": p001_binding,
        "microset_count": len(diagnostic_rows),
        "task_summaries": [
            {
                "task": row["task"],
                "query_count": row["query_count"],
                "raw_range_route_status_counts": row[
                    "raw_range_route_status_counts"
                ],
                "raw_range_geometry": row["raw_range_geometry"],
            }
            for row in task_summaries
        ],
        "overall_raw_range_geometry": overall_summary["raw_range_geometry"],
        "witness_semantics": {
            RAW_EXACT_PROXY: "offline literal range routing proxy only",
            RAW_OCCURRENCE_GEOMETRY_ONLY: (
                "repeated answer aliases create occurrence geometry, not unique "
                "semantic obligations"
            ),
            SEMANTIC_ANCHOR_NOT_SCORABLE: (
                "EventQA previous-event semantics require a later evaluator"
            ),
            NONVERBATIM_NOT_SCORABLE: (
                "declared answer-bearing content has no literal source range"
            ),
            NO_OFFLINE_WITNESS: "no strict offline route witness is available",
        },
        "construction_and_route_boundary": {
            "witness_assessed_after_query_blind_construction": True,
            "witness_assessed_after_owner_route": True,
            "witness_admitted_to_owner_formation": False,
            "witness_admitted_to_routing": False,
        },
        "external_execution": external_execution,
        "claim_boundary": (
            "This artifact cannot score EventQA semantic anchors and never treats "
            "literal occurrence routing as answer correctness or semantic closure."
        ),
    }
    probe_contract = _probe_contract()

    for name, payload in (
        ("raw diagnostics", raw_diagnostics),
        ("semantic Owner profile", semantic_owner_profile),
        ("witness route profile", witness_route_profile),
        ("probe contract", probe_contract),
    ):
        reject_forbidden_keys(
            payload,
            P003_FORBIDDEN_ARTIFACT_FIELDS,
            context=f"AR-P003 {name}",
        )
    return ARP003Profile(
        raw_diagnostics=raw_diagnostics,
        semantic_owner_profile=semantic_owner_profile,
        witness_route_profile=witness_route_profile,
        probe_contract=probe_contract,
    )
