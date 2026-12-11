"""AR-P004 matched Owner-descriptor ablation on the frozen P003 substrate.

The control exposes the existing normalized mean centroid.  The sole candidate
exposes an unnormalized coordinate-wise maximum of all sparse TF-IDF leaf
vectors in an Owner subtree.  This max envelope is compiled query-blind and
preserves a bounded indication that at least one descendant leaf contains a
rare feature; query-time routing still scores one descriptor per child and
never enumerates descendant leaves to compute the score.

Leaves, hierarchy membership, parent residuals, route width, visit budget,
microset membership, pressure telemetry, and witness semantics remain fixed.
Family, addressed reads, Reader, Judge, provider, and network surfaces are out
of scope.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import heapq
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np
from scipy.sparse import csr_matrix

from shared_foundation.canonical import (
    canonical_sha256,
    reject_forbidden_keys,
    require_sha256,
)

from .ar_p001_dataset import (
    ARContextRecord,
    ARDatasetSnapshot,
    ARQueryRecord,
    DATASET_NAME,
    DATASET_REVISION,
)
from .ar_p002_claim_bridge import (
    P001_IMPLEMENTATION_COMMIT,
    P001_MICROSET_ARTIFACT_SHA256,
    P001_MICROSET_MEMBERSHIP_SHA256,
    _selected_queries,
    assess_witness,
    validate_p001_microset_manifest,
)
from .ar_p003_owner_probe import (
    P003_FORBIDDEN_ARTIFACT_FIELDS,
    P003_LEAF_CONFIG,
    P003_OWNER_CONFIG,
    P003_ROUTE_CHILD_WIDTH,
    BuiltOwnerContext,
    _build_owner_context,
    _context_key_from_built,
    _context_key_from_query,
    _pressure_observation,
    _range_route_observation,
    _summary,
)
from .ar_p003_semantic_owner import (
    OwnerRouteObservation,
    SemanticOwnerHierarchy,
    distribution,
    route_sparse_semantic_owners,
)


P004_ID = "AR-P004"
EVIDENCE_CLASS = "owner_descriptor_zero_provider_matched_ablation_non_causal"
MEAN_CENTROID_CONTROL = "mean_centroid_control"
SUBTREE_SPARSE_MAX_POOL = "subtree_sparse_max_pool"
DESCRIPTOR_STRATEGIES = (MEAN_CENTROID_CONTROL, SUBTREE_SPARSE_MAX_POOL)

P003_IMPLEMENTATION_COMMIT = "4fa97114fe33d57e66b5eddbf7e0b11322a0773d"
P003_EVIDENCE_COMMIT = "6256ff0361861881b5e9135666d8a4c39deb0b8b"
P003_FINAL_CURATED_COMMIT = "3dd775537aa74fd20ac82d2dd24fc6d68310b09a"
P003_SEMANTIC_OWNER_PROFILE_SHA256 = (
    "ccf0b6be3fad6eddb14c8ee2fc92b27e2769260031deefdba0e119942a797bb9"
)
P003_CURATED_EVIDENCE_RECEIPT_SHA256 = (
    "dd3838d7c51a123581eebc076e3468468834f0af57f69b4d57178d784101c03d"
)
P003_CONSTRUCTION_PLAN_SET_SHA256 = (
    "989d721575ca4d3b057c78fa7e794cc80a76b663868cb29b6af9d18ac9f7d0d3"
)

APPROVED_GATES = {
    "longmem_raw_exact_queries_with_any_range_min": 5,
    "qa1_queries_with_any_range_min": 6,
    "qa1_routed_range_count_min": 36,
    "overall_local_leaf_exposure_ratio_median_max": 0.25,
    "overall_local_leaf_exposure_ratio_max_max": 0.50,
}
P003_CONTROL_EXPECTATION = {
    "longmem_raw_exact_queries_with_any_range": 1,
    "longmem_routed_range_count": 1,
    "qa1_queries_with_any_range": 6,
    "qa1_routed_range_count": 36,
    "overall_local_leaf_exposure_ratio_median": 0.224176,
    "overall_local_leaf_exposure_ratio_max": 0.476961,
}

P004_FORBIDDEN_ARTIFACT_FIELDS = frozenset(
    {
        *P003_FORBIDDEN_ARTIFACT_FIELDS,
        "descriptor_values",
        "max_pool_values",
        "raw_query",
    }
)

DescriptorValue = np.ndarray | csr_matrix


def _sparse_descriptor_hash(value: csr_matrix) -> str:
    row = value.tocsr()
    return canonical_sha256(
        {
            "shape": list(row.shape),
            "indices": row.indices.tolist(),
            "values": [round(float(item), 10) for item in row.data],
        }
    )


def _dense_descriptor_hash(value: np.ndarray) -> str:
    nonzero = np.flatnonzero(np.abs(value) >= 1e-12)
    return canonical_sha256(
        {
            "shape": list(value.shape),
            "indices": nonzero.tolist(),
            "values": [round(float(value[index]), 10) for index in nonzero],
        }
    )


def _descriptor_nonzero_count(value: DescriptorValue) -> int:
    return value.nnz if isinstance(value, csr_matrix) else int(np.count_nonzero(value))


@dataclass(frozen=True, slots=True)
class OwnerDescriptorPlan:
    strategy_id: str
    hierarchy_plan_sha256: str
    descriptor_sha256_by_owner: Mapping[str, str]
    plan_sha256: str
    descriptors: Mapping[str, DescriptorValue] = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strategy_id not in DESCRIPTOR_STRATEGIES:
            raise ValueError("unknown Owner descriptor strategy")
        require_sha256(self.hierarchy_plan_sha256, field="hierarchy_plan_sha256")
        require_sha256(self.plan_sha256, field="descriptor_plan_sha256")
        if set(self.descriptors) != set(self.descriptor_sha256_by_owner):
            raise ValueError("Owner descriptor identities do not close")
        for digest in self.descriptor_sha256_by_owner.values():
            require_sha256(digest, field="owner_descriptor_sha256")
        observed = canonical_sha256(
            {
                "strategy_id": self.strategy_id,
                "hierarchy_plan_sha256": self.hierarchy_plan_sha256,
                "descriptor_sha256_by_owner": dict(
                    sorted(self.descriptor_sha256_by_owner.items())
                ),
            }
        )
        if observed != self.plan_sha256:
            raise ValueError("Owner descriptor plan hash differs")

    def public_profile(self) -> dict[str, object]:
        nonzero = [_descriptor_nonzero_count(row) for row in self.descriptors.values()]
        return {
            "strategy_id": self.strategy_id,
            "owner_descriptor_count": len(self.descriptors),
            "descriptor_nonzero_feature_count": distribution(nonzero),
            "hierarchy_plan_sha256": self.hierarchy_plan_sha256,
            "descriptor_plan_sha256": self.plan_sha256,
            "query_blind_construction": True,
            "query_time_leaf_enumeration_for_descriptor_score": False,
            "descriptor_normalized": self.strategy_id == MEAN_CENTROID_CONTROL,
        }


def build_owner_descriptor_plan(
    hierarchy: SemanticOwnerHierarchy,
    strategy_id: str,
) -> OwnerDescriptorPlan:
    """Compile one descriptor per existing Owner without accepting a query."""

    if strategy_id not in DESCRIPTOR_STRATEGIES:
        raise ValueError("unknown Owner descriptor strategy")
    unit_index = {row.unit_id: index for index, row in enumerate(hierarchy.units)}
    descriptors: dict[str, DescriptorValue] = {}
    descriptor_hashes: dict[str, str] = {}
    for owner_id, node in hierarchy.nodes.items():
        if strategy_id == MEAN_CENTROID_CONTROL:
            descriptor = hierarchy.centroids[owner_id]
            digest = _dense_descriptor_hash(descriptor)
        else:
            indices = [unit_index[unit_id] for unit_id in node.subtree_unit_ids]
            pooled = hierarchy.unit_matrix[indices].max(axis=0)
            descriptor = csr_matrix(pooled, dtype=np.float64)
            descriptor.eliminate_zeros()
            digest = _sparse_descriptor_hash(descriptor)
        descriptors[owner_id] = descriptor
        descriptor_hashes[owner_id] = digest
    payload = {
        "strategy_id": strategy_id,
        "hierarchy_plan_sha256": hierarchy.plan_sha256,
        "descriptor_sha256_by_owner": dict(sorted(descriptor_hashes.items())),
    }
    return OwnerDescriptorPlan(
        strategy_id=strategy_id,
        hierarchy_plan_sha256=hierarchy.plan_sha256,
        descriptor_sha256_by_owner=MappingProxyType(descriptor_hashes),
        plan_sha256=canonical_sha256(payload),
        descriptors=MappingProxyType(descriptors),
    )


def _descriptor_score(query_vector: csr_matrix, value: DescriptorValue) -> float:
    if isinstance(value, csr_matrix):
        return float((query_vector @ value.T).toarray()[0, 0])
    return float(np.asarray(query_vector @ value).ravel()[0])


def route_owner_descriptor_plan(
    hierarchy: SemanticOwnerHierarchy,
    plan: OwnerDescriptorPlan,
    query: str,
    *,
    max_owner_visits: int,
    max_child_routes_per_owner: int = 1,
) -> OwnerRouteObservation:
    """Use the P003 route policy with a replaceable precomputed descriptor."""

    if plan.hierarchy_plan_sha256 != hierarchy.plan_sha256:
        raise ValueError("Owner descriptor plan binds another hierarchy")
    if set(plan.descriptors) != set(hierarchy.nodes):
        raise ValueError("Owner descriptor plan does not cover the hierarchy")
    if not query.strip() or max_owner_visits < 1 or max_child_routes_per_owner < 1:
        raise ValueError("Owner routing query and budgets must be non-empty")
    query_vector = hierarchy.vectorizer.transform((query,)).tocsr()
    visited: list[str] = []
    exposed: list[str] = []
    descriptor_events = 0
    unique_descriptors: set[str] = set()
    frontier: list[tuple[float, str]] = []

    def visit(owner_id: str) -> None:
        nonlocal descriptor_events
        node = hierarchy.nodes[owner_id]
        visited.append(owner_id)
        for unit_id in node.direct_unit_ids:
            if unit_id not in exposed:
                exposed.append(unit_id)
        scored_children: list[tuple[float, str]] = []
        for child_id in node.child_owner_ids:
            score = _descriptor_score(query_vector, plan.descriptors[child_id])
            scored_children.append((score, child_id))
            descriptor_events += 1
            unique_descriptors.add(child_id)
        for score, child_id in sorted(
            scored_children,
            key=lambda row: (-row[0], row[1]),
        )[:max_child_routes_per_owner]:
            if score > 0.0:
                heapq.heappush(frontier, (-score, child_id))

    visit(hierarchy.root_owner_id)
    while frontier and len(visited) < max_owner_visits:
        _, owner_id = heapq.heappop(frontier)
        if owner_id not in visited:
            visit(owner_id)
    stop_reason = "owner_visit_budget" if frontier else "frontier_exhausted"
    return OwnerRouteObservation(
        visited_owner_ids=tuple(visited),
        exposed_unit_ids=tuple(exposed),
        child_descriptor_exposure_events=descriptor_events,
        unique_child_descriptors_exposed=len(unique_descriptors),
        owner_visit_count=len(visited),
        local_unit_candidate_count=len(exposed),
        stop_reason=stop_reason,
    )


@dataclass(frozen=True, slots=True)
class BuiltDescriptorContext:
    owner_context: BuiltOwnerContext
    plans: Mapping[str, OwnerDescriptorPlan]
    public_profile: dict[str, object]


@dataclass(frozen=True, slots=True)
class ARP004Profile:
    raw_diagnostics: dict[str, object]
    descriptor_ablation_profile: dict[str, object]
    gate_decision_profile: dict[str, object]
    probe_contract: dict[str, object]


def _build_descriptor_context(record: ARContextRecord) -> BuiltDescriptorContext:
    owner_context = _build_owner_context(record)
    plans = {
        strategy: build_owner_descriptor_plan(owner_context.hierarchy, strategy)
        for strategy in DESCRIPTOR_STRATEGIES
    }
    return BuiltDescriptorContext(
        owner_context=owner_context,
        plans=MappingProxyType(plans),
        public_profile={
            **owner_context.public_profile,
            "descriptor_profiles": [
                plans[strategy].public_profile()
                for strategy in DESCRIPTOR_STRATEGIES
            ],
        },
    )


def _arm_summaries(
    rows: Sequence[Mapping[str, object]],
    strategy_id: str,
) -> dict[str, object]:
    flattened: list[dict[str, object]] = []
    for row in rows:
        arms = row["arms"]
        if not isinstance(arms, Mapping) or strategy_id not in arms:
            raise ValueError("P004 diagnostic row is missing an ablation arm")
        arm = arms[strategy_id]
        if not isinstance(arm, Mapping):
            raise ValueError("P004 diagnostic arm is invalid")
        flattened.append(
            {
                "task": row["task"],
                "pressure": arm["pressure"],
                "raw_range_route": arm["raw_range_route"],
                "route_stop_reason": arm["route_stop_reason"],
            }
        )
    by_task: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in flattened:
        by_task[str(row["task"])].append(row)
    return {
        "strategy_id": strategy_id,
        "task_summaries": [
            {"task": task, **_summary(by_task[task])}
            for task in ("QA1", "QA2", "LongMemEval", "EventQA")
        ],
        "overall_summary": _summary(flattened),
    }


def _task_summary(
    arm_summary: Mapping[str, object],
    task: str,
) -> Mapping[str, object]:
    rows = arm_summary["task_summaries"]
    if not isinstance(rows, list):
        raise ValueError("P004 task summaries are invalid")
    matches = [row for row in rows if isinstance(row, Mapping) and row["task"] == task]
    if len(matches) != 1:
        raise ValueError("P004 task summary does not close")
    return matches[0]


def _validate_p003_control(control: Mapping[str, object]) -> dict[str, object]:
    qa1 = _task_summary(control, "QA1")["raw_range_geometry"]
    longmem = _task_summary(control, "LongMemEval")["raw_range_geometry"]
    overall_pressure = control["overall_summary"]["pressure_components"]
    observed = {
        "longmem_raw_exact_queries_with_any_range": longmem[
            "queries_with_any_raw_range_routed"
        ],
        "longmem_routed_range_count": longmem["routed_closed_range_count"],
        "qa1_queries_with_any_range": qa1["queries_with_any_raw_range_routed"],
        "qa1_routed_range_count": qa1["routed_closed_range_count"],
        "overall_local_leaf_exposure_ratio_median": overall_pressure[
            "local_leaf_exposure_ratio"
        ]["median"],
        "overall_local_leaf_exposure_ratio_max": overall_pressure[
            "local_leaf_exposure_ratio"
        ]["max"],
    }
    if observed != P003_CONTROL_EXPECTATION:
        raise RuntimeError("P004 mean-centroid control does not reproduce P003")
    return {
        "expected": dict(P003_CONTROL_EXPECTATION),
        "observed": observed,
        "exactly_reproduced": True,
    }


def _evaluate_candidate_gates(
    candidate: Mapping[str, object],
) -> dict[str, object]:
    qa1 = _task_summary(candidate, "QA1")["raw_range_geometry"]
    longmem = _task_summary(candidate, "LongMemEval")["raw_range_geometry"]
    pressure = candidate["overall_summary"]["pressure_components"][
        "local_leaf_exposure_ratio"
    ]
    if longmem["applicable_query_count"] != 6 or qa1["applicable_query_count"] != 8:
        raise RuntimeError("P004 witness eligibility differs from the approved gate")
    observations = {
        "longmem_raw_exact_queries_with_any_range": longmem[
            "queries_with_any_raw_range_routed"
        ],
        "longmem_routed_range_count": longmem["routed_closed_range_count"],
        "qa1_queries_with_any_range": qa1["queries_with_any_raw_range_routed"],
        "qa1_routed_range_count": qa1["routed_closed_range_count"],
        "overall_local_leaf_exposure_ratio_median": pressure["median"],
        "overall_local_leaf_exposure_ratio_max": pressure["max"],
    }
    gates = {
        "longmem_any_range": {
            "operator": ">=",
            "threshold": APPROVED_GATES[
                "longmem_raw_exact_queries_with_any_range_min"
            ],
            "observed": observations[
                "longmem_raw_exact_queries_with_any_range"
            ],
        },
        "qa1_any_range": {
            "operator": ">=",
            "threshold": APPROVED_GATES["qa1_queries_with_any_range_min"],
            "observed": observations["qa1_queries_with_any_range"],
        },
        "qa1_routed_ranges": {
            "operator": ">=",
            "threshold": APPROVED_GATES["qa1_routed_range_count_min"],
            "observed": observations["qa1_routed_range_count"],
        },
        "pressure_median": {
            "operator": "<=",
            "threshold": APPROVED_GATES[
                "overall_local_leaf_exposure_ratio_median_max"
            ],
            "observed": observations[
                "overall_local_leaf_exposure_ratio_median"
            ],
        },
        "pressure_max": {
            "operator": "<=",
            "threshold": APPROVED_GATES[
                "overall_local_leaf_exposure_ratio_max_max"
            ],
            "observed": observations["overall_local_leaf_exposure_ratio_max"],
        },
    }
    for row in gates.values():
        row["passed"] = (
            row["observed"] >= row["threshold"]
            if row["operator"] == ">="
            else row["observed"] <= row["threshold"]
        )
    all_passed = all(bool(row["passed"]) for row in gates.values())
    return {
        "approved_gates": dict(APPROVED_GATES),
        "observations": observations,
        "gate_results": gates,
        "all_approved_gates_passed": all_passed,
        "candidate_decision": (
            "passed_descriptor_ablation_gate"
            if all_passed
            else "failed_descriptor_ablation_gate"
        ),
        "qa2_used_for_decision": False,
        "eventqa_used_for_decision": False,
    }


def _p004_contract() -> dict[str, object]:
    return {
        "schema_id": "seamem_ar_p004_descriptor_ablation_contract_v1",
        "profile_id": P004_ID,
        "lineage": "SeaMem",
        "research_track": "SeaMem",
        "expert_id": "ar-expert-001",
        "authorization": {
            "status": "explicitly_approved",
            "approved_scope": "p004_descriptor_only_ablation",
            "approved_on": "2026-08-29",
        },
        "p003_binding": {
            "implementation_commit": P003_IMPLEMENTATION_COMMIT,
            "evidence_commit": P003_EVIDENCE_COMMIT,
            "final_curated_commit": P003_FINAL_CURATED_COMMIT,
            "semantic_owner_profile_sha256": (
                P003_SEMANTIC_OWNER_PROFILE_SHA256
            ),
            "curated_evidence_receipt_sha256": (
                P003_CURATED_EVIDENCE_RECEIPT_SHA256
            ),
            "construction_plan_set_sha256": P003_CONSTRUCTION_PLAN_SET_SHA256,
        },
        "matched_arms": {
            MEAN_CENTROID_CONTROL: {
                "role": "control",
                "definition": (
                    "existing L2-normalized arithmetic mean of subtree leaf "
                    "TF-IDF vectors"
                ),
            },
            SUBTREE_SPARSE_MAX_POOL: {
                "role": "sole_candidate",
                "definition": (
                    "query-blind coordinate-wise maximum of subtree sparse "
                    "TF-IDF leaf vectors"
                ),
                "l2_normalized_after_pooling": False,
                "reason": (
                    "preserve an upper-envelope signal that any descendant "
                    "leaf contains a rare feature without query-time leaf scans"
                ),
            },
        },
        "frozen_surfaces": {
            "dataset_revision": DATASET_REVISION,
            "microset_membership_sha256": P001_MICROSET_MEMBERSHIP_SHA256,
            "microset_count": 32,
            "selected_context_count": 9,
            "leaf_config": asdict(P003_LEAF_CONFIG),
            "owner_config": asdict(P003_OWNER_CONFIG),
            "exclusive_hierarchy_membership": True,
            "parent_residual_membership": True,
            "route_child_width": P003_ROUTE_CHILD_WIDTH,
            "route_visit_budget": P003_OWNER_CONFIG.query_owner_visit_budget,
            "positive_similarity_descent": True,
            "pressure_interface": "P003_stagewise_vector",
            "witness_interface": "P003_offline_range_geometry",
        },
        "construction_boundary": {
            "descriptor_compiled_after_query_blind_hierarchy": True,
            "query_text_admitted": False,
            "task_label_admitted": False,
            "question_type_admitted": False,
            "question_date_admitted": False,
            "witness_admitted": False,
            "timestamp_used_as_partition_axis": False,
        },
        "routing_boundary": {
            "query_text_used_for_routing": True,
            "task_specific_branch": False,
            "query_time_leaf_enumeration_for_descriptor_score": False,
            "family_membership_admitted": False,
        },
        "approved_gates": dict(APPROVED_GATES),
        "gate_semantics": {
            "longmem": (
                "Owner seed adequacy requires any literal witness range in at "
                "least five of six raw-exact queries; all-range closure is not "
                "required before Family"
            ),
            "qa1": "must not regress below the P003 raw-range proxy",
            "pressure": (
                "overall local-leaf exposure ratio must remain bounded; "
                "descriptor and local pressure are not collapsed"
            ),
            "qa2": "diagnostic occurrence geometry only",
            "eventqa": "not used because semantic anchors are offline unscorable",
        },
        "external_execution": {
            "provider_calls": 0,
            "network_calls": 0,
            "reader_calls": 0,
            "judge_calls": 0,
        },
        "claim_boundary": (
            "AR-P004 can retain or reject one Owner descriptor candidate on a "
            "fixed microset. It cannot establish Family closure, retrieval "
            "recall, answer accuracy, the four-arm dual-topology claim, benchmark "
            "improvement, retain, promotion, MainResult, or formal status."
        ),
    }


def build_ar_p004_profile(
    snapshot: ARDatasetSnapshot,
    microset_manifest: Mapping[str, object],
) -> ARP004Profile:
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
        raise RuntimeError("P004 selected context census does not close")

    # Both descriptor arms for all nine contexts close before the first query.
    built_by_key: dict[tuple[str, str, int, str], BuiltDescriptorContext] = {}
    context_profiles: list[dict[str, object]] = []
    for record in context_records:
        context = _build_descriptor_context(record)
        key = _context_key_from_built(context.owner_context.built)
        built_by_key[key] = context
        context_profiles.append(context.public_profile)
    if set(built_by_key) != selected_context_keys:
        raise RuntimeError("P004 query-blind descriptor plans do not close")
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
    if construction_plan_set_sha256 != P003_CONSTRUCTION_PLAN_SET_SHA256:
        raise RuntimeError("P004 hierarchy substrate differs from P003")
    descriptor_plan_sets = {
        strategy: canonical_sha256(
            [
                {
                    "task": row["task"],
                    "context_index": row["context_index"],
                    "descriptor_plan_sha256": next(
                        profile["descriptor_plan_sha256"]
                        for profile in row["descriptor_profiles"]
                        if profile["strategy_id"] == strategy
                    ),
                }
                for row in context_profiles
            ]
        )
        for strategy in DESCRIPTOR_STRATEGIES
    }

    diagnostic_rows: list[dict[str, object]] = []
    control_parity_count = 0
    for query, manifest_row in selected:
        context = built_by_key[_context_key_from_query(query)]
        arm_rows: dict[str, dict[str, object]] = {}
        routes: dict[str, OwnerRouteObservation] = {}
        for strategy in DESCRIPTOR_STRATEGIES:
            route = route_owner_descriptor_plan(
                context.owner_context.hierarchy,
                context.plans[strategy],
                query.question,
                max_owner_visits=P003_OWNER_CONFIG.query_owner_visit_budget,
                max_child_routes_per_owner=P003_ROUTE_CHILD_WIDTH,
            )
            routes[strategy] = route
        p003_route = route_sparse_semantic_owners(
            context.owner_context.hierarchy,
            query.question,
            max_owner_visits=P003_OWNER_CONFIG.query_owner_visit_budget,
            max_child_routes_per_owner=P003_ROUTE_CHILD_WIDTH,
        )
        if routes[MEAN_CENTROID_CONTROL] != p003_route:
            raise RuntimeError("P004 control route differs from P003")
        control_parity_count += 1

        # Witness is first touched after both matched routes complete.
        assessment = assess_witness(query, context.owner_context.built.record.context)
        for strategy in DESCRIPTOR_STRATEGIES:
            route = routes[strategy]
            route_row = route.public_row()
            pressure = _pressure_observation(context.owner_context, route)
            range_route = _range_route_observation(
                query=query,
                assessment=assessment,
                units=context.owner_context.hierarchy.units,
                route=route,
            )
            arm_rows[strategy] = {
                "descriptor_plan_sha256": context.plans[strategy].plan_sha256,
                "route": route_row,
                "route_signature_sha256": canonical_sha256(route_row),
                "route_stop_reason": route.stop_reason,
                "pressure": pressure.public_row(),
                "raw_range_route": range_route.public_row(),
            }
        diagnostic_rows.append(
            {
                **query.identity.public_manifest_row(),
                "selection_stratum": manifest_row["selection_stratum"],
                "owner_plan_sha256": context.owner_context.hierarchy.plan_sha256,
                "witness": assessment.public_row(),
                "arms": arm_rows,
                "control_route_equal_to_p003": True,
                "both_routes_completed_before_witness_assessment": True,
                "witness_used_for_descriptor_construction": False,
                "witness_used_for_routing": False,
            }
        )
    if len(diagnostic_rows) != 32 or control_parity_count != 32:
        raise RuntimeError("P004 fixed microset or control parity does not close")

    arm_summaries = {
        strategy: _arm_summaries(diagnostic_rows, strategy)
        for strategy in DESCRIPTOR_STRATEGIES
    }
    control_reproduction = _validate_p003_control(
        arm_summaries[MEAN_CENTROID_CONTROL]
    )
    gate_decision = _evaluate_candidate_gates(
        arm_summaries[SUBTREE_SPARSE_MAX_POOL]
    )
    candidate_observed = gate_decision["observations"]
    control_observed = control_reproduction["observed"]
    deltas = {
        key: round(float(candidate_observed[key]) - float(control_observed[key]), 6)
        for key in control_observed
    }

    p001_binding = {
        "implementation_commit": P001_IMPLEMENTATION_COMMIT,
        "microset_artifact_sha256": P001_MICROSET_ARTIFACT_SHA256,
        "microset_membership_sha256": P001_MICROSET_MEMBERSHIP_SHA256,
    }
    p003_binding = {
        "implementation_commit": P003_IMPLEMENTATION_COMMIT,
        "evidence_commit": P003_EVIDENCE_COMMIT,
        "final_curated_commit": P003_FINAL_CURATED_COMMIT,
        "semantic_owner_profile_sha256": P003_SEMANTIC_OWNER_PROFILE_SHA256,
        "curated_evidence_receipt_sha256": (
            P003_CURATED_EVIDENCE_RECEIPT_SHA256
        ),
        "construction_plan_set_sha256": P003_CONSTRUCTION_PLAN_SET_SHA256,
        "control_reproduction": control_reproduction,
    }
    construction_binding = {
        "selected_context_count": len(context_profiles),
        "all_context_descriptor_plans_built_before_first_query_route": True,
        "construction_plan_set_sha256": construction_plan_set_sha256,
        "descriptor_plan_set_sha256": descriptor_plan_sets,
        "leaf_config": asdict(P003_LEAF_CONFIG),
        "owner_config": asdict(P003_OWNER_CONFIG),
        "route_child_width": P003_ROUTE_CHILD_WIDTH,
    }
    external_execution = {
        "provider_calls": 0,
        "network_calls": 0,
        "reader_calls": 0,
        "judge_calls": 0,
    }
    raw_diagnostics = {
        "schema_id": "seamem_ar_p004_raw_diagnostics_v1",
        "profile_id": P004_ID,
        "dataset_name": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "data_file_sha256": snapshot.data_file_sha256,
        "evidence_class": EVIDENCE_CLASS,
        "p001_binding": p001_binding,
        "p003_binding": p003_binding,
        "construction_binding": construction_binding,
        "microset_count": len(diagnostic_rows),
        "selected_context_count": len(context_profiles),
        "context_profiles": context_profiles,
        "rows": diagnostic_rows,
        "external_execution": external_execution,
        "claim_boundary": (
            "Detailed rows contain identity hashes, two text-free matched routes, "
            "stagewise pressure, and post-route witness geometry only."
        ),
    }
    descriptor_ablation_profile = {
        "schema_id": "seamem_ar_p004_descriptor_ablation_profile_v1",
        "profile_id": P004_ID,
        "dataset_name": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "data_file_sha256": snapshot.data_file_sha256,
        "evidence_class": EVIDENCE_CLASS,
        "p001_binding": p001_binding,
        "p003_binding": p003_binding,
        "construction_binding": construction_binding,
        "context_profiles": context_profiles,
        "arm_summaries": [
            arm_summaries[strategy] for strategy in DESCRIPTOR_STRATEGIES
        ],
        "matched_deltas_candidate_minus_control": deltas,
        "external_execution": external_execution,
        "interpretation_boundary": {
            "descriptor_is_only_mechanism_variable": True,
            "raw_range_routing_is_retrieval_recall": False,
            "raw_range_routing_is_semantic_closure": False,
            "descriptor_and_local_pressure_collapsed": False,
            "family_topology_executed": False,
            "benchmark_score_generated": False,
        },
        "claim_boundary": (
            "This matched profile can compare two Owner descriptors only; it "
            "cannot establish the dual-topology or benchmark claim."
        ),
    }
    gate_decision_profile = {
        "schema_id": "seamem_ar_p004_gate_decision_profile_v1",
        "profile_id": P004_ID,
        "control_strategy": MEAN_CENTROID_CONTROL,
        "candidate_strategy": SUBTREE_SPARSE_MAX_POOL,
        "p003_control_reproduction": control_reproduction,
        "candidate_gate_decision": gate_decision,
        "matched_deltas_candidate_minus_control": deltas,
        "component_decision_boundary": {
            "all_gates_pass_retains_candidate_descriptor": True,
            "gate_failure_rejects_candidate_descriptor": True,
            "gate_result_freezes_full_d010": False,
            "gate_result_authorizes_family": False,
        },
        "external_execution": external_execution,
        "claim_boundary": (
            "Passing retains one descriptor candidate for the next controlled "
            "Owner step; failing rejects only that descriptor."
        ),
    }
    probe_contract = _p004_contract()
    for name, payload in (
        ("raw diagnostics", raw_diagnostics),
        ("descriptor ablation profile", descriptor_ablation_profile),
        ("gate decision profile", gate_decision_profile),
        ("probe contract", probe_contract),
    ):
        reject_forbidden_keys(
            payload,
            P004_FORBIDDEN_ARTIFACT_FIELDS,
            context=f"AR-P004 {name}",
        )
    return ARP004Profile(
        raw_diagnostics=raw_diagnostics,
        descriptor_ablation_profile=descriptor_ablation_profile,
        gate_decision_profile=gate_decision_profile,
        probe_contract=probe_contract,
    )
