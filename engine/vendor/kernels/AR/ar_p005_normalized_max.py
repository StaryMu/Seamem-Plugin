"""AR-P005 L2-normalized subtree-max Owner descriptor holdout probe.

P005 separates an already exposed development surface from a disjoint,
outcome-blind holdout.  The sole candidate takes the P004 coordinate-wise
subtree maximum and L2-normalizes the resulting sparse descriptor once.  No
mixture weight, task branch, Family edge, addressed read, Reader, Judge,
provider, or network surface is admitted.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from math import ceil
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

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
    P003_LEAF_CONFIG,
    P003_OWNER_CONFIG,
    P003_ROUTE_CHILD_WIDTH,
    BuiltOwnerContext,
    _build_owner_context,
    _context_key_from_built,
    _context_key_from_query,
    _pressure_observation,
    _range_route_observation,
)
from .ar_p003_semantic_owner import (
    SemanticOwnerHierarchy,
    distribution,
    route_sparse_semantic_owners,
)
from .ar_p004_descriptor_ablation import (
    MEAN_CENTROID_CONTROL,
    P004_FORBIDDEN_ARTIFACT_FIELDS,
    SUBTREE_SPARSE_MAX_POOL,
    OwnerDescriptorPlan,
    _arm_summaries,
    _sparse_descriptor_hash,
    _task_summary,
    build_owner_descriptor_plan,
    route_owner_descriptor_plan,
)


P005_ID = "AR-P005"
EVIDENCE_CLASS = "owner_descriptor_disjoint_holdout_zero_provider_non_causal"
L2_NORMALIZED_SUBTREE_SPARSE_MAX = "l2_normalized_subtree_sparse_max_pool"
P005_STRATEGIES = (
    MEAN_CENTROID_CONTROL,
    SUBTREE_SPARSE_MAX_POOL,
    L2_NORMALIZED_SUBTREE_SPARSE_MAX,
)

P004_IMPLEMENTATION_COMMIT = "8fe33ebcda10ce0b186c7e88aca4ec21e3c768b6"
P004_EVIDENCE_COMMIT = "5ad3bb6eaf3225bfdb287a1adcaff9284380ffd7"
P004_FINAL_CURATED_COMMIT = "7cd50ffa0ee5876f88f4d7e8f287c04eb8343a50"
P004_CURATED_EVIDENCE_RECEIPT_SHA256 = (
    "f0469a279054306a584e166a894e40c1d5f5eb1e94be9406cdfe354f58dc66e1"
)
P005_DESIGN_SCREEN_SHA256 = (
    "d32bd1b65540f0a4f956c00926adedad481bc10d502b3c476fbf9cf367f18cc1"
)
P005_DESIGN_SCREEN_CODE_SHA256 = (
    "6797aff8535ec6d5fcfe6a500c553cbfc290a69c09c658d2e95565dde97922e1"
)

DEV_PARITY_EXPECTATIONS = {
    MEAN_CENTROID_CONTROL: {
        "longmem_queries_with_any_range": 1,
        "longmem_routed_range_count": 1,
        "qa1_queries_with_any_range": 6,
        "qa1_routed_range_count": 36,
        "overall_local_leaf_exposure_ratio_median": 0.224176,
        "overall_local_leaf_exposure_ratio_max": 0.476961,
    },
    SUBTREE_SPARSE_MAX_POOL: {
        "longmem_queries_with_any_range": 5,
        "longmem_routed_range_count": 11,
        "qa1_queries_with_any_range": 6,
        "qa1_routed_range_count": 28,
        "overall_local_leaf_exposure_ratio_median": 0.22831649999999998,
        "overall_local_leaf_exposure_ratio_max": 0.499377,
    },
    L2_NORMALIZED_SUBTREE_SPARSE_MAX: {
        "longmem_queries_with_any_range": 5,
        "longmem_routed_range_count": 14,
        "qa1_queries_with_any_range": 6,
        "qa1_routed_range_count": 36,
        "overall_local_leaf_exposure_ratio_median": 0.224176,
        "overall_local_leaf_exposure_ratio_max": 0.499377,
    },
}
DESIGN_SCREEN_STRATEGY_IDS = {
    MEAN_CENTROID_CONTROL: "mean_control",
    SUBTREE_SPARSE_MAX_POOL: "raw_max_reference",
    L2_NORMALIZED_SUBTREE_SPARSE_MAX: "l2_normalized_max",
}

HOLDOUT_TASK_QUOTAS = {"QA1": 8, "QA2": 8, "LongMemEval": 8, "EventQA": 8}
HOLDOUT_LONGMEM_QUOTAS = {
    "knowledge-update": 1,
    "multi-session": 2,
    "single-session-assistant": 1,
    "single-session-preference": 1,
    "single-session-user": 1,
    "temporal-reasoning": 2,
}
HOLDOUT_EVENT_CONTEXT_QUOTAS = (2, 2, 2, 1, 1)
HOLDOUT_LONGMEM_MIN_APPLICABLE = 4
HOLDOUT_LONGMEM_MIN_CONTROL_ZERO = 2
HOLDOUT_PRESSURE_MEDIAN_MAX = 0.25
HOLDOUT_PRESSURE_MAX_MAX = 0.50

_HOLDOUT_ROW_FIELDS = frozenset(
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
P005_FORBIDDEN_ARTIFACT_FIELDS = frozenset(
    {
        *P004_FORBIDDEN_ARTIFACT_FIELDS,
        "normalized_descriptor_values",
        "question",
        "reference_answers",
    }
)


def _ranked(queries: Iterable[ARQueryRecord]) -> list[ARQueryRecord]:
    return sorted(
        queries,
        key=lambda row: (
            row.identity.selection_rank_sha256,
            row.identity.identity_sha256,
        ),
    )


def _holdout_row(query: ARQueryRecord, *, stratum: str) -> dict[str, object]:
    return {**query.identity.public_manifest_row(), "selection_stratum": stratum}


def select_p005_outcome_blind_holdout(
    snapshot: ARDatasetSnapshot,
    p001_microset_manifest: Mapping[str, object],
) -> dict[str, object]:
    """Take the next salted-rank slice in every P001 stratum."""

    p001_rows = validate_p001_microset_manifest(p001_microset_manifest)
    p001_ids = {str(row["identity_sha256"]) for row in p001_rows}
    queries = tuple(snapshot.queries())
    by_task: dict[str, list[ARQueryRecord]] = defaultdict(list)
    for query in queries:
        by_task[query.identity.task].append(query)

    selected: list[dict[str, object]] = []
    for task in ("QA1", "QA2"):
        candidates = [
            row
            for row in _ranked(by_task[task])
            if row.identity.identity_sha256 not in p001_ids
        ][: HOLDOUT_TASK_QUOTAS[task]]
        if len(candidates) != HOLDOUT_TASK_QUOTAS[task]:
            raise ValueError(f"P005 {task} holdout stratum is incomplete")
        selected.extend(_holdout_row(row, stratum=task) for row in candidates)

    longmem_by_type: dict[str, list[ARQueryRecord]] = defaultdict(list)
    for query in by_task["LongMemEval"]:
        if query.question_type is None:
            raise ValueError("LongMemEval question type is missing")
        longmem_by_type[query.question_type].append(query)
    if set(longmem_by_type) != set(HOLDOUT_LONGMEM_QUOTAS):
        raise ValueError("LongMemEval question-type universe changed")
    for question_type, quota in sorted(HOLDOUT_LONGMEM_QUOTAS.items()):
        candidates = [
            row
            for row in _ranked(longmem_by_type[question_type])
            if row.identity.identity_sha256 not in p001_ids
        ][:quota]
        if len(candidates) != quota:
            raise ValueError("P005 LongMemEval holdout stratum is incomplete")
        selected.extend(
            _holdout_row(row, stratum=f"LongMemEval:{question_type}")
            for row in candidates
        )

    p001_event_rows = [row for row in p001_rows if row["task"] == "EventQA"]
    p001_event_by_stratum: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in p001_event_rows:
        p001_event_by_stratum[str(row["selection_stratum"])].append(row)
    expected_event_strata = {
        f"EventQA:context-rank-{index}": quota
        for index, quota in enumerate(HOLDOUT_EVENT_CONTEXT_QUOTAS)
    }
    if {
        key: len(value) for key, value in p001_event_by_stratum.items()
    } != expected_event_strata:
        raise ValueError("P001 EventQA context strata changed")
    event_by_context: dict[str, list[ARQueryRecord]] = defaultdict(list)
    for query in by_task["EventQA"]:
        event_by_context[query.identity.context_sha256].append(query)
    for stratum, quota in expected_event_strata.items():
        source_rows = p001_event_by_stratum[stratum]
        context_ids = {str(row["context_sha256"]) for row in source_rows}
        if len(context_ids) != 1:
            raise ValueError("P001 EventQA stratum does not bind one context")
        context_sha256 = next(iter(context_ids))
        candidates = [
            row
            for row in _ranked(event_by_context[context_sha256])
            if row.identity.identity_sha256 not in p001_ids
        ][:quota]
        if len(candidates) != quota:
            raise ValueError("P005 EventQA holdout stratum is incomplete")
        selected.extend(_holdout_row(row, stratum=stratum) for row in candidates)

    if len(selected) != 32 or len(
        {str(row["identity_sha256"]) for row in selected}
    ) != 32:
        raise ValueError("P005 holdout must contain 32 unique queries")
    if {str(row["identity_sha256"]) for row in selected} & p001_ids:
        raise ValueError("P005 holdout overlaps the exposed P001 microset")
    if Counter(str(row["task"]) for row in selected) != Counter(
        HOLDOUT_TASK_QUOTAS
    ):
        raise ValueError("P005 holdout task quotas do not close")

    manifest = {
        "schema_id": "seamem_ar_p005_holdout_manifest_v1",
        "profile_id": P005_ID,
        "dataset_name": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "source_p001_microset_membership_sha256": (
            P001_MICROSET_MEMBERSHIP_SHA256
        ),
        "selection_policy": {
            "outcome_blind": True,
            "p001_complementary_salted_rank_slice": 2,
            "reuse_frozen_p001_selection_rank": True,
            "new_selection_salt_introduced": False,
            "total_query_count": 32,
            "task_quotas": dict(HOLDOUT_TASK_QUOTAS),
            "longmemeval_question_type_quotas": dict(
                sorted(HOLDOUT_LONGMEM_QUOTAS.items())
            ),
            "eventqa_context_quotas_by_p001_context_rank": list(
                HOLDOUT_EVENT_CONTEXT_QUOTAS
            ),
            "excluded_selection_inputs": [
                "question text",
                "reference answer text",
                "oracle witness addressability",
                "P003 route outcome",
                "P004 route outcome",
                "P005 candidate outcome",
                "Reader output",
                "Judge output",
                "benchmark score",
            ],
        },
        "membership_sha256": canonical_sha256(selected),
        "rows": selected,
        "external_execution": {
            "provider_calls": 0,
            "network_calls": 0,
            "reader_calls": 0,
            "judge_calls": 0,
        },
        "claim_boundary": (
            "This disjoint outcome-blind holdout is a development component "
            "diagnostic only, not a benchmark-accuracy sample or formal result."
        ),
    }
    reject_forbidden_keys(
        manifest,
        P005_FORBIDDEN_ARTIFACT_FIELDS,
        context="AR-P005 holdout manifest",
    )
    return manifest


def validate_p005_holdout_manifest(
    snapshot: ARDatasetSnapshot,
    p001_microset_manifest: Mapping[str, object],
    manifest: Mapping[str, object],
) -> tuple[Mapping[str, object], ...]:
    expected = select_p005_outcome_blind_holdout(snapshot, p001_microset_manifest)
    if manifest != expected:
        raise ValueError("P005 holdout manifest differs from deterministic selection")
    rows = manifest.get("rows")
    if type(rows) is not list or any(
        not isinstance(row, Mapping) or set(row) != set(_HOLDOUT_ROW_FIELDS)
        for row in rows
    ):
        raise ValueError("P005 holdout row schema changed")
    return tuple(rows)


@dataclass(frozen=True, slots=True)
class NormalizedMaxDescriptorPlan:
    hierarchy_plan_sha256: str
    raw_max_plan_sha256: str
    descriptor_sha256_by_owner: Mapping[str, str]
    plan_sha256: str
    descriptors: Mapping[str, csr_matrix] = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        require_sha256(self.hierarchy_plan_sha256, field="hierarchy_plan_sha256")
        require_sha256(self.raw_max_plan_sha256, field="raw_max_plan_sha256")
        require_sha256(self.plan_sha256, field="normalized_max_plan_sha256")
        if set(self.descriptors) != set(self.descriptor_sha256_by_owner):
            raise ValueError("normalized-max descriptor identities do not close")
        for owner_id, descriptor in self.descriptors.items():
            require_sha256(
                self.descriptor_sha256_by_owner[owner_id],
                field="normalized_max_descriptor_sha256",
            )
            norm = float(np.linalg.norm(descriptor.data))
            if descriptor.nnz < 1 or not np.isclose(norm, 1.0, atol=1e-12):
                raise ValueError("normalized-max descriptor is not unit length")
        expected = canonical_sha256(
            {
                "strategy_id": L2_NORMALIZED_SUBTREE_SPARSE_MAX,
                "hierarchy_plan_sha256": self.hierarchy_plan_sha256,
                "raw_max_plan_sha256": self.raw_max_plan_sha256,
                "descriptor_sha256_by_owner": dict(
                    sorted(self.descriptor_sha256_by_owner.items())
                ),
            }
        )
        if expected != self.plan_sha256:
            raise ValueError("normalized-max descriptor plan hash differs")

    def public_profile(self) -> dict[str, object]:
        return {
            "strategy_id": L2_NORMALIZED_SUBTREE_SPARSE_MAX,
            "owner_descriptor_count": len(self.descriptors),
            "descriptor_nonzero_feature_count": distribution(
                row.nnz for row in self.descriptors.values()
            ),
            "hierarchy_plan_sha256": self.hierarchy_plan_sha256,
            "raw_max_plan_sha256": self.raw_max_plan_sha256,
            "descriptor_plan_sha256": self.plan_sha256,
            "query_blind_construction": True,
            "coordinatewise_max_before_normalization": True,
            "descriptor_l2_normalized_after_pooling": True,
            "query_time_leaf_enumeration_for_descriptor_score": False,
            "mixture_weight_used": False,
        }


def build_normalized_max_descriptor_plan(
    hierarchy: SemanticOwnerHierarchy,
    raw_max_plan: OwnerDescriptorPlan | None = None,
) -> NormalizedMaxDescriptorPlan:
    """Normalize each query-blind P004 max envelope exactly once."""

    raw_plan = raw_max_plan or build_owner_descriptor_plan(
        hierarchy,
        SUBTREE_SPARSE_MAX_POOL,
    )
    if raw_plan.strategy_id != SUBTREE_SPARSE_MAX_POOL:
        raise ValueError("P005 requires the P004 raw-max descriptor substrate")
    if raw_plan.hierarchy_plan_sha256 != hierarchy.plan_sha256:
        raise ValueError("P005 raw-max plan binds another hierarchy")
    descriptors: dict[str, csr_matrix] = {}
    descriptor_hashes: dict[str, str] = {}
    for owner_id, value in raw_plan.descriptors.items():
        if not isinstance(value, csr_matrix):
            raise ValueError("P005 raw-max descriptor is not sparse")
        normalized = value.copy().astype(np.float64)
        norm = float(np.linalg.norm(normalized.data))
        if not norm:
            raise ValueError("P005 cannot normalize an empty max descriptor")
        normalized.data /= norm
        normalized.eliminate_zeros()
        descriptors[owner_id] = normalized
        descriptor_hashes[owner_id] = _sparse_descriptor_hash(normalized)
    payload = {
        "strategy_id": L2_NORMALIZED_SUBTREE_SPARSE_MAX,
        "hierarchy_plan_sha256": hierarchy.plan_sha256,
        "raw_max_plan_sha256": raw_plan.plan_sha256,
        "descriptor_sha256_by_owner": dict(sorted(descriptor_hashes.items())),
    }
    return NormalizedMaxDescriptorPlan(
        hierarchy_plan_sha256=hierarchy.plan_sha256,
        raw_max_plan_sha256=raw_plan.plan_sha256,
        descriptor_sha256_by_owner=MappingProxyType(descriptor_hashes),
        plan_sha256=canonical_sha256(payload),
        descriptors=MappingProxyType(descriptors),
    )


@dataclass(frozen=True, slots=True)
class BuiltP005Context:
    owner_context: BuiltOwnerContext
    raw_max_plan: OwnerDescriptorPlan
    normalized_max_plan: NormalizedMaxDescriptorPlan
    public_profile: dict[str, object]


@dataclass(frozen=True, slots=True)
class ARP005Profile:
    raw_diagnostics: dict[str, object]
    normalized_max_profile: dict[str, object]
    holdout_gate_decision_profile: dict[str, object]
    holdout_manifest: dict[str, object]
    design_screen_summary: dict[str, object]
    probe_contract: dict[str, object]


def _build_p005_context(record: ARContextRecord) -> BuiltP005Context:
    owner_context = _build_owner_context(record)
    raw_plan = build_owner_descriptor_plan(
        owner_context.hierarchy,
        SUBTREE_SPARSE_MAX_POOL,
    )
    normalized_plan = build_normalized_max_descriptor_plan(
        owner_context.hierarchy,
        raw_plan,
    )
    return BuiltP005Context(
        owner_context=owner_context,
        raw_max_plan=raw_plan,
        normalized_max_plan=normalized_plan,
        public_profile={
            **owner_context.public_profile,
            "descriptor_profiles": [
                raw_plan.public_profile(),
                normalized_plan.public_profile(),
            ],
        },
    )


def validate_p005_design_screen(
    payload: Mapping[str, object],
) -> dict[str, object]:
    if (
        payload.get("schema_id")
        != "seamem_ar_p005_hybrid_design_screen_v1"
        or payload.get("status")
        != "exploratory_outcome_aware_development_screen_only"
    ):
        raise ValueError("P005 design screen identity changed")
    input_row = payload.get("input")
    boundary = payload.get("interpretation_boundary")
    references = payload.get("reference_reproduction")
    strategies = payload.get("strategies")
    external = payload.get("external_execution")
    if not all(
        isinstance(row, Mapping)
        for row in (input_row, boundary, references, external)
    ) or not isinstance(strategies, list):
        raise ValueError("P005 design screen schema is incomplete")
    if (
        input_row.get("p001_microset_membership_sha256")
        != P001_MICROSET_MEMBERSHIP_SHA256
        or input_row.get("query_count") != 32
        or boundary.get("candidate_preregistered") is not False
        or boundary.get("p005_gate_executed") is not False
        or boundary.get("same_microset_previously_exposed") is not True
        or any(int(external.get(key, -1)) != 0 for key in external)
    ):
        raise ValueError("P005 design screen boundary changed")
    by_strategy = {
        str(row.get("strategy")): row
        for row in strategies
        if isinstance(row, Mapping)
    }
    for strategy, expected in DEV_PARITY_EXPECTATIONS.items():
        row = by_strategy.get(DESIGN_SCREEN_STRATEGY_IDS[strategy])
        if row is None or row.get("observations") != expected:
            raise ValueError(f"P005 design-screen strategy changed: {strategy}")
    if any(
        references.get(strategy, {}).get("exactly_reproduced") is not True
        for strategy in ("mean_control", "raw_max_reference")
    ):
        raise ValueError("P005 design screen no longer reproduces P004")
    reject_forbidden_keys(
        payload,
        P005_FORBIDDEN_ARTIFACT_FIELDS,
        context="AR-P005 design screen",
    )
    return {
        "artifact_sha256": P005_DESIGN_SCREEN_SHA256,
        "screen_code_sha256": P005_DESIGN_SCREEN_CODE_SHA256,
        "status": payload["status"],
        "p001_microset_membership_sha256": (
            P001_MICROSET_MEMBERSHIP_SHA256
        ),
        "reference_reproduction": references,
        "selected_candidate": L2_NORMALIZED_SUBTREE_SPARSE_MAX,
        "selected_candidate_observations": by_strategy[
            DESIGN_SCREEN_STRATEGY_IDS[L2_NORMALIZED_SUBTREE_SPARSE_MAX]
        ]["observations"],
        "candidate_preregistered_by_screen": False,
        "p005_holdout_gate_executed_by_screen": False,
        "claim_boundary": (
            "The exposed design screen selected a mechanism class only; it "
            "cannot retain the candidate or adjudicate P005."
        ),
    }


def _strategy_observations(summary: Mapping[str, object]) -> dict[str, object]:
    qa1 = _task_summary(summary, "QA1")["raw_range_geometry"]
    longmem = _task_summary(summary, "LongMemEval")["raw_range_geometry"]
    pressure = summary["overall_summary"]["pressure_components"][
        "local_leaf_exposure_ratio"
    ]
    return {
        "longmem_queries_with_any_range": longmem[
            "queries_with_any_raw_range_routed"
        ],
        "longmem_routed_range_count": longmem["routed_closed_range_count"],
        "qa1_queries_with_any_range": qa1["queries_with_any_raw_range_routed"],
        "qa1_routed_range_count": qa1["routed_closed_range_count"],
        "overall_local_leaf_exposure_ratio_median": pressure["median"],
        "overall_local_leaf_exposure_ratio_max": pressure["max"],
    }


def _validate_dev_parity(
    summaries: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    rows = {}
    for strategy, expected in DEV_PARITY_EXPECTATIONS.items():
        observed = _strategy_observations(summaries[strategy])
        if observed != expected:
            raise RuntimeError(f"P005 development parity differs: {strategy}")
        rows[strategy] = {
            "expected": expected,
            "observed": observed,
            "exactly_reproduced": True,
        }
    return rows


def _evaluate_holdout_gate(
    diagnostic_rows: Sequence[Mapping[str, object]],
    summaries: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    control = MEAN_CENTROID_CONTROL
    candidate = L2_NORMALIZED_SUBTREE_SPARSE_MAX
    longmem_rows = []
    qa1_rows = []
    for row in diagnostic_rows:
        arms = row["arms"]
        control_range = arms[control]["raw_range_route"]
        candidate_range = arms[candidate]["raw_range_route"]
        if control_range["status"] != candidate_range["status"]:
            raise RuntimeError("P005 matched arms disagree on witness status")
        paired = {
            "identity_sha256": row["identity_sha256"],
            "query_index": row["query_index"],
            "control_ranges": int(control_range["routed_closed_range_count"]),
            "candidate_ranges": int(candidate_range["routed_closed_range_count"]),
            "status": control_range["status"],
        }
        if row["task"] == "LongMemEval" and paired["status"] == "raw_exact_proxy":
            longmem_rows.append(paired)
        if row["task"] == "QA1" and paired["status"] == "raw_exact_proxy":
            qa1_rows.append(paired)

    control_zero = [row for row in longmem_rows if row["control_ranges"] == 0]
    rescued = [row for row in control_zero if row["candidate_ranges"] > 0]
    eligibility = {
        "longmem_raw_exact_query_count": len(longmem_rows),
        "longmem_raw_exact_query_count_min": HOLDOUT_LONGMEM_MIN_APPLICABLE,
        "control_zero_longmem_query_count": len(control_zero),
        "control_zero_longmem_query_count_min": HOLDOUT_LONGMEM_MIN_CONTROL_ZERO,
        "qa1_raw_exact_query_count": len(qa1_rows),
        "qa1_raw_exact_query_count_required": HOLDOUT_TASK_QUOTAS["QA1"],
    }
    eligibility_passed = (
        len(longmem_rows) >= HOLDOUT_LONGMEM_MIN_APPLICABLE
        and len(control_zero) >= HOLDOUT_LONGMEM_MIN_CONTROL_ZERO
        and len(qa1_rows) == HOLDOUT_TASK_QUOTAS["QA1"]
    )
    longmem_control_total = sum(row["control_ranges"] for row in longmem_rows)
    longmem_candidate_total = sum(row["candidate_ranges"] for row in longmem_rows)
    qa1_control_total = sum(row["control_ranges"] for row in qa1_rows)
    qa1_candidate_total = sum(row["candidate_ranges"] for row in qa1_rows)
    qa1_control_any = sum(row["control_ranges"] > 0 for row in qa1_rows)
    qa1_candidate_any = sum(row["candidate_ranges"] > 0 for row in qa1_rows)
    pressure = summaries[candidate]["overall_summary"]["pressure_components"][
        "local_leaf_exposure_ratio"
    ]
    rescue_threshold = ceil(len(control_zero) / 2) if control_zero else 1
    gate_results = {
        "longmem_per_query_non_regression": {
            "operator": "all_candidate_ranges>=control_ranges",
            "observed": sum(
                row["candidate_ranges"] >= row["control_ranges"]
                for row in longmem_rows
            ),
            "threshold": len(longmem_rows),
        },
        "longmem_control_zero_rescue": {
            "operator": ">=ceil(control_zero_count/2)",
            "observed": len(rescued),
            "threshold": rescue_threshold,
        },
        "longmem_total_range_strict_improvement": {
            "operator": ">",
            "observed": longmem_candidate_total,
            "threshold": longmem_control_total,
        },
        "qa1_per_query_non_regression": {
            "operator": "all_candidate_ranges>=control_ranges",
            "observed": sum(
                row["candidate_ranges"] >= row["control_ranges"]
                for row in qa1_rows
            ),
            "threshold": len(qa1_rows),
        },
        "qa1_any_query_non_regression": {
            "operator": ">=control",
            "observed": qa1_candidate_any,
            "threshold": qa1_control_any,
        },
        "qa1_total_range_non_regression": {
            "operator": ">=control",
            "observed": qa1_candidate_total,
            "threshold": qa1_control_total,
        },
        "pressure_median": {
            "operator": "<=",
            "observed": pressure["median"],
            "threshold": HOLDOUT_PRESSURE_MEDIAN_MAX,
        },
        "pressure_max": {
            "operator": "<=",
            "observed": pressure["max"],
            "threshold": HOLDOUT_PRESSURE_MAX_MAX,
        },
    }
    for row in gate_results.values():
        if row["operator"] == ">":
            row["passed"] = row["observed"] > row["threshold"]
        elif row["operator"] in {">=control", ">=ceil(control_zero_count/2)"}:
            row["passed"] = row["observed"] >= row["threshold"]
        elif row["operator"] == "<=":
            row["passed"] = row["observed"] <= row["threshold"]
        else:
            row["passed"] = row["observed"] == row["threshold"]
    all_gates = all(bool(row["passed"]) for row in gate_results.values())
    passed = eligibility_passed and all_gates
    if not eligibility_passed:
        decision = "inconclusive_holdout_eligibility"
    elif passed:
        decision = "passed_p005_holdout_gate"
    else:
        decision = "failed_p005_holdout_gate"
    return {
        "eligibility": eligibility,
        "eligibility_passed": eligibility_passed,
        "gate_results": gate_results,
        "all_approved_gates_passed": passed,
        "candidate_decision": decision,
        "observations": {
            "longmem_control_total_ranges": longmem_control_total,
            "longmem_candidate_total_ranges": longmem_candidate_total,
            "longmem_control_zero_query_count": len(control_zero),
            "longmem_rescued_control_zero_query_count": len(rescued),
            "qa1_control_any_query_count": qa1_control_any,
            "qa1_candidate_any_query_count": qa1_candidate_any,
            "qa1_control_total_ranges": qa1_control_total,
            "qa1_candidate_total_ranges": qa1_candidate_total,
            "overall_local_leaf_exposure_ratio_median": pressure["median"],
            "overall_local_leaf_exposure_ratio_max": pressure["max"],
        },
        "qa2_used_for_decision": False,
        "eventqa_used_for_decision": False,
        "no_resampling_if_inconclusive": True,
    }


def _p005_contract() -> dict[str, object]:
    return {
        "schema_id": "seamem_ar_p005_normalized_max_contract_v1",
        "profile_id": P005_ID,
        "lineage": "SeaMem",
        "research_track": "SeaMem",
        "expert_id": "ar-expert-001",
        "authorization": {
            "status": "explicitly_approved",
            "approved_scope": "p005_l2_normalized_max_disjoint_holdout",
            "approved_on": "2026-08-29",
        },
        "p004_binding": {
            "implementation_commit": P004_IMPLEMENTATION_COMMIT,
            "evidence_commit": P004_EVIDENCE_COMMIT,
            "final_curated_commit": P004_FINAL_CURATED_COMMIT,
            "curated_evidence_receipt_sha256": (
                P004_CURATED_EVIDENCE_RECEIPT_SHA256
            ),
        },
        "design_screen_binding": {
            "artifact_sha256": P005_DESIGN_SCREEN_SHA256,
            "screen_code_sha256": P005_DESIGN_SCREEN_CODE_SHA256,
            "status": "exploratory_outcome_aware_development_screen_only",
            "p001_used_for_candidate_selection_only": True,
            "p001_used_for_p005_gate": False,
        },
        "matched_arms": {
            MEAN_CENTROID_CONTROL: {
                "role": "control",
                "definition": "existing L2-normalized subtree mean centroid",
            },
            SUBTREE_SPARSE_MAX_POOL: {
                "role": "diagnostic_reference",
                "definition": "P004 unnormalized subtree sparse max envelope",
                "used_for_gate": False,
            },
            L2_NORMALIZED_SUBTREE_SPARSE_MAX: {
                "role": "sole_candidate",
                "definition": (
                    "coordinate-wise subtree sparse max envelope followed by "
                    "one whole-descriptor L2 normalization"
                ),
                "mixture_weight_used": False,
                "task_branch_used": False,
            },
        },
        "frozen_surfaces": {
            "dataset_revision": DATASET_REVISION,
            "p001_microset_membership_sha256": (
                P001_MICROSET_MEMBERSHIP_SHA256
            ),
            "development_query_count": 32,
            "holdout_query_count": 32,
            "leaf_config": asdict(P003_LEAF_CONFIG),
            "owner_config": asdict(P003_OWNER_CONFIG),
            "exclusive_hierarchy_membership": True,
            "parent_residual_membership": True,
            "route_child_width": P003_ROUTE_CHILD_WIDTH,
            "route_visit_budget": P003_OWNER_CONFIG.query_owner_visit_budget,
            "pressure_interface": "P003_stagewise_vector",
            "witness_interface": "P003_offline_range_geometry",
        },
        "holdout_selection": {
            "outcome_blind": True,
            "disjoint_from_p001": True,
            "selection_rule": "next P001-salted rank slice within every stratum",
            "new_salt": False,
            "task_quotas": dict(HOLDOUT_TASK_QUOTAS),
            "longmemeval_question_type_quotas": dict(
                sorted(HOLDOUT_LONGMEM_QUOTAS.items())
            ),
            "eventqa_context_quotas": list(HOLDOUT_EVENT_CONTEXT_QUOTAS),
            "resampling_after_outcome": False,
        },
        "eligibility": {
            "longmem_raw_exact_query_count_min": (
                HOLDOUT_LONGMEM_MIN_APPLICABLE
            ),
            "control_zero_longmem_query_count_min": (
                HOLDOUT_LONGMEM_MIN_CONTROL_ZERO
            ),
            "qa1_raw_exact_query_count_required": 8,
            "failure_semantics": "inconclusive_without_resampling",
        },
        "approved_gates": {
            "longmem_per_query_range_non_regression": True,
            "longmem_rescue_at_least_half_control_zero_queries": True,
            "longmem_total_range_strict_improvement": True,
            "qa1_per_query_range_non_regression": True,
            "qa1_any_query_non_regression": True,
            "qa1_total_range_non_regression": True,
            "overall_local_leaf_exposure_ratio_median_max": (
                HOLDOUT_PRESSURE_MEDIAN_MAX
            ),
            "overall_local_leaf_exposure_ratio_max_max": (
                HOLDOUT_PRESSURE_MAX_MAX
            ),
        },
        "construction_boundary": {
            "all_context_plans_built_before_first_query_route": True,
            "query_text_admitted": False,
            "task_label_admitted": False,
            "witness_admitted": False,
            "timestamp_used_as_partition_axis": False,
        },
        "routing_boundary": {
            "query_text_used_for_routing": True,
            "task_specific_branch": False,
            "query_time_leaf_enumeration_for_descriptor_score": False,
            "family_membership_admitted": False,
            "threshold_or_budget_change_after_outcome": False,
        },
        "external_execution": {
            "provider_calls": 0,
            "network_calls": 0,
            "reader_calls": 0,
            "judge_calls": 0,
        },
        "claim_boundary": (
            "AR-P005 can retain or reject one normalized-max Owner descriptor "
            "on a disjoint component holdout. It cannot establish Family "
            "closure, retrieval recall, answer accuracy, benchmark improvement, "
            "retain, promotion, MainResult, or formal-version status."
        ),
    }


def _execute_partition(
    *,
    partition: str,
    selected: Sequence[tuple[ARQueryRecord, Mapping[str, object]]],
    contexts: Mapping[tuple[str, str, int, str], BuiltP005Context],
) -> tuple[list[dict[str, object]], dict[str, dict[str, object]]]:
    rows: list[dict[str, object]] = []
    for query, manifest_row in selected:
        context = contexts[_context_key_from_query(query)]
        hierarchy = context.owner_context.hierarchy
        routes = {
            MEAN_CENTROID_CONTROL: route_sparse_semantic_owners(
                hierarchy,
                query.question,
                max_owner_visits=P003_OWNER_CONFIG.query_owner_visit_budget,
                max_child_routes_per_owner=P003_ROUTE_CHILD_WIDTH,
            ),
            SUBTREE_SPARSE_MAX_POOL: route_owner_descriptor_plan(
                hierarchy,
                context.raw_max_plan,
                query.question,
                max_owner_visits=P003_OWNER_CONFIG.query_owner_visit_budget,
                max_child_routes_per_owner=P003_ROUTE_CHILD_WIDTH,
            ),
            L2_NORMALIZED_SUBTREE_SPARSE_MAX: route_owner_descriptor_plan(
                hierarchy,
                context.normalized_max_plan,  # type: ignore[arg-type]
                query.question,
                max_owner_visits=P003_OWNER_CONFIG.query_owner_visit_budget,
                max_child_routes_per_owner=P003_ROUTE_CHILD_WIDTH,
            ),
        }
        assessment = assess_witness(query, context.owner_context.built.record.context)
        arms = {}
        for strategy, route in routes.items():
            pressure = _pressure_observation(context.owner_context, route)
            range_route = _range_route_observation(
                query=query,
                assessment=assessment,
                units=hierarchy.units,
                route=route,
            )
            if strategy == MEAN_CENTROID_CONTROL:
                plan_sha256 = "p003-native-mean-centroid"
            elif strategy == SUBTREE_SPARSE_MAX_POOL:
                plan_sha256 = context.raw_max_plan.plan_sha256
            else:
                plan_sha256 = context.normalized_max_plan.plan_sha256
            route_row = route.public_row()
            arms[strategy] = {
                "descriptor_plan_identity": plan_sha256,
                "route": route_row,
                "route_signature_sha256": canonical_sha256(route_row),
                "route_stop_reason": route.stop_reason,
                "pressure": pressure.public_row(),
                "raw_range_route": range_route.public_row(),
            }
        rows.append(
            {
                **query.identity.public_manifest_row(),
                "partition": partition,
                "selection_stratum": manifest_row["selection_stratum"],
                "owner_plan_sha256": hierarchy.plan_sha256,
                "witness": assessment.public_row(),
                "arms": arms,
                "all_routes_completed_before_witness_assessment": True,
                "witness_used_for_descriptor_construction": False,
                "witness_used_for_routing": False,
            }
        )
    summaries = {
        strategy: _arm_summaries(rows, strategy) for strategy in P005_STRATEGIES
    }
    return rows, summaries


def build_ar_p005_profile(
    snapshot: ARDatasetSnapshot,
    p001_microset_manifest: Mapping[str, object],
    design_screen: Mapping[str, object],
) -> ARP005Profile:
    p001_rows = validate_p001_microset_manifest(p001_microset_manifest)
    design_screen_summary = validate_p005_design_screen(design_screen)
    holdout_manifest = select_p005_outcome_blind_holdout(
        snapshot,
        p001_microset_manifest,
    )
    holdout_rows = validate_p005_holdout_manifest(
        snapshot,
        p001_microset_manifest,
        holdout_manifest,
    )
    development = _selected_queries(snapshot, p001_rows)
    holdout = _selected_queries(snapshot, holdout_rows)
    if {
        query.identity.identity_sha256 for query, _ in development
    } & {query.identity.identity_sha256 for query, _ in holdout}:
        raise RuntimeError("P005 development and holdout queries overlap")

    selected_context_keys = {
        _context_key_from_query(query)
        for query, _ in (*development, *holdout)
    }
    contexts = {}
    context_profiles = []
    for record in snapshot.contexts():
        key = (
            record.spec.task,
            record.spec.source,
            record.context_index,
            record.context_sha256,
        )
        if key not in selected_context_keys:
            continue
        context = _build_p005_context(record)
        context_key = _context_key_from_built(context.owner_context.built)
        contexts[context_key] = context
        context_profiles.append(context.public_profile)
    if set(contexts) != selected_context_keys:
        raise RuntimeError("P005 context census does not close")
    context_profiles.sort(
        key=lambda row: (str(row["task"]), int(row["context_index"]))
    )

    development_rows, development_summaries = _execute_partition(
        partition="exposed_p001_development",
        selected=development,
        contexts=contexts,
    )
    dev_parity = _validate_dev_parity(development_summaries)
    holdout_diagnostics, holdout_summaries = _execute_partition(
        partition="disjoint_p005_holdout",
        selected=holdout,
        contexts=contexts,
    )
    gate = _evaluate_holdout_gate(holdout_diagnostics, holdout_summaries)
    control_observed = _strategy_observations(
        holdout_summaries[MEAN_CENTROID_CONTROL]
    )
    candidate_observed = _strategy_observations(
        holdout_summaries[L2_NORMALIZED_SUBTREE_SPARSE_MAX]
    )
    holdout_deltas = {
        key: round(float(candidate_observed[key]) - float(control_observed[key]), 6)
        for key in control_observed
    }
    external_execution = {
        "provider_calls": 0,
        "network_calls": 0,
        "reader_calls": 0,
        "judge_calls": 0,
    }
    p001_binding = {
        "implementation_commit": P001_IMPLEMENTATION_COMMIT,
        "microset_artifact_sha256": P001_MICROSET_ARTIFACT_SHA256,
        "microset_membership_sha256": P001_MICROSET_MEMBERSHIP_SHA256,
    }
    p004_binding = {
        "implementation_commit": P004_IMPLEMENTATION_COMMIT,
        "evidence_commit": P004_EVIDENCE_COMMIT,
        "final_curated_commit": P004_FINAL_CURATED_COMMIT,
        "curated_evidence_receipt_sha256": (
            P004_CURATED_EVIDENCE_RECEIPT_SHA256
        ),
    }
    construction_binding = {
        "selected_context_count": len(context_profiles),
        "all_context_plans_built_before_first_query_route": True,
        "leaf_config": asdict(P003_LEAF_CONFIG),
        "owner_config": asdict(P003_OWNER_CONFIG),
        "route_child_width": P003_ROUTE_CHILD_WIDTH,
        "development_query_count": len(development_rows),
        "holdout_query_count": len(holdout_diagnostics),
    }
    raw_diagnostics = {
        "schema_id": "seamem_ar_p005_raw_diagnostics_v1",
        "profile_id": P005_ID,
        "dataset_name": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "data_file_sha256": snapshot.data_file_sha256,
        "evidence_class": EVIDENCE_CLASS,
        "p001_binding": p001_binding,
        "p004_binding": p004_binding,
        "design_screen_binding": design_screen_summary,
        "construction_binding": construction_binding,
        "context_profiles": context_profiles,
        "development_rows": development_rows,
        "holdout_rows": holdout_diagnostics,
        "external_execution": external_execution,
        "claim_boundary": (
            "Detailed text-free matched route rows support component diagnosis "
            "only; they are not retrieval recall or benchmark accuracy."
        ),
    }
    normalized_max_profile = {
        "schema_id": "seamem_ar_p005_normalized_max_profile_v1",
        "profile_id": P005_ID,
        "dataset_name": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "data_file_sha256": snapshot.data_file_sha256,
        "evidence_class": EVIDENCE_CLASS,
        "p001_binding": p001_binding,
        "p004_binding": p004_binding,
        "design_screen_binding": design_screen_summary,
        "construction_binding": construction_binding,
        "context_profiles": context_profiles,
        "development_parity": dev_parity,
        "development_arm_summaries": [
            development_summaries[strategy] for strategy in P005_STRATEGIES
        ],
        "holdout_arm_summaries": [
            holdout_summaries[strategy] for strategy in P005_STRATEGIES
        ],
        "holdout_candidate_minus_control": holdout_deltas,
        "external_execution": external_execution,
        "interpretation_boundary": {
            "development_surface_used_for_gate": False,
            "holdout_surface_used_for_gate": True,
            "raw_range_routing_is_retrieval_recall": False,
            "family_topology_executed": False,
            "benchmark_score_generated": False,
        },
        "claim_boundary": (
            "This profile compares one normalized-max Owner descriptor against "
            "matched controls on a disjoint component holdout only."
        ),
    }
    holdout_gate_decision_profile = {
        "schema_id": "seamem_ar_p005_holdout_gate_decision_v1",
        "profile_id": P005_ID,
        "control_strategy": MEAN_CENTROID_CONTROL,
        "diagnostic_reference_strategy": SUBTREE_SPARSE_MAX_POOL,
        "candidate_strategy": L2_NORMALIZED_SUBTREE_SPARSE_MAX,
        "development_parity": dev_parity,
        "holdout_membership_sha256": holdout_manifest["membership_sha256"],
        "holdout_gate_decision": gate,
        "holdout_candidate_minus_control": holdout_deltas,
        "component_decision_boundary": {
            "eligible_all_gates_pass_retains_candidate_descriptor": True,
            "gate_failure_rejects_candidate_descriptor": True,
            "eligibility_failure_is_inconclusive": True,
            "inconclusive_result_allows_resampling": False,
            "gate_result_authorizes_family": False,
            "gate_result_freezes_full_d010": False,
        },
        "external_execution": external_execution,
        "claim_boundary": (
            "The holdout gate may retain or reject one Owner descriptor only."
        ),
    }
    probe_contract = _p005_contract()
    for name, payload in (
        ("raw diagnostics", raw_diagnostics),
        ("normalized max profile", normalized_max_profile),
        ("holdout gate", holdout_gate_decision_profile),
        ("holdout manifest", holdout_manifest),
        ("design screen summary", design_screen_summary),
        ("probe contract", probe_contract),
    ):
        reject_forbidden_keys(
            payload,
            P005_FORBIDDEN_ARTIFACT_FIELDS,
            context=f"AR-P005 {name}",
        )
    return ARP005Profile(
        raw_diagnostics=raw_diagnostics,
        normalized_max_profile=normalized_max_profile,
        holdout_gate_decision_profile=holdout_gate_decision_profile,
        holdout_manifest=holdout_manifest,
        design_screen_summary=design_screen_summary,
        probe_contract=probe_contract,
    )
