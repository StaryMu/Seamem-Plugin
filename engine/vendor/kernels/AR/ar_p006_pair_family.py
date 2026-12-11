"""AR-P006 bounded pair-Family four-arm development screen.

P006 freezes the P005 normalized-max Owner route.  Query-blind construction
links two leaves only when they are cross-Owner, mutually present in each
other's top-two cosine neighbors, and clear a fixed similarity floor.  Every
retained edge is one two-member Family; connected components and recursive
Family traversal are deliberately forbidden.

At query time the Owner route runs first.  Only the resulting local leaves are
ranked for four positive-signal seeds.  A seed may activate at most one exact
counterpart through its incident Family edges.  All raw text remains under the
source address and is materialized only after Family expansion under one
matched active-read budget.  Reference answers and evaluator witnesses are
assessed after all four arms have completed and never enter construction or
routing.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from math import ceil
from statistics import median
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

import numpy as np
import sklearn
from sklearn.neighbors import NearestNeighbors
import tiktoken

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
from .ar_p001_profile import _oracle_units
from .ar_p002_claim_bridge import (
    ActiveReadBudget,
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
    _context_key_from_built,
    _context_key_from_query,
    _covering_leaf_ids,
)
from .ar_p003_semantic_owner import (
    SemanticLeafUnit,
    SemanticOwnerHierarchy,
)
from .ar_p004_descriptor_ablation import route_owner_descriptor_plan
from .ar_p005_normalized_max import (
    L2_NORMALIZED_SUBTREE_SPARSE_MAX,
    P005_FORBIDDEN_ARTIFACT_FIELDS,
    BuiltP005Context,
    _build_p005_context,
    validate_p005_holdout_manifest,
)
from .contracts import sha256_text


P006_ID = "AR-P006"
EVIDENCE_CLASS = (
    "exposed_64_pair_family_four_arm_zero_provider_development_screen_non_causal"
)

P005_IMPLEMENTATION_COMMIT = "2db4d69676552f1dd978a977efc72b6337c4f59e"
P005_EVIDENCE_COMMIT = "31943f1a018681f9b64104ae39b7b9a9fa384de4"
P005_FINAL_CURATED_COMMIT = "8512a70149e2b3997fe7fcb9b78620900180d3ff"
P005_CURATED_EVIDENCE_RECEIPT_SHA256 = (
    "0be1a1dce471069807d50d67f853558805ab3b27b1e65eba4a0eaba42f002d2d"
)
P005_HOLDOUT_ARTIFACT_SHA256 = (
    "03a2ce0b077c63db6b3c6cbcbfe33be67113bce638a2a8640bb41840c139b0ad"
)

FLAT = "flat"
OWNER_ONLY = "owner_only"
FLAT_PLUS_FAMILY = "flat_plus_family"
OWNER_PLUS_FAMILY = "owner_plus_family"
P006_ARMS = (FLAT, OWNER_ONLY, FLAT_PLUS_FAMILY, OWNER_PLUS_FAMILY)
FAMILY_ARMS = frozenset({FLAT_PLUS_FAMILY, OWNER_PLUS_FAMILY})
OWNER_ARMS = frozenset({OWNER_ONLY, OWNER_PLUS_FAMILY})

P006_FORBIDDEN_ARTIFACT_FIELDS = frozenset(
    {
        *P005_FORBIDDEN_ARTIFACT_FIELDS,
        "family_member_text",
        "raw_read_text",
        "oracle_units",
        "previous_event",
        "haystack_sessions",
        "witness_ranges",
    }
)

_ENCODING_NAME = "o200k_base"
_ENCODING = tiktoken.get_encoding(_ENCODING_NAME)


def _exact_integer(value: object, *, field_name: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field_name} must be an exact integer >= {minimum}")
    return value


def _distribution(values: Iterable[int | float]) -> dict[str, int | float]:
    rows = sorted(values)
    if not rows:
        return {"count": 0, "min": 0, "median": 0, "p95_nearest_rank": 0, "max": 0}
    return {
        "count": len(rows),
        "min": rows[0],
        "median": median(rows),
        "p95_nearest_rank": rows[ceil(0.95 * len(rows)) - 1],
        "max": rows[-1],
    }


@dataclass(frozen=True, slots=True)
class PairFamilyConfig:
    cross_owner_neighbor_limit: int = 2
    minimum_cosine_similarity: float = 0.10
    seed_limit: int = 4
    max_materialized_counterparts_per_seed: int = 1
    exact_read_limit: int = 12
    max_raw_bytes_read: int = 196_608
    max_evidence_tokens_read: int = 196_608

    def __post_init__(self) -> None:
        for field_name in (
            "cross_owner_neighbor_limit",
            "seed_limit",
            "max_materialized_counterparts_per_seed",
            "exact_read_limit",
            "max_raw_bytes_read",
            "max_evidence_tokens_read",
        ):
            _exact_integer(getattr(self, field_name), field_name=field_name, minimum=1)
        if type(self.minimum_cosine_similarity) is not float or not (
            0.0 < self.minimum_cosine_similarity <= 1.0
        ):
            raise ValueError("minimum_cosine_similarity must be in (0, 1]")
        if self.max_materialized_counterparts_per_seed != 1:
            raise ValueError("P006 permits exactly one counterpart per seed")
        if self.seed_limit + self.seed_limit > self.exact_read_limit:
            raise ValueError("P006 read cap must admit seeds and one counterpart each")

    def public_row(self) -> dict[str, object]:
        return {
            **asdict(self),
            "family_member_count": 2,
            "mutual_neighbor_required": True,
            "cross_owner_required": True,
            "connected_components_forbidden": True,
            "recursive_family_traversal_forbidden": True,
            "tokenizer": _ENCODING_NAME,
        }


P006_CONFIG = PairFamilyConfig()
P006_ACTIVE_READ_BUDGET = ActiveReadBudget(
    budget_id="ar-p006-matched-active-read-v1",
    max_exact_spans_materialized=P006_CONFIG.exact_read_limit,
    max_raw_bytes_read=P006_CONFIG.max_raw_bytes_read,
    max_evidence_tokens_read=P006_CONFIG.max_evidence_tokens_read,
)


@dataclass(frozen=True, slots=True)
class PairFamily:
    family_id: str
    member_unit_ids: tuple[str, str]
    member_owner_ids: tuple[str, str]
    cosine_similarity: float
    relation_type: str = "mutual_cross_owner_sparse_cosine"
    version: int = 1

    def __post_init__(self) -> None:
        require_identifier(self.family_id, field="family_id")
        if tuple(sorted(self.member_unit_ids)) != self.member_unit_ids:
            raise ValueError("pair Family members must be sorted")
        if len(set(self.member_unit_ids)) != 2:
            raise ValueError("pair Family must contain exactly two leaves")
        if len(set(self.member_owner_ids)) != 2:
            raise ValueError("pair Family must cross exactly two Owners")
        if not (0.0 < self.cosine_similarity <= 1.0):
            raise ValueError("pair Family cosine is invalid")
        if self.version != 1:
            raise ValueError("P006 static pair Families require version one")

    def counterpart(self, unit_id: str) -> str:
        if unit_id == self.member_unit_ids[0]:
            return self.member_unit_ids[1]
        if unit_id == self.member_unit_ids[1]:
            return self.member_unit_ids[0]
        raise ValueError("unit is not a member of this Family")

    def public_row(self) -> dict[str, object]:
        return {
            "family_id": self.family_id,
            "member_unit_ids": list(self.member_unit_ids),
            "member_owner_ids": list(self.member_owner_ids),
            "cosine_similarity": self.cosine_similarity,
            "relation_type": self.relation_type,
            "version": self.version,
            "raw_payload_copied": False,
        }


@dataclass(frozen=True, slots=True)
class PairFamilyPlan:
    hierarchy_plan_sha256: str
    config: PairFamilyConfig
    backend_id: str
    backend_version: str
    neighbor_search_width: int
    descriptor_candidate_exposure_events: int
    families: Mapping[str, PairFamily]
    family_ids_by_unit: Mapping[str, tuple[str, ...]]
    owner_id_by_unit: Mapping[str, str]
    plan_sha256: str

    def __post_init__(self) -> None:
        require_sha256(self.hierarchy_plan_sha256, field="hierarchy_plan_sha256")
        require_sha256(self.plan_sha256, field="family_plan_sha256")
        require_identifier(self.backend_id, field="family_backend_id")
        if not self.backend_version:
            raise ValueError("family backend version is missing")
        _exact_integer(
            self.neighbor_search_width,
            field_name="neighbor_search_width",
            minimum=2,
        )
        _exact_integer(
            self.descriptor_candidate_exposure_events,
            field_name="descriptor_candidate_exposure_events",
            minimum=1,
        )
        expected_incidence: dict[str, list[str]] = {
            unit_id: [] for unit_id in self.owner_id_by_unit
        }
        for family_id, family in self.families.items():
            if family_id != family.family_id:
                raise ValueError("Family mapping key differs from Family identity")
            for unit_id, owner_id in zip(
                family.member_unit_ids,
                family.member_owner_ids,
                strict=True,
            ):
                if self.owner_id_by_unit.get(unit_id) != owner_id:
                    raise ValueError("Family member Owner binding differs")
                expected_incidence[unit_id].append(family_id)
        frozen_incidence = {
            unit_id: tuple(sorted(family_ids))
            for unit_id, family_ids in expected_incidence.items()
        }
        if dict(self.family_ids_by_unit) != frozen_incidence:
            raise ValueError("Family incidence index does not close")
        if max((len(rows) for rows in frozen_incidence.values()), default=0) > (
            self.config.cross_owner_neighbor_limit
        ):
            raise ValueError("mutual top-k incidence exceeded its hard degree cap")
        expected = canonical_sha256(
            {
                "hierarchy_plan_sha256": self.hierarchy_plan_sha256,
                "configuration": self.config.public_row(),
                "backend_id": self.backend_id,
                "backend_version": self.backend_version,
                "neighbor_search_width": self.neighbor_search_width,
                "families": [
                    self.families[key].public_row() for key in sorted(self.families)
                ],
            }
        )
        if expected != self.plan_sha256:
            raise ValueError("pair Family plan hash differs")

    def public_profile(self) -> dict[str, object]:
        incidences = [len(rows) for rows in self.family_ids_by_unit.values()]
        covered = sum(value > 0 for value in incidences)
        return {
            "hierarchy_plan_sha256": self.hierarchy_plan_sha256,
            "family_plan_sha256": self.plan_sha256,
            "backend_id": self.backend_id,
            "backend_version": self.backend_version,
            "configuration": self.config.public_row(),
            "leaf_count": len(self.owner_id_by_unit),
            "family_count": len(self.families),
            "covered_leaf_count": covered,
            "covered_leaf_ratio": round(
                covered / len(self.owner_id_by_unit), 6
            ),
            "family_size": _distribution(
                len(family.member_unit_ids) for family in self.families.values()
            ),
            "incidence_per_leaf": _distribution(incidences),
            "cross_owner_family_count": sum(
                len(set(family.member_owner_ids)) == 2
                for family in self.families.values()
            ),
            "neighbor_search_width": self.neighbor_search_width,
            "descriptor_candidate_exposure_events": (
                self.descriptor_candidate_exposure_events
            ),
            "query_blind_construction": True,
            "raw_payload_copied": False,
            "connected_components_materialized": False,
        }


def owner_id_by_unit(hierarchy: SemanticOwnerHierarchy) -> dict[str, str]:
    assignments: dict[str, str] = {}
    for owner_id, node in hierarchy.nodes.items():
        for unit_id in node.direct_unit_ids:
            if unit_id in assignments:
                raise ValueError("one leaf is assigned to multiple Owners")
            assignments[unit_id] = owner_id
    expected = {unit.unit_id for unit in hierarchy.units}
    if set(assignments) != expected:
        raise ValueError("exclusive Owner assignment does not cover every leaf")
    return assignments


def build_pair_family_plan(
    hierarchy: SemanticOwnerHierarchy,
    config: PairFamilyConfig = P006_CONFIG,
) -> PairFamilyPlan:
    """Compile deterministic overlapping pair Families without query inputs."""

    assignments = owner_id_by_unit(hierarchy)
    unit_ids = tuple(unit.unit_id for unit in hierarchy.units)
    if len(set(assignments.values())) < 2:
        raise ValueError("pair Family construction requires at least two Owners")
    index_by_unit = {unit_id: index for index, unit_id in enumerate(unit_ids)}
    owner_counts = Counter(assignments.values())
    search_width = min(
        len(unit_ids),
        max(owner_counts.values()) + config.cross_owner_neighbor_limit,
    )
    if search_width < 2:
        raise ValueError("pair Family neighbor search has insufficient width")
    model = NearestNeighbors(
        n_neighbors=search_width,
        algorithm="brute",
        metric="cosine",
        n_jobs=1,
    )
    distances, indices = model.fit(hierarchy.unit_matrix).kneighbors(
        hierarchy.unit_matrix,
        return_distance=True,
    )
    top_cross_owner: list[tuple[tuple[int, float], ...]] = []
    for source_index, (neighbor_indices, neighbor_distances) in enumerate(
        zip(indices, distances, strict=True)
    ):
        candidates: list[tuple[int, float]] = []
        source_id = unit_ids[source_index]
        source_owner = assignments[source_id]
        for target_index, distance in zip(
            neighbor_indices,
            neighbor_distances,
            strict=True,
        ):
            target_index = int(target_index)
            target_id = unit_ids[target_index]
            if target_index == source_index or assignments[target_id] == source_owner:
                continue
            similarity = float(np.clip(1.0 - float(distance), 0.0, 1.0))
            if similarity + 1e-12 < config.minimum_cosine_similarity:
                continue
            candidates.append((target_index, similarity))
        candidates.sort(key=lambda row: (-row[1], unit_ids[row[0]]))
        top_cross_owner.append(
            tuple(candidates[: config.cross_owner_neighbor_limit])
        )

    directed = [
        {target: similarity for target, similarity in rows}
        for rows in top_cross_owner
    ]
    families: dict[str, PairFamily] = {}
    incidence: dict[str, list[str]] = {unit_id: [] for unit_id in unit_ids}
    for left_index, neighbors in enumerate(directed):
        for right_index, left_similarity in neighbors.items():
            if left_index >= right_index or left_index not in directed[right_index]:
                continue
            right_similarity = directed[right_index][left_index]
            similarity = round((left_similarity + right_similarity) / 2.0, 12)
            member_ids = tuple(sorted((unit_ids[left_index], unit_ids[right_index])))
            member_owners = tuple(assignments[unit_id] for unit_id in member_ids)
            family_seed = {
                "hierarchy_plan_sha256": hierarchy.plan_sha256,
                "member_unit_ids": member_ids,
                "member_owner_ids": member_owners,
                "cosine_similarity": similarity,
                "relation_type": "mutual_cross_owner_sparse_cosine",
                "configuration": config.public_row(),
            }
            family_id = "pair-family-" + canonical_sha256(family_seed)[:24]
            family = PairFamily(
                family_id=family_id,
                member_unit_ids=member_ids,  # type: ignore[arg-type]
                member_owner_ids=member_owners,  # type: ignore[arg-type]
                cosine_similarity=similarity,
            )
            families[family_id] = family
            for unit_id in member_ids:
                incidence[unit_id].append(family_id)

    frozen_families = MappingProxyType(dict(sorted(families.items())))
    frozen_incidence = MappingProxyType(
        {
            unit_id: tuple(sorted(family_ids))
            for unit_id, family_ids in sorted(incidence.items())
        }
    )
    frozen_assignments = MappingProxyType(dict(sorted(assignments.items())))
    backend_id = "sklearn_nearest_neighbors_brute_cosine"
    payload = {
        "hierarchy_plan_sha256": hierarchy.plan_sha256,
        "configuration": config.public_row(),
        "backend_id": backend_id,
        "backend_version": sklearn.__version__,
        "neighbor_search_width": search_width,
        "families": [
            frozen_families[key].public_row() for key in sorted(frozen_families)
        ],
    }
    return PairFamilyPlan(
        hierarchy_plan_sha256=hierarchy.plan_sha256,
        config=config,
        backend_id=backend_id,
        backend_version=sklearn.__version__,
        neighbor_search_width=search_width,
        # The brute backend computes every query-leaf/training-leaf distance;
        # returned top-k width is not the number of construction comparisons.
        descriptor_candidate_exposure_events=len(unit_ids) * len(unit_ids),
        families=frozen_families,
        family_ids_by_unit=frozen_incidence,
        owner_id_by_unit=frozen_assignments,
        plan_sha256=canonical_sha256(payload),
    )


def _rank_candidate_units(
    hierarchy: SemanticOwnerHierarchy,
    question: str,
    candidate_unit_ids: Sequence[str],
) -> tuple[tuple[str, float], ...]:
    if not question.strip() or not candidate_unit_ids:
        raise ValueError("candidate ranking requires a question and candidates")
    unit_index = {unit.unit_id: index for index, unit in enumerate(hierarchy.units)}
    if len(set(candidate_unit_ids)) != len(candidate_unit_ids):
        raise ValueError("candidate ranking received duplicate leaves")
    try:
        indices = [unit_index[unit_id] for unit_id in candidate_unit_ids]
    except KeyError as exc:
        raise ValueError("candidate ranking received an unknown leaf") from exc
    query_vector = hierarchy.vectorizer.transform((question,)).tocsr()
    scores = (
        hierarchy.unit_matrix[indices] @ query_vector.T
    ).toarray().ravel()
    rows = [
        (unit_id, round(float(score), 12))
        for unit_id, score in zip(candidate_unit_ids, scores, strict=True)
    ]
    rows.sort(key=lambda row: (-row[1], row[0]))
    return tuple(rows)


def _exact_read_receipt(
    *,
    hierarchy: SemanticOwnerHierarchy,
    raw_source: str,
    ordered_unit_ids: Sequence[str],
    budget: ActiveReadBudget,
) -> dict[str, object]:
    by_id = {unit.unit_id: unit for unit in hierarchy.units}
    ordered_unique = tuple(dict.fromkeys(ordered_unit_ids))
    unknown = [unit_id for unit_id in ordered_unique if unit_id not in by_id]
    if unknown:
        raise ValueError("addressed read requested an unknown leaf")
    admitted: list[str] = []
    admitted_hashes: list[str] = []
    raw_bytes = 0
    evidence_tokens = 0
    budget_rejected = 0
    budget_stop_reason = "ordered_candidates_exhausted"
    for position, unit_id in enumerate(ordered_unique):
        remaining_count = len(ordered_unique) - position
        if len(admitted) >= budget.max_exact_spans_materialized:
            budget_rejected += remaining_count
            budget_stop_reason = "exact_span_cap_reached_before_materialization"
            break
        unit = by_id[unit_id]
        # One Python character occupies at most four UTF-8 bytes, and a
        # tiktoken encoding cannot emit more tokens than input bytes.  This
        # conservative address-only preflight lets the read stop before
        # slicing raw text when either remaining downstream cap is unsafe.
        prospective_upper_bound = unit.chars * 4
        if (
            raw_bytes + prospective_upper_bound > budget.max_raw_bytes_read
            or evidence_tokens + prospective_upper_bound
            > budget.max_evidence_tokens_read
        ):
            budget_rejected += remaining_count
            budget_stop_reason = (
                "byte_or_token_cap_preflight_stopped_before_materialization"
            )
            break
        if unit.char_end > len(raw_source):
            return {
                "complete": False,
                "reason": "address_outside_source_fail_closed",
                "materialized_unit_ids": [],
                "exact_spans_materialized": 0,
                "raw_bytes_read": 0,
                "evidence_tokens_read": 0,
                "budget_rejected_unit_count": 0,
                "receipt_sha256": canonical_sha256(
                    {"reason": "address_outside_source_fail_closed", "unit_id": unit_id}
                ),
            }
        text = raw_source[unit.char_start : unit.char_end]
        observed_hash = sha256_text(text)
        if observed_hash != unit.text_sha256:
            return {
                "complete": False,
                "reason": "source_hash_mismatch_fail_closed",
                "materialized_unit_ids": [],
                "exact_spans_materialized": 0,
                "raw_bytes_read": 0,
                "evidence_tokens_read": 0,
                "budget_rejected_unit_count": 0,
                "receipt_sha256": canonical_sha256(
                    {"reason": "source_hash_mismatch_fail_closed", "unit_id": unit_id}
                ),
            }
        unit_bytes = len(text.encode("utf-8"))
        unit_tokens = len(_ENCODING.encode(text, disallowed_special=()))
        if raw_bytes + unit_bytes > budget.max_raw_bytes_read:
            raise RuntimeError("P006 raw-byte preflight invariant failed")
        if evidence_tokens + unit_tokens > budget.max_evidence_tokens_read:
            raise RuntimeError("P006 token preflight invariant failed")
        admitted.append(unit_id)
        admitted_hashes.append(observed_hash)
        raw_bytes += unit_bytes
        evidence_tokens += unit_tokens
    payload = {
        "complete": True,
        "reason": "complete",
        "materialized_unit_ids": admitted,
        "materialized_text_sha256s": admitted_hashes,
        "exact_spans_materialized": len(admitted),
        "raw_bytes_read": raw_bytes,
        "evidence_tokens_read": evidence_tokens,
        "budget_rejected_unit_count": budget_rejected,
        "budget_stop_reason": budget_stop_reason,
        "ordered_unique_unit_count": len(ordered_unique),
        "raw_materialization_stopped_at_budget": budget_rejected > 0,
        "address_only_budget_preflight": "four_utf8_bytes_and_tokens_per_character",
        "budget": asdict(budget),
    }
    return {
        key: value
        for key, value in {
            **payload,
            "receipt_sha256": canonical_sha256(payload),
        }.items()
        if key != "materialized_text_sha256s"
    }


def execute_retrieval_arm(
    *,
    arm_id: str,
    hierarchy: SemanticOwnerHierarchy,
    family_plan: PairFamilyPlan,
    question: str,
    raw_source: str,
    base_candidate_unit_ids: Sequence[str],
    owner_descriptor_exposure_events: int,
    owner_visit_count: int,
    config: PairFamilyConfig = P006_CONFIG,
    budget: ActiveReadBudget = P006_ACTIVE_READ_BUDGET,
) -> dict[str, object]:
    """Run one retrieval arm without accepting task or evaluator fields."""

    if arm_id not in P006_ARMS:
        raise ValueError("unknown P006 arm")
    if family_plan.hierarchy_plan_sha256 != hierarchy.plan_sha256:
        raise ValueError("Family plan binds another Owner hierarchy")
    if family_plan.config != config:
        raise ValueError("Family plan configuration differs from the arm")
    ranked = _rank_candidate_units(hierarchy, question, base_candidate_unit_ids)
    seeds = tuple(
        unit_id
        for unit_id, score in ranked
        if score > 0.0
    )[: config.seed_limit]
    family_enabled = arm_id in FAMILY_ARMS
    examined_family_ids: set[str] = set()
    family_candidate_ids: set[str] = set()
    chosen_family_ids: list[str] = []
    chosen_counterparts: list[str] = []
    if family_enabled:
        for seed_id in seeds:
            incident = family_plan.family_ids_by_unit[seed_id]
            examined_family_ids.update(incident)
            ranked_incident = sorted(
                (family_plan.families[family_id] for family_id in incident),
                key=lambda family: (-family.cosine_similarity, family.family_id),
            )
            for family in ranked_incident:
                counterpart = family.counterpart(seed_id)
                family_candidate_ids.add(counterpart)
                if counterpart in seeds or counterpart in chosen_counterparts:
                    continue
                chosen_family_ids.append(family.family_id)
                chosen_counterparts.append(counterpart)
                break
            for family in ranked_incident:
                family_candidate_ids.add(family.counterpart(seed_id))
    if len(examined_family_ids) > config.seed_limit * config.cross_owner_neighbor_limit:
        raise RuntimeError("Family examination exceeded the seed-degree hard cap")
    if len(chosen_counterparts) > (
        len(seeds) * config.max_materialized_counterparts_per_seed
    ):
        raise RuntimeError("Family materialization exceeded its hard cap")

    ordered_reads = list(seeds)
    ordered_reads.extend(chosen_counterparts)
    already_ordered = set(ordered_reads)
    for unit_id, _ in ranked:
        if unit_id in already_ordered:
            continue
        ordered_reads.append(unit_id)
        already_ordered.add(unit_id)
    receipt = _exact_read_receipt(
        hierarchy=hierarchy,
        raw_source=raw_source,
        ordered_unit_ids=ordered_reads,
        budget=budget,
    )
    if receipt["complete"] is not True:
        raise RuntimeError("P006 addressed exact read failed closed")
    base = set(base_candidate_unit_ids)
    chosen = set(chosen_counterparts)
    promoted = chosen & base
    added = chosen - base
    all_exposed = base | family_candidate_ids
    pressure = {
        "unique_candidate_ids_exposed": len(all_exposed),
        "candidate_exposure_events": (
            owner_descriptor_exposure_events
            + len(base_candidate_unit_ids)
            + len(examined_family_ids)
            + len(family_candidate_ids)
        ),
        "owner_descriptors_scored": owner_descriptor_exposure_events,
        "owner_local_spans_enumerated": len(base_candidate_unit_ids),
        "seed_count": len(seeds),
        "family_ids_examined": len(examined_family_ids),
        "family_candidate_spans": len(family_candidate_ids),
        "family_added_spans": len(added),
        "family_promoted_local_spans": len(promoted),
        "family_counterparts_materialized": len(chosen_counterparts),
        "exact_spans_materialized": receipt["exact_spans_materialized"],
        "raw_bytes_read": receipt["raw_bytes_read"],
        "evidence_tokens_read": receipt["evidence_tokens_read"],
        "collapsed_pressure_score_defined": False,
    }
    return {
        "arm_id": arm_id,
        "owner_topology_active": arm_id in OWNER_ARMS,
        "family_topology_active": family_enabled,
        "base_candidate_unit_count": len(base_candidate_unit_ids),
        "owner_visit_count": owner_visit_count,
        "seed_unit_ids": list(seeds),
        "family_ids_examined": sorted(examined_family_ids),
        "selected_family_ids": chosen_family_ids,
        "family_candidate_unit_ids": sorted(family_candidate_ids),
        "family_materialized_unit_ids": chosen_counterparts,
        "exact_read": receipt,
        "pressure": pressure,
        "family_plan_sha256": family_plan.plan_sha256,
    }


def _longmem_declared_targets(
    query: ARQueryRecord,
    units: Sequence[SemanticLeafUnit],
) -> tuple[tuple[str, ...], ...]:
    if query.identity.task != "LongMemEval":
        return ()
    if type(query.haystack_sessions) is not list:
        raise ValueError("LongMem query-side sessions are unavailable")
    by_role_hash: dict[tuple[str, str], list[str]] = defaultdict(list)
    for unit in units:
        if unit.declared_role is not None:
            by_role_hash[(unit.declared_role, unit.semantic_text_sha256)].append(
                unit.unit_id
            )
    targets: list[tuple[str, ...]] = []
    for session in query.haystack_sessions:
        if type(session) is not list:
            raise ValueError("LongMem query-side session must be a list")
        for turn in session:
            if not isinstance(turn, Mapping):
                raise ValueError("LongMem query-side turn must be a mapping")
            if turn.get("has_answer") is not True:
                continue
            role = turn.get("role")
            content = turn.get("content")
            if type(role) is not str or type(content) is not str:
                raise ValueError("LongMem answer-bearing turn is invalid")
            targets.append(
                tuple(sorted(by_role_hash.get((role, sha256_text(content)), ())))
            )
    return tuple(targets)


def build_evaluator_witness_target(
    *,
    query: ARQueryRecord,
    hierarchy: SemanticOwnerHierarchy,
    raw_source: str,
) -> dict[str, object]:
    """Bind evaluator-only targets after every arm has already completed."""

    assessment = assess_witness(query, raw_source)
    range_leaf_ids = _covering_leaf_ids(hierarchy.units, assessment.ranges)
    declared_targets = _longmem_declared_targets(query, hierarchy.units)
    target_owner_sets = [
        {
            owner_id_by_unit(hierarchy)[unit_id]
            for unit_id in target
        }
        for target in declared_targets
        if target
    ]
    common_owners = (
        set.intersection(*target_owner_sets) if target_owner_sets else set()
    )
    cross_owner_required = (
        len(target_owner_sets) >= 2
        and not common_owners
        and len(set().union(*target_owner_sets)) >= 2
    )
    oracle_kind, oracle_units = _oracle_units(query)
    raw_range_semantics = {
        "QA1": "alternative_alias_any_hit_proxy",
        "QA2": "repeated_occurrence_geometry_only",
        "LongMemEval": "literal_occurrence_diagnostic_secondary_to_source_declared_units",
        "EventQA": "not_applicable_semantic_anchor",
    }[query.identity.task]
    return {
        **assessment.public_row(),
        "oracle_kind": oracle_kind,
        "oracle_unit_hashes_sha256": canonical_sha256(
            [sha256_text(unit) for unit in oracle_units]
        ),
        "raw_range_leaf_ids": [unit_id for unit_id in range_leaf_ids],
        "raw_range_leaf_coverable_count": sum(
            unit_id is not None for unit_id in range_leaf_ids
        ),
        "source_declared_target_leaf_ids": [
            list(target) for target in declared_targets
        ],
        "source_declared_target_count": len(declared_targets),
        "source_declared_target_match_count": sum(bool(target) for target in declared_targets),
        "source_declared_cross_owner_required": cross_owner_required,
        "raw_range_semantics": raw_range_semantics,
        "semantic_anchor_offline_scorable": False,
    }


def assess_arm_closure(
    *,
    arm: Mapping[str, object],
    target: Mapping[str, object],
) -> dict[str, object]:
    exact_read = arm.get("exact_read")
    if not isinstance(exact_read, Mapping):
        raise ValueError("arm exact-read receipt is missing")
    read_ids = set(exact_read.get("materialized_unit_ids", ()))
    range_targets = target.get("raw_range_leaf_ids")
    declared_targets = target.get("source_declared_target_leaf_ids")
    if not isinstance(range_targets, list) or not isinstance(declared_targets, list):
        raise ValueError("evaluator target schema differs")
    coverable_range_ids = [unit_id for unit_id in range_targets if unit_id is not None]
    raw_closed = sum(unit_id in read_ids for unit_id in coverable_range_ids)
    matched_declared = [
        tuple(str(unit_id) for unit_id in rows)
        for rows in declared_targets
        if isinstance(rows, list) and rows
    ]
    declared_closed = sum(bool(set(rows) & read_ids) for rows in matched_declared)
    raw_applicable = target.get("witness_class") == "raw_exact"
    semantic_anchor = target.get("witness_class") == "semantic_anchor"
    raw_range_semantics = target.get("raw_range_semantics")
    if raw_range_semantics == "alternative_alias_any_hit_proxy":
        raw_all_closed: bool | None = None
    else:
        raw_all_closed = (
            raw_closed == len(coverable_range_ids) and bool(coverable_range_ids)
            if raw_applicable
            else None
        )
    return {
        "raw_exact_ranges_eligible": len(coverable_range_ids),
        "raw_exact_ranges_closed": raw_closed,
        "raw_exact_query_eligible": raw_applicable,
        "raw_exact_query_any_closed": (
            raw_closed > 0 if raw_applicable else None
        ),
        "raw_exact_query_all_closed": raw_all_closed,
        "raw_range_semantics": raw_range_semantics,
        "source_declared_units_eligible": len(matched_declared),
        "source_declared_units_closed": declared_closed,
        "source_declared_query_eligible": bool(matched_declared),
        "source_declared_query_any_closed": (
            declared_closed > 0 if matched_declared else None
        ),
        "source_declared_query_all_closed": (
            declared_closed == len(matched_declared) if matched_declared else None
        ),
        "source_declared_cross_owner_required": target.get(
            "source_declared_cross_owner_required"
        ),
        "semantic_anchor_query_eligible": semantic_anchor,
        "semantic_anchor_query_closed": None,
        "currently_unscorable_query": target.get("witness_class")
        in {"semantic_anchor", "currently_unscorable"},
    }


def _arm_task_summary(
    rows: Sequence[Mapping[str, object]],
    arm_id: str,
) -> dict[str, object]:
    pressures: list[Mapping[str, object]] = []
    closures: list[Mapping[str, object]] = []
    activations = 0
    for row in rows:
        arms = row.get("arms")
        if not isinstance(arms, Mapping) or not isinstance(arms.get(arm_id), Mapping):
            raise ValueError("P006 diagnostic row lacks an arm")
        arm = arms[arm_id]
        pressure = arm.get("pressure")
        closure = arm.get("closure")
        if not isinstance(pressure, Mapping) or not isinstance(closure, Mapping):
            raise ValueError("P006 arm telemetry is incomplete")
        pressures.append(pressure)
        closures.append(closure)
        activations += int(int(pressure["family_ids_examined"]) > 0)
    pressure_fields = (
        "unique_candidate_ids_exposed",
        "candidate_exposure_events",
        "owner_descriptors_scored",
        "owner_local_spans_enumerated",
        "seed_count",
        "family_ids_examined",
        "family_candidate_spans",
        "family_added_spans",
        "family_promoted_local_spans",
        "family_counterparts_materialized",
        "exact_spans_materialized",
        "raw_bytes_read",
        "evidence_tokens_read",
    )
    raw_eligible = [row for row in closures if row["raw_exact_query_eligible"]]
    source_eligible = [
        row for row in closures if row["source_declared_query_eligible"]
    ]
    cross_owner = [
        row for row in source_eligible if row["source_declared_cross_owner_required"]
    ]
    return {
        "query_count": len(rows),
        "family_activation_query_count": activations,
        "pressure": {
            field_name: _distribution(
                int(row[field_name]) for row in pressures
            )
            for field_name in pressure_fields
        },
        "raw_exact": {
            "eligible_query_count": len(raw_eligible),
            "queries_with_any_closed": sum(
                row["raw_exact_query_any_closed"] is True for row in raw_eligible
            ),
            "queries_with_all_closed": sum(
                row["raw_exact_query_all_closed"] is True for row in raw_eligible
            ),
            "eligible_range_count": sum(
                int(row["raw_exact_ranges_eligible"]) for row in raw_eligible
            ),
            "closed_range_count": sum(
                int(row["raw_exact_ranges_closed"]) for row in raw_eligible
            ),
        },
        "source_declared": {
            "eligible_query_count": len(source_eligible),
            "cross_owner_required_query_count": len(cross_owner),
            "queries_with_any_closed": sum(
                row["source_declared_query_any_closed"] is True
                for row in source_eligible
            ),
            "queries_with_all_closed": sum(
                row["source_declared_query_all_closed"] is True
                for row in source_eligible
            ),
            "eligible_unit_count": sum(
                int(row["source_declared_units_eligible"])
                for row in source_eligible
            ),
            "closed_unit_count": sum(
                int(row["source_declared_units_closed"])
                for row in source_eligible
            ),
            "cross_owner_queries_with_any_closed": sum(
                row["source_declared_query_any_closed"] is True
                for row in cross_owner
            ),
            "cross_owner_queries_with_all_closed": sum(
                row["source_declared_query_all_closed"] is True
                for row in cross_owner
            ),
            "cross_owner_closed_unit_count": sum(
                int(row["source_declared_units_closed"])
                for row in cross_owner
            ),
        },
        "semantic_anchor": {
            "eligible_query_count": sum(
                row["semantic_anchor_query_eligible"] is True for row in closures
            ),
            "offline_closed_query_count": None,
        },
        "currently_unscorable_query_count": sum(
            row["currently_unscorable_query"] is True for row in closures
        ),
    }


def _arm_summaries(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    by_task: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        by_task[str(row["task"])].append(row)
    summaries = []
    for arm_id in P006_ARMS:
        summaries.append(
            {
                "arm_id": arm_id,
                "task_summaries": [
                    {
                        "task": task,
                        **_arm_task_summary(by_task[task], arm_id),
                    }
                    for task in ("QA1", "QA2", "LongMemEval", "EventQA")
                ],
                "overall_summary": _arm_task_summary(rows, arm_id),
            }
        )
    return summaries


def _task_arm_summary(
    summaries: Sequence[Mapping[str, object]],
    arm_id: str,
    task: str,
) -> Mapping[str, object]:
    matches = [row for row in summaries if row.get("arm_id") == arm_id]
    if len(matches) != 1:
        raise ValueError("P006 arm summary identity differs")
    task_rows = matches[0].get("task_summaries")
    if not isinstance(task_rows, list):
        raise ValueError("P006 task summaries are missing")
    selected = [row for row in task_rows if isinstance(row, Mapping) and row.get("task") == task]
    if len(selected) != 1:
        raise ValueError("P006 task summary identity differs")
    return selected[0]


def _development_comparison(
    rows: Sequence[Mapping[str, object]],
    summaries: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    task_rows: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        task_rows[str(row["task"])].append(row)
    comparisons = []
    for task in ("QA1", "QA2", "LongMemEval", "EventQA"):
        owner = _task_arm_summary(summaries, OWNER_ONLY, task)
        owner_family = _task_arm_summary(summaries, OWNER_PLUS_FAMILY, task)
        flat = _task_arm_summary(summaries, FLAT, task)
        flat_family = _task_arm_summary(summaries, FLAT_PLUS_FAMILY, task)
        improved = regressed = unchanged = 0
        cross_owner_improved = cross_owner_regressed = 0
        for row in task_rows[task]:
            arms = row["arms"]
            base_closure = arms[OWNER_ONLY]["closure"]
            family_closure = arms[OWNER_PLUS_FAMILY]["closure"]
            if task == "LongMemEval":
                base_value = int(base_closure["source_declared_units_closed"])
                family_value = int(family_closure["source_declared_units_closed"])
                comparison_basis = "source_declared_unit_count"
            elif task == "QA1":
                base_value = int(base_closure["raw_exact_query_any_closed"] is True)
                family_value = int(family_closure["raw_exact_query_any_closed"] is True)
                comparison_basis = "alternative_alias_any_hit_proxy"
            elif task == "QA2":
                base_value = int(base_closure["raw_exact_ranges_closed"])
                family_value = int(family_closure["raw_exact_ranges_closed"])
                comparison_basis = "repeated_occurrence_geometry_only"
            else:
                base_value = family_value = 0
                comparison_basis = "pressure_only_offline_closure_unscorable"
            if family_value > base_value:
                improved += 1
                if family_closure["source_declared_cross_owner_required"]:
                    cross_owner_improved += 1
            elif family_value < base_value:
                regressed += 1
                if family_closure["source_declared_cross_owner_required"]:
                    cross_owner_regressed += 1
            else:
                unchanged += 1
        owner_source = owner["source_declared"]
        owner_family_source = owner_family["source_declared"]
        flat_source = flat["source_declared"]
        flat_family_source = flat_family["source_declared"]
        comparisons.append(
            {
                "task": task,
                "comparison_basis": comparison_basis,
                "owner_plus_family_minus_owner_only": {
                    "improved_query_count": improved,
                    "regressed_query_count": regressed,
                    "unchanged_query_count": unchanged,
                    "cross_owner_improved_query_count": cross_owner_improved,
                    "cross_owner_regressed_query_count": cross_owner_regressed,
                    "raw_exact_closed_range_delta": (
                        owner_family["raw_exact"]["closed_range_count"]
                        - owner["raw_exact"]["closed_range_count"]
                    ),
                    "source_declared_closed_unit_delta": (
                        owner_family_source["closed_unit_count"]
                        - owner_source["closed_unit_count"]
                    ),
                    "source_declared_any_query_delta": (
                        owner_family_source["queries_with_any_closed"]
                        - owner_source["queries_with_any_closed"]
                    ),
                    "source_declared_all_query_delta": (
                        owner_family_source["queries_with_all_closed"]
                        - owner_source["queries_with_all_closed"]
                    ),
                },
                "flat_plus_family_minus_flat": {
                    "raw_exact_closed_range_delta": (
                        flat_family["raw_exact"]["closed_range_count"]
                        - flat["raw_exact"]["closed_range_count"]
                    ),
                    "source_declared_closed_unit_delta": (
                        flat_family_source["closed_unit_count"]
                        - flat_source["closed_unit_count"]
                    ),
                },
                "owner_by_family_source_declared_interaction": (
                    owner_family_source["closed_unit_count"]
                    - owner_source["closed_unit_count"]
                    - flat_family_source["closed_unit_count"]
                    + flat_source["closed_unit_count"]
                ),
            }
        )
    pressure_bounded_count = 0
    for row in rows:
        owner_family_pressure = row["arms"][OWNER_PLUS_FAMILY]["pressure"]
        flat_pressure = row["arms"][FLAT]["pressure"]
        pressure_bounded_count += int(
            owner_family_pressure["unique_candidate_ids_exposed"]
            < flat_pressure["unique_candidate_ids_exposed"]
        )
    return {
        "status": "exploratory_outcome_aware_exposed_64_development_screen_only",
        "task_comparisons": comparisons,
        "owner_plus_family_below_flat_unique_candidate_query_count": (
            pressure_bounded_count
        ),
        "query_count": len(rows),
        "all_owner_plus_family_unique_candidate_counts_below_flat": (
            pressure_bounded_count == len(rows)
        ),
        "numerical_claim_thresholds_locked": False,
        "reserved_independent_slice_executed": False,
        "component_decision": "not_made_pending_user_review",
        "may_support_mechanism_diagnosis": True,
        "may_support_benchmark_or_retention_claim": False,
    }


def _p006_contract() -> dict[str, object]:
    return {
        "schema_id": "seamem_ar_p006_pair_family_contract_v1",
        "profile_id": P006_ID,
        "lineage": "SeaMem",
        "research_track": "SeaMem",
        "expert_id": "ar-expert-001",
        "authorization": {
            "date": "2026-08-29",
            "text": "Approved the P006 iteration.",
            "authorized_scope": (
                "Implement the approved mutual cross-Owner top-two pair Family, "
                "four positive-signal seeds, matched twelve-span active read cap, "
                "and four-arm zero-provider development screen on the already "
                "exposed P001 plus P005 64-query surface only."
            ),
        },
        "p005_binding": {
            "implementation_commit": P005_IMPLEMENTATION_COMMIT,
            "evidence_commit": P005_EVIDENCE_COMMIT,
            "final_curated_commit": P005_FINAL_CURATED_COMMIT,
            "curated_evidence_receipt_sha256": (
                P005_CURATED_EVIDENCE_RECEIPT_SHA256
            ),
            "holdout_artifact_sha256": P005_HOLDOUT_ARTIFACT_SHA256,
            "owner_descriptor_strategy": L2_NORMALIZED_SUBTREE_SPARSE_MAX,
        },
        "construction": {
            "configuration": P006_CONFIG.public_row(),
            "owner_assignment": "frozen_P005_exclusive_semantic_owner_hierarchy",
            "descriptor": "frozen_P003_sparse_leaf_tfidf_vector",
            "family_rule": (
                "retain one two-member Family iff leaves cross Owners, each is "
                "in the other's top-two cross-Owner cosine neighbors, and "
                "cosine is at least 0.10"
            ),
            "family_construction_query_blind": True,
            "family_raw_payload_copied": False,
            "connected_component_materialization": False,
            "recursive_family_traversal": False,
        },
        "causal_order": [
            "owner_routing",
            "owner_local_leaf_scoring",
            "four_positive_signal_seed_selection",
            "seed_incident_pair_family_lookup",
            "one_counterpart_per_seed_expansion",
            "addressed_exact_reads",
            "evaluator_side_witness_assessment",
        ],
        "matched_arms": {
            FLAT: {"owner": False, "family": False},
            OWNER_ONLY: {"owner": True, "family": False},
            FLAT_PLUS_FAMILY: {"owner": False, "family": True},
            OWNER_PLUS_FAMILY: {"owner": True, "family": True},
        },
        "active_read_budget": asdict(P006_ACTIVE_READ_BUDGET),
        "telemetry": {
            "candidate_pressure": [
                "unique_candidate_ids_exposed",
                "candidate_exposure_events",
                "owner_descriptors_scored",
                "owner_local_spans_enumerated",
                "seed_count",
                "family_ids_examined",
                "family_candidate_spans",
                "family_added_spans",
                "family_promoted_local_spans",
                "family_counterparts_materialized",
                "exact_spans_materialized",
                "raw_bytes_read",
                "evidence_tokens_read",
            ],
            "collapsed_pressure_score_defined": False,
            "witness_classes_kept_separate": True,
        },
        "task_boundaries": {
            "LongMemEval": (
                "source-declared has_answer turn identity and cross-Owner closure "
                "are the primary offline Family diagnostic"
            ),
            "QA1": "raw any-hit and no-regression proxy; aliases are alternatives",
            "QA2": "repeated occurrence geometry is diagnostic only",
            "EventQA": "pressure only; semantic closure remains offline unscorable",
        },
        "source_reuse": [
            {
                "path": "benchmark/seamem/v2/experiments/e001/family_topology.py",
                "git_blob_oid": "62a7b33df01dc6cb44aa0316b3d08e1f17204133",
                "admitted_invariant": (
                    "cross-Owner reference-only Family and leaf-to-Family "
                    "anchor index"
                ),
                "runtime_imported": False,
            },
            {
                "path": (
                    "benchmark/seamem/v1/harnesses/"
                    "semantic_memory_canonical/domain/family.py"
                ),
                "git_blob_oid": "a7688bcd9fab2bc67ba15fbc8024e9975aa5c6f6",
                "admitted_invariant": "versioned raw-free semantic Family identity",
                "runtime_imported": False,
            },
            {
                "path": "benchmark/seamem/v1/adapters/e006_owner_agent_federation.py",
                "git_blob_oid": "004a3fac492c1e01749988576a42af2bdb8d7a08",
                "admitted_invariant": "addressed exact read with fail-closed atomic completion",
                "runtime_imported": False,
            },
        ],
        "development_surface": {
            "p001_exposed_query_count": 32,
            "p005_exposed_query_count": 32,
            "total_query_count": 64,
            "reserved_independent_slice_query_count": 32,
            "reserved_independent_slice_executed": False,
            "outcome_aware_after_all_arms_complete": True,
            "resampling": False,
        },
        "decision_boundary": {
            "numerical_thresholds_locked": False,
            "component_decision_made_by_execution": False,
            "fresh_confirmation_required_for_claim": True,
            "benchmark_score_generated": False,
            "retain_promotion_mainresult_authorized": False,
        },
        "external_execution": {
            "provider_calls": 0,
            "network_calls": 0,
            "reader_calls": 0,
            "judge_calls": 0,
            "benchmark_responses_generated": 0,
            "benchmark_scores_generated": 0,
        },
        "claim_boundary": (
            "AR-P006 is an exposed-64, zero-provider, four-arm component "
            "development screen. It may diagnose bounded pair-Family pressure "
            "and offline witness closure, but cannot establish benchmark "
            "performance, an independent confirmation, retain, promotion, "
            "MainResult, release, or formal-version status."
        ),
    }


@dataclass(frozen=True, slots=True)
class ARP006Profile:
    raw_diagnostics: dict[str, object]
    pair_family_profile: dict[str, object]
    development_screen_summary: dict[str, object]
    probe_contract: dict[str, object]


def build_ar_p006_profile(
    snapshot: ARDatasetSnapshot,
    p001_microset_manifest: Mapping[str, object],
    p005_holdout_manifest: Mapping[str, object],
) -> ARP006Profile:
    p001_rows = validate_p001_microset_manifest(p001_microset_manifest)
    p005_rows = validate_p005_holdout_manifest(
        snapshot,
        p001_microset_manifest,
        p005_holdout_manifest,
    )
    p001_selected = _selected_queries(snapshot, p001_rows)
    p005_selected = _selected_queries(snapshot, p005_rows)
    selected = tuple(
        (query, row, "exposed_p001_development")
        for query, row in p001_selected
    ) + tuple(
        (query, row, "exposed_p005_holdout_reused_for_p006_development")
        for query, row in p005_selected
    )
    identities = [query.identity.identity_sha256 for query, _, _ in selected]
    if len(identities) != 64 or len(set(identities)) != 64:
        raise RuntimeError("P006 exposed development membership does not close")
    selected_context_keys = {
        _context_key_from_query(query) for query, _, _ in selected
    }
    contexts: dict[tuple[str, str, int, str], BuiltP005Context] = {}
    family_plans: dict[tuple[str, str, int, str], PairFamilyPlan] = {}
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
        family_plan = build_pair_family_plan(context.owner_context.hierarchy)
        built_key = _context_key_from_built(context.owner_context.built)
        contexts[built_key] = context
        family_plans[built_key] = family_plan
        context_profiles.append(
            {
                "task": record.spec.task,
                "source": record.spec.source,
                "context_index": record.context_index,
                "context_sha256": record.context_sha256,
                "owner_plan_sha256": context.owner_context.hierarchy.plan_sha256,
                "owner_descriptor_plan_sha256": context.normalized_max_plan.plan_sha256,
                "family": family_plan.public_profile(),
            }
        )
    if set(contexts) != selected_context_keys or set(family_plans) != selected_context_keys:
        raise RuntimeError("P006 selected context construction does not close")
    context_profiles.sort(key=lambda row: (str(row["task"]), int(row["context_index"])))

    rows = []
    for query, manifest_row, partition in selected:
        key = _context_key_from_query(query)
        context = contexts[key]
        hierarchy = context.owner_context.hierarchy
        family_plan = family_plans[key]
        route = route_owner_descriptor_plan(
            hierarchy,
            context.normalized_max_plan,
            query.question,
            max_owner_visits=P003_OWNER_CONFIG.query_owner_visit_budget,
            max_child_routes_per_owner=P003_ROUTE_CHILD_WIDTH,
        )
        all_unit_ids = tuple(unit.unit_id for unit in hierarchy.units)
        arms: dict[str, dict[str, object]] = {}
        for arm_id in P006_ARMS:
            owner_active = arm_id in OWNER_ARMS
            base_candidates = route.exposed_unit_ids if owner_active else all_unit_ids
            arms[arm_id] = execute_retrieval_arm(
                arm_id=arm_id,
                hierarchy=hierarchy,
                family_plan=family_plan,
                question=query.question,
                raw_source=context.owner_context.built.record.context,
                base_candidate_unit_ids=base_candidates,
                owner_descriptor_exposure_events=(
                    route.child_descriptor_exposure_events if owner_active else 0
                ),
                owner_visit_count=route.owner_visit_count if owner_active else 0,
            )
        target = build_evaluator_witness_target(
            query=query,
            hierarchy=hierarchy,
            raw_source=context.owner_context.built.record.context,
        )
        for arm in arms.values():
            arm["closure"] = assess_arm_closure(arm=arm, target=target)
        public_target = {
            key_name: value
            for key_name, value in target.items()
            if key_name
            not in {
                "raw_range_leaf_ids",
                "source_declared_target_leaf_ids",
            }
        }
        rows.append(
            {
                **query.identity.public_manifest_row(),
                "partition": partition,
                "selection_stratum": manifest_row["selection_stratum"],
                "owner_plan_sha256": hierarchy.plan_sha256,
                "owner_descriptor_plan_sha256": context.normalized_max_plan.plan_sha256,
                "family_plan_sha256": family_plan.plan_sha256,
                "owner_route": route.public_row(),
                "arms": arms,
                "witness": public_target,
                "all_four_arms_completed_before_witness_assessment": True,
                "witness_used_for_construction_or_routing": False,
            }
        )

    summaries = _arm_summaries(rows)
    comparison = _development_comparison(rows, summaries)
    construction_binding = {
        "selected_context_count": len(contexts),
        "p001_query_count": 32,
        "p005_query_count": 32,
        "total_query_count": 64,
        "all_context_owner_and_family_plans_built_before_first_query_route": True,
        "leaf_config": asdict(P003_LEAF_CONFIG),
        "owner_config": asdict(P003_OWNER_CONFIG),
        "owner_descriptor_strategy": L2_NORMALIZED_SUBTREE_SPARSE_MAX,
        "route_child_width": P003_ROUTE_CHILD_WIDTH,
        "family_configuration": P006_CONFIG.public_row(),
        "active_read_budget": asdict(P006_ACTIVE_READ_BUDGET),
    }
    external = {
        "provider_calls": 0,
        "network_calls": 0,
        "reader_calls": 0,
        "judge_calls": 0,
        "benchmark_responses_generated": 0,
        "benchmark_scores_generated": 0,
    }
    raw = {
        "schema_id": "seamem_ar_p006_pair_family_diagnostics_v1",
        "profile_id": P006_ID,
        "dataset_name": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "data_file_sha256": snapshot.data_file_sha256,
        "evidence_class": EVIDENCE_CLASS,
        "p001_binding": {
            "implementation_commit": P001_IMPLEMENTATION_COMMIT,
            "microset_artifact_sha256": P001_MICROSET_ARTIFACT_SHA256,
            "microset_membership_sha256": P001_MICROSET_MEMBERSHIP_SHA256,
        },
        "p005_binding": _p006_contract()["p005_binding"],
        "construction_binding": construction_binding,
        "context_profiles": context_profiles,
        "rows": rows,
        "external_execution": external,
        "claim_boundary": _p006_contract()["claim_boundary"],
    }
    profile = {
        "schema_id": "seamem_ar_p006_pair_family_profile_v1",
        "profile_id": P006_ID,
        "dataset_name": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "data_file_sha256": snapshot.data_file_sha256,
        "evidence_class": EVIDENCE_CLASS,
        "p001_binding": raw["p001_binding"],
        "p005_binding": raw["p005_binding"],
        "construction_binding": construction_binding,
        "context_profiles": context_profiles,
        "arm_summaries": summaries,
        "external_execution": external,
        "interpretation_boundary": {
            "surface_previously_exposed": True,
            "outcome_aware_only_after_all_arms_complete": True,
            "reserved_independent_slice_executed": False,
            "numerical_claim_thresholds_locked": False,
            "benchmark_score_generated": False,
        },
        "claim_boundary": _p006_contract()["claim_boundary"],
    }
    screen = {
        "schema_id": "seamem_ar_p006_development_screen_summary_v1",
        "profile_id": P006_ID,
        "surface": {
            "p001_exposed_query_count": 32,
            "p005_exposed_query_count": 32,
            "total_query_count": 64,
            "selected_context_count": len(contexts),
            "reserved_independent_slice_executed": False,
        },
        "comparison": comparison,
        "external_execution": external,
        "decision_boundary": {
            "component_decision_made": False,
            "numerical_thresholds_locked": False,
            "requires_user_review": True,
            "fresh_confirmation_required": True,
        },
        "claim_boundary": _p006_contract()["claim_boundary"],
    }
    contract = _p006_contract()
    for payload in (raw, profile, screen, contract):
        reject_forbidden_keys(
            payload,
            P006_FORBIDDEN_ARTIFACT_FIELDS,
            context="AR-P006 profile",
        )
    return ARP006Profile(raw, profile, screen, contract)
