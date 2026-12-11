"""AR-P003 query-blind semantic Owner formation and routing microprobe.

D009 supplies exact source spans. A query-blind leaf compiler chooses exact
addressable evidence units from source geometry. A sparse semantic hierarchy
then assigns every unit to exactly one Owner; weak or ambiguous assignments
remain as parent residuals.

Vectorization and clustering reuse scikit-learn. Project-specific code is
limited to exact source binding, split admission, parent residuals,
deterministic identities, and pressure telemetry. Construction accepts no
query, answer, task label, evaluator witness, Family, Reader, Judge, provider,
or network surface.
"""

from __future__ import annotations

import ast
from collections import Counter, deque
from dataclasses import dataclass, field
from hashlib import sha256
import heapq
import math
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from shared_foundation.canonical import (
    canonical_sha256,
    require_identifier,
    require_sha256,
)

from .contracts import sha256_text
from .span_substrate import RawSpanNode, RawSpanSubstrate


P003_ID = "AR-P003"
EVIDENCE_CLASS = "semantic_owner_zero_provider_microprobe_non_causal"
TURN_LEAF_POLICY = "source_declared_turn"
PARAGRAPH_LEAF_POLICY = "natural_paragraph"
SENTENCE_BLOCK_LEAF_POLICY = "bounded_sentence_block"
LEAF_POLICIES = frozenset(
    {TURN_LEAF_POLICY, PARAGRAPH_LEAF_POLICY, SENTENCE_BLOCK_LEAF_POLICY}
)


@dataclass(frozen=True, slots=True)
class SemanticLeafConfig:
    """Physical leaf policy selected only from query-blind source geometry."""

    max_leaf_chars: int = 4096
    max_sentences_per_block: int = 32

    def __post_init__(self) -> None:
        if self.max_leaf_chars <= 0 or self.max_sentences_per_block <= 0:
            raise ValueError("semantic leaf bounds must be positive")


@dataclass(frozen=True, slots=True)
class SemanticLeafUnit:
    """One exact source-bound leaf with private construction text."""

    unit_id: str
    policy_id: str
    source_id: str
    source_version: int
    char_start: int
    char_end: int
    text_sha256: str
    semantic_text_sha256: str
    member_kind: str
    member_span_ids: tuple[str, ...]
    container_span_ids: tuple[str, ...]
    declared_role: str | None
    declared_time: str | None
    semantic_text: str = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.unit_id.startswith("semantic-leaf-"):
            raise ValueError("semantic leaf identity is invalid")
        if self.policy_id not in LEAF_POLICIES:
            raise ValueError("semantic leaf policy is invalid")
        require_identifier(self.source_id, field="source_id")
        if type(self.source_version) is not int or self.source_version < 1:
            raise ValueError("semantic leaf source version is invalid")
        if self.char_start < 0 or self.char_end <= self.char_start:
            raise ValueError("semantic leaf range is invalid")
        require_sha256(self.text_sha256, field="text_sha256")
        require_sha256(self.semantic_text_sha256, field="semantic_text_sha256")
        if not self.semantic_text.strip():
            raise ValueError("semantic leaf construction text is empty")
        if sha256_text(self.semantic_text) != self.semantic_text_sha256:
            raise ValueError("semantic leaf construction text hash differs")
        if self.member_kind not in {"sentence", "turn"}:
            raise ValueError("semantic leaf member kind is invalid")
        if not self.member_span_ids or len(set(self.member_span_ids)) != len(
            self.member_span_ids
        ):
            raise ValueError("semantic leaf members must be unique and non-empty")
        if len(set(self.container_span_ids)) != len(self.container_span_ids):
            raise ValueError("semantic leaf containers must be unique")

    @property
    def chars(self) -> int:
        return self.char_end - self.char_start

    def binding_row(self) -> dict[str, object]:
        """Return a text-free exact binding suitable for receipts."""

        return {
            "unit_id": self.unit_id,
            "policy_id": self.policy_id,
            "source_id": self.source_id,
            "source_version": self.source_version,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "text_sha256": self.text_sha256,
            "semantic_text_sha256": self.semantic_text_sha256,
            "member_kind": self.member_kind,
            "member_span_ids": list(self.member_span_ids),
            "container_span_ids": list(self.container_span_ids),
            "declared_role": self.declared_role,
            "declared_time": self.declared_time,
        }


def _ordered(nodes: Iterable[RawSpanNode]) -> tuple[RawSpanNode, ...]:
    return tuple(
        sorted(nodes, key=lambda row: (row.char_start, row.char_end, row.span_id))
    )


def _turn_content(raw_turn: str) -> str:
    """Use an explicitly serialized content field when one exists."""

    try:
        value = ast.literal_eval(raw_turn)
    except (SyntaxError, ValueError):
        return raw_turn
    if isinstance(value, dict) and type(value.get("content")) is str:
        content = value["content"]
        if content.strip():
            return content
    return raw_turn


def _make_leaf(
    substrate: RawSpanSubstrate,
    *,
    policy_id: str,
    member_kind: str,
    members: Sequence[RawSpanNode],
    char_start: int,
    char_end: int,
    containers: Sequence[str],
    semantic_text: str,
    declared_role: str | None = None,
    declared_time: str | None = None,
) -> SemanticLeafUnit:
    raw_text = substrate.source.raw_text[char_start:char_end]
    seed = {
        "structure_sha256": substrate.structure_sha256,
        "policy_id": policy_id,
        "member_span_ids": [row.span_id for row in members],
        "char_start": char_start,
        "char_end": char_end,
    }
    return SemanticLeafUnit(
        unit_id="semantic-leaf-" + canonical_sha256(seed)[:24],
        policy_id=policy_id,
        source_id=substrate.source.source_id,
        source_version=substrate.source.source_version,
        char_start=char_start,
        char_end=char_end,
        text_sha256=sha256_text(raw_text),
        semantic_text_sha256=sha256_text(semantic_text),
        member_kind=member_kind,
        member_span_ids=tuple(row.span_id for row in members),
        container_span_ids=tuple(dict.fromkeys(containers)),
        declared_role=declared_role,
        declared_time=declared_time,
        semantic_text=semantic_text,
    )


def _turn_leaves(substrate: RawSpanSubstrate) -> tuple[SemanticLeafUnit, ...]:
    turns = _ordered(
        row
        for row in substrate.spans_of_kind("turn")
        if row.origin == "source_declared"
    )
    if not turns:
        return ()
    by_id = {row.span_id: row for row in substrate.spans}
    rows: list[SemanticLeafUnit] = []
    for turn in turns:
        parent = by_id.get(turn.parent_span_id or "")
        raw_turn = substrate.materialize(turn.span_id)
        rows.append(
            _make_leaf(
                substrate,
                policy_id=TURN_LEAF_POLICY,
                member_kind="turn",
                members=(turn,),
                char_start=turn.char_start,
                char_end=turn.char_end,
                containers=(turn.parent_span_id,) if turn.parent_span_id else (),
                semantic_text=_turn_content(raw_turn),
                declared_role=turn.declared_role,
                declared_time=parent.declared_time if parent is not None else None,
            )
        )
    return tuple(rows)


def _sentence_blocks(
    substrate: RawSpanSubstrate,
    sentences: Sequence[RawSpanNode],
    *,
    containers: Sequence[str],
    config: SemanticLeafConfig,
) -> tuple[SemanticLeafUnit, ...]:
    ordered = _ordered(sentences)
    if not ordered:
        return ()
    groups: list[tuple[RawSpanNode, ...]] = []
    active: list[RawSpanNode] = []
    for sentence in ordered:
        prospective_chars = (
            sentence.char_end - active[0].char_start
            if active
            else sentence.char_end - sentence.char_start
        )
        if active and (
            len(active) >= config.max_sentences_per_block
            or prospective_chars > config.max_leaf_chars
        ):
            groups.append(tuple(active))
            active = []
        active.append(sentence)
    if active:
        groups.append(tuple(active))

    rows: list[SemanticLeafUnit] = []
    for group in groups:
        semantic_text = "\n".join(substrate.materialize(row.span_id) for row in group)
        rows.append(
            _make_leaf(
                substrate,
                policy_id=SENTENCE_BLOCK_LEAF_POLICY,
                member_kind="sentence",
                members=group,
                char_start=group[0].char_start,
                char_end=group[-1].char_end,
                containers=containers,
                semantic_text=semantic_text,
            )
        )
    return tuple(rows)


def _prose_leaves(
    substrate: RawSpanSubstrate,
    config: SemanticLeafConfig,
) -> tuple[SemanticLeafUnit, ...]:
    paragraphs = _ordered(substrate.spans_of_kind("paragraph"))
    sentences = _ordered(substrate.spans_of_kind("sentence"))
    if not sentences:
        raise ValueError("prose semantic leaves require D009 sentence spans")
    by_parent: dict[str, list[RawSpanNode]] = {}
    for sentence in sentences:
        if sentence.parent_span_id is None:
            raise ValueError("D009 sentence lost its paragraph parent")
        by_parent.setdefault(sentence.parent_span_id, []).append(sentence)

    rows: list[SemanticLeafUnit] = []
    use_natural_paragraphs = len(paragraphs) > 1
    for paragraph in paragraphs:
        members = _ordered(by_parent.get(paragraph.span_id, ()))
        if not members:
            raise ValueError("D009 paragraph has no sentence members")
        if use_natural_paragraphs and (
            paragraph.char_end - paragraph.char_start <= config.max_leaf_chars
        ):
            rows.append(
                _make_leaf(
                    substrate,
                    policy_id=PARAGRAPH_LEAF_POLICY,
                    member_kind="sentence",
                    members=members,
                    char_start=paragraph.char_start,
                    char_end=paragraph.char_end,
                    containers=(paragraph.span_id,),
                    semantic_text=substrate.materialize(paragraph.span_id),
                )
            )
        else:
            rows.extend(
                _sentence_blocks(
                    substrate,
                    members,
                    containers=(paragraph.span_id,),
                    config=config,
                )
            )
    return tuple(rows)


def build_semantic_leaf_units(
    substrate: RawSpanSubstrate,
    config: SemanticLeafConfig | None = None,
) -> tuple[SemanticLeafUnit, ...]:
    """Compile exact leaf units without accepting a query or task label."""

    active = config or SemanticLeafConfig()
    rows = _turn_leaves(substrate) or _prose_leaves(substrate, active)
    ordered = tuple(
        sorted(rows, key=lambda row: (row.char_start, row.char_end, row.unit_id))
    )
    if not ordered or len({row.unit_id for row in ordered}) != len(ordered):
        raise ValueError("semantic leaf compiler produced an invalid inventory")
    for left, right in zip(ordered, ordered[1:]):
        if left.char_end > right.char_start:
            raise ValueError("semantic leaf ranges overlap")
    eligible_kind = ordered[0].member_kind
    if any(row.member_kind != eligible_kind for row in ordered):
        raise ValueError("semantic leaf inventory mixes member kinds")
    eligible = (
        tuple(
            row.span_id
            for row in substrate.spans_of_kind("turn")
            if row.origin == "source_declared"
        )
        if eligible_kind == "turn"
        else tuple(row.span_id for row in substrate.spans_of_kind("sentence"))
    )
    assigned = Counter(
        member_id for row in ordered for member_id in row.member_span_ids
    )
    if set(assigned) != set(eligible) or any(value != 1 for value in assigned.values()):
        raise ValueError("semantic leaf membership does not close exactly once")
    for row in ordered:
        raw = substrate.source.raw_text[row.char_start : row.char_end]
        if (
            row.source_id != substrate.source.source_id
            or row.source_version != substrate.source.source_version
            or sha256_text(raw) != row.text_sha256
        ):
            raise ValueError("semantic leaf lost exact source binding")
    return ordered


@dataclass(frozen=True, slots=True)
class SparseSemanticOwnerConfig:
    """Query-blind split gates and a separately bounded route budget."""

    max_leaf_units: int = 64
    min_child_units: int = 8
    assignment_min_similarity: float = 0.05
    ambiguity_margin: float = 0.01
    minimum_centroid_distance: float = 0.05
    minimum_cohesion_gain: float = 0.01
    descriptor_term_limit: int = 12
    max_features: int = 32768
    query_owner_visit_budget: int = 12

    def __post_init__(self) -> None:
        if (
            self.max_leaf_units < 2
            or self.min_child_units < 1
            or self.min_child_units > self.max_leaf_units
            or self.descriptor_term_limit < 1
            or self.max_features < 128
            or self.query_owner_visit_budget < 1
        ):
            raise ValueError("sparse semantic Owner positive bounds are invalid")
        for value in (
            self.assignment_min_similarity,
            self.ambiguity_margin,
            self.minimum_centroid_distance,
            self.minimum_cohesion_gain,
        ):
            if not 0 <= value <= 1:
                raise ValueError("sparse semantic Owner gate is invalid")


@dataclass(frozen=True, slots=True)
class SemanticOwnerNode:
    owner_id: str
    parent_owner_id: str | None
    depth: int
    child_owner_ids: tuple[str, ...]
    direct_unit_ids: tuple[str, ...]
    subtree_unit_ids: tuple[str, ...]
    routing_descriptor_sha256: str
    centroid_sha256: str
    cohesion: float

    def __post_init__(self) -> None:
        if not self.owner_id.startswith("semantic-owner-"):
            raise ValueError("semantic Owner identity is invalid")
        if self.parent_owner_id is not None and not self.parent_owner_id.startswith(
            "semantic-owner-"
        ):
            raise ValueError("semantic Owner parent identity is invalid")
        if self.depth < 0 or not self.subtree_unit_ids:
            raise ValueError("semantic Owner geometry is invalid")
        if len(set(self.child_owner_ids)) != len(self.child_owner_ids):
            raise ValueError("semantic Owner children are not unique")
        if len(set(self.direct_unit_ids)) != len(self.direct_unit_ids):
            raise ValueError("semantic Owner residual units are not unique")
        if len(set(self.subtree_unit_ids)) != len(self.subtree_unit_ids):
            raise ValueError("semantic Owner subtree units are not unique")
        if not set(self.direct_unit_ids).issubset(self.subtree_unit_ids):
            raise ValueError("semantic Owner residual is outside its subtree")
        require_sha256(
            self.routing_descriptor_sha256,
            field="routing_descriptor_sha256",
        )
        require_sha256(self.centroid_sha256, field="centroid_sha256")
        if not 0 <= self.cohesion <= 1:
            raise ValueError("semantic Owner cohesion is invalid")

    def binding_row(self) -> dict[str, object]:
        return {
            "owner_id": self.owner_id,
            "parent_owner_id": self.parent_owner_id,
            "depth": self.depth,
            "child_owner_ids": list(self.child_owner_ids),
            "direct_unit_ids": list(self.direct_unit_ids),
            "subtree_unit_ids": list(self.subtree_unit_ids),
            "routing_descriptor_sha256": self.routing_descriptor_sha256,
            "centroid_sha256": self.centroid_sha256,
            "cohesion": self.cohesion,
        }


@dataclass(frozen=True, slots=True)
class OwnerSplitObservation:
    parent_owner_id: str
    child_owner_ids: tuple[str, ...]
    parent_unit_count: int
    residual_unit_count: int
    child_unit_counts: tuple[int, ...]
    parent_cohesion: float
    admitted_cohesion: float
    cohesion_gain: float
    centroid_distance: float

    def public_row(self) -> dict[str, object]:
        return {
            "parent_owner_id": self.parent_owner_id,
            "child_owner_ids": list(self.child_owner_ids),
            "parent_unit_count": self.parent_unit_count,
            "residual_unit_count": self.residual_unit_count,
            "child_unit_counts": list(self.child_unit_counts),
            "parent_cohesion": self.parent_cohesion,
            "admitted_cohesion": self.admitted_cohesion,
            "cohesion_gain": self.cohesion_gain,
            "centroid_distance": self.centroid_distance,
        }


@dataclass(frozen=True, slots=True)
class SemanticOwnerHierarchy:
    root_owner_id: str
    units: tuple[SemanticLeafUnit, ...]
    nodes: Mapping[str, SemanticOwnerNode]
    split_observations: tuple[OwnerSplitObservation, ...]
    plan_sha256: str
    vectorizer: TfidfVectorizer = field(repr=False, compare=False)
    unit_matrix: csr_matrix = field(repr=False, compare=False)
    centroids: Mapping[str, np.ndarray] = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.root_owner_id not in self.nodes:
            raise ValueError("semantic Owner root is missing")
        if len({row.unit_id for row in self.units}) != len(self.units):
            raise ValueError("semantic Owner hierarchy has duplicate units")
        if self.unit_matrix.shape[0] != len(self.units):
            raise ValueError("semantic Owner matrix row count differs")
        if set(self.centroids) != set(self.nodes):
            raise ValueError("semantic Owner centroids do not close")
        direct = [
            unit_id
            for node in self.nodes.values()
            for unit_id in node.direct_unit_ids
        ]
        expected = {row.unit_id for row in self.units}
        if len(direct) != len(set(direct)) or set(direct) != expected:
            raise ValueError("semantic Owner assignment is not exactly exclusive")
        for owner_id, node in self.nodes.items():
            if node.parent_owner_id is None and owner_id != self.root_owner_id:
                raise ValueError("semantic Owner hierarchy has multiple roots")
            for child_id in node.child_owner_ids:
                child = self.nodes.get(child_id)
                if child is None or child.parent_owner_id != owner_id:
                    raise ValueError("semantic Owner parent-child edge differs")
        observed = canonical_sha256(
            {
                "root_owner_id": self.root_owner_id,
                "unit_bindings": [row.binding_row() for row in self.units],
                "nodes": [
                    self.nodes[key].binding_row() for key in sorted(self.nodes)
                ],
                "splits": [row.public_row() for row in self.split_observations],
            }
        )
        if observed != self.plan_sha256:
            raise ValueError("semantic Owner plan hash differs")


@dataclass(slots=True)
class _MutableOwner:
    owner_id: str
    parent_owner_id: str | None
    depth: int
    indices: tuple[int, ...]
    direct_indices: tuple[int, ...] = ()
    child_owner_ids: list[str] = field(default_factory=list)
    cohesion: float = 0.0
    routing_descriptor_sha256: str = ""
    centroid_sha256: str = ""


def _normalized_centroid(matrix: csr_matrix, indices: Sequence[int]) -> np.ndarray:
    center = np.asarray(matrix[list(indices)].mean(axis=0)).ravel().astype(np.float64)
    norm = float(np.linalg.norm(center))
    if norm:
        center /= norm
    return center


def _cohesion(
    matrix: csr_matrix,
    indices: Sequence[int],
    centroid: np.ndarray,
) -> float:
    if not indices or not np.any(centroid):
        return 0.0
    values = np.asarray(matrix[list(indices)] @ centroid).ravel()
    return float(np.clip(values.mean(), 0.0, 1.0))


def _centroid_hash(centroid: np.ndarray) -> str:
    nonzero = np.flatnonzero(np.abs(centroid) >= 1e-12)
    return canonical_sha256(
        {
            "indices": nonzero.tolist(),
            "values": [round(float(centroid[index]), 10) for index in nonzero],
        }
    )


def _descriptor_hash(
    centroid: np.ndarray,
    feature_names: np.ndarray,
    limit: int,
) -> str:
    ranked = sorted(
        np.flatnonzero(centroid > 0),
        key=lambda index: (-float(centroid[index]), str(feature_names[index])),
    )[:limit]
    return canonical_sha256(
        [
            {
                "term": str(feature_names[index]),
                "weight": round(float(centroid[index]), 8),
            }
            for index in ranked
        ]
    )


def _split_seed(owner_id: str) -> int:
    return int(sha256(owner_id.encode("utf-8")).hexdigest()[:8], 16)


def _owner_id(parent_owner_id: str | None, unit_ids: Sequence[str]) -> str:
    return "semantic-owner-" + canonical_sha256(
        {
            "parent_owner_id": parent_owner_id,
            "subtree_unit_ids": sorted(unit_ids),
        }
    )[:24]


def build_sparse_semantic_owner_hierarchy(
    units: Sequence[SemanticLeafUnit],
    config: SparseSemanticOwnerConfig | None = None,
) -> SemanticOwnerHierarchy:
    """Build one exclusive hierarchy without accepting query-side values."""

    active = config or SparseSemanticOwnerConfig()
    rows = tuple(units)
    if not rows or len({row.unit_id for row in rows}) != len(rows):
        raise ValueError("semantic Owner construction requires unique leaves")
    if len({(row.source_id, row.source_version) for row in rows}) != 1:
        raise ValueError("one semantic Owner hierarchy must bind one source version")
    ordered = tuple(sorted(rows, key=lambda row: row.unit_id))
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        stop_words="english",
        token_pattern=r"(?u)\b[\w'-]{2,}\b",
        ngram_range=(1, 2),
        min_df=1,
        max_features=active.max_features,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float64,
    )
    matrix = vectorizer.fit_transform(row.semantic_text for row in ordered).tocsr()
    if matrix.shape[1] == 0:
        raise ValueError("semantic Owner vector space is empty")
    feature_names = vectorizer.get_feature_names_out()
    unit_ids = tuple(row.unit_id for row in ordered)
    root_id = _owner_id(None, unit_ids)
    mutable: dict[str, _MutableOwner] = {
        root_id: _MutableOwner(root_id, None, 0, tuple(range(len(ordered))))
    }
    centroids: dict[str, np.ndarray] = {}
    split_observations: list[OwnerSplitObservation] = []
    queue = deque((root_id,))

    while queue:
        owner_id = queue.popleft()
        node = mutable[owner_id]
        centroid = _normalized_centroid(matrix, node.indices)
        centroids[owner_id] = centroid
        node.cohesion = _cohesion(matrix, node.indices, centroid)
        node.centroid_sha256 = _centroid_hash(centroid)
        node.routing_descriptor_sha256 = _descriptor_hash(
            centroid,
            feature_names,
            active.descriptor_term_limit,
        )
        if (
            len(node.indices) <= active.max_leaf_units
            or node.cohesion >= 1.0 - 1e-12
        ):
            node.direct_indices = node.indices
            continue

        local = matrix[list(node.indices)]
        model = KMeans(
            n_clusters=2,
            random_state=_split_seed(owner_id),
            n_init=5,
            max_iter=100,
            algorithm="lloyd",
        ).fit(local)
        raw_child_centers = np.asarray(model.cluster_centers_, dtype=np.float64)
        labels = np.asarray(model.labels_, dtype=np.int64)
        label_counts = np.bincount(labels, minlength=2)
        child_sums = raw_child_centers * label_counts[:, None]
        norms = np.linalg.norm(child_sums, axis=1)
        if np.any(norms == 0):
            node.direct_indices = node.indices
            continue
        child_centers = child_sums / norms[:, None]
        centroid_distance = float(
            np.clip(1.0 - float(child_centers[0] @ child_centers[1]), 0.0, 1.0)
        )
        similarities = np.asarray(local @ child_centers.T)
        row_norm_squares = np.asarray(local.multiply(local).sum(axis=1)).ravel()
        sum_norm_squares = np.square(norms)
        assigned: dict[int, list[int]] = {0: [], 1: []}
        residual: list[int] = []
        for offset, global_index in enumerate(node.indices):
            label = int(labels[offset])
            other_label = 1 - label
            own_dot_sum = float(similarities[offset, label] * norms[label])
            leave_one_out_norm = math.sqrt(
                max(
                    0.0,
                    sum_norm_squares[label]
                    + row_norm_squares[offset]
                    - 2.0 * own_dot_sum,
                )
            )
            own_score = (
                (own_dot_sum - row_norm_squares[offset]) / leave_one_out_norm
                if leave_one_out_norm
                else 0.0
            )
            other_score = float(similarities[offset, other_label])
            if (
                own_score < active.assignment_min_similarity
                or own_score - other_score
                < active.ambiguity_margin
            ):
                residual.append(global_index)
            else:
                assigned[label].append(global_index)
        groups = tuple(tuple(sorted(assigned[label])) for label in (0, 1))
        if (
            any(len(group) < active.min_child_units for group in groups)
            or centroid_distance < active.minimum_centroid_distance
        ):
            node.direct_indices = node.indices
            continue

        admitted_score_sum = sum(
            _cohesion(matrix, group, _normalized_centroid(matrix, group))
            * len(group)
            for group in groups
        )
        residual_scores = [
            float(np.asarray(matrix[index] @ centroid).ravel()[0])
            for index in residual
        ]
        admitted_cohesion = float(
            np.clip(
                (admitted_score_sum + sum(residual_scores)) / len(node.indices),
                0.0,
                1.0,
            )
        )
        cohesion_gain = admitted_cohesion - node.cohesion
        if cohesion_gain < active.minimum_cohesion_gain:
            node.direct_indices = node.indices
            continue

        child_ids = []
        for group in groups:
            child_unit_ids = tuple(unit_ids[index] for index in group)
            child_id = _owner_id(owner_id, child_unit_ids)
            if child_id in mutable:
                raise ValueError("semantic Owner split repeated an identity")
            mutable[child_id] = _MutableOwner(
                child_id,
                owner_id,
                node.depth + 1,
                group,
            )
            child_ids.append(child_id)
            queue.append(child_id)
        node.child_owner_ids.extend(child_ids)
        node.direct_indices = tuple(sorted(residual))
        split_observations.append(
            OwnerSplitObservation(
                parent_owner_id=owner_id,
                child_owner_ids=tuple(child_ids),
                parent_unit_count=len(node.indices),
                residual_unit_count=len(residual),
                child_unit_counts=tuple(len(group) for group in groups),
                parent_cohesion=round(node.cohesion, 8),
                admitted_cohesion=round(admitted_cohesion, 8),
                cohesion_gain=round(cohesion_gain, 8),
                centroid_distance=round(centroid_distance, 8),
            )
        )

    frozen_nodes: dict[str, SemanticOwnerNode] = {}
    for owner_id, node in mutable.items():
        frozen_nodes[owner_id] = SemanticOwnerNode(
            owner_id=owner_id,
            parent_owner_id=node.parent_owner_id,
            depth=node.depth,
            child_owner_ids=tuple(node.child_owner_ids),
            direct_unit_ids=tuple(unit_ids[index] for index in node.direct_indices),
            subtree_unit_ids=tuple(unit_ids[index] for index in node.indices),
            routing_descriptor_sha256=node.routing_descriptor_sha256,
            centroid_sha256=node.centroid_sha256,
            cohesion=round(node.cohesion, 8),
        )
    payload = {
        "root_owner_id": root_id,
        "unit_bindings": [row.binding_row() for row in ordered],
        "nodes": [frozen_nodes[key].binding_row() for key in sorted(frozen_nodes)],
        "splits": [row.public_row() for row in split_observations],
    }
    return SemanticOwnerHierarchy(
        root_owner_id=root_id,
        units=ordered,
        nodes=MappingProxyType(frozen_nodes),
        split_observations=tuple(split_observations),
        plan_sha256=canonical_sha256(payload),
        vectorizer=vectorizer,
        unit_matrix=matrix,
        centroids=MappingProxyType(centroids),
    )


@dataclass(frozen=True, slots=True)
class OwnerRouteObservation:
    visited_owner_ids: tuple[str, ...]
    exposed_unit_ids: tuple[str, ...]
    child_descriptor_exposure_events: int
    unique_child_descriptors_exposed: int
    owner_visit_count: int
    local_unit_candidate_count: int
    stop_reason: str

    def __post_init__(self) -> None:
        if not self.visited_owner_ids:
            raise ValueError("Owner route must visit the root")
        if len(set(self.visited_owner_ids)) != len(self.visited_owner_ids):
            raise ValueError("Owner route visited one Owner twice")
        if len(set(self.exposed_unit_ids)) != len(self.exposed_unit_ids):
            raise ValueError("Owner route exposed one unit twice")
        if self.owner_visit_count != len(self.visited_owner_ids):
            raise ValueError("Owner route visit telemetry differs")
        if self.local_unit_candidate_count != len(self.exposed_unit_ids):
            raise ValueError("Owner route local candidate telemetry differs")
        if self.unique_child_descriptors_exposed > self.child_descriptor_exposure_events:
            raise ValueError("unique descriptor exposure exceeds exposure events")
        if self.stop_reason not in {"owner_visit_budget", "frontier_exhausted"}:
            raise ValueError("Owner route stop reason is invalid")

    def public_row(self) -> dict[str, object]:
        return {
            "visited_owner_ids": list(self.visited_owner_ids),
            "exposed_unit_ids": list(self.exposed_unit_ids),
            "child_descriptor_exposure_events": self.child_descriptor_exposure_events,
            "unique_child_descriptors_exposed": self.unique_child_descriptors_exposed,
            "owner_visit_count": self.owner_visit_count,
            "local_unit_candidate_count": self.local_unit_candidate_count,
            "stop_reason": self.stop_reason,
        }


def route_sparse_semantic_owners(
    hierarchy: SemanticOwnerHierarchy,
    query: str,
    *,
    max_owner_visits: int,
    max_child_routes_per_owner: int = 1,
) -> OwnerRouteObservation:
    """Follow bounded positive-signal paths; construction remains query-blind."""

    if (
        not query.strip()
        or max_owner_visits < 1
        or max_child_routes_per_owner < 1
    ):
        raise ValueError("Owner routing query and visit budget must be non-empty")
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
            score = float(
                np.asarray(query_vector @ hierarchy.centroids[child_id]).ravel()[0]
            )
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
        if owner_id in visited:
            continue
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


def distribution(values: Iterable[int | float]) -> dict[str, int | float]:
    rows = sorted(values)
    if not rows:
        raise ValueError("distribution requires at least one value")
    middle = len(rows) // 2
    median = (
        rows[middle]
        if len(rows) % 2
        else (rows[middle - 1] + rows[middle]) / 2
    )
    return {
        "min": rows[0],
        "median": median,
        "p95_nearest_rank": rows[math.ceil(0.95 * len(rows)) - 1],
        "max": rows[-1],
    }


def hierarchy_public_profile(hierarchy: SemanticOwnerHierarchy) -> dict[str, object]:
    """Emit text-free construction telemetry only."""

    nodes = tuple(hierarchy.nodes.values())
    policy_counts = Counter(row.policy_id for row in hierarchy.units)
    direct_counts = [len(row.direct_unit_ids) for row in nodes]
    leaves = [row for row in nodes if not row.child_owner_ids]
    return {
        "leaf_unit_count": len(hierarchy.units),
        "leaf_policy_counts": dict(sorted(policy_counts.items())),
        "leaf_chars": distribution(row.chars for row in hierarchy.units),
        "owner_count": len(nodes),
        "actual_max_depth": max(row.depth for row in nodes),
        "actual_max_fanout": max(len(row.child_owner_ids) for row in nodes),
        "depth_distribution": dict(
            sorted(
                (str(depth), count)
                for depth, count in Counter(row.depth for row in nodes).items()
            )
        ),
        "direct_unit_count": distribution(direct_counts),
        "root_residual_unit_count": len(
            hierarchy.nodes[hierarchy.root_owner_id].direct_unit_ids
        ),
        "leaf_owner_count": len(leaves),
        "leaf_local_unit_count": distribution(
            len(row.direct_unit_ids) for row in leaves
        ),
        "split_event_count": len(hierarchy.split_observations),
        "split_cohesion_gain": (
            distribution(row.cohesion_gain for row in hierarchy.split_observations)
            if hierarchy.split_observations
            else None
        ),
        "split_centroid_distance": (
            distribution(row.centroid_distance for row in hierarchy.split_observations)
            if hierarchy.split_observations
            else None
        ),
        "exclusive_assignment_closed": True,
        "timestamp_used_as_partition_axis": False,
        "plan_sha256": hierarchy.plan_sha256,
    }
