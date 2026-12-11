"""Thin, task-neutral adapter over the frozen AR Owner kernel.

Each index owns one immutable source version.  The caller allocates shared
query/read budgets across sources; this module never concatenates their text.
Owner-off keeps the exact P003 leaf encoder but forms no Owner hierarchy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from types import MappingProxyType, ModuleType
from typing import Any, Mapping, Protocol, Sequence

from .contracts import (EvidenceRef, ReadEvidence, SourceEvidence, SourceTurn,
                        canonical_hash)


class FrozenARModules(Protocol):
    def ar(self, module_name: str) -> ModuleType: ...


@dataclass(frozen=True)
class OwnerConfig:
    # Identical to the frozen P003 defaults; smaller values support fixtures.
    leaf_capacity: int = 64
    min_child_units: int = 8

    def __post_init__(self) -> None:
        if (type(self.leaf_capacity) is not int or self.leaf_capacity < 2
                or type(self.min_child_units) is not int
                or not 1 <= self.min_child_units <= self.leaf_capacity):
            raise ValueError("Owner capacity and child bounds are invalid")


@dataclass(frozen=True)
class ReadBudget:
    max_exact_spans_materialized: int = 12
    max_raw_bytes_read: int = 196608
    max_evidence_tokens_read: int = 196608
    budget_id: str = "fusion-owner-read-v1"

    def __post_init__(self) -> None:
        for name in ("max_exact_spans_materialized", "max_raw_bytes_read",
                     "max_evidence_tokens_read"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative exact integer")


@dataclass(frozen=True)
class _FlatLeafIndex:
    """The three P006 ranking/read fields, without any Owner objects."""

    units: tuple[Any, ...]
    vectorizer: Any = field(repr=False, compare=False)
    unit_matrix: Any = field(repr=False, compare=False)


@dataclass(frozen=True)
class _UnindexedLeafIndex:
    """Exact readable leaves whose text yields no features in the frozen encoder."""

    units: tuple[Any, ...]


@dataclass(frozen=True)
class LeafReadCost:
    """Query-blind exact cost bound for one immutable semantic leaf."""

    raw_bytes: int
    evidence_tokens: int
    text_sha256: str
    frozen_address_upper_bound: int

    def __post_init__(self) -> None:
        if (type(self.raw_bytes) is not int or self.raw_bytes < 1
                or type(self.evidence_tokens) is not int
                or self.evidence_tokens < 1
                or not isinstance(self.text_sha256, str)
                or len(self.text_sha256) != 64
                or type(self.frozen_address_upper_bound) is not int
                or self.frozen_address_upper_bound < self.raw_bytes):
            raise ValueError("leaf read cost ledger row is invalid")


def _read_cost_ledger_hash(source_key: tuple[str, int], source_sha256: str,
                           encoding_name: str,
                           costs: Mapping[str, LeafReadCost]) -> str:
    return canonical_hash({
        "source_key": source_key,
        "source_sha256": source_sha256,
        "encoding": encoding_name,
        "units": [
            {"unit_id": unit_id, **asdict(costs[unit_id])}
            for unit_id in sorted(costs)
        ],
    })


@dataclass(frozen=True)
class SourceIndex:
    source: SourceEvidence
    ar_source_id: str
    units: tuple[Any, ...]
    ref_by_unit: Mapping[str, EvidenceRef]
    read_cost_by_unit: Mapping[str, LeafReadCost]
    read_cost_ledger_sha256: str
    read_cost_encoding: str
    owner_by_unit: Mapping[str, str]
    owner_enabled: bool
    substrate: Any = field(repr=False, compare=False)
    search_index: Any = field(repr=False, compare=False)
    hierarchy: Any | None = field(repr=False, compare=False)
    descriptors: Any | None = field(repr=False, compare=False)
    indexing_reason: str = "indexed"
    annotations: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def unit_ids(self) -> tuple[str, ...]:
        return tuple(unit.unit_id for unit in self.units)

    def root_weighted_terms(self, limit: int = 64) -> tuple[tuple[str, float], ...]:
        """Read the existing root descriptor for a bounded source directory."""
        if type(limit) is not int or not 0 <= limit <= 64:
            raise ValueError("root term limit must be an integer between 0 and 64")
        if self.hierarchy is None or limit == 0:
            return ()
        descriptor = self.descriptors.descriptors[self.hierarchy.root_owner_id]
        features = self.search_index.vectorizer.get_feature_names_out()
        terms = [(str(features[column]), float(weight)) for column, weight in
                 zip(descriptor.indices, descriptor.data, strict=True)]
        terms.sort(key=lambda row: (-row[1], row[0]))
        return tuple(terms[:limit])

    @property
    def root_summary(self) -> str:
        return " ".join(term for term, _ in self.root_weighted_terms())

    def owner_for_ref(self, ref: EvidenceRef) -> str | None:
        """Attach a claim only when its exact span fits one existing leaf."""
        self.source.read(ref)
        for unit in self.units:
            if unit.char_start <= ref.start and ref.end <= unit.char_end:
                return self.owner_by_unit.get(unit.unit_id)
        return None


def compile_shared_space(indexes, frozen):
    """Retain AR geometry and reads; make lexical scores comparable across sources.

    Fit once on query-blind leaves. Preserve literal words (including one-letter
    names and stop words); rarity is determined by this corpus, not a stop list.
    Recompile the existing frozen max-pool descriptors in the shared space.
    Query-time routing still visits Owner nodes before ranking exposed leaves.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    rows = [(key, unit) for key, index in indexes.items() for unit in index.units]
    if not rows:
        return indexes, {'status': 'empty_leaf_inventory'}
    vectorizer = TfidfVectorizer(lowercase=True, strip_accents='unicode',
        stop_words=None, token_pattern=r'(?u)\b\w+\b', ngram_range=(1, 2), sublinear_tf=True)
    try:
        matrix = vectorizer.fit_transform(unit.semantic_text for _, unit in rows).tocsr()
    except ValueError as exc:
        if 'empty vocabulary' not in str(exc):
            raise
        return indexes, {'status': 'empty_literal_vocabulary'}
    module = frozen.ar('ar_p004_descriptor_ablation')
    compiled, offset = {}, 0
    for key, index in indexes.items():
        local = matrix[offset:offset + len(index.units)]
        offset += len(index.units)
        hierarchy = (replace(index.hierarchy, vectorizer=vectorizer, unit_matrix=local)
                     if index.hierarchy is not None else None)
        search = hierarchy or _FlatLeafIndex(index.units, vectorizer, local)
        descriptors = (module.build_owner_descriptor_plan(hierarchy, module.SUBTREE_SPARSE_MAX_POOL)
                       if hierarchy is not None else None)
        compiled[key] = replace(index, hierarchy=hierarchy, search_index=search,
                                descriptors=descriptors, indexing_reason='indexed')
    return compiled, {'status': 'shared_literal_space', 'leaf_count': len(rows),
                      'vocabulary_size': len(vectorizer.vocabulary_),
                      'basis_sha256': canonical_hash({
                          'features': vectorizer.get_feature_names_out().tolist(),
                          'idf': vectorizer.idf_.tolist()}),
                      'owner_geometry_changed': False, 'raw_read_geometry_changed': False}


@dataclass(frozen=True)
class CandidateBatch:
    # All exposed leaves after ranking, not a top-k that conceals scan pressure.
    refs: tuple[EvidenceRef, ...]
    unit_ids: tuple[str, ...]
    scores: tuple[float, ...]
    pressure: Mapping[str, int]
    stop_reason: str


@dataclass(frozen=True)
class ReadBatch:
    evidence: tuple[ReadEvidence, ...]
    unit_ids: tuple[str, ...]
    receipt: Mapping[str, Any]

    @property
    def cost(self) -> dict[str, int]:
        return {name: int(self.receipt[name]) for name in (
            "exact_spans_materialized", "raw_bytes_read", "evidence_tokens_read")}

    @property
    def reason(self) -> str:
        # The frozen receipt's `complete` means valid execution; a budget stop
        # is separate from whether every requested candidate was materialized.
        return str(self.receipt.get("budget_stop_reason", self.receipt["reason"]))


def _flat_leaf_index(units: Sequence[Any], semantic_config: Any) -> _FlatLeafIndex:
    """Mirror the frozen P003 encoder while omitting hierarchy construction.

    P003 does not expose its encoder separately.  Keep this parameter list
    identical to that frozen implementation; the parity test checks its fitted
    vocabulary, matrix and ranked scores against the actual Owner-on kernel.
    """
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    ordered = tuple(sorted(units, key=lambda row: row.unit_id))
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        stop_words="english",
        token_pattern=r"(?u)\b[\w'-]{2,}\b",
        ngram_range=(1, 2),
        min_df=1,
        max_features=semantic_config.max_features,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float64,
    )
    matrix = vectorizer.fit_transform(row.semantic_text for row in ordered).tocsr()
    if matrix.shape[1] == 0:
        raise ValueError("semantic Owner vector space is empty")
    return _FlatLeafIndex(ordered, vectorizer, matrix)


def _declared_metadata(source: SourceEvidence, contracts: ModuleType) -> Any:
    """Translate source declarations into the unchanged AR structure contract."""
    metadata = source.declared_metadata
    turns = metadata.turns
    if not turns and metadata.speaker is not None and not metadata.sessions:
        turns = (SourceTurn(0, len(source.raw_text), metadata.speaker, metadata.session_id),)
    declared_roles = tuple(anchor.value for anchor in metadata.anchors
                           if anchor.kind.casefold() in {"role", "speaker"})
    declared_times = tuple(anchor.value for anchor in metadata.anchors
                           if anchor.kind.casefold() in {"time", "temporal"})
    roles = tuple(dict.fromkeys(value for value in
                  (metadata.speaker, *(turn.speaker for turn in turns), *declared_roles)
                  if value is not None))
    times = tuple(dict.fromkeys(value for value in
                  (metadata.time, *(session.time for session in metadata.sessions), *declared_times)
                  if value is not None))
    boundaries = []
    sessions = []
    # Session-only sources still use D009's prose parser: a session is not a
    # declaration that an entire multi-paragraph document is one dialogue turn.
    # Its declarations remain in SourceEvidence and the Reader metadata.
    if turns:
        for number, session in enumerate(metadata.sessions):
            boundary_id = "source-session-" + canonical_hash((number, session.session_id))[:24]
            sessions.append((session.start, session.end, session.session_id, boundary_id))
            boundaries.append(contracts.DeclaredBoundary(
                boundary_id, "session", session.start, session.end,
                declared_time=session.time if session.time is not None else metadata.time))
        if not sessions and (metadata.session_id is not None or metadata.time is not None):
            boundary_id = "source-session-" + canonical_hash(metadata.session_id)[:24]
            sessions.append((0, len(source.raw_text), metadata.session_id, boundary_id))
            boundaries.append(contracts.DeclaredBoundary(
                boundary_id, "session", 0, len(source.raw_text), declared_time=metadata.time))
        for number, turn in enumerate(turns):
            parent = next((boundary_id for start, end, session_id, boundary_id in sessions
                           if start <= turn.start and turn.end <= end
                           and (turn.session_id is None or turn.session_id == session_id)), None)
            boundaries.append(contracts.DeclaredBoundary(
                f"source-turn-{number}", "turn", turn.start, turn.end,
                parent_boundary_id=parent,
                declared_role=turn.speaker if turn.speaker is not None else metadata.speaker))
    return contracts.SourceDeclaredMetadata(source_roles=roles, source_times=times,
                                            boundaries=tuple(boundaries))


class AROwnerKernel:
    """Use D009 -> P003 -> normalized P005 route -> P006 exact read."""

    def __init__(self, frozen: FrozenARModules, *, owner_enabled: bool = True,
                 config: OwnerConfig = OwnerConfig()):
        if type(owner_enabled) is not bool:
            raise ValueError("owner_enabled must be a boolean")
        self.frozen = frozen
        self.owner_enabled = owner_enabled
        self.config = config

    def build_source(self, source: SourceEvidence, *,
                     owner_enabled: bool | None = None) -> SourceIndex:
        enabled = self.owner_enabled if owner_enabled is None else owner_enabled
        if type(enabled) is not bool:
            raise ValueError("owner_enabled must be a boolean")
        contracts = self.frozen.ar("contracts")
        semantic = self.frozen.ar("ar_p003_semantic_owner")
        # The core accepts a restricted identifier alphabet.  This private
        # deterministic alias supports arbitrary external IDs without changing
        # their public provenance: every EvidenceRef uses SourceEvidence.ref.
        ar_source_id = "fusion-source-" + canonical_hash(source.key)
        observation_id = "fusion-observation-" + canonical_hash(
            (source.key, source.text_sha256, asdict(source.declared_metadata)))
        observation = contracts.ObservationContext(
            observation_id=observation_id,
            address=contracts.SourceAddress(
                source_id=ar_source_id,
                source_version=source.source_version,
                char_start=0,
                char_end=len(source.raw_text),
                text_sha256=source.text_sha256,
            ),
            sequence=source.sequence,
            raw_text=source.raw_text,
            source_declared_metadata=_declared_metadata(source, contracts),
        )
        if hasattr(source, 'available_spans'):
            from .availability import partial_boundaries
            observation = replace(observation, source_declared_metadata=partial_boundaries(
                source, contracts, self.frozen.ar('span_substrate')))
        from .span_index import build_indexed_substrate
        substrate = build_indexed_substrate(self.frozen.ar("span_substrate"), observation)
        leaves = semantic.build_semantic_leaf_units(substrate)
        if hasattr(source, 'available_spans'):
            from .availability import is_available
            leaves = tuple(u for u in leaves if is_available(source, source.ref(u.char_start, u.char_end)))
        config = semantic.SparseSemanticOwnerConfig(
            max_leaf_units=self.config.leaf_capacity,
            min_child_units=self.config.min_child_units,
        )
        hierarchy = None
        descriptors = None
        indexing_reason = "indexed"
        owner_by_unit: dict[str, str] = {}
        try:
            if not leaves:
                raise ValueError('semantic Owner vector space is empty')
            search_index = (semantic.build_sparse_semantic_owner_hierarchy(leaves, config)
                            if enabled else _flat_leaf_index(leaves, config))
        except ValueError as exc:
            # Handle only this known encoder boundary. All structural, hash and
            # configuration failures continue to propagate without a fallback.
            if "empty vocabulary" not in str(exc) and str(exc) != "semantic Owner vector space is empty":
                raise
            search_index = _UnindexedLeafIndex(tuple(sorted(leaves, key=lambda row: row.unit_id)))
            indexing_reason = "unindexed_empty_vocabulary"
        if enabled and indexing_reason == "indexed":
            hierarchy = search_index
            descriptors = self.frozen.ar("ar_p005_normalized_max").build_normalized_max_descriptor_plan(hierarchy)
            for owner_id, node in hierarchy.nodes.items():
                for unit_id in node.direct_unit_ids:
                    if unit_id in owner_by_unit:
                        raise ValueError("frozen Owner assignment is not exclusive")
                    owner_by_unit[unit_id] = owner_id
            if set(owner_by_unit) != {leaf.unit_id for leaf in leaves}:
                raise ValueError("frozen Owner assignment does not cover every leaf")
        ref_by_unit: dict[str, EvidenceRef] = {}
        read_cost_by_unit: dict[str, LeafReadCost] = {}
        encoding = self.frozen.ar("ar_p006_pair_family")._ENCODING
        encoding_name = str(getattr(encoding, "name", type(encoding).__name__))
        for unit in search_index.units:
            ref = source.ref(unit.char_start, unit.char_end)
            if ref.span_sha256 != unit.text_sha256:
                raise ValueError("frozen semantic leaf does not bind exact source text")
            ref_by_unit[unit.unit_id] = ref
            text = source.read(ref)
            read_cost_by_unit[unit.unit_id] = LeafReadCost(
                raw_bytes=len(text.encode("utf-8")),
                evidence_tokens=len(encoding.encode(text, disallowed_special=())),
                text_sha256=ref.span_sha256,
                frozen_address_upper_bound=len(text) * 4,
            )
        ledger_sha256 = _read_cost_ledger_hash(
            source.key, source.text_sha256, encoding_name, read_cost_by_unit)
        return SourceIndex(
            source=source,
            ar_source_id=ar_source_id,
            units=search_index.units,
            ref_by_unit=MappingProxyType(ref_by_unit),
            read_cost_by_unit=MappingProxyType(read_cost_by_unit),
            read_cost_ledger_sha256=ledger_sha256,
            read_cost_encoding=encoding_name,
            owner_by_unit=owner_by_unit,
            owner_enabled=enabled,
            substrate=substrate,
            search_index=search_index,
            hierarchy=hierarchy,
            descriptors=descriptors,
            indexing_reason=indexing_reason,
        )

    def discover(self, index: SourceIndex, query: str, *,
                 max_owner_visits: int = 12,
                 max_child_routes_per_owner: int = 1,
                 force_flat: bool = False) -> CandidateBatch:
        if not query.strip():
            raise ValueError("candidate discovery requires a nonblank query")
        if type(max_owner_visits) is not int or max_owner_visits < 0:
            raise ValueError("max_owner_visits must be a non-negative exact integer")
        if (type(max_child_routes_per_owner) is not int
                or max_child_routes_per_owner < 1):
            raise ValueError("max_child_routes_per_owner must be a positive exact integer")
        if type(force_flat) is not bool:
            raise ValueError("force_flat must be a boolean")
        pressure = {
            "candidate_before_owner": len(index.units),
            "candidate_after_owner": 0,
            "candidate_units_scored": 0,
            "owner_visit_count": 0,
            "child_descriptor_exposure_events": 0,
            "unique_child_descriptors_exposed": 0,
        }
        if index.indexing_reason == "unindexed_empty_vocabulary":
            pressure["candidate_after_owner"] = len(index.units)
            pressure["unindexed_candidate_units_exposed"] = len(index.units)
            return CandidateBatch(tuple(index.ref_by_unit[unit_id] for unit_id in index.unit_ids),
                                  index.unit_ids, (0.0,) * len(index.units), pressure,
                                  index.indexing_reason)
        if index.owner_enabled and index.hierarchy is not None and not force_flat:
            if max_owner_visits == 0:
                return CandidateBatch((), (), (), pressure, "owner_visit_budget")
            route = self.frozen.ar(
                "ar_p004_descriptor_ablation").route_owner_descriptor_plan(
                    index.hierarchy, index.descriptors, query,
                    max_owner_visits=max_owner_visits,
                    max_child_routes_per_owner=max_child_routes_per_owner,
                )
            candidate_ids = route.exposed_unit_ids
            pressure.update(
                owner_visit_count=route.owner_visit_count,
                child_descriptor_exposure_events=route.child_descriptor_exposure_events,
                unique_child_descriptors_exposed=route.unique_child_descriptors_exposed,
            )
            stop_reason = route.stop_reason
        else:
            candidate_ids = index.unit_ids
            stop_reason = ("bounded_flat_fallback" if force_flat and index.owner_enabled
                           else "flat_leaf_inventory_exhausted")
            if force_flat and index.owner_enabled:
                pressure["flat_fallbacks"] = 1
        pressure["candidate_after_owner"] = len(candidate_ids)
        pressure["candidate_units_scored"] = len(candidate_ids)
        ranked = self.frozen.ar("ar_p006_pair_family")._rank_candidate_units(
            index.search_index, query, candidate_ids) if candidate_ids else ()
        ordered_ids = tuple(unit_id for unit_id, _ in ranked)
        # Reuse refs formed during construction: discovery must not hash or
        # slice all raw candidates again merely to expose their addresses.
        refs = tuple(index.ref_by_unit[unit_id] for unit_id in ordered_ids)
        return CandidateBatch(refs, ordered_ids, tuple(score for _, score in ranked),
                              pressure, stop_reason)

    def rescore_exposed(self, index, query, unit_ids):
        """Rerank an already exposed frontier without charging another Owner visit."""
        if not set(unit_ids).issubset(index.ref_by_unit):
            raise ValueError('cached frontier contains an unknown unit')
        ranked = (tuple((unit, 0.0) for unit in unit_ids)
                  if index.indexing_reason == 'unindexed_empty_vocabulary' else
                  self.frozen.ar('ar_p006_pair_family')._rank_candidate_units(
                      index.search_index, query, unit_ids))
        ids = tuple(unit for unit, _ in ranked)
        return CandidateBatch(tuple(index.ref_by_unit[u] for u in ids), ids,
                              tuple(score for _, score in ranked),
                              {'owner_visit_count': 0, 'cached_frontier_rescored': len(ids)},
                              'cached_frontier')

    def materialize(self, index: SourceIndex, ordered_unit_ids: Sequence[str], *,
                    budget: ReadBudget = ReadBudget()) -> ReadBatch:
        source_hashes = {ref.source_sha256 for ref in index.ref_by_unit.values()}
        if (len(source_hashes) != 1
                or _read_cost_ledger_hash(
                    index.source.key, next(iter(source_hashes)),
                    index.read_cost_encoding, index.read_cost_by_unit)
                != index.read_cost_ledger_sha256):
            raise ValueError("leaf read cost ledger hash mismatch")
        ordered_unique = tuple(dict.fromkeys(ordered_unit_ids))
        unknown = [unit_id for unit_id in ordered_unique
                   if unit_id not in index.read_cost_by_unit]
        if unknown:
            raise ValueError("addressed read requested an unknown leaf")
        admitted: list[str] = []
        exact_bytes = exact_tokens = 0
        stop_reason = "ordered_candidates_exhausted"
        for unit_id in ordered_unique:
            if len(admitted) >= budget.max_exact_spans_materialized:
                stop_reason = "exact_span_cap_reached_before_materialization"
                break
            cost = index.read_cost_by_unit[unit_id]
            if (exact_bytes + cost.raw_bytes > budget.max_raw_bytes_read
                    or exact_tokens + cost.evidence_tokens
                    > budget.max_evidence_tokens_read):
                stop_reason = "exact_leaf_cost_budget_stopped_before_materialization"
                break
            admitted.append(unit_id)
            exact_bytes += cost.raw_bytes
            exact_tokens += cost.evidence_tokens
        rejected = len(ordered_unique) - len(admitted)
        if not admitted:
            payload = {
                "complete": True,
                "reason": "complete",
                "materialized_unit_ids": [],
                "exact_spans_materialized": 0,
                "raw_bytes_read": 0,
                "evidence_tokens_read": 0,
                "budget_rejected_unit_count": rejected,
                "budget_stop_reason": stop_reason,
                "ordered_unique_unit_count": len(ordered_unique),
                "raw_materialization_stopped_at_budget": bool(rejected),
                "budget": asdict(budget),
                "admission": "query_blind_exact_leaf_cost_ledger_v1",
                "read_cost_ledger_sha256": index.read_cost_ledger_sha256,
                "read_cost_encoding": index.read_cost_encoding,
                "frozen_core_called": False,
            }
            return ReadBatch((), (), {
                **payload, "receipt_sha256": canonical_hash(payload)})
        # The exact ledger proves the external budget before this call.  Give
        # unchanged frozen P006 enough internal worst-case envelope to pass its
        # address-only chars*4 preflight, then verify its measured receipt
        # against the ledger and the caller's real budget.
        internal_upper_bound = sum(
            index.read_cost_by_unit[unit_id].frozen_address_upper_bound
            for unit_id in admitted)
        active_budget = self.frozen.ar("ar_p002_claim_bridge").ActiveReadBudget(
            budget_id=budget.budget_id,
            max_exact_spans_materialized=len(admitted),
            max_raw_bytes_read=internal_upper_bound,
            max_evidence_tokens_read=internal_upper_bound,
        )
        frozen_receipt = self.frozen.ar("ar_p006_pair_family")._exact_read_receipt(
            hierarchy=index.search_index,
            raw_source=index.source.raw_text,
            ordered_unit_ids=admitted,
            budget=active_budget,
        )
        if not frozen_receipt["complete"]:
            raise ValueError(f"frozen exact read failed: {frozen_receipt['reason']}")
        unit_ids = tuple(frozen_receipt["materialized_unit_ids"])
        if (unit_ids != tuple(admitted)
                or int(frozen_receipt["raw_bytes_read"]) != exact_bytes
                or int(frozen_receipt["evidence_tokens_read"]) != exact_tokens
                or exact_bytes > budget.max_raw_bytes_read
                or exact_tokens > budget.max_evidence_tokens_read):
            raise ValueError("frozen exact read differs from the bound leaf cost ledger")
        evidence: list[ReadEvidence] = []
        for unit_id in unit_ids:
            ref = index.ref_by_unit[unit_id]
            evidence.append(ReadEvidence(
                ref=ref,
                text=index.source.read(ref),
                owner_id=index.owner_by_unit.get(unit_id),
                declared_metadata=index.source.metadata_for_ref(ref),
            ))
        payload = {
            "complete": True,
            "reason": "complete",
            "materialized_unit_ids": list(unit_ids),
            "exact_spans_materialized": len(unit_ids),
            "raw_bytes_read": exact_bytes,
            "evidence_tokens_read": exact_tokens,
            "budget_rejected_unit_count": rejected,
            "budget_stop_reason": stop_reason,
            "ordered_unique_unit_count": len(ordered_unique),
            "raw_materialization_stopped_at_budget": bool(rejected),
            "budget": asdict(budget),
            "admission": "query_blind_exact_leaf_cost_ledger_v1",
            "read_cost_ledger_sha256": index.read_cost_ledger_sha256,
            "read_cost_encoding": index.read_cost_encoding,
            "frozen_core_called": True,
            "frozen_receipt_sha256": frozen_receipt["receipt_sha256"],
            "frozen_internal_safety_envelope": {
                "max_raw_bytes_read": internal_upper_bound,
                "max_evidence_tokens_read": internal_upper_bound,
            },
        }
        receipt = {**payload, "receipt_sha256": canonical_hash(payload)}
        return ReadBatch(tuple(evidence), unit_ids, receipt)
