"""Directed, exact-evidence Family views over an immutable fusion snapshot.

A Family is a relationship proposal and an atomic reading unit.  Either endpoint
can retrieve its evidence; that does not invert the stored semantic direction.
``same_entity`` and ``predicate_alias`` are co-reading proposals, not canonical
key rewrites. An evidence-bound ``supersedes`` does not itself change Claim state.
"""
from __future__ import annotations

from collections import defaultdict, deque
from itertools import zip_longest
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Callable, Mapping, Sequence

from .contracts import (
    Claim, EvidenceRef, ReadEvidence, Snapshot, SourceEvidence, ToolResult, canonical_hash,
)


SUPPORTED_RELATION_KINDS = frozenset({
    "directed_join", "join", "supports", "contradicts", "supersedes",
    "same_entity", "predicate_alias",
})


def _bound(value: int, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < int(not allow_zero):
        raise ValueError(f"{name} must be a {'nonnegative' if allow_zero else 'positive'} integer")
    return value


def _unique_refs(refs: Sequence[EvidenceRef]) -> tuple[EvidenceRef, ...]:
    return tuple(dict.fromkeys(refs))


@dataclass(frozen=True)
class FamilyEdge:
    family_id: str
    kind: str
    left_claim_id: str
    right_claim_id: str
    evidence_refs: tuple[EvidenceRef, ...]
    owner_ids: tuple[str, ...]
    snapshot_hash: str
    origin: str


@dataclass(frozen=True, init=False)
class FamilyCatalog:
    """A bounded directed index; Off stops before relationship construction."""

    snapshot: Snapshot
    snapshot_hash: str
    enabled: bool
    edges: tuple[FamilyEdge, ...]
    truncated: bool
    by_left: Mapping[str, tuple[FamilyEdge, ...]]
    by_claim: Mapping[str, tuple[FamilyEdge, ...]]
    catalog_hash: str
    _claims: Mapping[str, Claim]
    _sources: Mapping[tuple[str, int], SourceEvidence]
    _join_by_subject: Mapping[str, tuple[str, ...]]
    _join_by_value: Mapping[str, tuple[str, ...]]
    _by_address: Mapping[tuple[str, str], tuple[str, ...]]
    _max_links_per_claim: int

    def __init__(self, snapshot: Snapshot, enabled: bool, edges: tuple[FamilyEdge, ...],
                 truncated: bool = False, *, max_links_per_claim: int = 64) -> None:
        snapshot_digest = snapshot.snapshot_hash
        grouped: dict[str, list[FamilyEdge]] = defaultdict(list)
        incident: dict[str, list[FamilyEdge]] = defaultdict(list)
        for edge in edges:
            grouped[edge.left_claim_id].append(edge)
            incident[edge.left_claim_id].append(edge)
            incident[edge.right_claim_id].append(edge)
        by_left = MappingProxyType({
            key: tuple(value) for key, value in grouped.items()
        })
        catalog_hash = canonical_hash({
            "snapshot_hash": snapshot_digest, "enabled": enabled,
            "edges": [asdict(edge) for edge in edges], "truncated": truncated,
            "lazy_exact_join": enabled, "lazy_same_address": enabled,
            "max_links_per_claim": max_links_per_claim,
        })
        join_by_subject: dict[str, list[str]] = defaultdict(list)
        join_by_value: dict[str, list[str]] = defaultdict(list)
        by_address = defaultdict(list)
        for claim in sorted(snapshot.claims if enabled else (), key=lambda row: row.claim_id):
            join_by_subject[claim.subject_key].append(claim.claim_id)
            join_by_value[claim.value_key].append(claim.claim_id)
            if enabled:
                by_address[(claim.subject_key, claim.relation_key)].append(claim.claim_id)
        for name, value in {
            "snapshot": snapshot, "snapshot_hash": snapshot_digest,
            "enabled": enabled, "edges": edges, "truncated": truncated,
            "by_left": by_left, "catalog_hash": catalog_hash,
            "by_claim": MappingProxyType({key: tuple(value) for key, value in incident.items()}),
            "_claims": MappingProxyType(snapshot.claim_map),
            "_sources": MappingProxyType(snapshot.source_map),
            "_join_by_subject": MappingProxyType({
                key: tuple(value) for key, value in join_by_subject.items()}),
            "_join_by_value": MappingProxyType({
                key: tuple(value) for key, value in join_by_value.items()}),
            "_by_address": MappingProxyType({key: tuple(value) for key, value in by_address.items()}),
            "_max_links_per_claim": max_links_per_claim,
        }.items():
            object.__setattr__(self, name, value)

    @classmethod
    def build(cls, snapshot: Snapshot, *, enabled: bool = True,
              max_links_per_claim: int = 64, max_total_links: int = 100_000) -> FamilyCatalog:
        if not isinstance(enabled, bool):
            raise ValueError("Family enabled must be a boolean")
        if not enabled:
            # No pair enumeration, proposal admission or derived index in Off.
            return cls(snapshot, False, (), max_links_per_claim=max_links_per_claim)
        _bound(max_links_per_claim, "max_links_per_claim")
        _bound(max_total_links, "max_total_links")
        claims = snapshot.claim_map
        sources = snapshot.source_map
        snapshot_digest = snapshot.snapshot_hash
        edges: dict[tuple[str, str, str], FamilyEdge] = {}
        count_by_left: dict[str, int] = defaultdict(int)
        truncated = False

        def admit(kind: str, left_id: str, right_id: str,
                  supporting_refs: tuple[EvidenceRef, ...], origin: str) -> None:
            nonlocal truncated
            if not isinstance(kind, str) or kind not in SUPPORTED_RELATION_KINDS:
                raise ValueError(f"unsupported relation proposal kind: {kind}")
            kind = "directed_join" if kind == "join" else kind
            if left_id == right_id or left_id not in claims or right_id not in claims:
                raise ValueError("Family requires two distinct existing Claim endpoints")
            left, right = claims[left_id], claims[right_id]
            if kind == "directed_join" and left.value_key != right.subject_key:
                raise ValueError("directed join must bind left value to right subject")
            # Endpoint evidence is compulsory, in addition to the producer's
            # supporting citations.  A valid citation is not semantic proof.
            refs = _unique_refs((left.ref, right.ref, *supporting_refs))
            for ref in refs:
                if not isinstance(ref, EvidenceRef):
                    raise ValueError("Family support must contain EvidenceRef objects")
                source = sources.get(ref.source_key)
                if source is None or source.ref(ref.start, ref.end) != ref:
                    raise ValueError("Family support is not bound to this snapshot")
            key = kind, left_id, right_id
            previous = edges.get(key)
            if previous is not None:
                refs = _unique_refs((*previous.evidence_refs, *refs))
                origin = previous.origin
                if refs == previous.evidence_refs:
                    return
            elif count_by_left[left_id] >= max_links_per_claim or len(edges) >= max_total_links:
                truncated = True
                return
            identity = {
                "snapshot_hash": snapshot_digest, "kind": kind,
                "left_claim_id": left_id, "right_claim_id": right_id,
                "evidence_refs": [asdict(ref) for ref in refs], "origin": origin,
            }
            owners = tuple(sorted({owner for owner in (left.owner_id, right.owner_id) if owner}))
            edges[key] = FamilyEdge(
                "family:" + canonical_hash(identity), kind, left_id, right_id,
                refs, owners, snapshot_digest, origin,
            )
            if previous is None:
                count_by_left[left_id] += 1

        # Admit explicit proposals first so bounded automatic fan-out cannot
        # silently displace their supporting evidence.
        for proposal in sorted(snapshot.relation_proposals, key=lambda row: (
                row.left_claim_id, row.right_claim_id, row.kind)):
            if not proposal.evidence_refs:
                raise ValueError("an explicit relation proposal requires source evidence")
            admit(proposal.kind, proposal.left_claim_id, proposal.right_claim_id,
                  proposal.evidence_refs, "producer_proposal")
        return cls(snapshot, True, tuple(edges[key] for key in sorted(edges)), truncated,
                   max_links_per_claim=max_links_per_claim)

    def _lazy_join_edge(self, left_id: str, right_id: str) -> FamilyEdge:
        left, right = self._claims[left_id], self._claims[right_id]
        if left_id == right_id or left.value_key != right.subject_key:
            raise ValueError("lazy join endpoints do not share an exact key")
        refs = _unique_refs((left.ref, right.ref))
        identity = {
            "snapshot_hash": self.snapshot_hash, "kind": "directed_join",
            "left_claim_id": left_id, "right_claim_id": right_id,
            "evidence_refs": [asdict(ref) for ref in refs], "origin": "exact_key_candidate",
        }
        owners = tuple(sorted({owner for owner in (left.owner_id, right.owner_id) if owner}))
        return FamilyEdge("family:" + canonical_hash(identity), "directed_join", left_id,
                          right_id, refs, owners, self.snapshot_hash, "exact_key_candidate")

    def _incident_edges(self, claim_id: str) -> tuple[FamilyEdge, ...]:
        explicit = list(self.by_claim.get(claim_id, ()))
        claim = self._claims[claim_id]
        pairs = []
        pairs.extend((claim_id, right_id)
                     for right_id in self._join_by_subject.get(claim.value_key, ())
                     if right_id != claim_id)
        pairs.extend((left_id, claim_id)
                     for left_id in self._join_by_value.get(claim.subject_key, ())
                     if left_id != claim_id)
        existing = {(edge.kind, edge.left_claim_id, edge.right_claim_id) for edge in explicit}
        neighbors = self._by_address.get((claim.subject_key, claim.relation_key), ())
        co_reads, joins = [], []
        for other in neighbors[:self._max_links_per_claim + 1]:
            if other != claim_id:
                co_reads.append(self._same_address_edge(claim_id, other))
        for left_id, right_id in sorted(set(pairs))[:self._max_links_per_claim]:
            if ("directed_join", left_id, right_id) not in existing:
                joins.append(self._lazy_join_edge(left_id, right_id))
        # Share the existing automatic fan-out cap between the two candidate
        # types, so competing values cannot crowd out the next relation hop.
        automatic = [edge for pair in zip_longest(co_reads, joins) for edge in pair if edge is not None]
        explicit.extend(automatic[:self._max_links_per_claim])
        # Producer relations remain ahead of lazy lexical candidates.
        return tuple(sorted(explicit, key=lambda edge: (
            edge.origin != "producer_proposal", edge.family_id)))

    def _same_address_edge(self, left_id, right_id):
        """Co-read related records; neither identity nor replacement proof."""
        left_id, right_id = sorted((left_id, right_id))
        left, right = self._claims[left_id], self._claims[right_id]
        if left_id == right_id or (left.subject_key, left.relation_key) != (right.subject_key, right.relation_key):
            raise ValueError('same-address candidate requires matching stored addresses')
        refs = _unique_refs((left.ref, right.ref))
        owners = tuple(sorted({x for x in (left.owner_id, right.owner_id) if x}))
        body = {'snapshot_hash': self.snapshot_hash, 'left': left_id, 'right': right_id,
                'origin': 'same_address_candidate', 'refs': [asdict(r) for r in refs]}
        return FamilyEdge('family:' + canonical_hash(body), 'co_read', left_id, right_id,
                          refs, owners, self.snapshot_hash, 'same_address_candidate')

    def _lazy_join_truncated(self, claim_id: str) -> bool:
        claim = self._claims[claim_id]
        pairs = {(claim_id, right_id)
                 for right_id in self._join_by_subject.get(claim.value_key, ())
                 if right_id != claim_id}
        pairs.update((left_id, claim_id)
                     for left_id in self._join_by_value.get(claim.subject_key, ())
                     if left_id != claim_id)
        address_count = len(self._by_address.get((claim.subject_key, claim.relation_key), ())) - 1
        return len(pairs) + max(0, address_count) > self._max_links_per_claim

    def expandable_claim_ids(self, claim_ids: Sequence[str]) -> tuple[str, ...]:
        """Return visible Claim IDs that currently have an incident Family.

        This is a read-only query-time precondition.  It includes both admitted
        producer relations and deterministic lazy exact-key joins, so hiding the
        tool cannot suppress an executable Family edge.
        """
        if isinstance(claim_ids, (str, bytes)):
            raise ValueError("Family precondition requires Claim IDs")
        seeds = tuple(dict.fromkeys(claim_ids))
        if any(not isinstance(item, str) or item not in self._claims for item in seeds):
            raise ValueError("Family precondition contains an unknown Claim")
        if not self.enabled:
            return ()
        return tuple(item for item in seeds if self._incident_edges(item))

    def validate_relation_view(self, row: Mapping[str, object]) -> bool:
        if not self.enabled:
            return False
        try:
            payload = dict(row)
            payload["evidence_refs"] = tuple(
                ref if isinstance(ref, EvidenceRef) else EvidenceRef(**ref)
                for ref in payload["evidence_refs"])
            payload["owner_ids"] = tuple(payload["owner_ids"])
            edge = FamilyEdge(**payload)
            if edge.snapshot_hash != self.snapshot_hash:
                return False
            known = {item.family_id: item for item in self.edges}.get(edge.family_id)
            if known is not None:
                return known == edge
            if edge.origin == 'same_address_candidate' and edge.kind == 'co_read':
                return self.enabled and self._same_address_edge(edge.left_claim_id, edge.right_claim_id) == edge
            if edge.origin != "exact_key_candidate" or edge.kind != "directed_join":
                return False
            return self._lazy_join_edge(edge.left_claim_id, edge.right_claim_id) == edge
        except (KeyError, TypeError, ValueError):
            return False

    def expand(self, seed_claim_ids: Sequence[str], *, max_hops: int = 2,
               max_families: int = 16, max_claims: int = 24, max_bytes: int = 12_000,
               max_reads: int = 64, max_tokens: int | None = None,
               token_counter: Callable[[str], int] | None = None,
               admitted_evidence: Sequence[ReadEvidence] = ()) -> ToolResult:
        """Read incident Families from either endpoint without reversing logic.

        Budget accounting includes unsuccessful read attempts.  Previously
        admitted exact spans are shared across views; failure never emits only
        half of a newly admitted Family.
        """
        empty_cost = {"family_candidates": 0, "families_activated": 0,
                      "read_events": 0, "evidence_bytes": 0, "read_bytes": 0,
                      "read_tokens": 0, "claims_admitted": 0}
        if not self.enabled:
            return ToolResult(cost=empty_cost, reason="family_disabled")
        for name, value in (("max_hops", max_hops), ("max_families", max_families),
                            ("max_claims", max_claims), ("max_bytes", max_bytes),
                            ("max_reads", max_reads)):
            _bound(value, name, allow_zero=True)
        if (max_tokens is None) != (token_counter is None):
            raise ValueError("max_tokens and token_counter must be supplied together")
        if max_tokens is not None:
            _bound(max_tokens, "max_tokens", allow_zero=True)
            if not callable(token_counter):
                raise ValueError("token_counter must be callable")

        def tokens(text: str) -> int:
            return 0 if token_counter is None else _bound(
                token_counter(text), "token count", allow_zero=True)
        # Snapshot contracts and this catalog are immutable.  Capture their
        # address maps at build time; a query validates only the sources it
        # actually reads instead of serializing the entire corpus again.
        claims = self._claims
        sources = self._sources
        seeds = tuple(dict.fromkeys(seed_claim_ids))
        unknown = tuple(f"unknown_seed:{item}" for item in seeds if item not in claims)
        unresolved = list(unknown)
        if self.truncated:
            unresolved.append("family_catalog_truncated")
        queue = deque((item, 0) for item in seeds if item in claims)
        best_depth = {item: 0 for item in seeds if item in claims}
        attempted: set[str] = set()
        evidence: dict[EvidenceRef, ReadEvidence] = {}
        for item in admitted_evidence:
            if not isinstance(item, ReadEvidence) or self.snapshot.read(item.ref) != item.text:
                raise ValueError("admitted Family evidence must bind this snapshot")
            evidence[item.ref] = item
        admitted_claims: set[str] = {
            claim_id for item in evidence.values() for claim_id in item.claim_ids
            if claim_id in claims
        }
        activated: list[str] = []
        activated_edges: list[FamilyEdge] = []
        cost = dict(empty_cost)
        while queue:
            anchor_id, depth = queue.popleft()
            if self._lazy_join_truncated(anchor_id):
                unresolved.append(f"family_join_candidates_truncated:{anchor_id}")
            if depth >= max_hops:
                if any(edge.family_id not in attempted for edge in self._incident_edges(anchor_id)):
                    unresolved.append(f"family_hop_budget:{anchor_id}")
                continue
            for edge in self._incident_edges(anchor_id):
                if edge.family_id in attempted:
                    continue
                attempted.add(edge.family_id)
                cost["family_candidates"] += 1
                if len(activated) >= max_families:
                    unresolved.append("family_activation_budget")
                    continue
                member_ids = (edge.left_claim_id, edge.right_claim_id)
                proposed_claims = admitted_claims | set(member_ids)
                missing_refs = tuple(ref for ref in edge.evidence_refs if ref not in evidence)
                raw_spans = tuple(sources[ref.source_key].raw_text[ref.start:ref.end]
                                  for ref in missing_refs)
                required_bytes = sum(len(text.encode("utf-8")) for text in raw_spans)
                required_tokens = sum(tokens(text) for text in raw_spans)
                if (len(proposed_claims) > max_claims
                        or cost["read_events"] + len(missing_refs) > max_reads
                        or cost["read_bytes"] + required_bytes > max_bytes
                        or (max_tokens is not None
                            and cost["read_tokens"] + required_tokens > max_tokens)):
                    unresolved.append(f"family_read_budget:{edge.family_id}")
                    continue
                pending: dict[EvidenceRef, ReadEvidence] = {}
                failed = False
                for ref in missing_refs:
                    cost["read_events"] += 1
                    try:
                        text = sources[ref.source_key].read(ref)
                    except (KeyError, ValueError):
                        unresolved.append(f"family_evidence_invalid:{edge.family_id}")
                        failed = True
                        break
                    cost["evidence_bytes"] += len(text.encode("utf-8"))
                    cost["read_bytes"] += len(text.encode("utf-8"))
                    cost["read_tokens"] += tokens(text)
                    ref_claims = tuple(item for item in member_ids if claims[item].ref == ref)
                    owner_set = {claims[item].owner_id for item in ref_claims}
                    owner_id = next(iter(owner_set)) if len(owner_set) == 1 else None
                    pending[ref] = ReadEvidence(ref, text, ref_claims, owner_id)
                if failed:
                    continue
                evidence.update(pending)
                # A source span shared by several assertions keeps all IDs.
                for ref in edge.evidence_refs:
                    existing = evidence[ref]
                    ids = tuple(dict.fromkeys((*existing.claim_ids, *(
                        item for item in member_ids if claims[item].ref == ref))))
                    owners = {claims[item].owner_id for item in ids}
                    owner = next(iter(owners)) if len(owners) == 1 else None
                    evidence[ref] = ReadEvidence(ref, existing.text, ids, owner)
                admitted_claims = proposed_claims
                activated.append(edge.family_id)
                activated_edges.append(edge)
                next_id = (edge.right_claim_id if anchor_id == edge.left_claim_id
                           else edge.left_claim_id)
                if next_id not in best_depth or depth + 1 < best_depth[next_id]:
                    best_depth[next_id] = depth + 1
                    queue.append((next_id, depth + 1))
        cost["families_activated"] = len(activated)
        cost["claims_admitted"] = len(admitted_claims)
        activated_rows = tuple(asdict(edge) for edge in activated_edges)
        return ToolResult(tuple(evidence.values()), tuple(activated),
                          tuple(dict.fromkeys(unresolved)), cost,
                          "partial" if unresolved else ("complete" if activated else "no_family"),
                          relation_views=activated_rows)


def build_family_catalog(snapshot: Snapshot, *, enabled: bool = True,
                         max_links_per_claim: int = 64,
                         max_total_links: int = 100_000) -> FamilyCatalog:
    return FamilyCatalog.build(snapshot, enabled=enabled,
                               max_links_per_claim=max_links_per_claim,
                               max_total_links=max_total_links)
