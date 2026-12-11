"""Immutable query-blind graph view over exact fusion Claims."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import re
from typing import Mapping, Sequence

from .contracts import EvidenceRef, Snapshot, SourceEvidence, canonical_hash, text_hash


def normal_key(value: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", value.casefold(), flags=re.UNICODE))


def conservative_aliases(value: str) -> tuple[str, ...]:
    normalized = normal_key(value)
    tokens = normalized.split()
    aliases = [normalized]
    if len(tokens) > 1 and tokens[0] in {"a", "an", "the"}:
        aliases.append(" ".join(tokens[1:]))
    return tuple(dict.fromkeys(alias for alias in aliases if alias))


@dataclass(frozen=True)
class ObservationIssue:
    issue_id: str
    entity_key: str
    reason: str
    ordinal: int | None = None
    ref: EvidenceRef | None = None

    def __post_init__(self) -> None:
        if (not self.issue_id or not normal_key(self.entity_key) or not self.reason
                or self.ordinal is not None
                and (type(self.ordinal) is not int or self.ordinal < 0)):
            raise ValueError("invalid observation issue")


@dataclass(frozen=True)
class GraphClaim:
    claim_id: str
    subject: str
    relation: str
    value: str
    subject_key: str
    relation_key: str
    value_key: str
    ref: EvidenceRef
    exact_text: str
    record_id: str
    ordinal: int | None = None

    def __post_init__(self) -> None:
        if (not all((self.claim_id, self.subject, self.relation, self.value,
                     self.subject_key, self.relation_key, self.value_key,
                     self.exact_text, self.record_id))
                or text_hash(self.exact_text) != self.ref.span_sha256
                or self.record_id != self.ref.source_id
                or self.ordinal is not None
                and (type(self.ordinal) is not int or self.ordinal < 0)):
            raise ValueError("graph claim requires an exact immutable witness")

    def resolver_record(self) -> dict[str, object]:
        return {
            "claim_id": self.claim_id,
            "subject": self.subject,
            "relation": self.relation,
            "value": self.value,
            "subject_key": self.subject_key,
            "relation_key": self.relation_key,
            "value_key": self.value_key,
            "record_id": self.record_id,
            "serial": self.ordinal if self.ordinal is not None else 0,
            "order_declared": self.ordinal is not None,
            "exact_witness": {
                "exact_text": self.exact_text,
                "exact_text_sha256": self.ref.span_sha256,
                "record_id": self.record_id,
                "serial": self.ordinal,
                "evidence_ref": asdict(self.ref),
            },
        }


@dataclass(frozen=True)
class RelationDescriptor:
    relation_key: str
    direction: str
    observed_relation_surfaces: tuple[str, ...]
    masked_clause_witnesses: tuple[str, ...]

    def __post_init__(self) -> None:
        if (not normal_key(self.relation_key) or self.direction != "subject_to_value"
                or not self.observed_relation_surfaces or not self.masked_clause_witnesses):
            raise ValueError("relation descriptor requires query-blind store evidence")

    def resolver_record(self) -> dict[str, object]:
        return {
            "relation_key": self.relation_key,
            "direction": self.direction,
            "observed_relation_surfaces": list(self.observed_relation_surfaces),
            "masked_clause_witnesses": list(self.masked_clause_witnesses),
        }


@dataclass(frozen=True)
class EntityAlias:
    surface: str
    entity_key: str
    supporting_claim_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if (not normal_key(self.surface) or not normal_key(self.entity_key)
                or not self.supporting_claim_ids):
            raise ValueError("entity alias requires independent Claim support")


@dataclass(frozen=True)
class ClaimGraphView:
    snapshot_hash: str
    claims: tuple[GraphClaim, ...]
    relation_descriptors: tuple[RelationDescriptor, ...]
    entity_aliases: tuple[EntityAlias, ...]
    observation_issues: tuple[ObservationIssue, ...] = ()
    derivation: Mapping[str, object] = field(default_factory=dict)
    view_sha256: str = ""

    def __post_init__(self) -> None:
        if (not self.snapshot_hash or not self.claims
                or len({claim.claim_id for claim in self.claims}) != len(self.claims)
                or len({row.relation_key for row in self.relation_descriptors})
                != len(self.relation_descriptors)):
            raise ValueError("claim graph view is incomplete or duplicated")
        expected = canonical_hash(self.payload())
        if self.view_sha256 and self.view_sha256 != expected:
            raise ValueError("claim graph view hash mismatch")
        if not self.view_sha256:
            object.__setattr__(self, "view_sha256", expected)

    def payload(self) -> dict[str, object]:
        return {
            "snapshot_hash": self.snapshot_hash,
            "claims": [asdict(row) for row in self.claims],
            "relation_descriptors": [asdict(row) for row in self.relation_descriptors],
            "entity_aliases": [asdict(row) for row in self.entity_aliases],
            "observation_issues": [asdict(row) for row in self.observation_issues],
            "derivation": dict(self.derivation),
        }

    @property
    def claim_map(self) -> dict[str, GraphClaim]:
        return {claim.claim_id: claim for claim in self.claims}

    @property
    def descriptor_records(self) -> tuple[dict[str, object], ...]:
        return tuple(row.resolver_record() for row in self.relation_descriptors)

    def read(self, ref: EvidenceRef) -> str:
        matches = {claim.exact_text for claim in self.claims if claim.ref == ref}
        if len(matches) != 1:
            raise ValueError("evidence reference is not uniquely materialized")
        return next(iter(matches))


def _masked_frame(snapshot: Snapshot, claim) -> str:
    source = snapshot.source_map[claim.ref.source_key]
    components = (
        (claim.subject.start, "<SUBJECT>"),
        (claim.relation.start,
         source.raw_text[claim.relation.start:claim.relation.end]),
        (claim.value.start, "<VALUE>"),
    )
    return " ".join(display for _, display in sorted(components))


def _global_subject_names(source: SourceEvidence, claim, subject: str) -> tuple[str, ...]:
    """Expose names, keeping contextual surface-to-key bindings on GraphClaim.

    A source occurrence identifies its subject within that occurrence; it does
    not independently establish a reusable alias. Automatic global admission
    requires lexical agreement with the entity key or a matching identity
    explicitly declared for the containing source/turn. Unproven alternate
    names remain local, with their exact witness available for later resolution.
    """
    key_names = set(conservative_aliases(claim.subject_key))
    names = set(conservative_aliases(subject)) & key_names
    metadata = source.declared_metadata
    containing = [turn for turn in metadata.turns
                  if turn.start <= claim.ref.start and claim.ref.end <= turn.end]
    # A local declaration takes precedence over a document-level speaker.
    # Never borrow a speaker from an adjacent or partially overlapping turn.
    if containing:
        speaker = containing[0].speaker
    elif not metadata.turns:
        speaker = metadata.speaker
    else:
        speaker = None
    if speaker is not None and normal_key(speaker) == normal_key(claim.subject_key):
        names.update(conservative_aliases(speaker))
    return tuple(sorted(names))


def build_claim_graph_view(
    snapshot: Snapshot,
    observation_issues: Sequence[ObservationIssue] = (),
) -> ClaimGraphView:
    if not snapshot.claims:
        raise ValueError("claim graph requires admitted exact Claims")
    claims = []
    descriptors: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {"surfaces": set(), "frames": set()})
    subject_alias_support: dict[tuple[str, str], set[str]] = defaultdict(set)
    contextual_subject_bindings = 0
    for claim in snapshot.claims:
        source = snapshot.source_map[claim.ref.source_key]
        subject = source.raw_text[claim.subject.start:claim.subject.end]
        relation = source.raw_text[claim.relation.start:claim.relation.end]
        value = source.raw_text[claim.value.start:claim.value.end]
        claims.append(GraphClaim(
            claim.claim_id, subject, relation, value,
            claim.subject_key, claim.relation_key, claim.value_key,
            claim.ref, snapshot.read(claim.ref), claim.ref.source_id,
        ))
        descriptors[claim.relation_key]["surfaces"].add(relation)
        descriptors[claim.relation_key]["frames"].add(_masked_frame(snapshot, claim))
        names = _global_subject_names(source, claim, subject)
        if normal_key(subject) not in names:
            contextual_subject_bindings += 1
        for alias in names:
            subject_alias_support[(alias, claim.subject_key)].add(claim.claim_id)
    relation_rows = tuple(RelationDescriptor(
        key, "subject_to_value", tuple(sorted(values["surfaces"])),
        tuple(sorted(values["frames"])))
        for key, values in sorted(descriptors.items()))
    alias_rows = tuple(EntityAlias(surface, key, tuple(sorted(support)))
                       for (surface, key), support in sorted(subject_alias_support.items()))
    issues = tuple(sorted(
        observation_issues,
        key=lambda row: (row.issue_id, normal_key(row.entity_key), row.ordinal or -1),
    ))
    derivation = {
        "schema_id": "fusion_claim_graph_derivation_v2",
        "source": "snapshot_exact_claims",
        "claim_count": len(claims),
        "descriptor_count": len(relation_rows),
        "issue_count": len(issues),
        "query_blind": True,
        "entity_alias_policy": "literal_name_or_declared_identity_v1",
        "contextual_subject_bindings": contextual_subject_bindings,
    }
    return ClaimGraphView(snapshot.snapshot_hash, tuple(claims), relation_rows,
                          alias_rows, issues, derivation)


__all__ = [
    "ClaimGraphView", "EntityAlias", "GraphClaim", "ObservationIssue",
    "RelationDescriptor", "build_claim_graph_view", "conservative_aliases", "normal_key",
]
