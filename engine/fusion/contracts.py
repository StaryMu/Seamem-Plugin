"""Task-neutral, exact-source contracts for the fusion component."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
from functools import cached_property
import json
from typing import Mapping


def text_hash(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def canonical_hash(value: object) -> str:
    return text_hash(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                separators=(",", ":")))


def _optional_metadata_text(value: str | None) -> None:
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError("declared metadata text must be nonblank or None")


def _metadata_span(start: int, end: int) -> None:
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError("declared metadata needs a nonempty exact character span")


@dataclass(frozen=True)
class SourceSession:
    session_id: str
    start: int
    end: int
    time: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ValueError("declared session requires an identity")
        _metadata_span(self.start, self.end)
        _optional_metadata_text(self.time)


@dataclass(frozen=True)
class SourceTurn:
    start: int
    end: int
    speaker: str | None = None
    session_id: str | None = None

    def __post_init__(self) -> None:
        _metadata_span(self.start, self.end)
        _optional_metadata_text(self.speaker)
        _optional_metadata_text(self.session_id)


@dataclass(frozen=True)
class DeclaredAnchor:
    """A source-declared value bound to an unchanged source interval.

    ``kind`` is an adapter-owned capability hint, not a benchmark label and not
    a semantic assertion made by the memory.  Resolvers may consume anchors
    they understand; unrelated tools must remain independent of them.
    """

    anchor_id: str
    kind: str
    value: str
    start: int
    end: int
    authority: str

    def __post_init__(self) -> None:
        for value in (self.anchor_id, self.kind, self.value, self.authority):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("declared anchor text must be nonblank")
        _metadata_span(self.start, self.end)


@dataclass(frozen=True)
class SourceMetadata:
    """Copied source declarations; offsets always address the unchanged raw text."""

    speaker: str | None = None
    session_id: str | None = None
    time: str | None = None
    sessions: tuple[SourceSession, ...] = ()
    turns: tuple[SourceTurn, ...] = ()
    anchors: tuple[DeclaredAnchor, ...] = ()

    def __post_init__(self) -> None:
        for value in (self.speaker, self.session_id, self.time):
            _optional_metadata_text(value)
        if (not isinstance(self.sessions, tuple) or not isinstance(self.turns, tuple)
                or not isinstance(self.anchors, tuple)
                or not all(isinstance(row, SourceSession) for row in self.sessions)
                or not all(isinstance(row, SourceTurn) for row in self.turns)
                or not all(isinstance(row, DeclaredAnchor) for row in self.anchors)):
            raise ValueError("declared metadata collections must contain typed immutable rows")
        if len({row.session_id for row in self.sessions}) != len(self.sessions):
            raise ValueError("duplicate declared session identity")
        if len({row.anchor_id for row in self.anchors}) != len(self.anchors):
            raise ValueError("duplicate declared anchor identity")
        for rows in (self.sessions, self.turns):
            ordered = sorted(rows, key=lambda row: (row.start, row.end))
            if any(left.end > right.start for left, right in zip(ordered, ordered[1:])):
                raise ValueError("declared sessions or turns overlap")


def source_metadata_from_dict(value: Mapping[str, object] | SourceMetadata | None) -> SourceMetadata:
    if value is None:
        return SourceMetadata()
    if isinstance(value, SourceMetadata):
        return value
    if not isinstance(value, Mapping) or set(value) - {
            "speaker", "session_id", "time", "sessions", "turns", "anchors"}:
        raise ValueError("unsupported source metadata fields")
    return SourceMetadata(
        speaker=value.get("speaker"), session_id=value.get("session_id"), time=value.get("time"),
        sessions=tuple(row if isinstance(row, SourceSession) else SourceSession(**row)
                       for row in value.get("sessions", ())),
        turns=tuple(row if isinstance(row, SourceTurn) else SourceTurn(**row)
                    for row in value.get("turns", ())),
        anchors=tuple(row if isinstance(row, DeclaredAnchor) else DeclaredAnchor(**row)
                      for row in value.get("anchors", ())),
    )


@dataclass(frozen=True)
class EvidenceRef:
    source_id: str
    source_version: int
    source_sha256: str
    start: int
    end: int
    span_sha256: str

    @property
    def source_key(self) -> tuple[str, int]:
        return self.source_id, self.source_version


@dataclass(frozen=True)
class SourceEvidence:
    source_id: str
    source_version: int
    raw_text: str
    sequence: int = 0
    declared_metadata: SourceMetadata = field(default_factory=SourceMetadata)

    def __post_init__(self) -> None:
        if not self.source_id or self.source_version < 1 or not self.raw_text.strip():
            raise ValueError("source requires identity, positive version and nonblank text")
        metadata = self.declared_metadata
        if not isinstance(metadata, SourceMetadata):
            raise ValueError("decode declared_metadata with source_metadata_from_dict")
        if any(row.end > len(self.raw_text)
               for row in (*metadata.sessions, *metadata.turns, *metadata.anchors)):
            raise ValueError("declared metadata span outside source")
        sessions = {row.session_id: row for row in metadata.sessions}
        for turn in metadata.turns:
            if sessions:
                parents = [session for session in sessions.values()
                           if session.start <= turn.start and turn.end <= session.end
                           and (turn.session_id is None or session.session_id == turn.session_id)]
                if len(parents) != 1:
                    raise ValueError("declared turn must fit exactly one declared session")
            elif turn.session_id is not None and turn.session_id != metadata.session_id:
                raise ValueError("declared turn references an unknown session")

    @property
    def key(self) -> tuple[str, int]:
        return self.source_id, self.source_version

    @cached_property
    def text_sha256(self) -> str:
        return text_hash(self.raw_text)

    def ref(self, start: int, end: int) -> EvidenceRef:
        if not 0 <= start < end <= len(self.raw_text):
            raise ValueError("source span outside bounds")
        return EvidenceRef(self.source_id, self.source_version, self.text_sha256,
                           start, end, text_hash(self.raw_text[start:end]))

    def read(self, ref: EvidenceRef) -> str:
        if ref.source_key != self.key or self.ref(ref.start, ref.end) != ref:
            raise ValueError("source reference does not match immutable evidence")
        return self.raw_text[ref.start:ref.end]

    def metadata_for_ref(self, ref: EvidenceRef) -> SourceMetadata:
        """Keep only overlapping declared structures, with original absolute offsets."""
        self.read(ref)
        metadata = self.declared_metadata
        return SourceMetadata(
            speaker=metadata.speaker, session_id=metadata.session_id, time=metadata.time,
            sessions=tuple(row for row in metadata.sessions
                           if row.start < ref.end and ref.start < row.end),
            turns=tuple(row for row in metadata.turns
                        if row.start < ref.end and ref.start < row.end),
            anchors=tuple(row for row in metadata.anchors
                          if row.start < ref.end and ref.start < row.end),
        )


@dataclass(frozen=True)
class TextSpan:
    start: int
    end: int


@dataclass(frozen=True)
class Claim:
    claim_id: str
    ref: EvidenceRef
    subject: TextSpan
    relation: TextSpan
    value: TextSpan
    subject_key: str
    relation_key: str
    value_key: str
    owner_id: str | None = None

    def validate(self, source: SourceEvidence) -> None:
        source.read(self.ref)
        spans = sorted((span.start, span.end) for span in
                       (self.subject, self.relation, self.value))
        if (not self.claim_id or not all((self.subject_key, self.relation_key, self.value_key))
                or any(not self.ref.start <= start < end <= self.ref.end
                       for start, end in spans)
                or any(left[1] > right[0] for left, right in zip(spans, spans[1:]))):
            raise ValueError("claim requires distinct exact component spans and keys")


@dataclass(frozen=True)
class RelationProposal:
    kind: str
    left_claim_id: str
    right_claim_id: str
    evidence_refs: tuple[EvidenceRef, ...]


@dataclass(frozen=True)
class Snapshot:
    sources: tuple[SourceEvidence, ...]
    claims: tuple[Claim, ...] = ()
    relation_proposals: tuple[RelationProposal, ...] = ()
    # Semantic producer coverage, not a host assertion of semantic correctness.
    complete_source_keys: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        sources = self.source_map
        if len(sources) != len(self.sources) or len(self.claim_map) != len(self.claims):
            raise ValueError("duplicate source or claim identity")
        if not set(self.complete_source_keys).issubset(sources):
            raise ValueError("coverage references unknown source")
        for claim in self.claims:
            if claim.ref.source_key not in sources:
                raise ValueError("claim references unknown source")
            claim.validate(sources[claim.ref.source_key])
        for proposal in self.relation_proposals:
            if (proposal.left_claim_id not in self.claim_map
                    or proposal.right_claim_id not in self.claim_map
                    or not proposal.evidence_refs):
                raise ValueError("relation lacks supported endpoints")
            for ref in proposal.evidence_refs:
                self.read(ref)

    @property
    def source_map(self) -> dict[tuple[str, int], SourceEvidence]:
        return {source.key: source for source in self.sources}

    @property
    def claim_map(self) -> dict[str, Claim]:
        return {claim.claim_id: claim for claim in self.claims}

    @cached_property
    def snapshot_hash(self) -> str:
        return canonical_hash(asdict(self))

    def read(self, ref: EvidenceRef) -> str:
        return self.source_map[ref.source_key].read(ref)


@dataclass(frozen=True)
class StatePolicyReceipt:
    policy_id: str
    authority: str
    # Actual source-declared order. Never populate this from query/LLM guesses.
    serial_by_source: Mapping[tuple[str, int], int]


@dataclass(frozen=True)
class ReadEvidence:
    ref: EvidenceRef
    text: str
    claim_ids: tuple[str, ...] = ()
    owner_id: str | None = None
    declared_metadata: SourceMetadata = field(default_factory=SourceMetadata)


@dataclass(frozen=True)
class DerivedUnit:
    """A reversible, provenance-bound tool conclusion.

    The conclusion is a proposal for Reader use.  Exact source witnesses remain
    authoritative, and the unit never rewrites source text or canonical keys.
    """

    derived_id: str
    capability: str
    conclusion: Mapping[str, object]
    witness_refs: tuple[EvidenceRef, ...]
    anchor_ids: tuple[str, ...] = ()
    producer: str = "tool_proposal"

    def __post_init__(self) -> None:
        if (not isinstance(self.derived_id, str) or not self.derived_id.strip()
                or not isinstance(self.capability, str) or not self.capability.strip()
                or not isinstance(self.conclusion, Mapping) or not self.conclusion
                or not self.witness_refs
                or len(set(self.witness_refs)) != len(self.witness_refs)
                or any(not isinstance(value, str) or not value.strip()
                       for value in (*self.anchor_ids, self.producer))):
            raise ValueError("derived unit requires capability, conclusion and exact witnesses")


@dataclass(frozen=True)
class VerifiedProof:
    """Replayable host proof, separate from reversible model proposals."""

    proof_id: str
    capability: str
    snapshot_hash: str
    question_sha256: str
    status: str
    conclusion: Mapping[str, object]
    witness_refs: tuple[EvidenceRef, ...]
    dependency_proof_ids: tuple[str, ...] = ()
    policy_receipt_sha256: str | None = None
    audit: Mapping[str, object] = field(default_factory=dict)
    proof_sha256: str = ""

    def __post_init__(self) -> None:
        statuses = {"certified", "provisional", "ambiguous", "unavailable"}
        if (not all(isinstance(value, str) and value.strip() for value in (
                self.proof_id, self.capability, self.snapshot_hash, self.question_sha256))
                or self.status not in statuses
                or not isinstance(self.conclusion, Mapping)
                or not isinstance(self.audit, Mapping)
                or len(set(self.witness_refs)) != len(self.witness_refs)
                or len(set(self.dependency_proof_ids)) != len(self.dependency_proof_ids)
                or any(not isinstance(value, str) or not value.strip()
                       for value in self.dependency_proof_ids)
                or self.policy_receipt_sha256 is not None
                and (not isinstance(self.policy_receipt_sha256, str)
                     or not self.policy_receipt_sha256.strip())
                or not isinstance(self.proof_sha256, str)):
            raise ValueError("invalid verified proof")


@dataclass(frozen=True)
class ToolResult:
    evidence: tuple[ReadEvidence, ...] = ()
    relation_ids: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()
    cost: Mapping[str, int] = field(default_factory=dict)
    reason: str = "complete"
    state_proof: Mapping[str, object] | None = None
    derived_units: tuple[DerivedUnit, ...] = ()
    relation_views: tuple[Mapping[str, object], ...] = ()
    verified_proofs: tuple[VerifiedProof, ...] = ()
