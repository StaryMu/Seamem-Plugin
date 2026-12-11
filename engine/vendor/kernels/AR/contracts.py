"""Strict outer contracts for ``ar-expert-001``.

The evaluation envelope is a harness-only object.  Expert-facing requests bind
only raw observations, their provenance, the query, an output contract, and a
resource budget.  In particular, no dataset, task, metric, or gold-answer
field exists on :class:`ExpertRequest`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import re


OUTPUT_KINDS = frozenset(
    {"natural_language", "label_identifier", "summary", "ordered_list"}
)
DECLARED_BOUNDARY_KINDS = frozenset(
    {"session", "paragraph", "turn", "sentence"}
)
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{0,191}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def canonical_sha256(value: object) -> str:
    """Return a stable UTF-8 SHA-256 for JSON-compatible contract values."""

    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _require_identifier(value: str, label: str) -> None:
    if not _IDENTIFIER_RE.fullmatch(value):
        raise ValueError(f"{label} is not a bounded identifier")


def _require_optional_text(value: str | None, label: str) -> None:
    if value is not None and (not value.strip() or len(value) > 256):
        raise ValueError(f"{label} must be non-empty and at most 256 characters")


@dataclass(frozen=True, slots=True)
class DeclaredBoundary:
    """An exact structural boundary supplied by the source adapter.

    Roles and times are copied verbatim.  They are never inferred from text.
    ``parent_boundary_id=None`` places the boundary directly below the
    automatically-created document root.
    """

    boundary_id: str
    kind: str
    char_start: int
    char_end: int
    parent_boundary_id: str | None = None
    declared_role: str | None = None
    declared_time: str | None = None

    def __post_init__(self) -> None:
        _require_identifier(self.boundary_id, "boundary_id")
        if self.kind not in DECLARED_BOUNDARY_KINDS:
            raise ValueError("declared boundary kind is not supported")
        if self.char_start < 0 or self.char_end <= self.char_start:
            raise ValueError("declared boundary must be a non-empty exact span")
        if self.parent_boundary_id is not None:
            _require_identifier(self.parent_boundary_id, "parent_boundary_id")
            if self.parent_boundary_id == self.boundary_id:
                raise ValueError("declared boundary cannot parent itself")
        _require_optional_text(self.declared_role, "declared_role")
        _require_optional_text(self.declared_time, "declared_time")


@dataclass(frozen=True, slots=True)
class SourceDeclaredMetadata:
    """The complete metadata surface admitted into the raw substrate.

    The deliberately closed schema prevents adapters from smuggling inferred
    facts, relations, current-state labels, dataset names, or task labels into
    construction.
    """

    source_roles: tuple[str, ...] = ()
    source_times: tuple[str, ...] = ()
    boundaries: tuple[DeclaredBoundary, ...] = ()

    def __post_init__(self) -> None:
        if len(set(self.source_roles)) != len(self.source_roles):
            raise ValueError("source_roles must be unique")
        if len(set(self.source_times)) != len(self.source_times):
            raise ValueError("source_times must be unique")
        if any(not value.strip() or len(value) > 256 for value in self.source_roles):
            raise ValueError("source_roles contain an invalid value")
        if any(not value.strip() or len(value) > 256 for value in self.source_times):
            raise ValueError("source_times contain an invalid value")
        boundary_ids = tuple(row.boundary_id for row in self.boundaries)
        if len(set(boundary_ids)) != len(boundary_ids):
            raise ValueError("declared boundary IDs must be unique")


@dataclass(frozen=True, slots=True)
class SourceAddress:
    source_id: str
    source_version: int
    char_start: int
    char_end: int
    text_sha256: str

    def __post_init__(self) -> None:
        _require_identifier(self.source_id, "source_id")
        if self.source_version < 1:
            raise ValueError("source_version must be positive")
        if self.char_start != 0 or self.char_end <= self.char_start:
            raise ValueError("observation address must cover a non-empty full source")
        if not _SHA256_RE.fullmatch(self.text_sha256):
            raise ValueError("source text hash is invalid")


@dataclass(frozen=True, slots=True)
class ObservationContext:
    observation_id: str
    address: SourceAddress
    sequence: int
    raw_text: str
    source_declared_metadata: SourceDeclaredMetadata = SourceDeclaredMetadata()

    def __post_init__(self) -> None:
        _require_identifier(self.observation_id, "observation_id")
        if self.sequence < 0:
            raise ValueError("observation sequence must be non-negative")
        if not self.raw_text:
            raise ValueError("observation raw_text must not be empty")
        if self.address.char_end != len(self.raw_text):
            raise ValueError("source address does not cover the exact raw text")
        if self.address.text_sha256 != sha256_text(self.raw_text):
            raise ValueError("source address hash does not bind the exact raw text")

    def canonical_record(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class OutputContract:
    kind: str

    def __post_init__(self) -> None:
        if self.kind not in OUTPUT_KINDS:
            raise ValueError("unsupported expert output kind")


@dataclass(frozen=True, slots=True)
class ExpertBudget:
    max_owner_visits: int
    max_candidate_checks: int
    max_addressed_reads: int
    max_reader_evidence_tokens: int

    def __post_init__(self) -> None:
        if any(
            value <= 0
            for value in (
                self.max_owner_visits,
                self.max_candidate_checks,
                self.max_addressed_reads,
                self.max_reader_evidence_tokens,
            )
        ):
            raise ValueError("expert budgets must be positive")


def _context_sha256(observations: tuple[ObservationContext, ...]) -> str:
    return canonical_sha256([row.canonical_record() for row in observations])


@dataclass(frozen=True, slots=True)
class ExpertRequest:
    """The only request surface visible to an expert policy."""

    request_id: str
    context_sha256: str
    observations: tuple[ObservationContext, ...]
    query: str
    output_contract: OutputContract
    budget: ExpertBudget

    @classmethod
    def build(
        cls,
        *,
        request_id: str,
        observations: tuple[ObservationContext, ...],
        query: str,
        output_contract: OutputContract,
        budget: ExpertBudget,
    ) -> "ExpertRequest":
        ordered = tuple(sorted(observations, key=lambda row: (row.sequence, row.observation_id)))
        return cls(
            request_id=request_id,
            context_sha256=_context_sha256(ordered),
            observations=ordered,
            query=query,
            output_contract=output_contract,
            budget=budget,
        )

    def __post_init__(self) -> None:
        _require_identifier(self.request_id, "request_id")
        if not self.observations:
            raise ValueError("expert request requires at least one observation")
        if len({row.observation_id for row in self.observations}) != len(self.observations):
            raise ValueError("expert request observations must be unique")
        if self.observations != tuple(
            sorted(self.observations, key=lambda row: (row.sequence, row.observation_id))
        ):
            raise ValueError("expert observations must be in canonical sequence order")
        if not self.query.strip():
            raise ValueError("expert query must not be empty")
        if self.context_sha256 != _context_sha256(self.observations):
            raise ValueError("expert context hash does not bind its observations")


@dataclass(frozen=True, slots=True)
class EvaluationEnvelope:
    """Harness-only metadata that must never be passed into expert policy."""

    evaluation_id: str
    query_id: str
    category: str
    dataset: str
    metric: str
    gold_answers: tuple[str, ...]
    destination: str

    def __post_init__(self) -> None:
        for label, value in (
            ("evaluation_id", self.evaluation_id),
            ("query_id", self.query_id),
            ("category", self.category),
            ("dataset", self.dataset),
            ("metric", self.metric),
            ("destination", self.destination),
        ):
            _require_identifier(value, label)
        if not self.gold_answers or any(not value.strip() for value in self.gold_answers):
            raise ValueError("evaluation gold answers must be non-empty")


@dataclass(frozen=True, slots=True)
class ObservationReceipt:
    """Structural, non-causal evidence for one query-blind build."""

    receipt_id: str
    observation_id: str
    source_id: str
    source_text_sha256: str
    structure_sha256: str
    root_span_id: str
    span_count: int
    span_kind_counts: tuple[tuple[str, int], ...]
    evidence_class: str = "structural_non_causal"
    query_blind: bool = True
    provider_call_count: int = 0
    network_call_count: int = 0
    semantic_annotation_count: int = 0

    def __post_init__(self) -> None:
        _require_identifier(self.receipt_id, "receipt_id")
        _require_identifier(self.observation_id, "observation_id")
        _require_identifier(self.source_id, "source_id")
        _require_identifier(self.root_span_id, "root_span_id")
        if not _SHA256_RE.fullmatch(self.source_text_sha256):
            raise ValueError("receipt source hash is invalid")
        if not _SHA256_RE.fullmatch(self.structure_sha256):
            raise ValueError("receipt structure hash is invalid")
        if self.span_count < 1 or self.span_count != sum(value for _, value in self.span_kind_counts):
            raise ValueError("receipt span counts do not close")
        if self.span_kind_counts != tuple(sorted(self.span_kind_counts)):
            raise ValueError("receipt span kind counts must be canonical")
        if len({kind for kind, _ in self.span_kind_counts}) != len(self.span_kind_counts):
            raise ValueError("receipt span kinds must be unique")
        if any(value < 1 for _, value in self.span_kind_counts):
            raise ValueError("receipt span kind counts must be positive")
        if (
            self.evidence_class != "structural_non_causal"
            or not self.query_blind
            or self.provider_call_count != 0
            or self.network_call_count != 0
            or self.semantic_annotation_count != 0
        ):
            raise ValueError("observation receipt crossed its evidence boundary")
