"""Lossless, query-blind, multi-granular raw-span substrate for AR.

Raw source text is stored exactly once.  Every structural node is an immutable
address into that text; nodes never contain summaries, inferred facts,
relations, entity state, task labels, or dataset labels.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import re

from .contracts import (
    DECLARED_BOUNDARY_KINDS,
    ObservationContext,
    ObservationReceipt,
    SourceDeclaredMetadata,
    canonical_sha256,
    sha256_text,
)


SPAN_KINDS = frozenset({"document", *DECLARED_BOUNDARY_KINDS})
SPAN_ORIGINS = frozenset({"root", "source_declared", "deterministic_structure"})
_ALLOWED_CHILD_KINDS = {
    "document": frozenset({"session", "turn", "paragraph", "sentence"}),
    "session": frozenset({"turn", "paragraph", "sentence"}),
    "turn": frozenset({"paragraph", "sentence"}),
    "paragraph": frozenset({"sentence"}),
    "sentence": frozenset(),
}
_PARAGRAPH_BREAK_RE = re.compile(r"(?:\r?\n)[ \t]*(?:\r?\n)+")
_SENTENCE_BREAK_RE = re.compile(
    r"(?<=[.!?。！？])(?:[ \t]+|(?:\r?\n)+)|(?:\r?\n)+"
)


@dataclass(frozen=True, slots=True)
class RawSource:
    observation_id: str
    source_id: str
    source_version: int
    sequence: int
    raw_text: str
    raw_text_sha256: str
    source_declared_metadata: SourceDeclaredMetadata

    @classmethod
    def from_observation(cls, observation: ObservationContext) -> "RawSource":
        return cls(
            observation_id=observation.observation_id,
            source_id=observation.address.source_id,
            source_version=observation.address.source_version,
            sequence=observation.sequence,
            raw_text=observation.raw_text,
            raw_text_sha256=observation.address.text_sha256,
            source_declared_metadata=observation.source_declared_metadata,
        )

    def __post_init__(self) -> None:
        if not self.raw_text:
            raise ValueError("raw source must not be empty")
        if self.raw_text_sha256 != sha256_text(self.raw_text):
            raise ValueError("raw source hash does not bind its exact text")


@dataclass(frozen=True, slots=True)
class RawSpanNode:
    span_id: str
    source_id: str
    source_version: int
    kind: str
    char_start: int
    char_end: int
    text_sha256: str
    parent_span_id: str | None
    ordinal: int
    previous_span_id: str | None
    next_span_id: str | None
    origin: str
    declared_boundary_id: str | None = None
    declared_role: str | None = None
    declared_time: str | None = None

    def __post_init__(self) -> None:
        if not self.span_id.startswith("span-"):
            raise ValueError("raw span ID is invalid")
        if self.kind not in SPAN_KINDS:
            raise ValueError("raw span kind is invalid")
        if self.char_start < 0 or self.char_end <= self.char_start:
            raise ValueError("raw span must be non-empty")
        if len(self.text_sha256) != 64:
            raise ValueError("raw span text hash is invalid")
        if self.ordinal < 0:
            raise ValueError("raw span ordinal must be non-negative")
        if self.origin not in SPAN_ORIGINS:
            raise ValueError("raw span origin is invalid")
        if self.origin == "source_declared" and self.declared_boundary_id is None:
            raise ValueError("source-declared span lost its boundary identity")
        if self.origin != "source_declared" and any(
            value is not None
            for value in (
                self.declared_boundary_id,
                self.declared_role,
                self.declared_time,
            )
        ):
            raise ValueError("non-declared span contains source-declared metadata")


@dataclass(frozen=True, slots=True)
class _SpanSpec:
    key: str
    kind: str
    char_start: int
    char_end: int
    parent_key: str | None
    origin: str
    declared_boundary_id: str | None = None
    declared_role: str | None = None
    declared_time: str | None = None


def _structure_sha256(
    source: RawSource,
    root_span_id: str,
    spans: tuple[RawSpanNode, ...],
) -> str:
    return canonical_sha256(
        {
            "source_id": source.source_id,
            "source_version": source.source_version,
            "source_text_sha256": source.raw_text_sha256,
            "source_declared_metadata": asdict(source.source_declared_metadata),
            "root_span_id": root_span_id,
            "spans": [asdict(row) for row in spans],
        }
    )


@dataclass(frozen=True, slots=True)
class RawSpanSubstrate:
    source: RawSource
    root_span_id: str
    spans: tuple[RawSpanNode, ...]
    structure_sha256: str
    receipt: ObservationReceipt

    def __post_init__(self) -> None:
        by_id = {row.span_id: row for row in self.spans}
        if not self.spans or len(by_id) != len(self.spans):
            raise ValueError("raw span substrate requires unique spans")
        if self.root_span_id not in by_id:
            raise ValueError("raw span substrate root is missing")
        root = by_id[self.root_span_id]
        if (
            root.kind != "document"
            or root.parent_span_id is not None
            or root.char_start != 0
            or root.char_end != len(self.source.raw_text)
            or root.ordinal != 0
            or root.previous_span_id is not None
            or root.next_span_id is not None
            or root.origin != "root"
        ):
            raise ValueError("raw span substrate document root is invalid")

        for row in self.spans:
            if (
                row.source_id != self.source.source_id
                or row.source_version != self.source.source_version
                or row.char_end > len(self.source.raw_text)
                or row.text_sha256
                != sha256_text(self.source.raw_text[row.char_start : row.char_end])
            ):
                raise ValueError("raw span address does not bind exact source text")
            if row.parent_span_id is None:
                if row.span_id != self.root_span_id:
                    raise ValueError("only the document root may omit a parent")
                continue
            parent = by_id.get(row.parent_span_id)
            if parent is None:
                raise ValueError("raw span parent is missing")
            if not (
                parent.char_start <= row.char_start
                and row.char_end <= parent.char_end
            ):
                raise ValueError("raw span is not contained by its parent")
            if row.kind not in _ALLOWED_CHILD_KINDS[parent.kind]:
                raise ValueError("raw span kind is invalid for its parent")

        children: dict[str, list[RawSpanNode]] = defaultdict(list)
        for row in self.spans:
            if row.parent_span_id is not None:
                children[row.parent_span_id].append(row)
        for parent_id, rows in children.items():
            ordered = sorted(rows, key=lambda row: row.ordinal)
            if [row.ordinal for row in ordered] != list(range(len(ordered))):
                raise ValueError("raw span sibling ordinals do not close")
            chronological = sorted(
                rows,
                key=lambda row: (row.char_start, row.char_end, row.kind, row.span_id),
            )
            if ordered != chronological:
                raise ValueError("raw span sibling ordinals are not chronological")
            for index, row in enumerate(ordered):
                expected_previous = ordered[index - 1].span_id if index else None
                expected_next = ordered[index + 1].span_id if index + 1 < len(ordered) else None
                if (
                    row.previous_span_id != expected_previous
                    or row.next_span_id != expected_next
                ):
                    raise ValueError("raw span sibling links do not close")
                if index and ordered[index - 1].char_end > row.char_start:
                    raise ValueError("raw span siblings overlap")
            if parent_id not in by_id:
                raise ValueError("raw span child index references a missing parent")

        for row in self.spans:
            seen: set[str] = set()
            cursor = row
            while cursor.parent_span_id is not None:
                if cursor.span_id in seen:
                    raise ValueError("raw span hierarchy contains a cycle")
                seen.add(cursor.span_id)
                cursor = by_id[cursor.parent_span_id]

        expected_structure = _structure_sha256(
            self.source,
            self.root_span_id,
            self.spans,
        )
        counts = tuple(sorted(Counter(row.kind for row in self.spans).items()))
        if self.structure_sha256 != expected_structure:
            raise ValueError("raw span structure hash is invalid")
        if (
            self.receipt.observation_id != self.source.observation_id
            or self.receipt.source_id != self.source.source_id
            or self.receipt.source_text_sha256 != self.source.raw_text_sha256
            or self.receipt.structure_sha256 != self.structure_sha256
            or self.receipt.root_span_id != self.root_span_id
            or self.receipt.span_count != len(self.spans)
            or self.receipt.span_kind_counts != counts
        ):
            raise ValueError("raw span receipt does not bind the substrate")

    def materialize(self, span_id: str) -> str:
        for row in self.spans:
            if row.span_id == span_id:
                value = self.source.raw_text[row.char_start : row.char_end]
                if sha256_text(value) != row.text_sha256:
                    raise ValueError("raw span materialization failed hash verification")
                return value
        raise KeyError(span_id)

    def spans_of_kind(self, kind: str) -> tuple[RawSpanNode, ...]:
        if kind not in SPAN_KINDS:
            raise ValueError("unknown raw span kind")
        return tuple(row for row in self.spans if row.kind == kind)


def _partition_ranges(
    text: str,
    *,
    char_start: int,
    char_end: int,
    boundary: re.Pattern[str],
) -> tuple[tuple[int, int], ...]:
    value = text[char_start:char_end]
    cursor = 0
    rows: list[tuple[int, int]] = []
    for match in boundary.finditer(value):
        end = match.end()
        piece = value[cursor:end]
        if piece.strip():
            rows.append((char_start + cursor, char_start + end))
        cursor = end
    if cursor < len(value) and value[cursor:].strip():
        rows.append((char_start + cursor, char_end))
    if not rows and value.strip():
        rows.append((char_start, char_end))
    return tuple(rows)


class RawSpanSubstrateBuilder:
    """Build exact span structure without accepting or observing a query."""

    @staticmethod
    def _declared_specs(observation: ObservationContext) -> tuple[_SpanSpec, ...]:
        rows = []
        for boundary in observation.source_declared_metadata.boundaries:
            rows.append(
                _SpanSpec(
                    key=f"declared:{boundary.boundary_id}",
                    kind=boundary.kind,
                    char_start=boundary.char_start,
                    char_end=boundary.char_end,
                    parent_key=(
                        f"declared:{boundary.parent_boundary_id}"
                        if boundary.parent_boundary_id is not None
                        else "root"
                    ),
                    origin="source_declared",
                    declared_boundary_id=boundary.boundary_id,
                    declared_role=boundary.declared_role,
                    declared_time=boundary.declared_time,
                )
            )
        return tuple(rows)

    @staticmethod
    def _prose_specs(raw_text: str) -> tuple[_SpanSpec, ...]:
        rows: list[_SpanSpec] = []
        paragraphs = _partition_ranges(
            raw_text,
            char_start=0,
            char_end=len(raw_text),
            boundary=_PARAGRAPH_BREAK_RE,
        )
        for paragraph_index, (start, end) in enumerate(paragraphs):
            paragraph_key = f"paragraph:{paragraph_index}"
            rows.append(
                _SpanSpec(
                    key=paragraph_key,
                    kind="paragraph",
                    char_start=start,
                    char_end=end,
                    parent_key="root",
                    origin="deterministic_structure",
                )
            )
            sentences = _partition_ranges(
                raw_text,
                char_start=start,
                char_end=end,
                boundary=_SENTENCE_BREAK_RE,
            )
            for sentence_index, (sentence_start, sentence_end) in enumerate(sentences):
                rows.append(
                    _SpanSpec(
                        key=f"{paragraph_key}:sentence:{sentence_index}",
                        kind="sentence",
                        char_start=sentence_start,
                        char_end=sentence_end,
                        parent_key=paragraph_key,
                        origin="deterministic_structure",
                    )
                )
        return tuple(rows)

    @staticmethod
    def _validate_specs(specs: tuple[_SpanSpec, ...], raw_length: int) -> None:
        by_key = {row.key: row for row in specs}
        if len(by_key) != len(specs) or "root" not in by_key:
            raise ValueError("raw span specifications are not unique and rooted")
        for row in specs:
            if row.kind not in SPAN_KINDS:
                raise ValueError("raw span specification kind is invalid")
            if row.char_start < 0 or row.char_end <= row.char_start or row.char_end > raw_length:
                raise ValueError("raw span specification is outside the source")
            if row.parent_key is None:
                if row.key != "root":
                    raise ValueError("only root may omit a parent specification")
                continue
            parent = by_key.get(row.parent_key)
            if parent is None:
                raise ValueError("declared boundary parent is missing")
            if not (
                parent.char_start <= row.char_start
                and row.char_end <= parent.char_end
            ):
                raise ValueError("declared boundary is outside its parent")
            if row.kind not in _ALLOWED_CHILD_KINDS[parent.kind]:
                raise ValueError("declared boundary kind is invalid for its parent")

        children: dict[str, list[_SpanSpec]] = defaultdict(list)
        for row in specs:
            if row.parent_key is not None:
                children[row.parent_key].append(row)
        for rows in children.values():
            ordered = sorted(rows, key=lambda row: (row.char_start, row.char_end, row.key))
            for left, right in zip(ordered, ordered[1:]):
                if left.char_end > right.char_start:
                    raise ValueError("declared sibling boundaries overlap or cross")

    def build(self, observation: ObservationContext) -> RawSpanSubstrate:
        source = RawSource.from_observation(observation)
        root_spec = _SpanSpec(
            key="root",
            kind="document",
            char_start=0,
            char_end=len(source.raw_text),
            parent_key=None,
            origin="root",
        )
        if observation.source_declared_metadata.boundaries:
            child_specs = self._declared_specs(observation)
        else:
            child_specs = self._prose_specs(source.raw_text)
        specs = (root_spec, *child_specs)
        self._validate_specs(specs, len(source.raw_text))

        ids_by_key: dict[str, str] = {}
        pending = list(specs)
        while pending:
            next_pending: list[_SpanSpec] = []
            progressed = False
            for row in pending:
                if row.parent_key is not None and row.parent_key not in ids_by_key:
                    next_pending.append(row)
                    continue
                parent_span_id = ids_by_key.get(row.parent_key) if row.parent_key else None
                span_id = "span-" + canonical_sha256(
                    {
                        "source_id": source.source_id,
                        "source_version": source.source_version,
                        "kind": row.kind,
                        "char_start": row.char_start,
                        "char_end": row.char_end,
                        "parent_span_id": parent_span_id,
                        "origin": row.origin,
                        "declared_boundary_id": row.declared_boundary_id,
                    }
                )[:24]
                if span_id in ids_by_key.values():
                    raise ValueError("raw span identity collision")
                ids_by_key[row.key] = span_id
                progressed = True
            if not progressed:
                raise ValueError("declared boundary hierarchy contains a cycle")
            pending = next_pending

        children: dict[str, list[_SpanSpec]] = defaultdict(list)
        for row in specs:
            if row.parent_key is not None:
                children[row.parent_key].append(row)
        sibling_state: dict[str, tuple[int, str | None, str | None]] = {}
        for parent_key, rows in children.items():
            ordered = sorted(
                rows,
                key=lambda row: (row.char_start, row.char_end, row.kind, ids_by_key[row.key]),
            )
            for index, row in enumerate(ordered):
                sibling_state[row.key] = (
                    index,
                    ids_by_key[ordered[index - 1].key] if index else None,
                    ids_by_key[ordered[index + 1].key] if index + 1 < len(ordered) else None,
                )

        built: list[RawSpanNode] = []
        for row in specs:
            if row.key == "root":
                ordinal, previous_id, next_id = 0, None, None
            else:
                ordinal, previous_id, next_id = sibling_state[row.key]
            built.append(
                RawSpanNode(
                    span_id=ids_by_key[row.key],
                    source_id=source.source_id,
                    source_version=source.source_version,
                    kind=row.kind,
                    char_start=row.char_start,
                    char_end=row.char_end,
                    text_sha256=sha256_text(source.raw_text[row.char_start : row.char_end]),
                    parent_span_id=(
                        ids_by_key[row.parent_key]
                        if row.parent_key is not None
                        else None
                    ),
                    ordinal=ordinal,
                    previous_span_id=previous_id,
                    next_span_id=next_id,
                    origin=row.origin,
                    declared_boundary_id=row.declared_boundary_id,
                    declared_role=row.declared_role,
                    declared_time=row.declared_time,
                )
            )
        spans = tuple(
            sorted(
                built,
                key=lambda row: (
                    0 if row.span_id == ids_by_key["root"] else 1,
                    row.char_start,
                    -row.char_end,
                    row.kind,
                    row.span_id,
                ),
            )
        )
        structure_sha = _structure_sha256(source, ids_by_key["root"], spans)
        counts = tuple(sorted(Counter(row.kind for row in spans).items()))
        receipt_seed = canonical_sha256(
            {
                "observation_id": source.observation_id,
                "source_id": source.source_id,
                "source_text_sha256": source.raw_text_sha256,
                "structure_sha256": structure_sha,
            }
        )
        receipt = ObservationReceipt(
            receipt_id=f"observation-receipt-{receipt_seed[:20]}",
            observation_id=source.observation_id,
            source_id=source.source_id,
            source_text_sha256=source.raw_text_sha256,
            structure_sha256=structure_sha,
            root_span_id=ids_by_key["root"],
            span_count=len(spans),
            span_kind_counts=counts,
        )
        return RawSpanSubstrate(
            source=source,
            root_span_id=ids_by_key["root"],
            spans=spans,
            structure_sha256=structure_sha,
            receipt=receipt,
        )
