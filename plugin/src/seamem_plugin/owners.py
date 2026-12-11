"""Owner documents and verbatim structured reads over SeaMem shards.

An *Owner* is one node of the structural overlay produced by
``engine/structure/structure_owners.build()``: a source root, a declared
session, a repeated field value, a positional slice or a lexical sub-owner.
This module turns those nodes into BM25 documents, ranks them for a query and
reads their member units back verbatim. A unit is never split and never
re-cut: ``read_owner`` returns the exact ``unit['text']`` the engine froze.
"""
from __future__ import annotations

from datetime import datetime, timezone
import logging
import math
import time
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from .bm25 import BM25, tokenize
from .model import Evidence

if TYPE_CHECKING:
    from .shards import Shard

logger = logging.getLogger(__name__)

RANKING_TEXT_CHARS = 4000
DEFAULT_UNIT_CHARS = 200

#: Owners closer to a session boundary are read before broader scopes.
KIND_WEIGHTS: dict[str, float] = {
    'session': 1.05,
    'field': 1.0,
    'lexical': 0.95,
    'position': 0.9,
    'source': 0.85,
}
DEFAULT_KIND_WEIGHT = 0.8

RECENCY_FLOOR = 0.85
RECENCY_GAIN = 0.25
RECENCY_HALF_LIFE_DAYS = 30.0

UnitRow = tuple[str, str, int, int]
OwnerDocument = dict[str, Any]


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _unit_row(unit: Mapping[str, Any]) -> UnitRow | None:
    """Normalise one engine unit (native or positional) to a plain row."""
    unit_id = str(unit.get('unit_id') or '')
    text = unit.get('text')
    if not unit_id or not isinstance(text, str) or not text:
        return None
    ref = unit.get('ref') or {}
    start = _as_int(ref.get('start', ref.get('char_start', 0)))
    end = _as_int(ref.get('end', ref.get('char_end', start + len(text))), start + len(text))
    return unit_id, text, start, end


def _unit_maps(structure: Mapping[str, Any]) -> tuple[dict[str, UnitRow], dict[str, UnitRow]]:
    """Index native units and positional read units by ``unit_id``."""
    native: dict[str, UnitRow] = {}
    positional: dict[str, UnitRow] = {}
    for unit in structure.get('units') or ():
        if not isinstance(unit, Mapping):
            continue
        row = _unit_row(unit)
        if row is not None:
            native[row[0]] = row
    raw = structure.get('positional_read_units') or {}
    rows = raw.values() if isinstance(raw, Mapping) else raw
    for unit in rows:
        if not isinstance(unit, Mapping):
            continue
        row = _unit_row(unit)
        if row is not None:
            positional[row[0]] = row
    return native, positional


def structure_units(structure: Mapping[str, Any]) -> list[UnitRow]:
    """Native units in source order; used for cards and unit statistics."""
    native, _positional = _unit_maps(structure or {})
    return sorted(native.values(), key=lambda row: (row[2], row[3], row[0]))


def _node_rows(node: Mapping[str, Any], native: Mapping[str, UnitRow],
               positional: Mapping[str, UnitRow]) -> list[UnitRow]:
    """Resolve a node's ``unit_ids`` to rows, keeping source order."""
    prefer_positional = str(node.get('kind') or '') == 'position'
    rows: list[UnitRow] = []
    for unit_id in node.get('unit_ids') or ():
        key = str(unit_id)
        row = positional.get(key) if prefer_positional else None
        if row is None:
            row = native.get(key) or positional.get(key)
        if row is not None:
            rows.append(row)
    rows.sort(key=lambda row: (row[2], row[3], row[0]))
    return rows


def owner_documents(shard: 'Shard') -> list[OwnerDocument]:
    """One document per Owner node, with ranking text and member spans.

    ``text`` is the optional node metadata description followed by the member
    unit texts, capped for ranking only. ``members`` keeps the uncapped span
    data that ``read_owner`` needs.
    """
    structure = shard.structure or {}
    native, positional = _unit_maps(structure)
    nodes = structure.get('nodes') or {}
    documents: list[OwnerDocument] = []
    if not isinstance(nodes, Mapping):
        return documents
    for fallback_handle, node in nodes.items():
        if not isinstance(node, Mapping):
            continue
        rows = _node_rows(node, native, positional)
        if not rows:
            continue
        metadata = node.get('metadata') or {}
        description = metadata.get('description')
        pieces: list[str] = []
        if isinstance(description, str) and description.strip():
            pieces.append(description.strip())
        pieces.extend(row[1] for row in rows)
        documents.append({
            'handle': str(node.get('handle') or fallback_handle),
            'kind': str(node.get('kind') or 'unknown'),
            'unit_ids': [row[0] for row in rows],
            'text': '\n'.join(pieces)[:RANKING_TEXT_CHARS],
            'members': [{'unit_id': row[0], 'start': row[2], 'end': row[3], 'chars': len(row[1])}
                        for row in rows],
            'parent': node.get('parent'),
        })
    return documents


def parse_epoch(value: Any) -> float | None:
    """Parse an ISO-8601 timestamp, date or unix epoch into unix seconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        pass
    else:
        return number if math.isfinite(number) else None
    candidate = text[:-1] + '+00:00' if text.endswith('Z') else text
    parsed: datetime | None = None
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError:
        for pattern in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%d'):
            try:
                parsed = datetime.strptime(text, pattern)
                break
            except ValueError:
                continue
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def manifest_epoch(manifest: Mapping[str, Any] | None) -> float | None:
    """Newest known timestamp for a shard manifest, in unix seconds."""
    if not isinstance(manifest, Mapping):
        return None
    candidates: list[Any] = [manifest.get('built_at'), manifest.get('ts'), manifest.get('created_at')]
    for record in manifest.get('record_map') or ():
        if isinstance(record, Mapping):
            candidates.append(record.get('ts'))
    epochs = [epoch for epoch in (parse_epoch(value) for value in candidates) if epoch is not None]
    return max(epochs) if epochs else None


def now_epoch(value: Any = None) -> float:
    """Resolve ``now`` (None, datetime, epoch or ISO string) to unix seconds."""
    if value is None:
        return time.time()
    if isinstance(value, datetime):
        moment = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return moment.timestamp()
    parsed = parse_epoch(value)
    return parsed if parsed is not None else time.time()


def _recency_weight(manifest: Mapping[str, Any] | None, moment: float) -> float:
    epoch = manifest_epoch(manifest)
    if epoch is None:
        return 1.0
    age_days = max(0.0, (moment - epoch) / 86400.0)
    return RECENCY_FLOOR + RECENCY_GAIN * math.pow(0.5, age_days / RECENCY_HALF_LIFE_DAYS)


def has_cue(query: str, documents: Iterable[Mapping[str, Any]]) -> bool:
    """Whether any query token occurs in at least one owner document."""
    terms = set(tokenize(query or ''))
    if not terms:
        return False
    for document in documents:
        if terms.intersection(tokenize(str(document.get('text') or ''))):
            return True
    return False


def rank_owners(shards: Sequence['Shard'], query: str, *, max_owners: int = 6,
                now: Any = None) -> tuple[list[tuple['Shard', OwnerDocument, float]], int, bool]:
    """Rank owners and report ``(selected, considered, cue_existed)``.

    ``select_owners`` is the frozen public surface; recall uses this variant to
    learn whether the query had a usable cue without ranking twice.
    """
    shard_list = list(shards or ())
    if max_owners <= 0 or not shard_list:
        return [], 0, False
    moment = now_epoch(now)
    entries: list[tuple['Shard', OwnerDocument, float, float]] = []
    for shard in shard_list:
        recency = _recency_weight(shard.manifest, moment)
        newest = manifest_epoch(shard.manifest) or 0.0
        for document in owner_documents(shard):
            entries.append((shard, document, recency, newest))
    if not entries:
        return [], 0, False
    index = BM25([tokenize(entry[1]['text']) for entry in entries])
    scores = index.scores(tokenize(query))
    cue = any(score > 0.0 for score in scores)
    if not cue:
        order = sorted(range(len(entries)), key=lambda i: (-entries[i][3], i))
        selected = [(entries[i][0], dict(entries[i][1], score=0.0), 0.0) for i in order]
        return selected, len(entries), False
    weighted = [scores[i] * entries[i][2]
                * KIND_WEIGHTS.get(entries[i][1]['kind'], DEFAULT_KIND_WEIGHT)
                for i in range(len(entries))]
    order = sorted(range(len(entries)), key=lambda i: (-weighted[i], -entries[i][3], i))
    selected = []
    for i in order:
        if weighted[i] <= 0.0 or len(selected) >= max_owners:
            break
        selected.append((entries[i][0], dict(entries[i][1], score=weighted[i]), weighted[i]))
    return selected, len(entries), True


def select_owners(shards: Sequence['Shard'], query: str, *, max_owners: int = 6,
                  now: Any = None) -> list[tuple['Shard', OwnerDocument, float]]:
    """Rank Owner nodes for ``query`` with BM25, recency and kind weights.

    With no usable cue every Owner is returned, newest shard first, so a
    query-blind question still sees the whole structured index.
    """
    selected, _considered, _cue = rank_owners(shards, query, max_owners=max_owners, now=now)
    return selected


def _provenance(manifest: Mapping[str, Any], start: int, end: int) -> tuple[str, str, str]:
    """Record ts/cwd/kind for a span, chosen by largest offset overlap."""
    fallback_ts = str(manifest.get('built_at') or manifest.get('ts') or '')
    fallback_cwd = str(manifest.get('cwd') or '')
    best: Mapping[str, Any] | None = None
    best_overlap = 0
    for record in manifest.get('record_map') or ():
        if not isinstance(record, Mapping):
            continue
        record_start = _as_int(record.get('start', 0))
        record_end = _as_int(record.get('end', record_start), record_start)
        overlap = min(end, record_end) - max(start, record_start)
        if overlap > best_overlap:
            best, best_overlap = record, overlap
    if best is None:
        return fallback_ts, fallback_cwd, ''
    return (str(best.get('ts') or fallback_ts),
            str(best.get('cwd') or fallback_cwd),
            str(best.get('kind') or ''))


def _cue_rows(rows: Sequence[UnitRow], query: str | None, budget_chars: int) -> list[UnitRow] | None:
    """Best-scoring units within budget, re-sorted into source order."""
    terms = tokenize(query or '')
    if not terms:
        return None
    index = BM25([tokenize(row[1]) for row in rows])
    scores = index.scores(terms)
    ranked = [position for position, value in enumerate(scores) if value > 0.0]
    if not ranked:
        return None
    ranked.sort(key=lambda i: (-scores[i], rows[i][2], rows[i][3], rows[i][0]))
    chosen: list[int] = []
    used = 0
    for position in ranked:
        length = len(rows[position][1])
        if used + length > budget_chars:
            continue
        chosen.append(position)
        used += length
    chosen.sort(key=lambda i: (rows[i][2], rows[i][3], rows[i][0]))
    return [rows[i] for i in chosen]


def _source_rows(rows: Sequence[UnitRow], budget_chars: int) -> list[UnitRow]:
    """Readable prefix in source order, stopping before the first overflow."""
    chosen: list[UnitRow] = []
    used = 0
    for row in rows:
        length = len(row[1])
        if used + length > budget_chars:
            break
        chosen.append(row)
        used += length
    return chosen


def read_owner(shard: 'Shard', node: Mapping[str, Any], *, budget_chars: int,
               query: str | None = None, cue: bool = True) -> list[Evidence]:
    """Read exact unit text from one Owner, never splitting a unit.

    With ``cue=True`` the Owner's units are scored against the query and only
    matching units are taken, then re-sorted by ``(start, end)`` so the slice
    stays source-ordered. With no usable cue (or ``cue=False``) the Owner is
    read from its source-order head, which is the structured-read fallback.
    """
    if budget_chars <= 0:
        return []
    structure = shard.structure or {}
    native, positional = _unit_maps(structure)
    rows = _node_rows(node, native, positional)
    if not rows:
        return []
    chosen = _cue_rows(rows, query, budget_chars) if cue else None
    if chosen is None:
        chosen = _source_rows(rows, budget_chars)
    manifest = shard.manifest or {}
    session_id = str(shard.session_id)
    score = float(node.get('score') or 0.0)
    evidence: list[Evidence] = []
    for unit_id, text, start, end in chosen:
        ts, cwd, record_kind = _provenance(manifest, start, end)
        evidence.append(Evidence(text=text, ref=f'{session_id}:{unit_id}', session_id=session_id,
                                 ts=ts, cwd=cwd, kind=record_kind or 'summary', score=score))
    return evidence
