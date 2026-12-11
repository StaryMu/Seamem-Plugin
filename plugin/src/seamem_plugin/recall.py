"""Budgeted fast recall and the SessionStart card.

Recall selects Owner nodes, reads a per-owner quota of exact units, drops
duplicate text, caps repeated sessions and packs the result until the caller's
character budget is spent. No model calls, no summaries: every returned
``Evidence.text`` is an original unit.
"""
from __future__ import annotations

import hashlib
import logging
import time
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from .bm25 import tokenize
from .model import Evidence, RecallPacket
from .owners import (DEFAULT_UNIT_CHARS, manifest_epoch, parse_epoch, rank_owners,
                     read_owner, structure_units)

if TYPE_CHECKING:
    from .shards import Shard

logger = logging.getLogger(__name__)

MAX_ITEMS_PER_SESSION = 3
CARD_ITEMS = 3
CARD_BLOCK_CHARS = 240
MAX_QUERY_TERMS = 64
_PREVIEW_KEYS = ('first_user', 'first_user_text', 'preview', 'title')


def _int(value: object, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _query_terms(query: str) -> list[str]:
    return list(dict.fromkeys(tokenize(query or '')))[:MAX_QUERY_TERMS]


def _mean_unit_chars(selected: Sequence[tuple['Shard', Mapping[str, Any], float]]) -> int:
    """Mean member-unit length over the selected owners, floored at 1."""
    lengths = [int(member.get('chars') or 0) for _shard, document, _score in selected
               for member in document.get('members') or ()]
    lengths = [length for length in lengths if length > 0]
    if not lengths:
        return DEFAULT_UNIT_CHARS
    return max(1, int(round(sum(lengths) / len(lengths))))


def _timestamp_key(value: str) -> float:
    epoch = parse_epoch(value)
    return epoch if epoch is not None else 0.0


def _dedupe(candidates: Iterable[Evidence]) -> list[Evidence]:
    """Keep the first evidence for each exact text sha1."""
    seen: set[str] = set()
    unique: list[Evidence] = []
    for item in candidates:
        digest = hashlib.sha1(item.text.encode('utf-8')).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        unique.append(item)
    return unique


def _cap_per_session(candidates: Iterable[Evidence]) -> list[Evidence]:
    """Keep at most ``MAX_ITEMS_PER_SESSION`` items per session."""
    counts: dict[str, int] = {}
    capped: list[Evidence] = []
    for item in candidates:
        count = counts.get(item.session_id, 0)
        if count >= MAX_ITEMS_PER_SESSION:
            continue
        counts[item.session_id] = count + 1
        capped.append(item)
    return capped


def _pack(candidates: Iterable[Evidence], *, budget_chars: int, max_items: int) -> tuple[list[Evidence], int]:
    """Whole items only, sorted order preserved, never over budget."""
    packed: list[Evidence] = []
    used = 0
    for item in candidates:
        if len(packed) >= max_items:
            break
        length = len(item.text)
        if used + length > budget_chars:
            continue
        packed.append(item)
        used += length
    return packed, used


def recall(shards: Sequence['Shard'], query: str, *, budget_chars: int = 6000,
           max_items: int = 8, max_owners: int = 6) -> RecallPacket:
    """Structured read for one query over the newest shards."""
    started = time.perf_counter()
    shard_list = list(shards or ())
    selected, considered, cue = rank_owners(shard_list, query, max_owners=max_owners)
    mean_unit = _mean_unit_chars(selected)
    unit_quota = max(1, budget_chars // max(1, len(selected)) // max(1, mean_unit)) if selected else 0
    owner_budget = max(1, unit_quota * max(1, mean_unit)) if selected else 0

    candidates: list[Evidence] = []
    units_read = 0
    for shard, document, _score in selected:
        items = read_owner(shard, document, budget_chars=owner_budget, query=query, cue=cue)
        units_read += len(items)
        candidates.extend(items)

    deduped = _dedupe(candidates)
    deduped.sort(key=lambda item: (-item.score, -_timestamp_key(item.ts), item.session_id, item.ref))
    capped = _cap_per_session(deduped)
    packed, used = _pack(capped, budget_chars=budget_chars, max_items=max_items)

    trace: dict[str, Any] = {
        'mode': 'recall',
        'query_terms': _query_terms(query),
        'cue': cue,
        'fallback': not cue,
        'owners_considered': considered,
        'owners_selected': [f'{shard.session_id}:{document["handle"]}' for shard, document, _ in selected],
        'mean_unit_chars': mean_unit,
        'unit_quota': unit_quota,
        'owner_budget_chars': owner_budget,
        'units_read': units_read,
        'duplicates_dropped': len(candidates) - len(deduped),
        'session_capped': len(deduped) - len(capped),
        'items': len(packed),
        'used_chars': used,
        'elapsed_ms': round((time.perf_counter() - started) * 1000.0, 3),
    }
    return RecallPacket(evidence=tuple(packed), query=str(query or ''),
                        budget_chars=int(budget_chars), used_chars=used, trace=trace)


def _first_user_block(shard: 'Shard') -> tuple[str, str]:
    """First user record excerpt and its entry id for the SessionStart card."""
    manifest = shard.manifest or {}
    records = [record for record in manifest.get('record_map') or () if isinstance(record, Mapping)]
    user_records = [record for record in records if str(record.get('kind') or '') == 'user']
    units = structure_units(shard.structure or {})
    if user_records:
        first = min(user_records, key=lambda record: (_int(record.get('start')),
                                                      _int(record.get('end'))))
        start = _int(first.get('start'))
        end = _int(first.get('end'), start)
        entry_id = str(first.get('entry_id') or '')
        best = None
        for row in units:
            overlap = min(end, row[3]) - max(start, row[2])
            if overlap > 0 and (best is None or (row[2], row[3]) < (best[2], best[3])):
                best = row
        if best is None:
            later = [row for row in units if row[2] >= start]
            if later:
                best = min(later, key=lambda row: (row[2], row[3]))
        if best is not None and best[1].strip():
            return best[1].strip(), entry_id
    for key in _PREVIEW_KEYS:
        value = manifest.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip(), ''
    return '', ''


def _card_date(manifest: Mapping[str, Any]) -> str:
    epoch = manifest_epoch(manifest)
    if epoch is None:
        return str(manifest.get('built_at') or manifest.get('ts') or '')
    return time.strftime('%Y-%m-%d', time.gmtime(epoch))


def card(shards: Sequence['Shard'], *, budget_chars: int = 2000) -> RecallPacket:
    """SessionStart card: newest three shards with first user block and counts."""
    started = time.perf_counter()
    shard_list = list(shards or ())
    ordered = sorted(shard_list, key=lambda shard: (-(manifest_epoch(shard.manifest) or 0.0),
                                                    str(shard.session_id), str(shard.harness)))
    sessions = len({(str(shard.harness), str(shard.session_id)) for shard in shard_list})
    total_units = sum(len(shard.structure.get('units') or ()) for shard in shard_list)
    total_records = sum(len(shard.manifest.get('record_map') or ()) for shard in shard_list)

    evidence: list[Evidence] = []
    used = 0
    for shard in ordered[:CARD_ITEMS]:
        block, entry_id = _first_user_block(shard)
        if not block:
            continue
        room = min(CARD_BLOCK_CHARS, budget_chars - used)
        if room <= 0:
            break
        excerpt = block[:room]
        manifest = shard.manifest or {}
        evidence.append(Evidence(
            text=excerpt,
            ref=f'{shard.session_id}:{entry_id}' if entry_id else f'{shard.session_id}:card',
            session_id=str(shard.session_id),
            ts=_card_date(manifest),
            cwd=str(manifest.get('cwd') or ''),
            kind='user',
            score=0.0,
        ))
        used += len(excerpt)

    trace: dict[str, Any] = {
        'mode': 'card',
        'shards': len(shard_list),
        'sessions': sessions,
        'units': total_units,
        'records': total_records,
        'used_chars': used,
        'elapsed_ms': round((time.perf_counter() - started) * 1000.0, 3),
    }
    return RecallPacket(evidence=tuple(evidence), query='', budget_chars=int(budget_chars),
                        used_chars=used, trace=trace)
