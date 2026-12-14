"""Read-only JSON view over built shard artifacts.

This module deliberately never imports the engine (or anything heavier than the
standard library): hooks, recall and stats must work on a machine where the
engine virtualenv is absent.  Shard text values are plain JSON, so lists stay
lists where the engine used tuples.
"""
from __future__ import annotations

import os

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any, Iterator, Mapping

logger = logging.getLogger(__name__)

MANIFEST = 'manifest.json'
STRUCTURE = 'structure.json'
SNAPSHOT = 'snapshot.json'


@dataclass(frozen=True)
class Shard:
    """One immutable session snapshot together with its structure overlay."""

    harness: str
    session_id: str
    epoch: str
    root: Path
    manifest: Mapping[str, Any]
    structure: Mapping[str, Any]

    @property
    def built_at(self) -> str:
        """UTC ISO timestamp recorded when the shard finished building."""
        return str(self.manifest.get('built_at', ''))

    @property
    def nodes(self) -> Mapping[str, Any]:
        return self.structure.get('nodes', {})

    @property
    def units(self) -> tuple[Any, ...]:
        return tuple(self.structure.get('units', ()))

    @property
    def snapshot_path(self) -> Path:
        return self.root / SNAPSHOT


def load_shards(state_dir: str | Path, limit: int = 64) -> list[Shard]:
    """Return up to ``limit`` shards under ``<state_dir>/shards``, newest first.

    Pure JSON reads.  Directories without a readable manifest and structure are
    skipped with a warning so one damaged shard never hides the others.
    """
    if limit <= 0:
        return []
    base = Path(state_dir).expanduser() / 'shards'
    if not base.is_dir():
        return []
    candidates = sorted(_manifests(base), key=lambda row: _key(row[0], row[1]), reverse=True)
    shards: list[Shard] = []
    for manifest, directory in candidates:
        shard = _load(directory, manifest)
        if shard is not None:
            shards.append(shard)
        if len(shards) >= limit:
            break
    return shards


SEARCH_LIMIT_ENV = 'SEAMEM_SEARCH_MAX_SHARDS'
DEFAULT_SEARCH_LIMIT = 4
LARGE_STORE_SHARDS = 200
LARGE_STORE_SEARCH_LIMIT = 1


def search_limit(state_dir: str | Path | None = None) -> int:
    """Shard window for a fast search/recall.

    An explicit ``SEAMEM_SEARCH_MAX_SHARDS`` wins. Otherwise a store with more
    than ``LARGE_STORE_SHARDS`` manifests uses the newest shard only: loading
    dozens of multi-megabyte structures is worse than sparse recall, and the
    fixed window kept large stores above the MCP timeout.
    """
    raw = (os.environ.get(SEARCH_LIMIT_ENV) or '').strip()
    if raw:
        try:
            value = int(raw)
        except ValueError:
            value = 0
        if value > 0:
            return value
    if state_dir is not None and count_shards(state_dir) > LARGE_STORE_SHARDS:
        return LARGE_STORE_SEARCH_LIMIT
    return DEFAULT_SEARCH_LIMIT


def count_shards(state_dir: str | Path) -> int:
    """Count shard manifests without reading them (a cheap hook guard)."""
    base = Path(state_dir).expanduser() / 'shards'
    if not base.is_dir():
        return 0
    return sum(1 for _ in base.glob('*/*/*/manifest.json'))


def latest_shard(state_dir: str | Path, session_id: str) -> Shard | None:
    """Return the newest shard for ``session_id``, or ``None`` when absent."""
    base = Path(state_dir).expanduser() / 'shards'
    if not base.is_dir():
        return None
    matches = sorted(((manifest, directory) for manifest, directory in _manifests(base)
                      if manifest.get('session_id') == session_id),
                     key=lambda row: _key(row[0], row[1]), reverse=True)
    for manifest, directory in matches:
        shard = _load(directory, manifest)
        if shard is not None:
            return shard
    return None


def _manifests(base: Path) -> Iterator[tuple[dict[str, Any], Path]]:
    for path in sorted(base.glob('*/*/*/manifest.json')):
        try:
            with path.open('r', encoding='utf-8') as stream:
                manifest = json.load(stream)
        except (OSError, ValueError) as error:
            logger.warning('skipping unreadable manifest %s: %s', path, error)
            continue
        if isinstance(manifest, dict):
            yield manifest, path.parent
        else:
            logger.warning('skipping non-object manifest %s', path)


def _key(manifest: Mapping[str, Any], directory: Path) -> tuple[str, str, str]:
    return (str(manifest.get('built_at', '')), str(manifest.get('epoch', '')), str(directory))


def _load(directory: Path, manifest: Mapping[str, Any]) -> Shard | None:
    path = directory / STRUCTURE
    try:
        with path.open('r', encoding='utf-8') as stream:
            structure = json.load(stream)
    except (OSError, ValueError) as error:
        logger.warning('skipping shard without structure %s: %s', directory, error)
        return None
    if not isinstance(structure, dict):
        logger.warning('skipping shard with non-object structure %s', directory)
        return None
    return Shard(
        harness=str(manifest.get('harness') or directory.parents[1].name),
        session_id=str(manifest.get('session_id') or directory.parents[0].name),
        epoch=str(manifest.get('epoch') or directory.name),
        root=directory,
        manifest=manifest,
        structure=structure,
    )
