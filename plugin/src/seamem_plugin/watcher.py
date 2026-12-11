"""Automatic Codex ingest: poll rollout files, insert records, build sessions.

Codex has no Stop hook, so this watcher supplies the same pipeline the Claude
Code hook runs: incremental parse from stored offsets, insert, then one detached
``build --session`` per session that gained records. It imports neither the
engine nor anything heavier than the standard library; harness config files are
never touched.
"""
from __future__ import annotations

from dataclasses import replace
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from . import config
from .parsers import for_harness, load_entry
from .store import Store

logger = logging.getLogger(__name__)

PLUGIN_ROOT = Path(__file__).resolve().parents[2]
MAX_WINDOWS = 16
WINDOW_LINES = 4000
HINT_LINES = 50
DEFAULT_HARNESS = 'codex'


def codex_home() -> Path:
    """``$CODEX_HOME`` when set, else ``~/.codex``."""
    override = (os.environ.get('CODEX_HOME') or '').strip()
    return Path(override).expanduser() if override else Path.home() / '.codex'


def scan_sessions(codex_home: str | Path) -> list[Path]:
    """Every ``*.jsonl`` under ``<codex_home>/sessions``, newest first."""
    base = Path(codex_home).expanduser() / 'sessions'
    if not base.is_dir():
        return []
    files = [path for path in base.rglob('*.jsonl') if path.is_file()]
    return sorted(files, key=lambda path: (-_mtime(path), str(path)))


def watch(config: config.Config, *, harness: str = DEFAULT_HARNESS,
          interval: float = 5.0, once: bool = False,
          max_cycles: int | None = None, spawn: bool = True) -> dict[str, Any]:
    """Poll Codex sessions until ``once``/``max_cycles`` or forever.

    Each cycle ingests new lines from every rollout file; a session that gained
    records gets one detached build. ``spawn=False`` keeps tests side-effect free
    while still reporting gained sessions.
    """
    summary: dict[str, Any] = {
        'files_scanned': 0,
        'records_inserted': 0,
        'sessions_built': 0,
        'sessions_gained': 0,
        'cycles': 0,
        'errors': [],
    }
    while True:
        files, inserted, built, gained, errors = _cycle(config, harness, spawn)
        summary['files_scanned'] += files
        summary['records_inserted'] += inserted
        summary['sessions_built'] += built
        summary['sessions_gained'] += gained
        summary['errors'].extend(errors)
        summary['cycles'] += 1
        if once or (max_cycles is not None and summary['cycles'] >= max(1, int(max_cycles))):
            break
        time.sleep(max(0.0, float(interval)))
    return summary


def _cycle(cfg: config.Config, harness: str, spawn: bool) -> tuple[int, int, int, int, list[str]]:
    """One scan: ``(files, inserted, built, gained, errors)``."""
    files = scan_sessions(codex_home())
    if not files:
        return 0, 0, 0, 0, []
    module = for_harness(harness)
    inserted = 0
    sessions: list[str] = []
    errors: list[str] = []
    with Store(cfg.db_path) as store:
        for path in files:
            try:
                canonical = _session_hint(path)
                count, gained = _ingest_file(store, module, path, canonical)
            except Exception as exc:  # one broken file must not stop the scan
                logger.warning('watch: %s failed: %s', path, exc)
                errors.append(f'{path}: {exc}')
                continue
            inserted += count
            for session_id in gained:
                if session_id not in sessions:
                    sessions.append(session_id)
    built = 0
    if spawn:
        for session_id in sessions:
            error = _spawn_build(session_id, cfg, harness)
            if error:
                errors.append(error)
            else:
                built += 1
    return len(files), inserted, built, len(sessions), errors


def _session_hint(path: Path) -> str:
    """Session id from the leading ``session_meta`` line, else the file stem."""
    try:
        with path.open('rb') as stream:
            for _ in range(HINT_LINES):
                raw = stream.readline()
                if not raw:
                    break
                if (b'session_meta' not in raw and b'"session"' not in raw
                        and b'session_id' not in raw):
                    continue
                entry = load_entry(raw)
                if entry is None:
                    continue
                payload = entry.get('payload')
                if isinstance(payload, dict) and entry.get('type') in ('session_meta', 'session'):
                    value = payload.get('id') or payload.get('session_id')
                    if isinstance(value, str) and value.strip():
                        return value.strip()
                value = entry.get('session_id')
                if isinstance(value, str) and value.strip():
                    return value.strip()
    except OSError:
        pass
    return path.stem


def _ingest_file(store: Store, module: Any, path: Path,
                 canonical: str) -> tuple[int, list[str]]:
    """Parse one rollout incrementally; ``(inserted, sessions that gained)``."""
    key = _existing_key(store, module.HARNESS, canonical)
    byte_offset, line_offset = store.offset(key)
    total = _record_count(store, key)
    inserted_total = 0
    gained: list[str] = []
    for _ in range(MAX_WINDOWS):
        records, new_byte, new_line = module.parse(
            path, byte_offset=byte_offset, line_offset=line_offset, max_lines=WINDOW_LINES)
        if not records and (new_byte, new_line) == (byte_offset, line_offset):
            break
        normalised = [record if record.session_id == canonical
                      else replace(record, session_id=canonical) for record in records]
        key = store.session_key(module.HARNESS, canonical, str(path))
        inserted = store.insert_records(normalised)
        total += inserted
        inserted_total += inserted
        store.set_offset(key, new_byte, new_line, total)
        if inserted and canonical not in gained:
            gained.append(canonical)
        if (new_byte, new_line) == (byte_offset, line_offset):
            break
        byte_offset, line_offset = new_byte, new_line
    return inserted_total, gained


def _existing_key(store: Store, harness: str, session_id: str) -> int:
    """Session row id for a file, or ``0`` before its first insert."""
    row = store.db.execute(
        'SELECT id FROM sessions WHERE harness=? AND session_id=? '
        'ORDER BY updated_at DESC LIMIT 1', (harness, session_id)).fetchone()
    return int(row['id']) if row else 0


def _record_count(store: Store, key: int) -> int:
    if not key:
        return 0
    row = store.db.execute(
        'SELECT record_count FROM ingest_state WHERE session_key=?', (key,)).fetchone()
    return int(row['record_count']) if row else 0


def _spawn_build(session_id: str, cfg: config.Config, harness: str) -> str | None:
    """Start the detached build the Stop hook would start; error text or None."""
    binary = PLUGIN_ROOT / 'bin' / 'seamem-plugin'
    if not binary.exists():
        return f'{session_id}: {binary} missing, build skipped'
    try:
        subprocess.Popen(
            [sys.executable, str(binary), 'build', '--session', session_id,
             '--project', cfg.project_root, '--harness', harness],
            cwd=str(PLUGIN_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        return f'{session_id}: build spawn failed: {exc}'
    return None


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0
