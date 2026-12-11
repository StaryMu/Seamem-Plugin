"""Automatic transcript ingest: poll session files, insert records, build.

Claude Code has a Stop hook; Codex and DeepSeek Harness (DSH) have no such
hook, so this watcher supplies the same pipeline the hook runs: incremental
parse from stored offsets, insert, then one detached ``build --session`` per
session that gained records. It imports neither the engine nor anything heavier
than the standard library plus the transcript parser; harness config files are
never touched.

Codex rollouts are plain ``<CODEX_HOME>/sessions/**/*.jsonl``. DSH archives are
zstd-compressed ``<DSH_HOME>/sessions/**/session.v4.jsonl.zstd``; compressed
byte offsets are meaningless for them, so only the decompressed line offset is
persisted.

Build subprocesses are capped by ``max_builds`` (default 2). A first run can
discover dozens of sessions; without the cap it would start one detached build
per session at once.
"""
from __future__ import annotations

from dataclasses import replace
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterable

from . import config
from .parsers import for_harness, load_entry
from .store import Store

logger = logging.getLogger(__name__)

PLUGIN_ROOT = Path(__file__).resolve().parents[2]
MAX_WINDOWS = 16
WINDOW_LINES = 4000
HINT_LINES = 50
DEFAULT_HARNESS = 'codex'
DEFAULT_MAX_BUILDS = 2
BUILD_SLOT_WAIT = 0.2
BUILD_SLOT_ATTEMPTS = 25  # bounded: about five seconds per queued build
_PATTERNS = {'codex': '*.jsonl', 'dsh': 'session.v4.jsonl.zstd'}
_DSH_ALIASES = frozenset({'dsh', 'deepseek', 'deepseek-harness'})


def codex_home() -> Path:
    """``$CODEX_HOME`` when set, else ``~/.codex``."""
    override = (os.environ.get('CODEX_HOME') or '').strip()
    return Path(override).expanduser() if override else Path.home() / '.codex'


def dsh_home() -> Path:
    """``$DSH_HOME`` when set, else ``~/.dsh``."""
    override = (os.environ.get('DSH_HOME') or '').strip()
    return Path(override).expanduser() if override else Path.home() / '.dsh'


def _normalise(harness: str | None) -> str:
    key = (harness or DEFAULT_HARNESS).strip().lower().replace('_', '-')
    return 'dsh' if key in _DSH_ALIASES else key


def _harness_home(harness: str) -> Path:
    return dsh_home() if _normalise(harness) == 'dsh' else codex_home()


def scan_sessions(home: str | Path, harness: str = DEFAULT_HARNESS) -> list[Path]:
    """Session files for ``harness`` under ``<home>/sessions``, newest first."""
    base = Path(home).expanduser() / 'sessions'
    if not base.is_dir():
        return []
    pattern = _PATTERNS.get(_normalise(harness), '*.jsonl')
    files = [path for path in base.rglob(pattern) if path.is_file()]
    return sorted(files, key=lambda path: (-_mtime(path), str(path)))


def claude_projects() -> Path:
    """Claude Code's transcript root (``$CLAUDE_CONFIG_DIR/projects``)."""
    base = Path(os.environ.get('CLAUDE_CONFIG_DIR') or Path.home() / '.claude').expanduser()
    return base / 'projects'


def legacy_project_roots() -> list[str]:
    """Project roots seen before install, used to keep old projects inert.

    Existing SeaMem configs count, as do cwds recorded in Claude Code, Codex
    and DSH session metadata. Only headers are read; no transcript is ingested.
    """
    roots: set[str] = set()
    state = Path(os.environ.get('SEAMEM_HOME') or Path.home() / config.APP_DIR_NAME)
    projects = state / 'projects'
    if projects.is_dir():
        for path in projects.glob('*/config.json'):
            try:
                raw = json.loads(path.read_text(encoding='utf-8'))
            except (OSError, ValueError, TypeError):
                continue
            value = raw.get('project_root') if isinstance(raw, dict) else None
            if isinstance(value, str) and value.strip():
                roots.add(str(Path(value).expanduser().resolve()))

    for harness in ('claude-code', 'codex', 'dsh'):
        try:
            module = for_harness(harness)
            if harness == 'claude-code':
                files = sorted(claude_projects().rglob('*.jsonl'))
            else:
                files = scan_sessions(_harness_home(harness), harness)
            for path in files:
                cwd = _session_cwd(path, module)
                if cwd:
                    roots.add(str(Path(cwd).expanduser().resolve()))
        except (ImportError, OSError, ValueError):
            continue
    return sorted(roots)


def _within(path: str | Path, root: str | Path) -> bool:
    """Whether ``path`` is ``root`` or one of its descendants."""
    try:
        value = Path(path).expanduser().resolve()
        base = Path(root).expanduser().resolve()
    except OSError:
        return False
    return value == base or base in value.parents


def _session_cwd(path: Path, module: Any) -> str:
    """Session cwd from the parser's cheap header probe, or ``''``."""
    probe = getattr(module, 'session_cwd', None)
    if not callable(probe):
        return ''
    try:
        return str(probe(path) or '')
    except (OSError, ValueError, ImportError):
        return ''


def _belongs(path: Path, module: Any, project_root: str | Path) -> bool:
    """A watcher only consumes sessions whose cwd is inside its project."""
    cwd = _session_cwd(path, module)
    return not cwd or _within(cwd, project_root)


def _backfill_files(module: Any, paths: Iterable[str] | None,
                    path_dir: str | None) -> list[Path]:
    if paths:
        return [Path(path).expanduser() for path in paths]
    pattern = _PATTERNS.get(module.HARNESS, '*.jsonl')
    if path_dir:
        return sorted(Path(path_dir).expanduser().rglob(pattern))
    if module.HARNESS == 'claude-code':
        return sorted(claude_projects().rglob('*.jsonl'))
    return scan_sessions(_harness_home(module.HARNESS), module.HARNESS)


def backfill(config: config.Config, *, harness: str = 'claude-code',
             paths: Iterable[str] | None = None, path_dir: str | None = None,
             build: bool = True) -> dict[str, Any]:
    """Ingest historical transcripts for one project and optionally build.

    Explicit ``paths`` and ``path_dir`` are taken as-is; a bare call scans the
    harness's session root and keeps only sessions whose recorded cwd belongs
    to ``config.project_root``. This is the old-project counterpart to the
    live watcher, which applies the same cwd filter on every cycle.
    """
    module = for_harness(harness)
    cfg = replace(config, harness=module.HARNESS)
    files = _backfill_files(module, paths, path_dir)
    explicit = bool(paths or path_dir)
    selected = [path for path in files
                if explicit or _belongs(path, module, cfg.project_root)]
    inserted = 0
    sessions: list[str] = []
    errors: list[str] = []
    with Store(cfg.db_path) as store:
        for path in selected:
            try:
                canonical = _session_hint(path, module)
                count, gained = _ingest_file(store, module, path, canonical)
            except Exception as exc:  # one unreadable file must not stop the scan
                errors.append(f'{path}: {exc}')
                continue
            inserted += count
            for session_id in gained:
                if session_id not in sessions:
                    sessions.append(session_id)
    built: list[Any] = []
    if build:
        from . import engine_bridge
        for session_id in sessions:
            try:
                built.append(engine_bridge.build_session(cfg, session_id)['epoch'])
            except Exception as exc:  # report per-session failures and continue
                errors.append(f'{session_id}: {exc}')
    return {
        'harness': module.HARNESS,
        'project_root': cfg.project_root,
        'files_seen': len(files),
        'files_ingested': len(selected),
        'records_inserted': inserted,
        'sessions_gained': len(sessions),
        'sessions_built': len(built) if build else 0,
        'built': built,
        'errors': errors,
    }


def watch(config: config.Config, *, harness: str = DEFAULT_HARNESS,
          interval: float = 5.0, once: bool = False,
          max_cycles: int | None = None, spawn: bool = True,
          max_builds: int = DEFAULT_MAX_BUILDS) -> dict[str, Any]:
    """Poll sessions until ``once``/``max_cycles`` or forever.

    Each cycle ingests new lines from every session file; a session that gained
    records gets one detached build, with at most ``max_builds`` live at once.
    ``spawn=False`` keeps tests side-effect free while still reporting gained
    sessions.
    """
    if not config.enabled:
        return {'disabled': True, 'harness': harness, 'files_scanned': 0,
                'records_inserted': 0, 'sessions_built': 0, 'builds_started': 0,
                'sessions_gained': 0, 'max_builds': max(1, int(max_builds)),
                'pending_builds': 0, 'cycles': 0, 'errors': []}
    limit = max(1, int(max_builds))
    summary: dict[str, Any] = {
        'files_scanned': 0,
        'records_inserted': 0,
        'sessions_built': 0,
        'builds_started': 0,
        'sessions_gained': 0,
        'max_builds': limit,
        'pending_builds': 0,
        'cycles': 0,
        'errors': [],
    }
    live: list[Any] = []
    pending: list[str] = []
    while True:
        files, inserted, built, gained, errors, pending = _cycle(
            config, harness, spawn, limit, pending, live)
        summary['files_scanned'] += files
        summary['records_inserted'] += inserted
        summary['sessions_built'] += built
        summary['builds_started'] += built
        summary['sessions_gained'] += gained
        summary['pending_builds'] = len(pending)
        summary['errors'].extend(errors)
        summary['cycles'] += 1
        if once or (max_cycles is not None and summary['cycles'] >= max(1, int(max_cycles))):
            break
        time.sleep(max(0.0, float(interval)))
    return summary


def _cycle(cfg: config.Config, harness: str, spawn: bool, max_builds: int,
           pending: list[str], live: list[Any]
           ) -> tuple[int, int, int, int, list[str], list[str]]:
    """One scan: ``(files, inserted, built, gained, errors, pending)``."""
    module = for_harness(harness)
    harness = module.HARNESS
    files = scan_sessions(_harness_home(harness), harness)
    if not files and (not spawn or not pending):
        return 0, 0, 0, 0, [], list(pending) if not spawn else pending
    inserted = 0
    sessions: list[str] = []
    errors: list[str] = []
    with Store(cfg.db_path) as store:
        for path in files:
            if not _belongs(path, module, cfg.project_root):
                logger.debug('watch: skipping %s (cwd outside %s)', path, cfg.project_root)
                continue
            try:
                canonical = _session_hint(path, module)
                count, gained = _ingest_file(store, module, path, canonical)
            except Exception as exc:  # one broken file must not stop the scan
                logger.warning('watch: %s failed: %s', path, exc)
                errors.append(f'{path}: {exc}')
                continue
            inserted += count
            for session_id in gained:
                if session_id not in sessions:
                    sessions.append(session_id)
    queue = list(dict.fromkeys([*pending, *sessions]))
    if spawn:
        built, pending_out = _spawn_builds(queue, cfg, harness, max_builds, errors, live)
    else:
        built, pending_out = 0, list(pending)
    return len(files), inserted, built, len(sessions), errors, pending_out


def _session_hint(path: Path, module: Any) -> str:
    """Session id from the parser's hint when it has one, else the JSONL shape."""
    hint = getattr(module, 'session_hint', None)
    if callable(hint):
        return str(hint(path))
    return _jsonl_session_hint(path)


def _jsonl_session_hint(path: Path) -> str:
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
    """Parse one session incrementally; ``(inserted, sessions that gained)``."""
    key = _existing_key(store, module.HARNESS, canonical)
    byte_offset, line_offset = store.offset(key)
    total = _record_count(store, key)
    inserted_total = 0
    gained: list[str] = []
    for _ in range(MAX_WINDOWS):
        parse_byte = 0 if module.HARNESS == 'dsh' else byte_offset
        records, new_byte, new_line = module.parse(
            path, byte_offset=parse_byte, line_offset=line_offset, max_lines=WINDOW_LINES)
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


def _reap(live: list[Any]) -> None:
    """Drop handles whose build already exited."""
    live[:] = [process for process in live if process.poll() is None]


def _wait_for_slot(live: list[Any], limit: int, session_id: str,
                   errors: list[str]) -> bool:
    """Wait briefly for a build slot; never block the whole scan indefinitely."""
    _reap(live)
    for _ in range(BUILD_SLOT_ATTEMPTS):
        if len(live) < limit:
            return True
        time.sleep(BUILD_SLOT_WAIT)
        _reap(live)
    if len(live) < limit:
        return True
    errors.append(f'{session_id}: build slots busy; build left pending')
    return False


def _spawn_builds(session_ids: list[str], cfg: config.Config, harness: str,
                  max_builds: int, errors: list[str],
                  live: list[Any]) -> tuple[int, list[str]]:
    """Start detached builds within the cap; return ``(started, still_pending)``."""
    limit = max(1, int(max_builds))
    started = 0
    for index, session_id in enumerate(session_ids):
        if not _wait_for_slot(live, limit, session_id, errors):
            return started, session_ids[index:]
        error, process = _spawn_build(session_id, cfg, harness)
        if error:
            errors.append(error)
            continue
        started += 1
        if process is not None:
            live.append(process)
    return started, []


def _spawn_build(session_id: str, cfg: config.Config,
                 harness: str) -> tuple[str | None, Any | None]:
    """Start the detached build the Stop hook would start; ``(error, process)``."""
    binary = PLUGIN_ROOT / 'bin' / 'seamem-plugin'
    if not binary.exists():
        return f'{session_id}: {binary} missing, build skipped', None
    try:
        process = subprocess.Popen(
            [sys.executable, str(binary), 'build', '--session', session_id,
             '--project', cfg.project_root, '--harness', harness],
            cwd=str(PLUGIN_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        return f'{session_id}: build spawn failed: {exc}', None
    return None, process


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0
