"""Claude Code hook adapters for SeaMem.

stdout is protocol: exactly one JSON object, and every handler is fail-open --
a missing transcript, absent recall module or corrupt state file degrades to
``{}`` and exit code 0. Diagnostics go to ``<state_dir>/logs/hooks.log``.

Hooks are inert until a project opts in (:func:`config.find` never creates
state). ``SEAMEM_HOOK_PROFILE`` then ``Config.hook_profile`` selects the
profile, ``SEAMEM_DISABLED_HOOKS`` subtracts events, and a co-installed
``claude-mem`` degrades ``standard`` to stop + pre-compact only. This module
imports neither the engine nor numpy; ``stop`` spawns the heavy build.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import hashlib
import json
import logging
import os
import re
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable

from . import config
from .parsers import for_harness
from .store import Store

PLUGIN_ROOT = Path(__file__).resolve().parents[2]
HOOK_NAMES = config.HOOK_EVENTS
MAX_WINDOWS = 16
WINDOW_LINES = 4000
DEDUPE_WINDOW = 8
ANCHOR_REFS = 8
MAX_SESSION_CARD_CHARS = 2000
DEFAULT_HARNESS = 'claude-code'
COEXISTENCE_EVENTS = frozenset({'session-start', 'user-prompt-submit'})
COEXISTENCE_NOTE = 'coexisting with claude-mem; injection stays off unless profile=full'
LOGGER = logging.getLogger(__name__)


def handle(event_name: str, event: Mapping[str, Any] | None) -> dict[str, Any]:
    """Dispatch one hook event; never raises and always returns a dict."""
    handler = _HANDLERS.get(event_name)
    if handler is None:
        return {}
    payload: Mapping[str, Any] = event if isinstance(event, Mapping) else {}
    try:
        result = handler(payload)
        return result if isinstance(result, dict) else {}
    except Exception as exc:  # noqa: BLE001 - a hook must never break the harness
        LOGGER.exception('%s failed: %s', event_name, exc)
        return {}


def main(event_name: str) -> int:
    """Read one event from stdin, print one JSON object, always return 0."""
    _configure_stderr_logging()
    event: dict[str, Any] = {}
    try:
        raw = '' if sys.stdin is None or sys.stdin.isatty() else sys.stdin.read()
    except Exception:  # noqa: BLE001 - closed stdin is not a hook failure
        raw = ''
    if raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                event = parsed
        except (json.JSONDecodeError, ValueError):
            LOGGER.warning('hook %s: invalid stdin JSON', event_name)
    result = handle(event_name, event)
    try:
        sys.stdout.write(json.dumps(result, ensure_ascii=False) + '\n')
        sys.stdout.flush()
    except Exception:  # noqa: BLE001 - stdout may already be gone
        LOGGER.exception('hook %s: stdout write failed', event_name)
    return 0


def _gate(event: Mapping[str, Any], name: str) -> config.Config | None:
    """Return the opt-in config when ``name`` may run, else ``None``.

    :func:`config.find` never creates state, so an un-opted-in project gets
    no store, no log and no directory.
    """
    root = _cwd(event)
    harness = (os.environ.get('SEAMEM_HARNESS') or DEFAULT_HARNESS).strip() or DEFAULT_HARNESS
    cfg = config.find_or_enable(root, harness)
    if cfg is None or not cfg.enabled or cfg.mode == 'off':
        return None
    if name not in config.events_for(cfg):
        return None
    if (name in COEXISTENCE_EVENTS and config.profile_for(cfg) == 'standard'
            and config.claude_mem_enabled(root)):
        _log(cfg.state_dir, COEXISTENCE_NOTE)
        return None
    return cfg


def _session_start(event: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _gate(event, 'session-start')
    if cfg is None:
        return {}
    transcript = _transcript(event)
    session_id = _session_id(event, transcript)
    if _ingest(cfg, transcript, session_id) is None:
        return {}
    if cfg.mode == 'paper':
        return {}
    return _context('SessionStart', _card(cfg))


POINTER = ('SeaMem: this project has indexed past sessions. If the question depends on '
           'earlier decisions, past errors, file paths or conventions, call the SeaMem '
           'seamem_search tool FIRST, before grepping or reading the repository - the '
           'repository does not contain that history. Ignore this for unrelated tasks.')


def _pointer_context() -> dict[str, Any]:
    return _context('UserPromptSubmit', POINTER)


POINTER_LEXICAL_MAX_SHARDS = 200


def _pointer_lexical_limit() -> int:
    """Shard count above which the hook skips the Owner lexical scan.

    The pointer is best effort. Loading a large shard tree for a prompt with no
    memory-intent word used to exceed the 10s hook timeout; counting manifests
    is cheap, loading their structures is not.
    """
    raw = (os.environ.get('SEAMEM_HOOK_POINTER_MAX_SHARDS') or '').strip()
    if not raw:
        return POINTER_LEXICAL_MAX_SHARDS
    try:
        value = int(raw)
    except ValueError:
        return POINTER_LEXICAL_MAX_SHARDS
    return max(0, value)


def _pointer_needed(cfg: config.Config, prompt: str) -> bool:
    """Intent words, or a lexical cue against the stored Owners.

    A lexical cue is only attempted for a small store: on a large store the
    shard scan is skipped so UserPromptSubmit stays under its hook timeout.
    """
    if _memory_intent(prompt):
        return True
    try:
        from . import recall, shards
        if shards.count_shards(cfg.state_dir) > _pointer_lexical_limit():
            return False
        loaded = shards.load_shards(cfg.state_dir, limit=8)
        if not loaded:
            return False
        return bool(recall.rank_owners(loaded, prompt)[2])
    except Exception:  # noqa: BLE001 - a pointer is best effort
        return False


def _user_prompt_submit(event: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _gate(event, 'user-prompt-submit')
    if cfg is None:
        return {}
    prompt = event.get('prompt')
    if not isinstance(prompt, str):
        return {}
    prompt = prompt.strip()
    if not prompt or prompt.startswith('/'):
        return {}
    if len(prompt) < cfg.min_prompt_chars:
        return {}
    if cfg.mode == 'paper':
        return _pointer_context() if _pointer_needed(cfg, prompt) else {}
    if config.profile_for(cfg) == 'minimal':
        return _pointer_context() if _pointer_needed(cfg, prompt) else {}
    state_path = Path(cfg.state_dir) / 'state.json'
    state = _read_state(state_path)
    digest = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
    hashes = _prompt_hashes(state)
    if digest in hashes[-DEDUPE_WINDOW:]:
        return {}
    text = _prompt_recall(cfg, prompt)
    state['prompt_hashes'] = (hashes + [digest])[-DEDUPE_WINDOW:]
    state['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    _write_state(state_path, state)
    return _context('UserPromptSubmit', text)


def _stop(event: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _gate(event, 'stop')
    if cfg is None:
        return {}
    transcript = _transcript(event)
    session_id = _session_id(event, transcript)
    if _ingest(cfg, transcript, session_id) is None:
        return {}
    _spawn_build(session_id, cfg)
    return {}


def _spawn_build(session_id: str, cfg: config.Config) -> None:
    state_dir = cfg.state_dir
    if not session_id:
        _log(state_dir, 'stop: no session id, build skipped')
        return
    binary = PLUGIN_ROOT / 'bin' / 'seamem-plugin'
    if not binary.exists():
        _log(state_dir, f'stop: {binary} missing, build skipped')
        return
    try:
        subprocess.Popen(
            [sys.executable, str(binary), 'build', '--session', session_id,
             '--project', cfg.project_root, '--harness', cfg.harness],
            cwd=str(PLUGIN_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        _log(state_dir, f'stop: build spawn failed: {exc}', exc_info=True)


def _pre_compact(event: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _gate(event, 'pre-compact')
    if cfg is None:
        return {}
    transcript = _transcript(event)
    session_id = _session_id(event, transcript)
    state_path = Path(cfg.state_dir) / 'state.json'
    state = _read_state(state_path)
    now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    state['anchor'] = {
        'session_id': session_id,
        'evidence_refs': _anchor_refs(cfg, session_id),
        'at': now,
    }
    state['updated_at'] = now
    _write_state(state_path, state)
    return {}


def _anchor_refs(cfg: config.Config, session_id: str) -> list[str]:
    path = Path(cfg.db_path)
    if not path.exists():
        return []
    try:
        with Store(path) as store:
            if session_id:
                row = store.db.execute(
                    'SELECT id, session_id FROM sessions WHERE session_id=? '
                    'ORDER BY updated_at DESC LIMIT 1', (session_id,)).fetchone()
            else:
                row = store.db.execute(
                    'SELECT id, session_id FROM sessions ORDER BY updated_at DESC LIMIT 1'
                ).fetchone()
            if row is None:
                return []
            rows = store.db.execute(
                'SELECT entry_id FROM records WHERE session_key=? '
                'ORDER BY seq DESC, id DESC LIMIT ?', (row['id'], ANCHOR_REFS)).fetchall()
            return [f"{row['session_id']}:{item['entry_id']}" for item in reversed(rows)]
    except Exception as exc:  # noqa: BLE001 - anchors are best effort
        _log(cfg.state_dir, f'anchor refs unavailable: {exc}', exc_info=True)
        return []


def _ingest(cfg: config.Config, transcript: Path | None, session_id: str) -> str | None:
    """Parse new transcript lines into the store; ``None`` when there is no file."""
    if transcript is None:
        return None
    canonical = session_id or transcript.stem or 'unknown'
    module = _parser_for(cfg, transcript)
    records_added = 0
    with Store(cfg.db_path) as store:
        key = store.session_key(module.HARNESS, canonical, path=str(transcript))
        byte_offset, line_offset = store.offset(key)
        total = _stored_count(store, key)
        for _window in range(MAX_WINDOWS):
            records, new_byte, new_line = module.parse(
                transcript, byte_offset=byte_offset, line_offset=line_offset,
                max_lines=WINDOW_LINES)
            if not records and new_byte == byte_offset and new_line == line_offset:
                break
            normalised = [record if record.session_id == canonical
                          else replace(record, session_id=canonical) for record in records]
            inserted = store.insert_records(normalised)
            records_added += inserted
            total += inserted
            store.set_offset(key, new_byte, new_line, total)
            if new_byte == byte_offset and new_line == line_offset:
                break
            byte_offset, line_offset = new_byte, new_line
    if records_added:
        _log(cfg.state_dir, f'ingested {records_added} records from {transcript.name}')
    return canonical


def _parser_for(cfg: config.Config, transcript: Path) -> Any:
    try:
        return for_harness(_harness_for(cfg, transcript))
    except ValueError:
        return for_harness(DEFAULT_HARNESS)


def _harness_for(cfg: config.Config, transcript: Path) -> str:
    name = transcript.name.lower()
    text = str(transcript).replace('\\', '/').lower()
    if '/.codex/' in text or '/codex/sessions/' in text or name.startswith('rollout-'):
        return 'codex'
    if '/.dsh/' in text or name.endswith('.jsonl.zstd'):
        return 'dsh'
    configured = (cfg.harness or DEFAULT_HARNESS).lower()
    if configured != DEFAULT_HARNESS:
        return configured
    if '/.claude/' in text:
        return DEFAULT_HARNESS
    return configured


def _stored_count(store: Store, key: int) -> int:
    row = store.db.execute(
        'SELECT record_count FROM ingest_state WHERE session_key=?', (key,)).fetchone()
    return int(row[0]) if row else 0


def _card(cfg: config.Config) -> str:
    budget = max(0, min(cfg.budget_session, MAX_SESSION_CARD_CHARS))
    try:
        from . import format as renderer  # noqa: PLC0415 - optional sibling module
        from . import recall, shards
        loaded = shards.load_shards(cfg.state_dir, limit=shards.search_limit(cfg.state_dir))
        if not loaded:
            return ''
        packet = recall.card(loaded, budget_chars=budget)
        if getattr(packet, 'empty', True):
            return ''
        return _cap(renderer.render(packet), budget)
    except Exception as exc:  # noqa: BLE001 - a broken recall path stays silent
        _log(cfg.state_dir, f'session card unavailable: {exc}', exc_info=True)
        return ''


_MEMORY_INTENT = re.compile(
    r'上次|之前|以前|当时|上周|过去|历史|记得|记录|决策|决定|为什么|原因|做过什么|干了什么|'
    r'last time|previously|earlier|before|why did|decision|remember|recall|what did we',
    re.IGNORECASE)


def _memory_intent(prompt: str) -> bool:
    """True when the prompt plausibly asks about past project history."""
    return bool(_MEMORY_INTENT.search(prompt))


def _prompt_recall(cfg: config.Config, prompt: str) -> str:
    try:
        from . import format as renderer  # noqa: PLC0415 - optional sibling module
        from . import recall, shards
        loaded = shards.load_shards(cfg.state_dir, limit=shards.search_limit(cfg.state_dir))
        if not loaded:
            return ''
        packet = recall.recall(loaded, prompt, budget_chars=cfg.budget_prompt,
                               max_items=cfg.max_items)
        if getattr(packet, 'empty', True):
            return ''
        trace = getattr(packet, 'trace', {}) or {}
        if not trace.get('cue', True) and not _memory_intent(prompt):
            _log(cfg.state_dir, 'prompt recall skipped: no cue and no memory intent')
            return ''
        return _cap(renderer.render(packet), cfg.budget_prompt)
    except Exception as exc:  # noqa: BLE001 - prompt recall is best effort
        _log(cfg.state_dir, f'prompt recall unavailable: {exc}', exc_info=True)
        return ''


def _cwd(event: Mapping[str, Any]) -> str:
    value = event.get('cwd')
    if isinstance(value, str) and value.strip():
        return value
    return os.getcwd()


def _transcript(event: Mapping[str, Any]) -> Path | None:
    for key in ('transcript_path', 'transcriptPath'):
        value = event.get(key)
        if isinstance(value, str) and value.strip():
            path = Path(value).expanduser()
            return path if path.is_file() else None
    return None


def _session_id(event: Mapping[str, Any], transcript: Path | None) -> str:
    for key in ('session_id', 'sessionId'):
        value = event.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return transcript.stem if transcript is not None else ''


def _context(event_name: str, text: str) -> dict[str, Any]:
    if not text or not text.strip():
        return {}
    return {'hookSpecificOutput': {'hookEventName': event_name, 'additionalContext': text}}


def _cap(text: str, limit: int) -> str:
    """Trim rendered memory so a hook payload never exceeds its budget."""
    if not text:
        return ''
    limit = max(0, int(limit))
    if limit == 0:
        return ''
    if len(text) <= limit:
        return text
    closing = '</seamem-memory>'
    stripped = text.rstrip()
    if stripped.endswith(closing) and limit > len(closing) + 64:
        body = stripped[:-len(closing)].rstrip()
        allowed = limit - len(closing) - 1
        return body[:allowed].rstrip() + '\n' + closing
    return text[:limit]


def _read_state(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _write_state(path: Path, state: dict[str, Any]) -> None:
    config.write_atomic(path, json.dumps(state, indent=2, ensure_ascii=False) + '\n')


def _prompt_hashes(state: dict[str, Any]) -> list[str]:
    values = state.get('prompt_hashes')
    return [value for value in values if isinstance(value, str)] if isinstance(values, list) else []


def _log(state_dir: str | None, message: str, *, exc_info: bool = False) -> None:
    try:
        base = Path(state_dir) if state_dir else Path(
            os.environ.get('SEAMEM_HOME', '~/.seamem')).expanduser()
        log_dir = base / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger(f'seamem.hooks.file.{abs(hash(str(base)))}')
        if not logger.handlers:
            handler = logging.FileHandler(log_dir / 'hooks.log', encoding='utf-8')
            handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
            logger.propagate = False
        logger.info(message, exc_info=exc_info)
    except Exception:  # noqa: BLE001 - never let logging fail a hook
        pass


def _configure_stderr_logging() -> None:
    if LOGGER.handlers:
        return
    LOGGER.addHandler(logging.StreamHandler(sys.stderr))
    LOGGER.setLevel(logging.WARNING)
    LOGGER.propagate = False


_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    'session-start': _session_start,
    'user-prompt-submit': _user_prompt_submit,
    'stop': _stop,
    'pre-compact': _pre_compact,
}
