"""Parser for Codex rollout JSONL files (``~/.codex/sessions/**.jsonl``).

Supported shapes (one or more per file; unknown types are ignored)
------------------------------------------------------------------

* ``{"type": "session_meta", "payload": {"id", "cwd", "originator"}}`` --
  establishes the session id and working directory, emits no record.
* ``{"type": "turn_context", "payload": {"cwd", ...}}`` -- updates cwd.
* ``{"type": "response_item", "payload": {"type": "message", "role":
  "user"|"assistant", "content": [{"type": "input_text"|"output_text",
  "text": ...}]}}``.
* ``{"type": "response_item", "payload": {"type": "function_call", "name",
  "arguments", "call_id"}}`` and ``custom_tool_call`` / ``local_shell_call``
  -> ``tool`` records; ``function_call_output`` / ``custom_tool_call_output``
  -> ``tool`` records whose speaker is resolved through ``call_id`` (including
  calls seen earlier in the file).
* ``{"type": "event_msg", "payload": {"type": "user_message"|"agent_message",
  "message": ...}}`` -> user/assistant records.  ``agent_reasoning`` and
  ``reasoning`` are skipped as thinking.
* Legacy top-level ``{"role": "user"|"assistant", "content": ...}`` and
  ``{"message": {"role", "content"}}`` shapes.

Entry ids prefer a payload/event ``id``, then ``call:<call_id>`` /
``out:<call_id>`` for tool traffic, and fall back to ``sha256(line)[:16]``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from ..model import Record
from . import (build_record, collect_files, fallback_id, flatten_content,
               load_entry, read_window, string_field)

HARNESS = 'codex'
_CALL_TYPES = ('function_call', 'custom_tool_call', 'local_shell_call')
_OUTPUT_TYPES = ('function_call_output', 'custom_tool_call_output')
_REASONING_TYPES = ('reasoning', 'agent_reasoning')


def session_cwd(path: str | Path) -> str:
    """Working directory from the leading Codex metadata, or ``''``."""
    target = Path(path)
    try:
        with target.open('rb') as stream:
            for _ in range(50):
                raw = stream.readline()
                if not raw:
                    break
                if b'"cwd"' not in raw and b'session_meta' not in raw and b'turn_context' not in raw:
                    continue
                entry = load_entry(raw)
                if not isinstance(entry, dict):
                    continue
                payload = entry.get('payload')
                for value in ((payload.get('cwd') if isinstance(payload, dict) else None),
                              entry.get('cwd')):
                    if isinstance(value, str) and value.strip():
                        return value.strip()
    except OSError:
        pass
    return ''


def parse(path: str | Path, *, byte_offset: int = 0, line_offset: int = 0,
          max_lines: int = 4000) -> tuple[list[Record], int, int]:
    """Incrementally parse a Codex rollout, returning ``(records, byte, line)``."""
    window = read_window(path, byte_offset=byte_offset, line_offset=line_offset,
                         max_lines=max_lines)
    target = Path(path)
    fallback_session = target.stem
    context = _seed_context(target, byte_offset, fallback_session)
    tool_names: dict[str, str] = {}
    parsed: list[tuple[int, bytes, dict[str, Any], dict[str, str]]] = []
    for seq, raw in window.lines:
        entry = load_entry(raw)
        if entry is None:
            continue
        _update_context(entry, context)
        parsed.append((seq, raw, entry, dict(context)))
        for call_id, name in _tool_calls(entry):
            tool_names.setdefault(call_id, name)
    unresolved = {call_id for _seq, _raw, entry, _ctx in parsed
                  for call_id in _output_call_ids(entry) if call_id not in tool_names}
    if unresolved and byte_offset > 0:
        tool_names.update(_scan_earlier_calls(target, byte_offset, unresolved))
    records: list[Record] = []
    for seq, raw, entry, snapshot in parsed:
        records.extend(_entry_records(entry, raw, seq, snapshot, tool_names))
    return records, window.byte_offset, window.line_offset


# --- context ---------------------------------------------------------------

def _seed_context(path: Path, stop_byte: int, fallback_session: str) -> dict[str, str]:
    """Recover session id/cwd carried by lines before the current window."""
    context = {'session_id': fallback_session, 'cwd': ''}
    if stop_byte <= 0 or not path.is_file():
        return context
    try:
        with path.open('rb') as stream:
            position = 0
            while position < stop_byte:
                raw = stream.readline()
                if not raw or not raw.endswith(b'\n'):
                    break
                position = stream.tell()
                if position > stop_byte:
                    break
                if b'session_meta' not in raw and b'turn_context' not in raw \
                        and b'"cwd"' not in raw:
                    continue
                entry = load_entry(raw)
                if entry is not None:
                    _update_context(entry, context)
    except OSError:
        return context
    return context


def _update_context(entry: dict[str, Any], context: dict[str, str]) -> None:
    payload = entry.get('payload')
    if isinstance(payload, dict):
        cwd = payload.get('cwd')
        if isinstance(cwd, str) and cwd.strip():
            context['cwd'] = cwd.strip()
        if entry.get('type') in ('session_meta', 'session'):
            session = string_field(payload, 'id', 'session_id')
            if session:
                context['session_id'] = session
    cwd = entry.get('cwd')
    if isinstance(cwd, str) and cwd.strip():
        context['cwd'] = cwd.strip()
    session = string_field(entry, 'session_id')
    if session:
        context['session_id'] = session


# --- entry dispatch --------------------------------------------------------

def _entry_records(entry: dict[str, Any], raw: bytes, seq: int,
                   context: dict[str, str], tool_names: dict[str, str]) -> list[Record]:
    payload = entry.get('payload')
    entry_type = entry.get('type')
    ts = string_field(entry, 'timestamp', 'ts')
    if isinstance(payload, dict):
        if entry_type == 'response_item':
            return _response_item_records(payload, raw, seq, context, tool_names, ts)
        if entry_type == 'event_msg':
            return _event_msg_records(payload, raw, seq, context, ts)
        if entry_type == 'message':
            return _message_records(payload, raw, seq, context, ts)
    candidate: dict[str, Any] | None = None
    if isinstance(entry.get('role'), str):
        candidate = entry
    elif isinstance(entry.get('message'), dict):
        candidate = entry['message']
    if candidate is not None:
        return _message_records(candidate, raw, seq, context, ts)
    return []


def _response_item_records(payload: dict[str, Any], raw: bytes, seq: int,
                           context: dict[str, str], tool_names: dict[str, str],
                           ts: str) -> list[Record]:
    item_type = payload.get('type')
    if item_type == 'message':
        return _message_records(payload, raw, seq, context, ts)
    if item_type in _REASONING_TYPES:
        return []
    if item_type in _CALL_TYPES:
        return _call_records(payload, raw, seq, context, ts)
    if item_type in _OUTPUT_TYPES:
        return _output_records(payload, raw, seq, context, tool_names, ts)
    return []


def _event_msg_records(payload: dict[str, Any], raw: bytes, seq: int,
                       context: dict[str, str], ts: str) -> list[Record]:
    event_type = payload.get('type')
    if event_type in _REASONING_TYPES:
        return []
    if event_type == 'user_message':
        kind, speaker = 'user', 'user'
    elif event_type == 'agent_message':
        kind, speaker = 'assistant', 'assistant'
    else:
        return []
    text = payload.get('message')
    if text is None:
        text = payload.get('text')
    if text is None:
        text = payload.get('content')
    record = build_record(harness=HARNESS, session_id=context['session_id'],
                          entry_id=_payload_id(payload) or fallback_id(raw), seq=seq,
                          kind=kind, speaker=speaker, ts=ts or _timestamp(payload),
                          cwd=context['cwd'], text=text)
    return [record] if record else []


def _message_records(payload: dict[str, Any], raw: bytes, seq: int,
                     context: dict[str, str], ts: str) -> list[Record]:
    role = payload.get('role')
    if role not in ('user', 'assistant'):
        return []
    content = payload.get('content')
    if content is None:
        content = payload.get('message')
    if content is None:
        content = payload.get('text')
    record = build_record(harness=HARNESS, session_id=context['session_id'],
                          entry_id=_payload_id(payload) or fallback_id(raw), seq=seq,
                          kind=role, speaker=role, ts=ts or _timestamp(payload),
                          cwd=context['cwd'], text=flatten_content(content),
                          files=collect_files(content))
    return [record] if record else []


def _call_records(payload: dict[str, Any], raw: bytes, seq: int,
                  context: dict[str, str], ts: str) -> list[Record]:
    item_type = payload.get('type')
    name = string_field(payload, 'name') or ('shell' if item_type == 'local_shell_call'
                                             else 'tool')
    call_id = string_field(payload, 'call_id')
    body_value = payload.get('arguments')
    if body_value is None:
        body_value = payload.get('input')
    if body_value is None and item_type == 'local_shell_call':
        body_value = payload.get('action')
    if body_value is None:
        body_value = payload.get('command')
    body = body_value if isinstance(body_value, str) else flatten_content(body_value)
    entry_id = _payload_id(payload) or (f'call:{call_id}' if call_id else fallback_id(raw))
    record = build_record(harness=HARNESS, session_id=context['session_id'],
                          entry_id=entry_id, seq=seq, kind='tool', speaker=name,
                          ts=ts or _timestamp(payload), cwd=context['cwd'], text=body,
                          files=collect_files(_maybe_json(body_value)), tool=True)
    return [record] if record else []


def _output_records(payload: dict[str, Any], raw: bytes, seq: int,
                    context: dict[str, str], tool_names: dict[str, str],
                    ts: str) -> list[Record]:
    call_id = string_field(payload, 'call_id')
    name = tool_names.get(call_id, 'tool') if call_id else 'tool'
    output = payload.get('output')
    if output is None:
        output = payload.get('content')
    entry_id = _payload_id(payload) or (f'out:{call_id}' if call_id else fallback_id(raw))
    record = build_record(harness=HARNESS, session_id=context['session_id'],
                          entry_id=entry_id, seq=seq, kind='tool', speaker=name,
                          ts=ts or _timestamp(payload), cwd=context['cwd'],
                          text=flatten_content(output), tool=True)
    return [record] if record else []


# --- helpers ---------------------------------------------------------------

def _timestamp(payload: dict[str, Any]) -> str:
    return string_field(payload, 'timestamp', 'ts')


def _payload_id(payload: dict[str, Any]) -> str:
    return string_field(payload, 'id', 'event_id')


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return value
    return value


def _tool_calls(entry: dict[str, Any]) -> Iterable[tuple[str, str]]:
    payload = entry.get('payload')
    if not isinstance(payload, dict) or payload.get('type') not in _CALL_TYPES:
        return
    call_id = string_field(payload, 'call_id')
    name = string_field(payload, 'name') or ('shell' if payload.get('type') ==
                                              'local_shell_call' else '')
    if call_id and name:
        yield call_id, name


def _output_call_ids(entry: dict[str, Any]) -> Iterable[str]:
    payload = entry.get('payload')
    if not isinstance(payload, dict) or payload.get('type') not in _OUTPUT_TYPES:
        return
    call_id = string_field(payload, 'call_id')
    if call_id:
        yield call_id


def _scan_earlier_calls(path: Path, stop_byte: int,
                        wanted: set[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    remaining = set(wanted)
    try:
        with path.open('rb') as stream:
            position = 0
            while position < stop_byte and remaining:
                raw = stream.readline()
                if not raw or not raw.endswith(b'\n'):
                    break
                position = stream.tell()
                if position > stop_byte:
                    break
                if not any(marker in raw for marker in
                           (b'function_call', b'custom_tool_call', b'local_shell_call')):
                    continue
                entry = load_entry(raw)
                if entry is None:
                    continue
                for call_id, name in _tool_calls(entry):
                    found[call_id] = name
                    remaining.discard(call_id)
    except OSError:
        return found
    return found
