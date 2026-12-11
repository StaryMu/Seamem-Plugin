"""Parser for Claude Code transcript JSONL files (``~/.claude/projects/**.jsonl``).

Entry shapes handled
--------------------

* ``{"type": "user", "message": {"role": "user", "content": "..."}, "uuid",
  "sessionId", "timestamp", "cwd"}`` -- plain prompt text.
* A user ``content`` list containing ``{"type": "text", ...}`` and/or
  ``{"type": "tool_result", "tool_use_id": ..., "content": ...}`` blocks.
  Tool results are emitted as ``tool`` records whose speaker is the tool name
  recorded for the matching ``tool_use`` id, even when that ``tool_use``
  appeared earlier in the file (a bounded rescan of the already-consumed
  prefix resolves cross-call ids).
* ``{"type": "assistant", "message": {"content": [{"type": "text"},
  {"type": "tool_use", "id", "name", "input"}, {"type": "thinking"}]}}`` --
  text and tool calls become separate records; ``thinking`` and
  ``redacted_thinking`` blocks are skipped.
* ``{"type": "summary", "summary": "..."}`` -- a ``summary`` record.

Unknown entry types are ignored.  ``isSidechain`` entries are kept with their
normal kind; the flag is not rewritten.  Entry ids use ``uuid`` and fall back
to ``sha256(line)[:16]``; extra records from one entry get a stable suffix.
``seq`` is the absolute source-line index.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from ..model import Record
from . import (build_record, collect_files, fallback_id, flatten_content,
               load_entry, read_window, string_field)

HARNESS = 'claude-code'


def session_cwd(path: str | Path) -> str:
    """Working directory from the leading transcript entries, or ``''``."""
    target = Path(path)
    try:
        with target.open('rb') as stream:
            for _ in range(50):
                raw = stream.readline()
                if not raw:
                    break
                if b'"cwd"' not in raw:
                    continue
                entry = load_entry(raw)
                if not isinstance(entry, dict):
                    continue
                value = entry.get('cwd')
                if isinstance(value, str) and value.strip():
                    return value.strip()
    except OSError:
        pass
    return ''


def parse(path: str | Path, *, byte_offset: int = 0, line_offset: int = 0,
          max_lines: int = 4000) -> tuple[list[Record], int, int]:
    """Incrementally parse a Claude Code transcript.

    Returns ``(records, new_byte_offset, new_line_offset)``.  The offsets are
    safe to persist and pass back in on the next call.
    """
    window = read_window(path, byte_offset=byte_offset, line_offset=line_offset,
                         max_lines=max_lines)
    parsed: list[tuple[int, bytes, dict[str, Any]]] = []
    tool_names: dict[str, str] = {}
    for seq, raw in window.lines:
        entry = load_entry(raw)
        if entry is None:
            continue
        parsed.append((seq, raw, entry))
        for tool_id, name in _tool_uses(entry):
            tool_names.setdefault(tool_id, name)
    unresolved = {tool_id for _seq, _raw, entry in parsed
                  for tool_id in _tool_result_ids(entry) if tool_id not in tool_names}
    if unresolved and byte_offset > 0:
        tool_names.update(_scan_earlier_tool_names(Path(path), byte_offset, unresolved))
    fallback_session = Path(path).stem
    records: list[Record] = []
    for seq, raw, entry in parsed:
        records.extend(_entry_records(entry, raw, seq, fallback_session, tool_names))
    return records, window.byte_offset, window.line_offset


# --- entry dispatch --------------------------------------------------------

def _entry_records(entry: dict[str, Any], raw: bytes, seq: int, fallback_session: str,
                   tool_names: dict[str, str]) -> list[Record]:
    message = entry.get('message')
    kind_type = entry.get('type')
    if not isinstance(kind_type, str):
        if isinstance(message, dict) and isinstance(message.get('role'), str):
            kind_type = message['role']
        elif isinstance(entry.get('role'), str):
            kind_type = entry['role']
    if not isinstance(kind_type, str):
        return []
    kind_type = kind_type.lower()
    session_id = string_field(entry, 'sessionId', 'session_id') or fallback_session
    cwd = string_field(entry, 'cwd')
    ts = string_field(entry, 'timestamp', 'ts')
    uuid = entry.get('uuid')
    base_id = uuid.strip() if isinstance(uuid, str) and uuid.strip() else fallback_id(raw)
    meta = dict(session_id=session_id, cwd=cwd, ts=ts, base_id=base_id, seq=seq,
                raw=raw, tool_names=tool_names)
    if kind_type == 'summary':
        return _summary_records(entry, meta)
    if kind_type == 'user':
        return _user_records(entry, meta)
    if kind_type == 'assistant':
        return _assistant_records(entry, meta)
    return []


def _message_content(entry: dict[str, Any]) -> Any:
    message = entry.get('message')
    if isinstance(message, dict):
        return message.get('content')
    if isinstance(message, str):
        return message
    return entry.get('content')


# --- per-kind builders -----------------------------------------------------

def _summary_records(entry: dict[str, Any], meta: dict[str, Any]) -> list[Record]:
    text = entry.get('summary')
    if not isinstance(text, str) or not text.strip():
        text = flatten_content(entry.get('message') or entry.get('content'))
    record = build_record(harness=HARNESS, session_id=meta['session_id'],
                          entry_id=meta['base_id'], seq=meta['seq'], kind='summary',
                          speaker='system', ts=meta['ts'], cwd=meta['cwd'], text=text)
    return [record] if record else []


def _user_records(entry: dict[str, Any], meta: dict[str, Any]) -> list[Record]:
    content = _message_content(entry)
    text_parts: list[str] = []
    results: list[tuple[int, str, str, tuple[str, ...]]] = []
    if isinstance(content, str):
        text_parts.append(content)
    elif isinstance(content, list):
        for index, block in enumerate(content):
            if not isinstance(block, dict):
                continue
            block_type = block.get('type')
            if block_type == 'text':
                value = block.get('text')
                if isinstance(value, str) and value.strip():
                    text_parts.append(value)
            elif block_type == 'tool_result':
                tool_id = block.get('tool_use_id')
                name = meta['tool_names'].get(tool_id) if isinstance(tool_id, str) else None
                body = flatten_content(block.get('content') if 'content' in block
                                       else block.get('output'))
                if body.strip():
                    results.append((index, name or 'tool', body,
                                    collect_files(block.get('content'))))
    records: list[Record] = []
    text = '\n'.join(part.strip() for part in text_parts if part.strip())
    spoken = build_record(harness=HARNESS, session_id=meta['session_id'],
                          entry_id=meta['base_id'], seq=meta['seq'], kind='user',
                          speaker='user', ts=meta['ts'], cwd=meta['cwd'], text=text)
    if spoken:
        records.append(spoken)
    for index, name, body, files in results:
        record = build_record(harness=HARNESS, session_id=meta['session_id'],
                              entry_id=f"{meta['base_id']}:tool:{index}", seq=meta['seq'],
                              kind='tool', speaker=name, ts=meta['ts'], cwd=meta['cwd'],
                              text=body, files=files, tool=True)
        if record:
            records.append(record)
    return records


def _assistant_records(entry: dict[str, Any], meta: dict[str, Any]) -> list[Record]:
    content = _message_content(entry)
    text_parts: list[str] = []
    calls: list[tuple[int, str, str, tuple[str, ...]]] = []
    if isinstance(content, str):
        text_parts.append(content)
    elif isinstance(content, list):
        for index, block in enumerate(content):
            if not isinstance(block, dict):
                continue
            block_type = block.get('type')
            if block_type in ('thinking', 'redacted_thinking'):
                continue
            if block_type == 'text':
                value = block.get('text')
                if isinstance(value, str) and value.strip():
                    text_parts.append(value)
            elif block_type == 'tool_use':
                name = block.get('name')
                name = name.strip() if isinstance(name, str) and name.strip() else 'tool'
                payload = block.get('input')
                body = _render_payload(payload)
                calls.append((index, name, body, collect_files(payload)))
    records: list[Record] = []
    text = '\n'.join(part.strip() for part in text_parts if part.strip())
    spoken = build_record(harness=HARNESS, session_id=meta['session_id'],
                          entry_id=meta['base_id'], seq=meta['seq'], kind='assistant',
                          speaker='assistant', ts=meta['ts'], cwd=meta['cwd'], text=text)
    if spoken:
        records.append(spoken)
    for index, name, body, files in calls:
        record = build_record(harness=HARNESS, session_id=meta['session_id'],
                              entry_id=f"{meta['base_id']}:tool:{index}", seq=meta['seq'],
                              kind='tool', speaker=name, ts=meta['ts'], cwd=meta['cwd'],
                              text=body, files=files, tool=True)
        if record:
            records.append(record)
    return records


def _render_payload(payload: Any) -> str:
    if isinstance(payload, str):
        return payload
    if payload is None:
        return ''
    try:
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(payload)


# --- tool id maps ----------------------------------------------------------

def _tool_uses(entry: dict[str, Any]) -> Iterable[tuple[str, str]]:
    content = _message_content(entry)
    if not isinstance(content, list):
        return
    for block in content:
        if not isinstance(block, dict) or block.get('type') != 'tool_use':
            continue
        tool_id = block.get('id')
        name = block.get('name')
        if isinstance(tool_id, str) and tool_id and isinstance(name, str) and name.strip():
            yield tool_id, name.strip()


def _tool_result_ids(entry: dict[str, Any]) -> Iterable[str]:
    content = _message_content(entry)
    if not isinstance(content, list):
        return
    for block in content:
        if not isinstance(block, dict) or block.get('type') != 'tool_result':
            continue
        tool_id = block.get('tool_use_id')
        if isinstance(tool_id, str) and tool_id:
            yield tool_id


def _scan_earlier_tool_names(path: Path, stop_byte: int,
                             wanted: set[str]) -> dict[str, str]:
    """Resolve tool ids whose ``tool_use`` lies before the current window."""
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
                if b'tool_use' not in raw:
                    continue
                entry = load_entry(raw)
                if entry is None:
                    continue
                for tool_id, name in _tool_uses(entry):
                    found[tool_id] = name
                    remaining.discard(tool_id)
    except OSError:
        return found
    return found
