"""Parser for DeepSeek Harness (DSH) session archives.

DSH stores one session per file at
``<DSH_HOME>/sessions/**/session.v4.jsonl.zstd`` (``DSH_HOME`` defaults to
``~/.dsh``).  The file is a zstd-compressed, multi-frame JSONL stream.  Because
compressed byte offsets are not stable line boundaries, this parser always
decompresses the whole archive and makes the returned offsets *decompressed
line* based::

    parse(path, *, byte_offset=0, line_offset=0, max_lines=4000)
        -> (records, 0, new_line_offset)

``byte_offset`` is accepted for signature parity with the other harnesses and
is always returned as ``0``.  Only newline-terminated decompressed lines are
consumed, so a frame still being appended is never half-parsed.

Event shapes handled
--------------------

* ``{"type": "session", "id", "cwd", "createdAt"}`` -- establishes the session
  id, working directory and timestamp fallback; emits no record.
* ``{"type": "user/message", "seq", "time", "data": {"id", "role",
  "content": [{"type": "text", "text": ...}]}}`` -> ``user`` records.
* ``{"type": "assistant/message", "seq", "time", "data": {"message":
  {"content": [{"type": "text"}, {"type": "reasoning"},
  {"type": "tool-call", "id", "name", "arguments"}]}}}`` -> ``assistant``
  records for text blocks and ``tool`` records for tool calls.  ``reasoning``
  blocks are skipped.
* ``{"type": "tool/result", "seq", "time", "data": {"message": {"content":
  [{"type": "text"}], "toolCallId"}}}`` -> ``tool`` records whose speaker is
  the tool name recorded for the matching call id (resolved across windows).

Every other event type (``step/start``, ``turn/start``, ``job/*``,
``permission/*``, ``delivery-accepted`` ...) is ignored.  Entry ids are
``dsh-<event seq>-<block index>`` and stay stable across re-parses; ``seq`` is
the DSH event sequence number.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable

from ..model import Record
from . import build_record, load_entry, string_field

HARNESS = 'dsh'

try:  # DSH ingest is the only optional dependency in this package.
    import zstandard as _zstandard
except ImportError:  # pragma: no cover - exercised by the skip test only
    _zstandard = None

_READ_CHUNK = 1 << 20
_SESSION = 'session'
_USER = 'user/message'
_ASSISTANT = 'assistant/message'
_TOOL_RESULT = 'tool/result'
_TEXT = 'text'
_REASONING = 'reasoning'
_TOOL_CALL = 'tool-call'


# --- archive reader --------------------------------------------------------

def _require_zstandard() -> Any:
    if _zstandard is None:
        raise ImportError(
            'the DeepSeek Harness parser needs the `zstandard` package: '
            'pip install zstandard')
    return _zstandard


def _read_lines(path: Path) -> list[bytes]:
    """Decompress ``path`` and return its complete newline-terminated lines."""
    zstd = _require_zstandard()
    chunks: list[bytes] = []
    try:
        with path.open('rb') as stream:
            reader = zstd.ZstdDecompressor().stream_reader(
                stream, read_across_frames=True)
            try:
                while True:
                    chunk = reader.read(_READ_CHUNK)
                    if not chunk:
                        break
                    chunks.append(chunk)
            except zstd.ZstdError:
                # A frame still being written: keep the complete prefix.
                pass
            finally:
                reader.close()
    except OSError:
        return []
    return b''.join(chunks).split(b'\n')[:-1]


# --- public API ------------------------------------------------------------

def session_hint(path: str | Path) -> str:
    """Session id from the leading ``session`` event, else the path stem.

    The watcher needs the id before it knows how many lines were consumed, so
    this reads only until the first newline instead of the whole archive.
    """
    target = Path(path)
    zstd = _require_zstandard()
    buffer = b''
    try:
        with target.open('rb') as stream:
            reader = zstd.ZstdDecompressor().stream_reader(
                stream, read_across_frames=True)
            try:
                while b'\n' not in buffer and len(buffer) < _READ_CHUNK:
                    chunk = reader.read(4096)
                    if not chunk:
                        break
                    buffer += chunk
            except zstd.ZstdError:
                pass
            finally:
                reader.close()
    except OSError:
        return target.stem
    entry = load_entry(buffer.split(b'\n', 1)[0])
    if isinstance(entry, dict) and entry.get('type') == _SESSION:
        value = string_field(entry, 'id', 'session_id')
        if value:
            return value
    return target.stem


def session_cwd(path: str | Path) -> str:
    """Working directory from the leading DSH session event, or ``''``."""
    target = Path(path)
    zstd = _require_zstandard()
    buffer = b''
    try:
        with target.open('rb') as stream:
            reader = zstd.ZstdDecompressor().stream_reader(stream, read_across_frames=True)
            try:
                while b'\n' not in buffer and len(buffer) < _READ_CHUNK:
                    chunk = reader.read(4096)
                    if not chunk:
                        break
                    buffer += chunk
            except zstd.ZstdError:
                pass
            finally:
                reader.close()
    except OSError:
        return ''
    entry = load_entry(buffer.split(b'\n', 1)[0])
    if isinstance(entry, dict) and entry.get('type') == _SESSION:
        return string_field(entry, 'cwd')
    return ''


def parse(path: str | Path, *, byte_offset: int = 0, line_offset: int = 0,
          max_lines: int = 4000) -> tuple[list[Record], int, int]:
    """Incrementally parse a DSH session archive.

    Returns ``(records, 0, new_line_offset)``.  The compressed ``byte_offset``
    is deliberately not used or advanced; persist ``line_offset`` instead.
    """
    target = Path(path)
    lines = _read_lines(target)
    start = max(0, int(line_offset))
    stop = min(len(lines), start + max(0, int(max_lines)))
    session_id, cwd, session_ts = _prefix_context(lines[:stop], target.stem)
    window: list[tuple[int, dict[str, Any]]] = []
    tool_names: dict[str, str] = {}
    for index in range(start, stop):
        entry = load_entry(lines[index])
        if entry is None:
            continue
        window.append((index, entry))
        for call_id, name in _tool_calls(entry):
            tool_names.setdefault(call_id, name)
    needed = {call_id for _index, entry in window
              for call_id in _result_call_ids(entry) if call_id not in tool_names}
    if needed:
        tool_names.update(_prefix_tool_names(lines[:start], needed))
    records: list[Record] = []
    for index, entry in window:
        records.extend(_entry_records(entry, index, session_id, cwd,
                                      session_ts, tool_names))
    return records, 0, max(start, stop)


# --- context ---------------------------------------------------------------

def _prefix_context(lines: Iterable[bytes],
                    fallback_session: str) -> tuple[str, str, str]:
    """Recover session id, cwd and createdAt from lines up to the window end."""
    session_id, cwd, created = fallback_session, '', ''
    for raw in lines:
        if b'"session"' not in raw:
            continue
        entry = load_entry(raw)
        if entry is None or entry.get('type') != _SESSION:
            continue
        session_id = string_field(entry, 'id', 'session_id') or session_id
        cwd = string_field(entry, 'cwd')
        created = _iso_ms(entry.get('createdAt'))
        break
    return session_id, cwd, created


def _prefix_tool_names(lines: Iterable[bytes], wanted: set[str]) -> dict[str, str]:
    """Resolve call ids whose ``tool-call`` block precedes the current window."""
    found: dict[str, str] = {}
    remaining = set(wanted)
    for raw in lines:
        if not remaining:
            break
        if b'tool-call' not in raw:
            continue
        entry = load_entry(raw)
        if entry is None:
            continue
        for call_id, name in _tool_calls(entry):
            if call_id in remaining:
                found[call_id] = name
                remaining.discard(call_id)
    return found


# --- entry dispatch --------------------------------------------------------

def _entry_records(entry: dict[str, Any], line_index: int, session_id: str,
                   cwd: str, session_ts: str,
                   tool_names: dict[str, str]) -> list[Record]:
    event_type = entry.get('type')
    data = entry.get('data')
    if not isinstance(data, dict):
        data = {}
    seq = _event_seq(entry, line_index)
    ts = _iso_ms(entry.get('time')) or session_ts
    if event_type == _USER:
        return _user_records(data, seq, ts, session_id, cwd)
    if event_type == _ASSISTANT:
        return _assistant_records(data, seq, ts, session_id, cwd)
    if event_type == _TOOL_RESULT:
        return _tool_result_records(data, seq, ts, session_id, cwd, tool_names)
    return []


def _user_records(data: dict[str, Any], seq: int, ts: str, session_id: str,
                  cwd: str) -> list[Record]:
    records: list[Record] = []
    for block_index, text in _text_blocks(data.get('content')):
        record = build_record(harness=HARNESS, session_id=session_id,
                              entry_id=f'dsh-{seq}-{block_index}', seq=seq,
                              kind='user', speaker='user', ts=ts, cwd=cwd,
                              text=text)
        if record:
            records.append(record)
    return records


def _assistant_records(data: dict[str, Any], seq: int, ts: str,
                       session_id: str, cwd: str) -> list[Record]:
    message = data.get('message')
    content = message.get('content') if isinstance(message, dict) else None
    records: list[Record] = []
    if not isinstance(content, list):
        return records
    for block_index, block in enumerate(content):
        if not isinstance(block, dict):
            continue
        block_type = block.get('type')
        if block_type == _REASONING:
            continue
        entry_id = f'dsh-{seq}-{block_index}'
        if block_type == _TEXT:
            text = block.get('text')
            record = build_record(harness=HARNESS, session_id=session_id,
                                  entry_id=entry_id, seq=seq, kind='assistant',
                                  speaker='assistant', ts=ts, cwd=cwd, text=text)
        elif block_type == _TOOL_CALL:
            name = string_field(block, 'name') or 'tool'
            record = build_record(harness=HARNESS, session_id=session_id,
                                  entry_id=entry_id, seq=seq, kind='tool',
                                  speaker=name, ts=ts, cwd=cwd,
                                  text=_render_arguments(block.get('arguments')),
                                  tool=True)
        else:
            continue
        if record:
            records.append(record)
    return records


def _tool_result_records(data: dict[str, Any], seq: int, ts: str,
                         session_id: str, cwd: str,
                         tool_names: dict[str, str]) -> list[Record]:
    message = data.get('message')
    content = message.get('content') if isinstance(message, dict) else None
    call_id = _result_call_id(data, message)
    speaker = tool_names.get(call_id, 'tool') if call_id else 'tool'
    records: list[Record] = []
    for block_index, text in _text_blocks(content):
        record = build_record(harness=HARNESS, session_id=session_id,
                              entry_id=f'dsh-{seq}-{block_index}', seq=seq,
                              kind='tool', speaker=speaker, ts=ts, cwd=cwd,
                              text=text, tool=True)
        if record:
            records.append(record)
    return records


# --- helpers ---------------------------------------------------------------

def _event_seq(entry: dict[str, Any], line_index: int) -> int:
    value = entry.get('seq')
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return line_index
    return int(value)


def _text_blocks(content: Any) -> Iterable[tuple[int, str]]:
    """Yield ``(block_index, text)`` for text blocks, preserving order."""
    if isinstance(content, str):
        yield 0, content
        return
    if not isinstance(content, list):
        return
    for block_index, block in enumerate(content):
        if not isinstance(block, dict) or block.get('type') != _TEXT:
            continue
        text = block.get('text')
        if isinstance(text, str):
            yield block_index, text


def _render_arguments(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ''
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


def _result_call_id(data: dict[str, Any], message: Any) -> str:
    if isinstance(message, dict):
        call_id = string_field(message, 'toolCallId', 'callId')
        source = message.get('source')
        if not call_id and isinstance(source, dict):
            call_id = string_field(source, 'callId')
        if call_id:
            return call_id
    return string_field(data, 'toolCallId', 'callId')


def _tool_calls(entry: dict[str, Any]) -> Iterable[tuple[str, str]]:
    if entry.get('type') != _ASSISTANT:
        return
    data = entry.get('data')
    message = data.get('message') if isinstance(data, dict) else None
    content = message.get('content') if isinstance(message, dict) else None
    if not isinstance(content, list):
        return
    for block in content:
        if not isinstance(block, dict) or block.get('type') != _TOOL_CALL:
            continue
        call_id = string_field(block, 'id')
        name = string_field(block, 'name')
        if call_id and name:
            yield call_id, name


def _result_call_ids(entry: dict[str, Any]) -> Iterable[str]:
    if entry.get('type') != _TOOL_RESULT:
        return
    data = entry.get('data')
    message = data.get('message') if isinstance(data, dict) else None
    call_id = _result_call_id(data if isinstance(data, dict) else {}, message)
    if call_id:
        yield call_id


def _iso_ms(value: Any) -> str:
    """Render epoch milliseconds as ISO-8601 UTC with millisecond precision."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return ''
    try:
        moment = datetime.fromtimestamp(float(value) / 1000.0, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return ''
    return moment.isoformat(timespec='milliseconds').replace('+00:00', 'Z')
