"""Transcript parsers for the harnesses SeaMem supports.

Every harness module exposes the same incremental reader::

    parse(path, *, byte_offset=0, line_offset=0, max_lines=4000)
        -> tuple[list[Record], int, int]

The two returned integers are the byte offset of the first byte not yet
consumed and the number of newline-terminated lines consumed from the start of
the file.  A final line without a trailing ``\\n`` is never consumed, so an
in-flight write can neither be half-parsed nor parsed twice.  ``dsh`` archives
are zstd-compressed, so that parser always returns ``byte_offset=0`` and
advances only the decompressed line offset.

For line-oriented harnesses, records are emitted with ``seq`` set to the
absolute 0-based source-line index; ``dsh`` uses the event sequence number.
Records produced from one multi-block entry (text plus tool calls) share that
index; the store orders by row id, not by ``seq``.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from ..model import Record
from ..redact import redact

MAX_TOOL_CHARS = 2000
_FILE_KEYS = ('file_path', 'notebook_path', 'path', 'filename')
_FILE_LIST_KEYS = ('files', 'file_paths', 'paths')
_MAX_FILE_DEPTH = 6


@dataclass(frozen=True)
class LineWindow:
    """Complete lines read from one incremental slice of a transcript."""

    lines: tuple[tuple[int, bytes], ...]
    byte_offset: int
    line_offset: int

    @property
    def empty(self) -> bool:
        return not self.lines


# --- incremental line reader ----------------------------------------------

def read_window(path: str | Path, *, byte_offset: int = 0, line_offset: int = 0,
                max_lines: int = 4000) -> LineWindow:
    """Read at most ``max_lines`` complete lines after ``line_offset`` skipped ones.

    ``byte_offset`` must point at a line boundary (normally a value previously
    returned by this helper).  When ``byte_offset`` is 0, ``line_offset`` is
    used to skip that many already-consumed lines; when it is non-zero the byte
    position is authoritative and ``line_offset`` is treated as the absolute
    consumed-line count (the value this helper returned last time), so passing
    both returned offsets back never skips lines twice.

    The returned offsets always point at a boundary of a *complete* line, or
    at the same place when nothing was consumed.
    """
    target = Path(path)
    safe_byte = max(0, int(byte_offset))
    safe_line = max(0, int(line_offset))
    safe_max = max(0, int(max_lines))
    if safe_max == 0 or not target.is_file():
        return LineWindow((), safe_byte, safe_line)
    base = 0 if safe_byte == 0 else safe_line
    skip = max(0, safe_line - base)
    output: list[tuple[int, bytes]] = []
    position = safe_byte
    index = 0
    processed = 0
    try:
        with target.open('rb') as stream:
            stream.seek(safe_byte)
            while processed < safe_max:
                raw = stream.readline()
                if not raw:
                    break
                if not raw.endswith(b'\n'):
                    # The writer is still on this line; leave the offset before it.
                    break
                position = stream.tell()
                current = index
                index += 1
                if current < skip:
                    continue
                output.append((base + current, raw.rstrip(b'\r\n')))
                processed += 1
    except OSError:
        return LineWindow((), safe_byte, safe_line)
    return LineWindow(tuple(output), position, base + index)


def decode_line(raw: bytes) -> str:
    """Decode one JSONL line, substituting undecodable bytes."""
    return raw.decode('utf-8', errors='replace')


def fallback_id(raw: bytes) -> str:
    """Stable entry id for lines that carry no uuid."""
    return hashlib.sha256(raw).hexdigest()[:16]


def load_entry(raw: bytes) -> dict[str, Any] | None:
    """Parse one line as a JSON object, returning ``None`` for anything else."""
    try:
        value = json.loads(decode_line(raw))
    except (json.JSONDecodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


# --- content helpers -------------------------------------------------------

def flatten_content(value: Any) -> str:
    """Render content blocks (strings, lists, dicts) as plain text."""
    if value is None:
        return ''
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        parts = [flatten_content(item) for item in value]
        return '\n'.join(part for part in parts if part.strip())
    if isinstance(value, dict):
        block_type = value.get('type')
        if block_type in ('text', 'input_text', 'output_text'):
            return flatten_content(value.get('text'))
        if block_type == 'image':
            return '[image]'
        if block_type in ('tool_result', 'function_call_output'):
            inner = value.get('content') if 'content' in value else value.get('output')
            return flatten_content(inner)
        if isinstance(value.get('text'), str):
            return value['text']
        if value.get('content') is not None:
            return flatten_content(value.get('content'))
        try:
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def collect_files(value: Any) -> tuple[str, ...]:
    """Collect path-looking values from tool input/output structures."""
    found: list[str] = []
    _walk_files(value, found, 0)
    return tuple(dict.fromkeys(found))


def _walk_files(value: Any, found: list[str], depth: int) -> None:
    if depth > _MAX_FILE_DEPTH:
        return
    if isinstance(value, dict):
        for key in _FILE_KEYS:
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                found.append(candidate.strip())
        for key in _FILE_LIST_KEYS:
            candidate = value.get(key)
            if isinstance(candidate, (list, tuple)):
                for item in candidate:
                    if isinstance(item, str) and item.strip():
                        found.append(item.strip())
        for key, item in value.items():
            if key in _FILE_KEYS or key in _FILE_LIST_KEYS:
                continue
            if isinstance(item, (dict, list)):
                _walk_files(item, found, depth + 1)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, (dict, list)):
                _walk_files(item, found, depth + 1)


def build_record(*, harness: str, session_id: str, entry_id: str, seq: int, kind: str,
                 speaker: str, ts: str, cwd: str, text: Any,
                 files: Iterable[str] = (), tool: bool = False) -> Record | None:
    """Redact and clamp one candidate record; ``None`` when nothing remains."""
    body = text if isinstance(text, str) else flatten_content(text)
    cleaned = body.strip()
    if not cleaned:
        return None
    cleaned, was_redacted = redact(cleaned)
    cleaned = cleaned.strip()
    if not cleaned:
        return None
    if tool and len(cleaned) > MAX_TOOL_CHARS:
        cleaned = cleaned[:MAX_TOOL_CHARS]
    unique_files = tuple(dict.fromkeys(
        item.strip() for item in files if isinstance(item, str) and item.strip()))
    return Record(
        harness=harness,
        session_id=session_id or 'unknown',
        entry_id=entry_id,
        seq=int(seq),
        kind=kind,
        speaker=speaker or kind,
        ts=ts if isinstance(ts, str) else '',
        cwd=cwd if isinstance(cwd, str) else '',
        text=cleaned,
        files=unique_files,
        redacted=was_redacted,
    )


def string_field(entry: dict[str, Any], *keys: str) -> str:
    """First non-empty string among ``keys`` in ``entry``."""
    for key in keys:
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ''


# --- harness registry ------------------------------------------------------

def for_harness(name: str):
    """Return the parser module registered for a harness name."""
    normalised = (name or '').strip().lower().replace('_', '-')
    module = _HARNESSES.get(normalised)
    if module is None:
        supported = ', '.join(sorted(_HARNESSES))
        raise ValueError(f'unknown harness {name!r}; supported: {supported}')
    return module


from . import claude_code, codex, dsh  # noqa: E402  (helpers above must exist first)

_HARNESSES = {
    'claude': claude_code,
    'claude-code': claude_code,
    'cc': claude_code,
    'codex': codex,
    'codex-cli': codex,
    'dsh': dsh,
    'deepseek': dsh,
    'deepseek-harness': dsh,
}

__all__ = [
    'LineWindow',
    'build_record',
    'claude_code',
    'codex',
    'collect_files',
    'decode_line',
    'dsh',
    'fallback_id',
    'flatten_content',
    'for_harness',
    'load_entry',
    'read_window',
    'string_field',
]
