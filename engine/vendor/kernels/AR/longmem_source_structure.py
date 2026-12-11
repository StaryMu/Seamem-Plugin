"""Query-blind source-structure adapter for serialized LongMem conversations.

MemoryAgentBench stores each LongMem context as one Python-literal list whose
items alternate between a source timestamp and a list of turn dictionaries.
This module recovers only that source-declared syntax.  It never accepts a
query, answer label, ``haystack_sessions`` value, or inferred event time.
"""

from __future__ import annotations

import ast
from bisect import bisect_right
from dataclasses import dataclass

from .contracts import DeclaredBoundary, SourceDeclaredMetadata


@dataclass(frozen=True, slots=True)
class _Utf8LineOffsets:
    char_length: int
    byte_length: int
    multibyte_starts: tuple[int, ...]
    multibyte_ends: tuple[int, ...]
    cumulative_extra_bytes: tuple[int, ...]

    @classmethod
    def build(cls, line: str) -> "_Utf8LineOffsets":
        byte_cursor = 0
        starts: list[int] = []
        ends: list[int] = []
        extras: list[int] = []
        cumulative_extra = 0
        for character in line:
            width = len(character.encode("utf-8"))
            if width > 1:
                starts.append(byte_cursor)
                ends.append(byte_cursor + width)
                cumulative_extra += width - 1
                extras.append(cumulative_extra)
            byte_cursor += width
        return cls(
            char_length=len(line),
            byte_length=byte_cursor,
            multibyte_starts=tuple(starts),
            multibyte_ends=tuple(ends),
            cumulative_extra_bytes=tuple(extras),
        )

    def char_column(self, byte_column: int) -> int:
        if byte_column < 0 or byte_column > self.byte_length:
            raise ValueError("AST byte column is outside the source line")
        containing_index = bisect_right(self.multibyte_starts, byte_column) - 1
        if (
            containing_index >= 0
            and self.multibyte_starts[containing_index] < byte_column
            < self.multibyte_ends[containing_index]
        ):
            raise ValueError("AST byte column splits a UTF-8 code point")
        completed_index = bisect_right(self.multibyte_ends, byte_column) - 1
        extra = (
            self.cumulative_extra_bytes[completed_index]
            if completed_index >= 0
            else 0
        )
        char_column = byte_column - extra
        if char_column < 0 or char_column > self.char_length:
            raise ValueError("AST character column is outside the source line")
        return char_column


@dataclass(frozen=True, slots=True)
class _SourceOffsets:
    raw_length: int
    line_char_starts: tuple[int, ...]
    lines: tuple[_Utf8LineOffsets, ...]

    @classmethod
    def build(cls, raw_text: str) -> "_SourceOffsets":
        source_lines = raw_text.splitlines(keepends=True)
        if not source_lines:
            raise ValueError("serialized LongMem source is empty")
        starts: list[int] = []
        cursor = 0
        for line in source_lines:
            starts.append(cursor)
            cursor += len(line)
        return cls(
            raw_length=len(raw_text),
            line_char_starts=tuple(starts),
            lines=tuple(_Utf8LineOffsets.build(line) for line in source_lines),
        )

    def node_range(self, node: ast.AST) -> tuple[int, int]:
        """Convert CPython AST UTF-8 columns into source character offsets."""

        if any(
            getattr(node, field, None) is None
            for field in ("lineno", "col_offset", "end_lineno", "end_col_offset")
        ):
            raise ValueError("serialized LongMem AST node has no exact source range")
        start_line_index = int(node.lineno) - 1
        end_line_index = int(node.end_lineno) - 1
        if not (
            0 <= start_line_index < len(self.lines)
            and start_line_index <= end_line_index < len(self.lines)
        ):
            raise ValueError("serialized LongMem AST line is outside the source")
        start = self.line_char_starts[start_line_index] + self.lines[
            start_line_index
        ].char_column(int(node.col_offset))
        end = self.line_char_starts[end_line_index] + self.lines[
            end_line_index
        ].char_column(int(node.end_col_offset))
        if start < 0 or end <= start or end > self.raw_length:
            raise ValueError("serialized LongMem AST range is invalid")
        return start, end


def _literal_string(node: ast.AST, *, field: str) -> str:
    if not isinstance(node, ast.Constant) or type(node.value) is not str:
        raise ValueError(f"serialized LongMem {field} must be a string literal")
    if not node.value.strip():
        raise ValueError(f"serialized LongMem {field} must not be empty")
    return node.value


def _turn_fields(node: ast.AST) -> tuple[str, str]:
    if not isinstance(node, ast.Dict) or len(node.keys) != 2:
        raise ValueError("serialized LongMem turn must contain role and content")
    fields: dict[str, str] = {}
    for key_node, value_node in zip(node.keys, node.values):
        if key_node is None:
            raise ValueError("serialized LongMem turn may not use dictionary expansion")
        key = _literal_string(key_node, field="turn key")
        if key in fields:
            raise ValueError("serialized LongMem turn keys must be unique")
        fields[key] = _literal_string(value_node, field=f"turn {key}")
    if set(fields) != {"role", "content"}:
        raise ValueError("serialized LongMem turn must contain role and content")
    return fields["role"], fields["content"]


def parse_longmem_source_declared_metadata(raw_text: str) -> SourceDeclaredMetadata:
    """Recover exact session/turn ranges from one serialized LongMem source.

    Source timestamps remain nullable in the generic D009 contract.  This
    adapter requires them only because the admitted LongMem serialization
    explicitly declares one before every session.
    """

    if type(raw_text) is not str or not raw_text.strip():
        raise ValueError("serialized LongMem source must be a non-empty string")
    try:
        expression = ast.parse(raw_text, mode="eval")
    except SyntaxError as exc:
        raise ValueError("serialized LongMem source is not a Python literal") from exc
    root = expression.body
    if not isinstance(root, ast.List) or not root.elts or len(root.elts) % 2:
        raise ValueError(
            "serialized LongMem source must alternate timestamp and session"
        )

    boundaries: list[DeclaredBoundary] = []
    source_roles: list[str] = []
    source_times: list[str] = []
    offsets = _SourceOffsets.build(raw_text)
    for session_index in range(len(root.elts) // 2):
        time_node = root.elts[2 * session_index]
        turns_node = root.elts[2 * session_index + 1]
        declared_time = _literal_string(time_node, field="session timestamp")
        if len(declared_time) > 256:
            raise ValueError("serialized LongMem session timestamp is too long")
        if not isinstance(turns_node, ast.List):
            raise ValueError("serialized LongMem session must be a list of turns")

        session_id = f"session-{session_index:04d}"
        session_start, _ = offsets.node_range(time_node)
        _, session_end = offsets.node_range(turns_node)
        boundaries.append(
            DeclaredBoundary(
                boundary_id=session_id,
                kind="session",
                char_start=session_start,
                char_end=session_end,
                declared_time=declared_time,
            )
        )
        if declared_time not in source_times:
            source_times.append(declared_time)

        for turn_index, turn_node in enumerate(turns_node.elts):
            role, _ = _turn_fields(turn_node)
            if len(role) > 256:
                raise ValueError("serialized LongMem turn role is too long")
            turn_start, turn_end = offsets.node_range(turn_node)
            boundaries.append(
                DeclaredBoundary(
                    boundary_id=(
                        f"session-{session_index:04d}-turn-{turn_index:04d}"
                    ),
                    kind="turn",
                    char_start=turn_start,
                    char_end=turn_end,
                    parent_boundary_id=session_id,
                    declared_role=role,
                )
            )
            if role not in source_roles:
                source_roles.append(role)

    return SourceDeclaredMetadata(
        source_roles=tuple(source_roles),
        source_times=tuple(source_times),
        boundaries=tuple(boundaries),
    )
