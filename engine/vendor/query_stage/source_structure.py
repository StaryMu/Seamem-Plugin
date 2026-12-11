"""Recover source-written structure through the already admitted AR parser.

This input adapter accepts only SourceEvidence and frozen dependencies. It has
no query, evaluator metadata, entity inference or event-time interpretation.
"""
from dataclasses import replace

from .contracts import (DeclaredAnchor, SourceEvidence, SourceMetadata,
                        SourceSession, SourceTurn)


def recover_source_structure(source: SourceEvidence, frozen) -> SourceEvidence:
    """Recognize timestamp/session literals without changing raw coordinates.

    Explicit declarations take precedence. Unsupported or malformed literals
    remain ordinary documents; dependency-integrity failures still propagate.
    The parser inspects syntax and never evaluates source code.
    """
    if source.declared_metadata != SourceMetadata() or not source.raw_text.startswith("["):
        return source
    parser = frozen.ar("longmem_source_structure")
    try:
        declared = parser.parse_longmem_source_declared_metadata(source.raw_text)
    except (ValueError, RecursionError):
        return source
    sessions = tuple(SourceSession(
        row.boundary_id, row.char_start, row.char_end, row.declared_time)
        for row in declared.boundaries if row.kind == "session")
    turns = tuple(SourceTurn(
        row.char_start, row.char_end, row.declared_role, row.parent_boundary_id)
        for row in declared.boundaries if row.kind == "turn")
    anchors = tuple(DeclaredAnchor(
        "source-time-" + row.session_id, "temporal", row.time,
        row.start, row.end, "source_serialized_session_time")
        for row in sessions if row.time is not None)
    return replace(source, declared_metadata=SourceMetadata(
        sessions=sessions, turns=turns, anchors=anchors))
