"""Immutable records and recall packets shared by every adapter."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

KINDS = ('user', 'assistant', 'tool', 'summary', 'system')


@dataclass(frozen=True)
class Record:
    """One durable unit of transcript evidence."""

    harness: str
    session_id: str
    entry_id: str
    seq: int
    kind: str
    speaker: str
    ts: str
    cwd: str
    text: str
    files: tuple[str, ...] = ()
    redacted: bool = False

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f'unknown record kind: {self.kind}')
        if not self.text.strip():
            raise ValueError('record text is empty')
        if not self.entry_id:
            raise ValueError('record entry_id is empty')

    @property
    def ref(self) -> str:
        """Stable citation of this record inside its session."""
        return f'{self.session_id}:{self.entry_id}'

    @property
    def key(self) -> tuple[str, str]:
        return self.session_id, self.entry_id


@dataclass(frozen=True)
class Evidence:
    """A recalled original passage with provenance."""

    text: str
    ref: str
    session_id: str
    ts: str
    cwd: str
    kind: str
    score: float


@dataclass(frozen=True)
class RecallPacket:
    """The result of one recall: original text only, never generated summaries."""

    evidence: tuple[Evidence, ...]
    query: str
    budget_chars: int
    used_chars: int
    trace: Mapping[str, object] = field(default_factory=dict)

    @property
    def empty(self) -> bool:
        return not self.evidence
