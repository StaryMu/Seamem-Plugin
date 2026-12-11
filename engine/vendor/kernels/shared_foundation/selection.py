"""Deterministic outcome-blind selection for paired analysis."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from .canonical import canonical_sha256, reject_forbidden_keys, require_sha256


FORBIDDEN_SELECTION_KEYS = frozenset(
    {"query", "gold", "answer", "response", "metric", "score", "outcome", "reference"}
)


@dataclass(frozen=True, slots=True)
class SelectionRecord:
    identity: Mapping[str, str | int]
    control_complete: bool
    candidate_complete: bool
    control_effective_input_sha256: str
    candidate_effective_input_sha256: str

    def __post_init__(self) -> None:
        if not self.identity:
            raise ValueError("selection identity cannot be empty")
        reject_forbidden_keys(self.identity, FORBIDDEN_SELECTION_KEYS, context="selection identity")
        for key, value in self.identity.items():
            if type(key) is not str or not key:
                raise ValueError("selection identity keys must be non-empty strings")
            if type(value) not in (str, int) or (type(value) is str and not value):
                raise ValueError("selection identity values must be non-empty strings or integers")
        if type(self.control_complete) is not bool or type(self.candidate_complete) is not bool:
            raise ValueError("selection completeness flags must be exact booleans")
        require_sha256(
            self.control_effective_input_sha256,
            field="control_effective_input_sha256",
        )
        require_sha256(
            self.candidate_effective_input_sha256,
            field="candidate_effective_input_sha256",
        )
        object.__setattr__(self, "identity", MappingProxyType(dict(self.identity)))

    @property
    def identity_sha256(self) -> str:
        return canonical_sha256(self.identity)


@dataclass(frozen=True, slots=True)
class SelectedUnit:
    identity: Mapping[str, str | int]
    identity_sha256: str
    selection_sha256: str
    rank: int
    control_effective_input_sha256: str
    candidate_effective_input_sha256: str


def select_outcome_blind(
    rows: tuple[SelectionRecord, ...], *, salt: str, maximum_units: int
) -> tuple[SelectedUnit, ...]:
    if type(salt) is not str or not salt:
        raise ValueError("selection salt must be non-empty")
    if type(maximum_units) is not int or maximum_units <= 0:
        raise ValueError("maximum_units must be a positive exact integer")
    identities = [row.identity_sha256 for row in rows]
    if len(set(identities)) != len(identities):
        raise ValueError("selection population contains duplicate identities")
    eligible = [
        row
        for row in rows
        if row.control_complete
        and row.candidate_complete
        and row.control_effective_input_sha256 != row.candidate_effective_input_sha256
    ]
    ordered = sorted(
        eligible,
        key=lambda row: canonical_sha256({"salt": salt, "identity": row.identity}),
    )
    selected: list[SelectedUnit] = []
    for rank, row in enumerate(ordered[:maximum_units], start=1):
        selection_sha = canonical_sha256({"salt": salt, "identity": row.identity})
        selected.append(
            SelectedUnit(
                identity=MappingProxyType(dict(row.identity)),
                identity_sha256=row.identity_sha256,
                selection_sha256=selection_sha,
                rank=rank,
                control_effective_input_sha256=row.control_effective_input_sha256,
                candidate_effective_input_sha256=row.candidate_effective_input_sha256,
            )
        )
    return tuple(selected)
