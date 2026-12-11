"""Small, claim-scoped statistics for paired comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from statistics import fmean

from .canonical import require_sha256


def _finite_number(value: object, *, field: str) -> int | float:
    if type(value) not in (int, float):
        raise ValueError(f"{field} must be a finite exact integer or float")
    try:
        finite = isfinite(float(value))
    except OverflowError as error:
        raise ValueError(f"{field} must be a finite exact integer or float") from error
    if not finite:
        raise ValueError(f"{field} must be a finite exact integer or float")
    return value


@dataclass(frozen=True, slots=True)
class PairedScore:
    identity_sha256: str
    control_score: int | float
    candidate_score: int | float

    def __post_init__(self) -> None:
        require_sha256(self.identity_sha256, field="identity_sha256")
        _finite_number(self.control_score, field="control_score")
        _finite_number(self.candidate_score, field="candidate_score")

    @property
    def delta(self) -> int | float:
        return self.candidate_score - self.control_score


def summarize_paired_scores(
    rows: tuple[PairedScore, ...], *, claim_scope: str
) -> dict[str, object]:
    if not rows:
        raise ValueError("paired score summary requires at least one pair")
    if len({row.identity_sha256 for row in rows}) != len(rows):
        raise ValueError("paired score summary contains duplicate identities")
    if type(claim_scope) is not str or not claim_scope or claim_scope != claim_scope.strip():
        raise ValueError("claim_scope must be a non-empty canonical string")
    deltas = [
        _finite_number(row.delta, field="candidate_minus_control")
        for row in rows
    ]
    return {
        "pair_count": len(rows),
        "candidate_wins": sum(delta > 0 for delta in deltas),
        "ties": sum(delta == 0 for delta in deltas),
        "candidate_losses": sum(delta < 0 for delta in deltas),
        "mean_candidate_minus_control": fmean(deltas),
        "claim_scope": claim_scope,
    }
