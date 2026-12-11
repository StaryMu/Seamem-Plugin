"""Deterministic admission control for exact evidence reads.

The semantic controller decides what evidence is missing and supplies a focused
query.  This module does not infer task types or inspect source text.  It only
allocates the remaining exact-read budget over immutable ranked candidates.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvidenceCandidate:
    candidate_id: str
    relevance: float
    raw_bytes: int
    evidence_tokens: int
    provenance_key: str

    def __post_init__(self) -> None:
        if (not isinstance(self.candidate_id, str) or not self.candidate_id
                or not isinstance(self.relevance, (int, float))
                or self.relevance < 0
                or type(self.raw_bytes) is not int or self.raw_bytes < 1
                or type(self.evidence_tokens) is not int or self.evidence_tokens < 1
                or not isinstance(self.provenance_key, str)
                or not self.provenance_key):
            raise ValueError("evidence candidate is invalid")


@dataclass(frozen=True)
class EvidenceSchedule:
    candidate_ids: tuple[str, ...]
    receipt: dict[str, int | str | bool]


def _validate_bound(name: str, value: int, *, positive: bool = False) -> None:
    lower = 1 if positive else 0
    if type(value) is not int or value < lower:
        raise ValueError(f"{name} must be an integer >= {lower}")


def schedule_evidence_reads(
        candidates: tuple[EvidenceCandidate, ...], *, max_reads: int,
        bytes_left: int, tokens_left: int, slots_left: int, rounds_left: int,
        obligation_attempts: int, obligation_has_progress: bool,
        obligation_no_progress_count: int, coverage_mode: bool,
        reserve_raw_bytes: int, reserve_evidence_tokens: int,
        initial_read_limit: int = 2) -> EvidenceSchedule:
    """Admit ranked reads while retaining one bounded recovery opportunity.

    A first attempt acquires a small anchor packet.  Fresh semantic progress may
    retain one worst-leaf recovery opportunity for a later query.  A repeated
    no-progress attempt spends that reserve instead of hoarding it.  If the
    reserve itself makes every current candidate infeasible, it is recycled in
    the same call because waiting without new evidence cannot improve the next
    query.  Within the current envelope, scan a finite relevance frontier and
    skip candidates that do not fit exactly instead of allowing one large leaf
    to terminate the scan.

    Provenance never overrides measured relevance.  It only breaks exact score
    ties, where the retrieval signal supplies no preference.
    """
    _validate_bound("max_reads", max_reads, positive=True)
    _validate_bound("initial_read_limit", initial_read_limit, positive=True)
    _validate_bound("bytes_left", bytes_left)
    _validate_bound("tokens_left", tokens_left)
    _validate_bound("slots_left", slots_left)
    _validate_bound("rounds_left", rounds_left, positive=True)
    _validate_bound("obligation_attempts", obligation_attempts)
    _validate_bound("obligation_no_progress_count", obligation_no_progress_count)
    _validate_bound("reserve_raw_bytes", reserve_raw_bytes)
    _validate_bound("reserve_evidence_tokens", reserve_evidence_tokens)
    if type(obligation_has_progress) is not bool or type(coverage_mode) is not bool:
        raise ValueError("scheduler progress and coverage flags must be boolean")
    if len({row.candidate_id for row in candidates}) != len(candidates):
        raise ValueError("candidate identities must be unique")

    phase = ("acquire" if obligation_attempts == 0 else
             "replenish" if obligation_has_progress
             and obligation_no_progress_count == 0 else "recover")
    reserve_active = bool(
        candidates and phase == "replenish" and rounds_left > 1 and slots_left > 1
        and bytes_left >= reserve_raw_bytes
        and tokens_left >= reserve_evidence_tokens)
    reserved_bytes = reserve_raw_bytes if reserve_active else 0
    reserved_tokens = reserve_evidence_tokens if reserve_active else 0
    reserved_slots = 1 if reserve_active else 0
    call_bytes = max(0, bytes_left - reserved_bytes)
    call_tokens = max(0, tokens_left - reserved_tokens)
    call_slots = max(0, slots_left - reserved_slots)
    frontier_size = min(len(candidates), max_reads * rounds_left)
    frontier = sorted(
        candidates, key=lambda row: (-float(row.relevance), row.candidate_id)
    )[:frontier_size]

    reserve_recycled = False
    if (reserve_active and frontier
            and not any(row.raw_bytes <= call_bytes
                        and row.evidence_tokens <= call_tokens for row in frontier)):
        reserve_active = False
        reserve_recycled = True
        reserved_bytes = reserved_tokens = reserved_slots = 0
        call_bytes, call_tokens, call_slots = bytes_left, tokens_left, slots_left

    selected: list[EvidenceCandidate] = []
    pending = list(frontier)
    used_bytes = used_tokens = 0
    skipped_for_cost: set[str] = set()
    seen_provenance: set[str] = set()
    acquisition_cap = max_reads if coverage_mode else min(max_reads, initial_read_limit)
    read_cap = min(acquisition_cap if phase == "acquire" else max_reads,
                   call_slots)
    while pending and len(selected) < read_cap:
        best_relevance = pending[0].relevance
        tied = [row for row in pending if row.relevance == best_relevance]
        tied.sort(key=lambda row: (
            row.provenance_key in seen_provenance,
            max(row.raw_bytes / max(1, call_bytes),
                row.evidence_tokens / max(1, call_tokens)),
            row.candidate_id,
        ))
        ordered = [*tied, *(row for row in pending if row.relevance != best_relevance)]
        admitted = None
        for row in ordered:
            if (used_bytes + row.raw_bytes <= call_bytes
                    and used_tokens + row.evidence_tokens <= call_tokens):
                admitted = row
                break
            skipped_for_cost.add(row.candidate_id)
        if admitted is None:
            break
        selected.append(admitted)
        pending.remove(admitted)
        used_bytes += admitted.raw_bytes
        used_tokens += admitted.evidence_tokens
        seen_provenance.add(admitted.provenance_key)

    return EvidenceSchedule(tuple(row.candidate_id for row in selected), {
        "scheduler_policy": "marginal-exact-read-v2",
        "scheduler_phase": phase,
        "scheduler_obligation_attempts": obligation_attempts,
        "scheduler_obligation_has_progress": obligation_has_progress,
        "scheduler_obligation_no_progress_count": obligation_no_progress_count,
        "scheduler_coverage_mode": coverage_mode,
        "scheduler_frontier": frontier_size,
        "scheduler_selected": len(selected),
        "scheduler_selected_provenance": len(seen_provenance),
        "scheduler_skipped_for_exact_cost": len(skipped_for_cost),
        "scheduler_reserved_bytes": reserved_bytes,
        "scheduler_reserved_tokens": reserved_tokens,
        "scheduler_reserved_slots": reserved_slots,
        "scheduler_reserve_active": reserve_active,
        "scheduler_reserve_recycled": reserve_recycled,
        "scheduler_call_byte_limit": call_bytes,
        "scheduler_call_token_limit": call_tokens,
        "scheduler_call_slot_limit": call_slots,
    })
