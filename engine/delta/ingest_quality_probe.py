"""Passive signals that separate ingest gaps from query-time repetition.

The probe observes immutable snapshots and the semantic requests that already
cross the backend boundary.  It never changes a request, calls a model, or
controls retrieval.  Literal reference matching is optional and diagnostic
only; tasks without a literal answer receive structural statistics without an
ingest verdict.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
import re

from .controller import evidence_key


LITERAL_METRICS = frozenset({
    "exact_match",
    "substring_exact_match",
    "judge_correct",
})


def _plain(value):
    if isinstance(value, Mapping):
        return dict(value)
    if is_dataclass(value):
        return asdict(value)
    return value


def _normalized(value) -> str:
    return " ".join(re.findall(r"[^\W_]+", str(value).casefold()))


def _literal_hit(text: object, answers: Sequence[str]) -> bool:
    haystack = _normalized(text)
    return bool(haystack) and any(
        len(needle := _normalized(answer)) >= 3 and needle in haystack
        for answer in answers
    )


def _snapshot_text(snapshot) -> tuple[str, list[str], bool]:
    document = _plain(snapshot)
    if not isinstance(document, Mapping):
        return "", [], False
    sources = {}
    for source in document.get("sources", ()):
        source = _plain(source)
        if not isinstance(source, Mapping):
            continue
        source_id = source.get("source_id")
        raw_text = source.get("raw_text")
        if source_id is not None and isinstance(raw_text, str):
            sources[str(source_id)] = raw_text
    claim_texts = []
    for claim in document.get("claims", ()):
        claim = _plain(claim)
        if not isinstance(claim, Mapping):
            continue
        ref = _plain(claim.get("ref"))
        if not isinstance(ref, Mapping):
            continue
        raw = sources.get(str(ref.get("source_id")))
        start, end = ref.get("start"), ref.get("end")
        if (isinstance(raw, str) and isinstance(start, int) and
                isinstance(end, int) and 0 <= start <= end <= len(raw)):
            claim_texts.append(raw[start:end])
    return "\n".join(sources.values()), claim_texts, True


class IngestQualityProbe:
    """Collect one query's structural and optional literal coverage signals."""

    def __init__(self, *, case_id=None, primary_metric=None,
                 reference_answers=(), rank_cutoff=8, receipt=None):
        self.case_id = case_id
        self.primary_metric = primary_metric
        self.reference_answers = tuple(
            str(answer) for answer in reference_answers
            if isinstance(answer, (str, int, float)) and str(answer).strip()
        )
        self.rank_cutoff = rank_cutoff
        self.receipt = receipt or (lambda _row: None)
        self.request_count = 0
        self.plan_requests = 0
        self.ordinary_requests = 0
        self.settlement_requests = 0
        self.answer_requests = 0
        self.unique_evidence = set()
        self.previous_evidence = set()
        self.owner_ids = set()
        self.delivered_body_characters = 0
        self.repeated_body_characters = 0
        self.new_evidence_counts = []
        self.candidate_counts = []
        self.identical_candidate_set_requests = 0
        self.unsupported_ordinary_requests = 0
        self.unsupported_after_literal_hit = 0
        self.first_nonempty_request = None
        self.first_literal_candidate_request = None
        self.first_literal_candidate_rank = None
        self.response_tools = Counter()
        self.backend_errors = 0
        self.snapshot_observed = False
        self.source_text = ""
        self.claim_texts = []

    def observe_snapshot(self, snapshot):
        self.source_text, self.claim_texts, self.snapshot_observed = (
            _snapshot_text(snapshot))

    def observe_request(self, request):
        self.request_count += 1
        stage = getattr(request, "stage", None)
        payload = getattr(request, "payload", {})
        if not isinstance(payload, Mapping):
            payload = {}
        if stage == "answer":
            self.answer_requests += 1
            self.receipt({
                "event": "ingest_quality_probe_summary",
                **self.report(),
            })
        if stage != "plan":
            return
        self.plan_requests += 1
        settlement = payload.get("control_phase") == "settle"
        if settlement:
            self.settlement_requests += 1
        else:
            self.ordinary_requests += 1
        rows = payload.get("candidate_evidence", ())
        if not isinstance(rows, (list, tuple)):
            rows = ()
        keys = []
        literal_ranks = []
        body_characters = 0
        for rank, row in enumerate(rows, 1):
            if not isinstance(row, Mapping):
                continue
            key = evidence_key(row)
            keys.append(key)
            text = row.get("text", "")
            body_characters += len(text) if isinstance(text, str) else 0
            if key in self.unique_evidence and isinstance(text, str):
                self.repeated_body_characters += len(text)
            owner_id = row.get("owner_id")
            if owner_id:
                self.owner_ids.add(str(owner_id))
            if _literal_hit(text, self.reference_answers):
                literal_ranks.append(rank)
        current = set(keys)
        self.delivered_body_characters += body_characters
        new = current - self.unique_evidence
        if current and self.first_nonempty_request is None:
            self.first_nonempty_request = self.request_count
        if current == self.previous_evidence and current:
            self.identical_candidate_set_requests += 1
        self.unique_evidence.update(current)
        self.previous_evidence = current
        self.new_evidence_counts.append(len(new))
        self.candidate_counts.append(len(keys))
        if literal_ranks and self.first_literal_candidate_request is None:
            self.first_literal_candidate_request = self.request_count
            self.first_literal_candidate_rank = min(literal_ranks)
        deficits = payload.get("deficits", ())
        unsupported = any(
            isinstance(row, Mapping) and row.get("essential", True) and
            row.get("support_level") in (None, "unsupported", "contested")
            for row in deficits if isinstance(deficits, (list, tuple))
        )
        if not settlement and unsupported:
            self.unsupported_ordinary_requests += 1
            if self.first_literal_candidate_request is not None:
                self.unsupported_after_literal_hit += 1
        self.receipt({
            "event": "ingest_quality_probe_request",
            "case_id": self.case_id,
            "request_index": self.request_count,
            "stage": stage,
            "control_phase": payload.get("control_phase"),
            "candidate_evidence": len(keys),
            "new_evidence": len(new),
            "owner_count_so_far": len(self.owner_ids),
            "literal_candidate_rank": min(literal_ranks) if literal_ranks else None,
            "body_characters": body_characters,
        })

    def observe_response(self, response):
        response = _plain(response)
        if not isinstance(response, Mapping):
            return
        action = response.get("action")
        if isinstance(action, Mapping) and action.get("tool"):
            self.response_tools[str(action["tool"])] += 1

    def observe_backend_error(self, error):
        self.backend_errors += 1
        self.receipt({
            "event": "ingest_quality_probe_backend_error",
            "case_id": self.case_id,
            "error_type": type(error).__name__,
        })

    def report(self):
        eligible = (
            self.primary_metric in LITERAL_METRICS and
            bool(self.reference_answers)
        )
        source_hit = (_literal_hit(self.source_text, self.reference_answers)
                      if eligible and self.snapshot_observed else None)
        claim_hit = (any(_literal_hit(text, self.reference_answers)
                         for text in self.claim_texts)
                     if eligible and self.snapshot_observed else None)
        candidate_hit = (self.first_literal_candidate_request is not None
                         if eligible else None)
        if not eligible:
            signal = "structural_only"
        elif candidate_hit:
            if (self.first_literal_candidate_rank is not None and
                    self.first_literal_candidate_rank > self.rank_cutoff):
                signal = "suspected_candidate_rank_gap"
            elif self.unsupported_after_literal_hit >= 2:
                signal = "retrieval_closure_or_planning"
            else:
                signal = "no_ingest_signal"
        elif source_hit is False:
            signal = "reference_not_literal_in_source"
        elif claim_hit is False and source_hit is True:
            signal = "suspected_claim_extraction_gap"
        elif claim_hit is True:
            signal = "suspected_owner_family_or_ranking_gap"
        else:
            signal = "insufficient_snapshot_evidence"
        return {
            "case_id": self.case_id,
            "primary_metric": self.primary_metric,
            "literal_probe_eligible": eligible,
            "snapshot_observed": self.snapshot_observed,
            "source_literal_hit": source_hit,
            "claim_literal_hit": claim_hit,
            "candidate_literal_hit": candidate_hit,
            "first_literal_candidate_request": self.first_literal_candidate_request,
            "first_literal_candidate_rank": self.first_literal_candidate_rank,
            "signal": signal,
            "request_count": self.request_count,
            "plan_requests": self.plan_requests,
            "ordinary_plan_requests": self.ordinary_requests,
            "settlement_requests": self.settlement_requests,
            "answer_requests": self.answer_requests,
            "unique_evidence": len(self.unique_evidence),
            "owner_count": len(self.owner_ids),
            "identical_candidate_set_requests": self.identical_candidate_set_requests,
            "zero_new_evidence_requests": sum(count == 0 for count in self.new_evidence_counts),
            "repeated_body_characters": self.repeated_body_characters,
            "delivered_body_characters": self.delivered_body_characters,
            "repeated_body_fraction": (
                self.repeated_body_characters / self.delivered_body_characters
                if self.delivered_body_characters else 0.0
            ),
            "unsupported_ordinary_requests": self.unsupported_ordinary_requests,
            "unsupported_after_literal_hit": self.unsupported_after_literal_hit,
            "response_tools": dict(sorted(self.response_tools.items())),
            "backend_errors": self.backend_errors,
        }


class IngestQualityProbeBackend:
    """Transparent one-for-one wrapper around an existing semantic backend."""

    def __init__(self, backend, probe):
        self.backend = backend
        self.probe = probe

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def complete(self, request):
        self.probe.observe_request(request)
        try:
            response = self.backend.complete(request)
        except Exception as error:
            self.probe.observe_backend_error(error)
            raise
        self.probe.observe_response(response)
        return response
