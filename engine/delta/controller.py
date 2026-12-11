"""Deterministic adaptive full/delta evidence delivery.

The host keeps the complete evidence ledger.  A normal planning round may
receive only newly admitted evidence plus exact witnesses required by open
obligations; a full view is forced for the initial and final rounds and for
explicitly observable global-risk conditions.  The controller never asks a
model for a confidence score and never deletes the host's raw evidence.

This module is deliberately independent of the GEPA runtime.  It is an
adapter seam, so the existing Planner, Organizer, settlement,
Owner and Family semantics can be held fixed while the view frequency is
tested separately.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, is_dataclass, replace
from hashlib import sha256
import json
import math
import re
from typing import Any


BODY_FIELDS = ("evidence", "candidate_evidence", "temporal_evidence")
REF_FIELDS = (
    "source_id",
    "source_version",
    "start",
    "end",
    "source_sha256",
    "span_sha256",
)
INDEX_FIELDS = (
    "owner_id",
    "claim_ids",
    "source",
    "source_id",
    "source_version",
    "start",
    "end",
    "source_sha256",
    "span_sha256",
)


class DeltaViewError(ValueError):
    """Raised when a delta view cannot preserve an addressable evidence row."""


def _plain(value: Any) -> Any:
    """Convert dataclasses and containers into deterministic JSON data."""
    if is_dataclass(value) and not isinstance(value, type):
        return _plain(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _plain(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(child) for child in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_plain(child) for child in value), key=repr)
    return value


def _json(value: Any) -> str:
    try:
        return json.dumps(
            _plain(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise DeltaViewError(f"value is not serializable: {exc}") from exc


def _fingerprint(value: Any) -> str:
    return sha256(_json(value).encode("utf-8")).hexdigest()


def estimate_tokens(value: Any) -> int:
    """Return a provider-neutral upper-bound estimate for JSON input size.

    This is only a stable local gate.  Production accounting must continue to
    use the Provider's native usage fields, as the 006 receipt does.
    """
    encoded = _json(value).encode("utf-8")
    return max(1, math.ceil(len(encoded) / 4))


def _mapping(value: Any, *, label: str) -> dict[str, Any]:
    plain = _plain(value)
    if not isinstance(plain, Mapping):
        raise DeltaViewError(f"{label} must be a mapping")
    return dict(plain)


def evidence_key(value: Any) -> str:
    """Return a stable key for an EvidenceRef or an addressable evidence row."""
    plain = _plain(value)
    if isinstance(plain, Mapping):
        nested = plain.get("ref")
        if isinstance(nested, Mapping):
            plain = nested
        selected = {field: plain[field] for field in REF_FIELDS if field in plain}
        if selected:
            return "ref:" + _fingerprint(selected)
        if "handle" in plain:
            return "handle:" + str(plain["handle"])
        if "id" in plain:
            return "id:" + str(plain["id"])
    return "row:" + _fingerprint(plain)


def _complete_ref(value: Any) -> Mapping[str, Any] | None:
    plain = _plain(value)
    if not isinstance(plain, Mapping):
        return None
    nested = plain.get("ref")
    if isinstance(nested, Mapping):
        plain = nested
    if not all(field in plain for field in REF_FIELDS):
        return None
    if (not isinstance(plain["source_id"], str) or not plain["source_id"].strip()
            or not isinstance(plain["source_sha256"], str)
            or not plain["source_sha256"].strip()
            or not isinstance(plain["span_sha256"], str)
            or not plain["span_sha256"].strip()
            or type(plain["source_version"]) is not int
            or type(plain["start"]) is not int
            or type(plain["end"]) is not int
            or plain["source_version"] < 1
            or plain["start"] < 0
            or plain["end"] < plain["start"]):
        return None
    return plain


def _row_key(row: Mapping[str, Any]) -> str | None:
    if "ref" in row:
        if _complete_ref(row["ref"]) is None:
            return None
        return evidence_key(row["ref"])
    if any(field in row for field in REF_FIELDS):
        if _complete_ref(row) is None:
            return None
        return evidence_key(row)
    if row.get("handle") is not None:
        return evidence_key({"handle": row["handle"]})
    if row.get("id") is not None:
        return evidence_key({"id": row["id"]})
    return None


def _row_handle(row: Mapping[str, Any], index: int) -> str:
    handle = row.get("handle")
    if isinstance(handle, str) and handle:
        return handle
    identifier = row.get("id")
    if isinstance(identifier, str) and identifier:
        return identifier
    return f"e{index}"


def _iter_rows(value: Any, *, field: str) -> tuple[dict[str, Any], ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise DeltaViewError(f"{field} must be a list or tuple")
    return tuple(_mapping(row, label=f"{field}[{index}]")
                 for index, row in enumerate(value))


@dataclass(frozen=True)
class DeltaConfig:
    """Bounded deterministic gate settings for one query."""

    no_progress_full_after: int = 2
    max_delta_fraction: float = 0.50
    calibration_interval: int | None = None

    def __post_init__(self) -> None:
        if type(self.no_progress_full_after) is not int or self.no_progress_full_after <= 0:
            raise ValueError("no_progress_full_after must be a positive integer")
        if (not isinstance(self.max_delta_fraction, (int, float))
                or isinstance(self.max_delta_fraction, bool)
                or not 0 < float(self.max_delta_fraction) <= 1):
            raise ValueError("max_delta_fraction must be in (0, 1]")
        if self.calibration_interval is not None and (
                type(self.calibration_interval) is not int or self.calibration_interval <= 0):
            raise ValueError("calibration_interval must be a positive integer or None")


@dataclass(frozen=True)
class DeltaDecision:
    mode: str
    reason: str
    round_index: int
    full_view_count: int
    delta_view_count: int
    no_progress_rounds: int
    full_token_estimate: int | None = None
    delta_token_estimate: int | None = None
    risk_flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvidenceViewResult:
    payload: dict[str, Any]
    mode: str
    reason: str
    fallback: bool
    available_evidence_count: int
    delivered_evidence_count: int
    omitted_evidence_count: int
    selected_keys: tuple[str, ...]


_RISK_ALIASES = (
    ("new_entity", ("new_entity", "new_entities")),
    ("new_relation", ("new_relation", "new_relations")),
    ("new_time", ("new_time", "new_times", "new_temporal")),
    ("conflict", ("conflict", "conflicts", "contradiction", "contradictions")),
    ("coverage_regressed", ("coverage_regressed", "coverage_regression")),
    ("ledger_invalid", ("ledger_invalid", "invalid_ledger")),
    ("recovery_failed", ("recovery_failed", "view_recovery_failed")),
    ("exhaustive_scope", ("exhaustive", "requires_exhaustive")),
)
_GLOBAL_WORDS = frozenset({
    "all", "every", "each", "count", "at_least", "at_most", "earliest", "latest",
    "before", "after", "between", "overlap", "aggregate", "exhaustive", "cardinality",
})
_WORD_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)


def _present(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return bool(value)


def _risk_flags(signals: Mapping[str, Any] | None,
                obligations: Iterable[Mapping[str, Any]]) -> tuple[str, ...]:
    signals = signals or {}
    flags: list[str] = []
    for label, aliases in _RISK_ALIASES:
        if any(_present(signals.get(alias)) for alias in aliases):
            flags.append(label)

    for row in obligations:
        item = _mapping(row, label="obligation")
        if any(item.get(key) is True for key in (
                "global_verified", "coverage_verified", "global_coverage_verified")):
            continue
        words = set(_WORD_RE.findall(" ".join(
            str(item.get(key, "")) for key in (
                "operator", "kind", "requirement", "cardinality", "scope", "query"))))
        if words & _GLOBAL_WORDS:
            flags.append("global_scope")
            break
    return tuple(dict.fromkeys(flags))


class AdaptiveDeltaController:
    """Host-side state machine for adaptive full/delta views."""

    def __init__(self, config: DeltaConfig | None = None):
        self.config = config or DeltaConfig()
        self._last_round: int | None = None
        self._last_full_round: int | None = None
        self._last_risk_signature: tuple[str, ...] = ()
        self._full_views = 0
        self._delta_views = 0
        self._no_progress_rounds = 0
        self._last_decision: DeltaDecision | None = None

    @property
    def last_decision(self) -> DeltaDecision | None:
        return self._last_decision

    def snapshot(self) -> dict[str, Any]:
        return {
            "full_view_count": self._full_views,
            "delta_view_count": self._delta_views,
            "no_progress_rounds": self._no_progress_rounds,
            "last_round": self._last_round,
            "last_full_round": self._last_full_round,
            "config": asdict(self.config),
        }

    @staticmethod
    def _estimate(value: int | None, *, label: str) -> int | None:
        if value is None:
            return None
        if type(value) is not int or value < 0:
            raise ValueError(f"{label} must be a nonnegative integer or None")
        return value

    def decide(
        self,
        *,
        round_index: int,
        is_final: bool = False,
        new_refs: Iterable[Any] = (),
        required_refs: Iterable[Any] = (),
        signals: Mapping[str, Any] | None = None,
        obligations: Iterable[Mapping[str, Any]] = (),
        material_progress: bool | None = None,
        full_token_estimate: int | None = None,
        delta_token_estimate: int | None = None,
    ) -> DeltaDecision:
        if type(round_index) is not int or round_index < 0:
            raise ValueError("round_index must be a nonnegative integer")
        if self._last_round is not None and round_index <= self._last_round:
            raise ValueError("round_index must increase monotonically")
        if type(is_final) is not bool:
            raise ValueError("is_final must be bool")
        full_token_estimate = self._estimate(full_token_estimate, label="full_token_estimate")
        delta_token_estimate = self._estimate(delta_token_estimate, label="delta_token_estimate")

        new_keys = {evidence_key(value) for value in new_refs}
        # Required refs are material to the view, but do not by themselves
        # count as new progress: an old witness being retained is not a new
        # evidence event.
        _ = {evidence_key(value) for value in required_refs}
        flags = _risk_flags(signals, obligations)
        risk_changed = bool(flags) and (
            flags != self._last_risk_signature or bool(new_keys) or self._last_round is None)
        if material_progress is None:
            material_progress = bool(new_keys) or _present((signals or {}).get("material_progress"))
        if type(material_progress) is not bool:
            raise ValueError("material_progress must be bool or None")
        next_no_progress = 0 if material_progress else self._no_progress_rounds + 1

        if self._last_round is None:
            mode, reason = "full", "initial"
        elif is_final:
            mode, reason = "full", "final"
        elif risk_changed:
            mode, reason = "full", "risk_" + flags[0]
        elif next_no_progress >= self.config.no_progress_full_after:
            mode, reason = "full", "no_progress"
        elif (full_token_estimate is not None and full_token_estimate > 0
              and delta_token_estimate is not None
              and delta_token_estimate > self.config.max_delta_fraction * full_token_estimate):
            mode, reason = "full", "delta_budget"
        elif (self.config.calibration_interval is not None
              and self._last_full_round is not None
              and round_index - self._last_full_round >= self.config.calibration_interval):
            mode, reason = "full", "periodic_calibration"
        else:
            mode, reason = "delta", "local_delta"

        self._last_round = round_index
        self._last_risk_signature = flags
        if mode == "full":
            self._full_views += 1
            self._last_full_round = round_index
            self._no_progress_rounds = 0
        else:
            self._delta_views += 1
            self._no_progress_rounds = next_no_progress
        decision = DeltaDecision(
            mode=mode,
            reason=reason,
            round_index=round_index,
            full_view_count=self._full_views,
            delta_view_count=self._delta_views,
            no_progress_rounds=self._no_progress_rounds,
            full_token_estimate=full_token_estimate,
            delta_token_estimate=delta_token_estimate,
            risk_flags=flags,
        )
        self._last_decision = decision
        return decision

    def _promote_fallback(self, decision: DeltaDecision, reason: str) -> DeltaDecision:
        if decision.mode != "delta" or self._delta_views <= 0:
            raise DeltaViewError("only a delta decision can be promoted to a full fallback")
        self._delta_views -= 1
        self._full_views += 1
        self._last_full_round = decision.round_index
        self._no_progress_rounds = 0
        promoted = replace(
            decision,
            mode="full",
            reason=reason,
            full_view_count=self._full_views,
            delta_view_count=self._delta_views,
            no_progress_rounds=0,
        )
        self._last_decision = promoted
        return promoted

    def prepare(
        self,
        payload: Mapping[str, Any],
        *,
        round_index: int,
        current_rows: Iterable[Any] = (),
        retain_refs: Iterable[Any] = (),
        all_rows: Iterable[Any] | None = None,
        signals: Mapping[str, Any] | None = None,
        obligations: Iterable[Mapping[str, Any]] = (),
        material_progress: bool | None = None,
        is_final: bool = False,
        full_token_estimate: int | None = None,
        delta_token_estimate: int | None = None,
    ) -> tuple[DeltaDecision, EvidenceViewResult]:
        # Materialise iterables before estimating or passing them to more than
        # one consumer.  A caller may provide a generator from the retrieval
        # loop; estimating it first would otherwise consume the new rows and
        # silently deliver an empty delta.
        current_rows = tuple(current_rows)
        retain_refs = tuple(retain_refs)
        if all_rows is not None:
            all_rows = tuple(all_rows)
        if full_token_estimate is None:
            full_token_estimate = estimate_tokens(payload)
        if delta_token_estimate is None:
            delta_token_estimate = estimate_tokens(current_rows)
        decision = self.decide(
            round_index=round_index,
            is_final=is_final,
            new_refs=current_rows,
            required_refs=retain_refs,
            signals=signals,
            obligations=obligations,
            material_progress=material_progress,
            full_token_estimate=full_token_estimate,
            delta_token_estimate=delta_token_estimate,
        )
        result = build_evidence_view(
            payload,
            decision,
            current_rows=current_rows,
            retain_refs=retain_refs,
            all_rows=all_rows,
        )
        if result.fallback and decision.mode == "delta":
            decision = self._promote_fallback(decision, result.reason)
            # Keep the fallback marker after promoting the state machine.  A
            # second full build is needed so the controller's counts and the
            # payload's delivery receipt agree, but the caller still needs to
            # know that the delta request was rejected for safety.
            result = _full_result(
                payload,
                decision,
                fallback=True,
                reason=decision.reason,
            )
        elif decision.mode == "delta" and not result.fallback:
            # The complete provenance index is a deliberate safety cost, but
            # for short evidence rows it can outweigh the omitted text.  Use
            # the *constructed* view, rather than only current_rows, for the
            # final budget gate so an accepted delta can never increase the
            # Planner input estimate.
            actual_delta_tokens = estimate_tokens(result.payload)
            if actual_delta_tokens >= full_token_estimate:
                decision = self._promote_fallback(decision, "delta_budget_actual")
                result = _full_result(
                    payload,
                    decision,
                    fallback=True,
                    reason=decision.reason,
                )
        return decision, result


@dataclass(frozen=True)
class _IndexedRow:
    key: str
    handle: str
    row: dict[str, Any]


def _collect_rows(payload: Mapping[str, Any],
                  all_rows: Iterable[Any] | None) -> tuple[_IndexedRow, ...]:
    raw_rows: list[dict[str, Any]] = []
    if all_rows is not None:
        raw_rows.extend(_mapping(row, label=f"all_rows[{index}]")
                        for index, row in enumerate(all_rows))
    else:
        for field in BODY_FIELDS:
            raw_rows.extend(_iter_rows(payload.get(field), field=field))
    indexed: list[_IndexedRow] = []
    seen: set[str] = set()
    for index, row in enumerate(raw_rows):
        key = _row_key(row)
        if key is None:
            raise DeltaViewError("evidence row has no stable ref or handle")
        if key in seen:
            continue
        seen.add(key)
        indexed.append(_IndexedRow(key, _row_handle(row, index), row))
    return tuple(indexed)


def _index_entry(item: _IndexedRow) -> dict[str, Any]:
    row = item.row
    entry: dict[str, Any] = {"handle": item.handle, "ref_key": item.key}
    ref = row.get("ref")
    if isinstance(ref, Mapping):
        entry["ref"] = deepcopy(dict(ref))
        for field in REF_FIELDS:
            if field in ref:
                entry[field] = deepcopy(ref[field])
    for field in INDEX_FIELDS:
        if field in row and field not in entry:
            entry[field] = deepcopy(row[field])
    return entry


def _control(decision: DeltaDecision, *, available: int, delivered: int,
             selected: tuple[_IndexedRow, ...], index: tuple[dict[str, Any], ...],
             fallback: bool = False) -> dict[str, Any]:
    selected_handles = [item.handle for item in selected]
    return {
        "schema": "delta-evidence-view-v1",
        "delivery_mode": decision.mode,
        "reason": decision.reason,
        "round_index": decision.round_index,
        "full_view_available": True,
        "available_evidence_count": available,
        "delivered_evidence_count": delivered,
        "omitted_evidence_count": max(0, available - delivered),
        "index_count": len(index),
        "selected_handles": selected_handles,
        "fallback": fallback,
    }


def _full_result(payload: Mapping[str, Any], decision: DeltaDecision, *,
                 fallback: bool, reason: str | None = None) -> EvidenceViewResult:
    view = deepcopy(dict(payload))
    try:
        indexed = _collect_rows(payload, None)
    except DeltaViewError:
        indexed = ()
    selected = tuple(indexed)
    effective = decision if reason is None else replace(decision, mode="full", reason=reason)
    index = tuple(_index_entry(item) for item in indexed)
    view["delta_control"] = _control(
        effective,
        available=len(indexed),
        delivered=len(indexed),
        selected=selected,
        index=index,
        fallback=fallback,
    )
    return EvidenceViewResult(
        payload=view,
        mode="full",
        reason=effective.reason,
        fallback=fallback,
        available_evidence_count=len(indexed),
        delivered_evidence_count=len(indexed),
        omitted_evidence_count=0,
        selected_keys=tuple(item.key for item in indexed),
    )


def build_evidence_view(
    payload: Mapping[str, Any],
    decision: DeltaDecision,
    *,
    current_rows: Iterable[Any] = (),
    retain_refs: Iterable[Any] = (),
    all_rows: Iterable[Any] | None = None,
) -> EvidenceViewResult:
    """Build a full or delta payload without losing addressable evidence.

    In delta mode the complete index remains visible, while raw evidence body
    fields contain only current rows and exact retained witnesses.  Relation,
    history, progressive state and other non-evidence fields are copied as-is
    to keep this first candidate focused on evidence view frequency.
    """
    if not isinstance(payload, Mapping):
        raise DeltaViewError("payload must be a mapping")
    if decision.mode not in {"full", "delta"}:
        raise DeltaViewError("decision.mode must be full or delta")
    if decision.mode == "full":
        return _full_result(payload, decision, fallback=False)

    try:
        indexed = list(_collect_rows(payload, all_rows))
        by_key = {item.key: item for item in indexed}
        current = []
        for index, row in enumerate(current_rows):
            item = _mapping(row, label=f"current_rows[{index}]")
            key = _row_key(item)
            if key is None:
                raise DeltaViewError("current evidence row has no stable ref or handle")
            if key not in by_key:
                new_item = _IndexedRow(key, _row_handle(item, len(indexed)), item)
                indexed.append(new_item)
                by_key[key] = new_item
            current.append(key)
        retain_keys = set()
        for ref in retain_refs:
            key = evidence_key(ref)
            retain_keys.add(key)
        selected_keys = set(current) | retain_keys
        if not retain_keys.issubset(by_key):
            return _full_result(payload, decision, fallback=True, reason="missing_required_ref")

        selected = tuple(item for item in indexed if item.key in selected_keys)
        index_entries = tuple(_index_entry(item) for item in indexed)
        view = deepcopy(dict(payload))
        for field in BODY_FIELDS:
            if field not in view:
                continue
            rows = _iter_rows(view[field], field=field)
            filtered: list[dict[str, Any]] = []
            for row in rows:
                key = _row_key(row)
                if key is None:
                    raise DeltaViewError(f"{field} contains an unaddressable row")
                if key in selected_keys:
                    filtered.append(row)
            view[field] = tuple(filtered) if isinstance(view[field], tuple) else filtered
        # Candidate evidence is the stable, canonical body field for the
        # planner.  It also carries new rows supplied separately from payload.
        view["candidate_evidence"] = [deepcopy(item.row) for item in selected]
        view["evidence_index"] = [deepcopy(entry) for entry in index_entries]
        view["delta_control"] = _control(
            decision,
            available=len(indexed),
            delivered=len(selected),
            selected=selected,
            index=index_entries,
        )
        return EvidenceViewResult(
            payload=view,
            mode="delta",
            reason=decision.reason,
            fallback=False,
            available_evidence_count=len(indexed),
            delivered_evidence_count=len(selected),
            omitted_evidence_count=len(indexed) - len(selected),
            selected_keys=tuple(item.key for item in selected),
        )
    except DeltaViewError as exc:
        return _full_result(payload, decision, fallback=True, reason="unaddressable_evidence")
