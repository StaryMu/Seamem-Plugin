"""Explicit-policy state selection over an immutable ClaimGraphView.

This module never interprets source arrival order. Adapters translate an
authoritative ordinal, as-of time, or validity interval into a sealed
SelectionPolicy before selection can occur.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from typing import Mapping, Sequence

from .claim_graph import ClaimGraphView, normal_key
from .contracts import (Snapshot, StatePolicyReceipt, VerifiedProof, canonical_hash,
                        text_hash)
from .proofs import proof_sha256, seal_proof


SELECTION_MODES = frozenset({"latest", "as_of", "valid_at"})


@dataclass(frozen=True)
class SelectionPolicy:
    policy_id: str
    authority: str
    mode: str
    parameters: Mapping[str, object]
    receipt_sha256: str

    def __post_init__(self) -> None:
        if (not isinstance(self.policy_id, str) or not self.policy_id.strip()
                or not isinstance(self.authority, str) or not self.authority.strip()
                or self.mode not in SELECTION_MODES
                or not isinstance(self.parameters, Mapping)
                or not isinstance(self.receipt_sha256, str)
                or self.receipt_sha256 != canonical_hash(selection_policy_payload(self))):
            raise ValueError("invalid or unsealed selection policy")


def selection_policy_payload(policy: SelectionPolicy) -> dict[str, object]:
    return {
        "policy_id": policy.policy_id,
        "authority": policy.authority,
        "mode": policy.mode,
        "parameters": dict(policy.parameters),
    }


def create_selection_policy(
    policy_id: str,
    authority: str,
    mode: str,
    parameters: Mapping[str, object],
) -> SelectionPolicy:
    payload = {
        "policy_id": policy_id,
        "authority": authority,
        "mode": mode,
        "parameters": dict(parameters),
    }
    return SelectionPolicy(**payload, receipt_sha256=canonical_hash(payload))


def selection_policy_from_source_order(
    snapshot: Snapshot,
    receipt: StatePolicyReceipt,
) -> SelectionPolicy:
    """Translate one declared source order into the shared Claim policy.

    This is a boundary translation.  The resolver receives Claim identities and
    never interprets source arrival order, ``sequence``, or a legacy policy name.
    Missing source authority stays missing so only the affected state address
    becomes ambiguous during selection.
    """
    if not isinstance(snapshot, Snapshot) or not isinstance(receipt, StatePolicyReceipt):
        raise ValueError("source order translation requires a snapshot and receipt")
    source_rows = [
        {
            "source_id": source_id,
            "source_version": source_version,
            "order": order,
        }
        for (source_id, source_version), order in sorted(receipt.serial_by_source.items())
    ]
    if any(isinstance(row["order"], bool) or not isinstance(row["order"], int)
           or row["order"] < 0 for row in source_rows):
        raise ValueError("declared source order must use nonnegative integers")
    order_by_claim_id = {
        claim.claim_id: receipt.serial_by_source[claim.ref.source_key]
        for claim in snapshot.claims if claim.ref.source_key in receipt.serial_by_source
    }
    return create_selection_policy(
        "source_declared_latest_v1",
        receipt.authority,
        "latest",
        {
            "order_by_claim_id": order_by_claim_id,
            "source_order_receipt": {
                "source_policy_id": receipt.policy_id,
                "source_rows": source_rows,
            },
        },
    )


@dataclass(frozen=True)
class StateSelectionResult:
    selected_claim_ids: tuple[str, ...]
    excluded_claim_ids: tuple[str, ...]
    active_claim_ids: tuple[str, ...]
    competing_claim_ids: tuple[str, ...]
    address_decisions: tuple[Mapping[str, object], ...]
    proof: VerifiedProof


@dataclass(frozen=True)
class StateCandidate:
    group_id: str
    candidate_id: str
    claim_id: str
    subject_address: str
    relation_address: str
    endpoint_key: str

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) and value.strip() for value in asdict(self).values()):
            raise ValueError("state candidate requires complete addresses and identity")


@dataclass(frozen=True)
class CandidateSelectionReceipt:
    policy_receipt_sha256: str
    selected_candidate_ids_by_group: Mapping[str, tuple[str, ...]]
    competing_candidate_ids_by_group: Mapping[str, tuple[str, ...]]
    receipt_sha256: str

    def __post_init__(self) -> None:
        payload = candidate_selection_payload(self)
        if (not self.policy_receipt_sha256
                or self.receipt_sha256 != canonical_hash(payload)
                or any(not key or not values for key, values
                       in self.selected_candidate_ids_by_group.items())):
            raise ValueError("invalid candidate selection receipt")


def candidate_selection_payload(receipt: CandidateSelectionReceipt) -> dict[str, object]:
    return {
        "policy_receipt_sha256": receipt.policy_receipt_sha256,
        "selected_candidate_ids_by_group": {
            key: list(values)
            for key, values in sorted(receipt.selected_candidate_ids_by_group.items())
        },
        "competing_candidate_ids_by_group": {
            key: list(values)
            for key, values in sorted(receipt.competing_candidate_ids_by_group.items())
        },
    }


def select_state_candidates(
    candidates: Sequence[StateCandidate],
    policy: SelectionPolicy,
) -> CandidateSelectionReceipt:
    """Select within caller-declared subject/relation addresses under policy."""
    if not isinstance(policy, SelectionPolicy) or policy.mode != "latest":
        raise ValueError("candidate selection V1 requires an explicit latest policy")
    raw_order = policy.parameters.get("order_by_claim_id", {})
    if not isinstance(raw_order, Mapping):
        raise ValueError("candidate selection requires order_by_claim_id")
    grouped: dict[str, list[StateCandidate]] = defaultdict(list)
    addresses = {}
    for candidate in candidates:
        if not isinstance(candidate, StateCandidate):
            raise ValueError("candidate selection requires typed candidates")
        address = candidate.subject_address, candidate.relation_address
        if candidate.group_id in addresses and addresses[candidate.group_id] != address:
            raise ValueError("state candidate group crosses an address")
        addresses[candidate.group_id] = address
        grouped[candidate.group_id].append(candidate)
    selected, competing = {}, {}
    for group_id, rows in sorted(grouped.items()):
        ordered = []
        for row in rows:
            if row.claim_id not in raw_order:
                raise ValueError("state candidate lacks authoritative order")
            comparable = _comparable(raw_order[row.claim_id])
            ordered.append((comparable, row))
        if not _same_domain(tuple(value for value, _ in ordered)):
            raise ValueError("state candidate group mixes ordering domains")
        maximum = max(value[1] for value, _ in ordered)
        winners = tuple(sorted(
            row.candidate_id for value, row in ordered if value[1] == maximum))
        selected[group_id] = winners
        if len(winners) > 1:
            competing[group_id] = winners
    payload = {
        "policy_receipt_sha256": policy.receipt_sha256,
        "selected_candidate_ids_by_group": {
            key: list(values) for key, values in sorted(selected.items())
        },
        "competing_candidate_ids_by_group": {
            key: list(values) for key, values in sorted(competing.items())
        },
    }
    return CandidateSelectionReceipt(
        policy.receipt_sha256, selected, competing, canonical_hash(payload))


def _comparable(value: object) -> tuple[str, float]:
    if isinstance(value, bool):
        raise ValueError("boolean is not an ordering value")
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("ordering value must be finite")
        return "number", number
    if isinstance(value, str) and value.strip():
        raw = value.strip()
        try:
            parsed = datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith("Z") else raw)
        except ValueError as exc:
            raise ValueError("time ordering values must use ISO-8601") from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return "time", parsed.astimezone(timezone.utc).timestamp()
    raise ValueError("unsupported ordering value")


def _same_domain(values: Sequence[tuple[str, float]]) -> bool:
    return bool(values) and len({kind for kind, _ in values}) == 1


class StateSelectionResolver:
    """Select Claims only within one subject/relation address."""

    def __init__(self, graph: ClaimGraphView) -> None:
        if not isinstance(graph, ClaimGraphView):
            raise ValueError("state selection requires one ClaimGraphView")
        self.graph = graph
        self.claims = graph.claim_map
        grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
        for claim in graph.claims:
            grouped[(normal_key(claim.subject_key), normal_key(claim.relation_key))].append(
                claim.claim_id)
        self.addresses = {
            address: tuple(sorted(claim_ids)) for address, claim_ids in grouped.items()
        }

    def _scope(
        self, requested_addresses: Sequence[Sequence[str]] | None,
    ) -> tuple[tuple[str, str], ...]:
        if requested_addresses is None:
            return tuple(sorted(self.addresses))
        if not requested_addresses:
            raise ValueError("requested state scope cannot be empty")
        normalized = []
        for raw in requested_addresses:
            if (not isinstance(raw, Sequence) or isinstance(raw, (str, bytes))
                    or len(raw) != 2):
                raise ValueError("requested state address must be [subject, relation]")
            address = normal_key(str(raw[0])), normal_key(str(raw[1]))
            if not all(address):
                raise ValueError("requested state address is blank")
            normalized.append(address)
        return tuple(dict.fromkeys(normalized))

    @staticmethod
    def _target(
        policy: SelectionPolicy, temporal_proof: VerifiedProof | None,
    ) -> object:
        if "target" in policy.parameters:
            return policy.parameters["target"]
        if temporal_proof is not None:
            if (not isinstance(temporal_proof, VerifiedProof)
                    or temporal_proof.capability != "temporal_constraints"
                    or temporal_proof.status not in {"certified", "provisional"}
                    or temporal_proof.proof_sha256 != proof_sha256(temporal_proof)):
                raise ValueError("selection target requires a valid temporal proof")
            if "selection_target" in temporal_proof.conclusion:
                return temporal_proof.conclusion["selection_target"]
        raise ValueError("selection policy requires an explicit target")

    def _ordered_decision(
        self,
        claim_ids: tuple[str, ...],
        policy: SelectionPolicy,
        *,
        target: tuple[str, float] | None,
    ) -> dict[str, object]:
        raw_order = policy.parameters.get("order_by_claim_id", {})
        if not isinstance(raw_order, Mapping):
            raise ValueError("ordered selection requires order_by_claim_id")
        comparable: dict[str, tuple[str, float]] = {}
        missing = []
        for claim_id in claim_ids:
            try:
                comparable[claim_id] = _comparable(raw_order[claim_id])
            except (KeyError, ValueError):
                missing.append(claim_id)
        if missing or not _same_domain(tuple(comparable.values())):
            return {
                "status": "ambiguous",
                "selected": (),
                "competing": claim_ids,
                "reason": "unorderable_relevant_claims",
                "order_by_claim_id": {key: raw_order[key] for key in comparable},
            }
        if target is not None and any(value[0] != target[0] for value in comparable.values()):
            return {
                "status": "ambiguous",
                "selected": (),
                "competing": claim_ids,
                "reason": "ordering_domain_mismatch",
                "order_by_claim_id": {key: raw_order[key] for key in comparable},
            }
        eligible = {
            claim_id: value for claim_id, value in comparable.items()
            if target is None or value[1] <= target[1]
        }
        if not eligible:
            return {
                "status": "unavailable", "selected": (), "competing": (),
                "reason": "no_claim_at_selection_target",
                "order_by_claim_id": {key: raw_order[key] for key in comparable},
            }
        maximum = max(value[1] for value in eligible.values())
        winners = tuple(sorted(key for key, value in eligible.items() if value[1] == maximum))
        endpoint_keys = {normal_key(self.claims[key].value_key) for key in winners}
        status = "certified" if len(endpoint_keys) == 1 else "ambiguous"
        return {
            "status": status,
            "selected": winners if status == "certified" else (),
            "competing": winners if len(winners) > 1 else (),
            "reason": "unique_endpoint_at_maximum" if status == "certified"
                      else "distinct_endpoints_at_same_order",
            "selected_order": next(raw_order[key] for key in winners),
            "order_by_claim_id": {key: raw_order[key] for key in comparable},
        }

    def _validity_decision(
        self,
        claim_ids: tuple[str, ...],
        policy: SelectionPolicy,
        target: tuple[str, float],
    ) -> dict[str, object]:
        raw_intervals = policy.parameters.get("validity_by_claim_id", {})
        if not isinstance(raw_intervals, Mapping):
            raise ValueError("valid_at selection requires validity_by_claim_id")
        active, missing, clean = [], [], {}
        for claim_id in claim_ids:
            raw = raw_intervals.get(claim_id)
            try:
                if not isinstance(raw, Mapping) or set(raw) != {"start", "end"}:
                    raise ValueError
                start = _comparable(raw["start"])
                end = None if raw["end"] is None else _comparable(raw["end"])
                if start[0] != target[0] or end is not None and end[0] != target[0]:
                    raise ValueError
                if end is not None and end[1] <= start[1]:
                    raise ValueError
                clean[claim_id] = {"start": raw["start"], "end": raw["end"]}
                if start[1] <= target[1] and (end is None or target[1] < end[1]):
                    active.append(claim_id)
            except (KeyError, ValueError):
                missing.append(claim_id)
        if missing:
            return {
                "status": "ambiguous", "selected": (), "competing": claim_ids,
                "reason": "unverifiable_relevant_interval", "validity_by_claim_id": clean,
            }
        if not active:
            return {
                "status": "unavailable", "selected": (), "competing": (),
                "reason": "no_claim_valid_at_target", "validity_by_claim_id": clean,
            }
        endpoint_keys = {normal_key(self.claims[key].value_key) for key in active}
        status = "certified" if len(endpoint_keys) == 1 else "ambiguous"
        winners = tuple(sorted(active))
        return {
            "status": status,
            "selected": winners if status == "certified" else (),
            "competing": winners if len(winners) > 1 else (),
            "reason": "unique_endpoint_valid_at_target" if status == "certified"
                      else "distinct_endpoints_valid_at_target",
            "validity_by_claim_id": clean,
        }

    def select(
        self,
        question: str,
        policy: SelectionPolicy,
        *,
        requested_addresses: Sequence[Sequence[str]] | None = None,
        temporal_proof: VerifiedProof | None = None,
        dependency_proof_ids: Sequence[str] = (),
    ) -> StateSelectionResult:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("state selection requires a nonblank question")
        if not isinstance(policy, SelectionPolicy):
            raise ValueError("state selection requires a sealed SelectionPolicy")
        if temporal_proof is not None and (
                temporal_proof.snapshot_hash != self.graph.snapshot_hash
                or temporal_proof.question_sha256 != text_hash(question)):
            raise ValueError("temporal proof belongs to another snapshot or question")
        scope = self._scope(requested_addresses)
        target = None
        if policy.mode in {"as_of", "valid_at"}:
            target = _comparable(self._target(policy, temporal_proof))
        decisions, selected, excluded, competing = [], [], [], []
        dominated, potential = [], []
        overall = "certified"
        issue_by_entity: dict[str, list] = defaultdict(list)
        for issue in self.graph.observation_issues:
            issue_by_entity[normal_key(issue.entity_key)].append(issue)
        for address in scope:
            claim_ids = self.addresses.get(address, ())
            if not claim_ids:
                decision = {
                    "address": list(address), "status": "unavailable",
                    "selected": (), "competing": (), "reason": "unknown_state_address",
                }
            elif policy.mode in {"latest", "as_of"}:
                decision = self._ordered_decision(
                    claim_ids, policy, target=target if policy.mode == "as_of" else None)
                decision["address"] = list(address)
            else:
                assert target is not None
                decision = self._validity_decision(claim_ids, policy, target)
                decision["address"] = list(address)
            selected.extend(decision["selected"])
            competing.extend(decision["competing"])
            excluded.extend(key for key in claim_ids if key not in decision["selected"])
            if decision["status"] == "ambiguous":
                overall = "ambiguous"
            elif decision["status"] == "unavailable" and overall != "ambiguous":
                overall = "unavailable"
            if decision["status"] == "certified":
                selected_order = decision.get("selected_order")
                for issue in issue_by_entity.get(address[0], ()):
                    row = {
                        "issue_id": issue.issue_id,
                        "entity_key": issue.entity_key,
                        "ordinal": issue.ordinal,
                        "address": list(address),
                    }
                    if (isinstance(selected_order, int) and issue.ordinal is not None
                            and issue.ordinal < selected_order):
                        dominated.append(row)
                    else:
                        potential.append(row)
            decisions.append(decision)
        if overall == "certified" and potential:
            overall = "provisional"
        selected_ids = tuple(sorted(set(selected)))
        excluded_ids = tuple(sorted(set(excluded)))
        competing_ids = tuple(sorted(set(competing)))
        unscoped_ids = {
            claim_id for address, ids in self.addresses.items() if address not in scope
            for claim_id in ids
        }
        active_ids = tuple(sorted(unscoped_ids | set(selected_ids)))
        supporting = overall in {"certified", "provisional"}
        conclusion = ({
            "selected_claim_ids": selected_ids,
            "excluded_claim_ids": excluded_ids,
            "active_claim_ids": active_ids,
            "scope": [list(address) for address in scope],
        } if supporting else {"disposition": overall})
        dependencies = tuple(dict.fromkeys(
            (*dependency_proof_ids,
             *((temporal_proof.proof_id,) if temporal_proof is not None else ()))))
        seed = {
            "capability": "state_selection",
            "snapshot_hash": self.graph.snapshot_hash,
            "question_sha256": text_hash(question),
            "policy_receipt_sha256": policy.receipt_sha256,
            "scope": [list(address) for address in scope],
        }
        proof = seal_proof(VerifiedProof(
            proof_id="proof:" + canonical_hash(seed)[:24],
            capability="state_selection",
            snapshot_hash=self.graph.snapshot_hash,
            question_sha256=text_hash(question),
            status=overall,
            conclusion=conclusion,
            witness_refs=tuple(dict.fromkeys(
                self.claims[claim_id].ref for claim_id in selected_ids)) if supporting else (),
            dependency_proof_ids=dependencies,
            policy_receipt_sha256=policy.receipt_sha256,
            audit={
                "policy": asdict(policy),
                "address_decisions": decisions,
                "competing_claim_ids": competing_ids,
                "dominated_older_issues": dominated,
                "potential_competing_issues": potential,
                "target": policy.parameters.get("target"),
            },
        ))
        return StateSelectionResult(
            selected_ids, excluded_ids, active_ids, competing_ids, tuple(decisions), proof)


def verify_state_selection_proof(
    proof: VerifiedProof,
    graph: ClaimGraphView,
    question: str,
    policy: SelectionPolicy,
    *,
    temporal_proof: VerifiedProof | None = None,
) -> bool:
    if proof.capability != "state_selection":
        return False
    try:
        scope = [
            row["address"] for row in proof.audit.get("address_decisions", ())
        ]
        temporal_id = temporal_proof.proof_id if temporal_proof is not None else None
        dependencies = tuple(
            identity for identity in proof.dependency_proof_ids
            if identity != temporal_id)
        replay = StateSelectionResolver(graph).select(
            question, policy, requested_addresses=scope,
            temporal_proof=temporal_proof,
            dependency_proof_ids=dependencies,
        ).proof
    except (KeyError, TypeError, ValueError):
        return False
    # Preserve the same sealed content after a JSON checkpoint round trip.
    return canonical_hash(asdict(replay)) == canonical_hash(asdict(proof))


__all__ = [
    "CandidateSelectionReceipt", "SELECTION_MODES", "SelectionPolicy",
    "StateCandidate", "StateSelectionResolver", "StateSelectionResult",
    "candidate_selection_payload", "create_selection_policy",
    "select_state_candidates", "selection_policy_from_source_order",
    "selection_policy_payload", "verify_state_selection_proof",
]
