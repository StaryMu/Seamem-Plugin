"""Auditable projection into the frozen FC state and relation kernel.

The v1 kernel accepts one assertion per source and only an explicitly supplied
maximum-serial policy.  Rejected projections leave the original Snapshot intact.
The adapter emits exact source evidence, never a kernel endpoint as an answer.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from copy import deepcopy
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol, Sequence

from .contracts import (
    Claim, EvidenceRef, ReadEvidence, Snapshot, SourceEvidence, StatePolicyReceipt, ToolResult,
    canonical_hash, text_hash,
)


MAX_SERIAL_POLICY = "max_numeric_record_serial"
STATE_PROOF_SCHEMA = "fusion_state_proof_v1"


class FrozenLoader(Protocol):
    def fc(self, module_name: str) -> Any: ...


def _nonnegative(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _token_meter(max_tokens: int | None, counter: Callable[[str], int] | None
                 ) -> Callable[[str], int]:
    if (max_tokens is None) != (counter is None):
        raise ValueError("max_tokens and token_counter must be supplied together")
    if max_tokens is not None:
        _nonnegative(max_tokens, "max_tokens")
        if not callable(counter):
            raise ValueError("token_counter must be callable")
    return lambda text: 0 if counter is None else _nonnegative(counter(text), "token count")


@dataclass(frozen=True)
class StateProjection:
    snapshot: Snapshot
    snapshot_hash: str
    status: str
    policy_id: str | None = None
    authority: str | None = None
    policy_hash: str | None = None
    context_hash: str | None = None
    store: Any = field(default=None, repr=False)
    record_to_claim: Mapping[str, str] = field(default_factory=dict)
    record_to_ref: Mapping[str, EvidenceRef] = field(default_factory=dict)
    state_roles: Mapping[str, str] = field(default_factory=dict)
    projection_hash: str | None = None
    cost: Mapping[str, int] = field(default_factory=dict)
    detail: str = ""
    source_by_key: Mapping[tuple[str, int], SourceEvidence] = field(default_factory=dict, repr=False)
    claim_by_id: Mapping[str, Claim] = field(default_factory=dict, repr=False)

    @property
    def allowed(self) -> bool:
        return self.status == "compiled" and self.store is not None

    @property
    def current_claim_ids(self) -> tuple[str, ...]:
        return tuple(key for key, role in self.state_roles.items() if role == "current")

    @property
    def stale_claim_ids(self) -> tuple[str, ...]:
        return tuple(key for key, role in self.state_roles.items() if role == "stale")


class FCStateAdapter:
    """Load only from the supplied hash-verified frozen-module loader."""

    def __init__(self, loader: FrozenLoader) -> None:
        self.loader = loader

    @staticmethod
    def _state_proof(projection: StateProjection, question: str,
                     program: Mapping[str, Any], requested_scope: str,
                     core: Mapping[str, Any], telemetry: Mapping[str, Any]) -> dict[str, Any]:
        """A thin verified-state view; all factual text stays in exact evidence."""
        closure = core["closure_receipt"]
        claims = []
        for native_id in closure["exact_evidence_claim_ids"]:
            native = projection.store["claims_by_id"][native_id]
            record_id = native["record_id"]
            claims.append({
                "native_claim_id": native_id,
                "claim_id": projection.record_to_claim[record_id],
                "state_role": native["state_role"], "serial": native["serial"],
                "subject_key": native["subject_key"], "relation_key": native["relation_key"],
                "value_key": native["value_key"],
                "evidence_ref": asdict(projection.record_to_ref[record_id]),
            })
        proof = {
            "schema_id": STATE_PROOF_SCHEMA,
            "projection_hash": projection.projection_hash,
            "snapshot_hash": projection.snapshot_hash,
            "store_sha256": projection.store["store_sha256"],
            "question_sha256": text_hash(question), "requested_scope": requested_scope,
            "policy": {"policy_id": projection.policy_id, "authority": projection.authority,
                       "receipt_sha256": projection.policy_hash},
            "query_program": deepcopy(dict(program)),
            "lookup_budget": telemetry["lookup_budget"],
            "max_candidates": telemetry["max_candidates"],
            "claims": claims, "revisions": deepcopy(core["revisions"]),
            "joins": deepcopy(core["joins"]), "families": deepcopy(core["families"]),
            "closure": {key: deepcopy(closure[key]) for key in (
                "complete", "status", "route_complete", "revision_proof_complete",
                "obligations_complete", "route_claim_ids", "exact_evidence_claim_ids")},
        }
        proof["proof_sha256"] = canonical_hash(proof)
        return proof

    def verify_state_proof(self, projection: StateProjection, question: str,
                           proof: Mapping[str, Any], *,
                           evidence_refs: Sequence[EvidenceRef]) -> bool:
        """Replay the frozen pure computation; do not load new source evidence.

        A self-consistent hash alone cannot establish the provenance of a state
        role. Recompute the native result under the bound program and require
        every witness to be present in the receiving Reader packet. This checks
        the declared current/latest scope, not an LLM's interpretation of time.
        """
        if projection is None or not projection.allowed or not isinstance(proof, Mapping):
            return False
        try:
            if (proof["schema_id"] != STATE_PROOF_SCHEMA
                    or proof["projection_hash"] != projection.projection_hash
                    or proof["snapshot_hash"] != projection.snapshot_hash
                    or proof["store_sha256"] != projection.store["store_sha256"]
                    or proof["question_sha256"] != text_hash(question)
                    or proof["requested_scope"] not in ("current", "latest")):
                return False
            digest = canonical_hash({key: value for key, value in proof.items() if key != "proof_sha256"})
            if proof["proof_sha256"] != digest:
                return False
            received = set(evidence_refs)
            if any(EvidenceRef(**row["evidence_ref"]) not in received for row in proof["claims"]):
                return False
            runtime = self.loader.fc("fc_generic_semantic_runtime")
            core, telemetry = runtime.execute_query_program(
                projection.store, question, proof["query_program"],
                lookup_budget=proof["lookup_budget"], max_candidates=proof["max_candidates"])
            expected = self._state_proof(projection, question, proof["query_program"],
                                         proof["requested_scope"], core, telemetry)
            return expected == proof
        except (KeyError, ValueError, TypeError, AttributeError):
            return False

    def compile(self, snapshot: Snapshot, policy: StatePolicyReceipt | None, *,
                max_reads: int = 65_536, max_bytes: int = 8_000_000,
                max_tokens: int | None = None,
                token_counter: Callable[[str], int] | None = None) -> StateProjection:
        """Compile only complete single-Claim coverage under an explicit policy.

        ``authority`` records the caller's policy authority; this adapter cannot
        establish the semantic truth of that declaration or producer coverage.
        Source.sequence, textual similarity and proposal order are never used to
        manufacture the serial order.
        """
        _nonnegative(max_reads, "max_reads")
        _nonnegative(max_bytes, "max_bytes")
        tokens = _token_meter(max_tokens, token_counter)
        snapshot_digest = snapshot.snapshot_hash
        cost = {"read_events": 0, "evidence_bytes": 0, "read_bytes": 0,
                "read_tokens": 0, "native_compiles": 0}

        def refuse(status: str, detail: str = "") -> StateProjection:
            return StateProjection(
                snapshot, snapshot_digest, status,
                policy.policy_id if policy else None,
                policy.authority if policy else None,
                cost=MappingProxyType(dict(cost)), detail=detail,
            )

        if policy is None or policy.policy_id != MAX_SERIAL_POLICY:
            return refuse("unsupported_policy")
        if not isinstance(policy.authority, str) or not policy.authority.strip():
            return refuse("missing_policy_authority")
        sources = snapshot.source_map
        if not sources or set(snapshot.complete_source_keys) != set(sources):
            return refuse("incomplete_source_coverage")
        by_source: dict[tuple[str, int], list[Claim]] = {}
        for claim in snapshot.claims:
            by_source.setdefault(claim.ref.source_key, []).append(claim)
        if any(len(rows) > 1 for rows in by_source.values()):
            return refuse("multi_claim_source", "FC v1 requires one Claim per source")
        if set(by_source) != set(sources):
            return refuse("missing_source_claim")
        serials = dict(policy.serial_by_source)
        if set(serials) != set(sources):
            return refuse("incomplete_serial_coverage")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0
               for value in serials.values()):
            return refuse("invalid_serial")
        if len(set(serials.values())) != len(serials):
            return refuse("duplicate_serial")
        total_bytes = sum(len(source.raw_text.encode("utf-8")) for source in sources.values())
        total_tokens = sum(tokens(source.raw_text) for source in sources.values())
        if (len(sources) > max_reads or total_bytes > max_bytes
                or (max_tokens is not None and total_tokens > max_tokens)):
            return refuse("projection_read_budget")
        policy_hash = canonical_hash({
            "policy_id": policy.policy_id, "authority": policy.authority,
            "serials": [[*key, serials[key]] for key in sorted(serials)],
        })
        context_hash = canonical_hash({
            "snapshot_hash": snapshot_digest, "state_policy_receipt_hash": policy_hash,
        })
        records: list[dict[str, Any]] = []
        proposals: list[dict[str, Any]] = []
        record_to_claim: dict[str, str] = {}
        record_to_ref: dict[str, EvidenceRef] = {}
        for key in sorted(sources, key=lambda item: (serials[item], item)):
            source = sources[key]
            claim = by_source[key][0]
            full_ref = source.ref(0, len(source.raw_text))
            cost["read_events"] += 1
            try:
                text = source.read(full_ref)
            except (KeyError, ValueError) as error:
                return refuse("projection_evidence_invalid", str(error))
            cost["evidence_bytes"] += len(text.encode("utf-8"))
            cost["read_bytes"] += len(text.encode("utf-8"))
            cost["read_tokens"] += tokens(text)
            record_id = "fusion-record:" + canonical_hash(asdict(full_ref))
            record = {"record_id": record_id, "serial": serials[key],
                      "text": text, "text_sha256": full_ref.span_sha256}
            records.append(record)
            claim_payload: dict[str, Any] = {}
            for name in ("subject", "relation", "value"):
                span = getattr(claim, name)
                claim_payload[name] = {"surface": text[span.start:span.end],
                                       "start": span.start, "end": span.end}
                claim_payload[f"{name}_key"] = getattr(claim, f"{name}_key")
            proposal_id = "fusion-proposal:" + canonical_hash({
                "claim": asdict(claim), "context_hash": context_hash,
            })
            proposals.append({
                "proposal_id": proposal_id, "record_id": record_id,
                "serial": serials[key], "record_text_sha256": record["text_sha256"],
                "disposition": "claim", "claim": claim_payload,
            })
            record_to_claim[record_id] = claim.claim_id
            record_to_ref[record_id] = full_ref
        runtime = self.loader.fc("fc_generic_semantic_runtime")
        bundle = {
            "schema_id": runtime.SEMANTIC_PROPOSAL_BUNDLE_SCHEMA_ID,
            "producer_kind": "fusion_exact_source_projection",
            "query_blind": True, "context_sha256": context_hash,
            "record_envelope_sha256": canonical_hash(records),
            "state_policy": policy.policy_id, "record_proposals": proposals,
        }
        cost["native_compiles"] += 1
        try:
            store = runtime.compile_semantic_proposal_bundle(
                records, bundle, expected_context_sha256=context_hash)
        except ValueError as error:
            return refuse("native_compile_rejected", str(error))
        if store["coverage_receipt"]["complete_for_state_resolution"] is not True:
            return refuse("native_coverage_incomplete")
        state_roles = {record_to_claim[row["record_id"]]: row["state_role"]
                       for row in store["claims_by_id"].values()}
        projection_hash = canonical_hash({
            "snapshot_hash": snapshot_digest, "policy_hash": policy_hash,
            "store_sha256": store["store_sha256"],
            "record_bindings": [{"record_id": key, "claim_id": record_to_claim[key],
                                 "ref": asdict(record_to_ref[key])}
                                for key in sorted(record_to_ref)],
        })
        return StateProjection(
            snapshot, snapshot_digest, "compiled", policy.policy_id, policy.authority,
            policy_hash, context_hash, store, MappingProxyType(record_to_claim),
            MappingProxyType(record_to_ref), MappingProxyType(state_roles), projection_hash,
            MappingProxyType(dict(cost)),
            source_by_key=MappingProxyType(sources),
            claim_by_id=MappingProxyType(snapshot.claim_map),
        )

    def execute(self, projection: StateProjection, question: str,
                program: Mapping[str, Any], *, family_enabled: bool = True,
                requested_scope: str | None = None,
                lookup_budget: int = 64, max_candidates: int = 24,
                max_bytes: int = 12_000, max_reads: int = 64,
                max_tokens: int | None = None,
                token_counter: Callable[[str], int] | None = None) -> ToolResult:
        """Run the bounded native program and atomically read its whole proof.

        The caller must declare current/latest semantics. Historical, as-of or
        unspecified scopes are unsupported; this wrapper does not infer time
        intent from English keywords or certify the caller's semantic judgment.
        Native execution always derives Families, so Off returns before loading
        or executing it.  Ordinary observation retrieval remains available from
        the unchanged Snapshot through the caller's locate/read tools.
        """
        cost = {"native_executions": 0, "lookups_used": 0, "candidates_inspected": 0,
                "read_events": 0, "evidence_bytes": 0, "read_bytes": 0,
                "read_tokens": 0, "families_activated": 0}
        if not isinstance(family_enabled, bool):
            raise ValueError("Family enabled must be a boolean")
        if not family_enabled:
            return ToolResult(cost=cost, reason="family_disabled")
        if requested_scope not in ("current", "latest"):
            return ToolResult(unresolved=("unsupported_temporal_scope",), cost=cost,
                              reason="unsupported_temporal_scope")
        _nonnegative(max_bytes, "max_bytes")
        _nonnegative(max_reads, "max_reads")
        tokens = _token_meter(max_tokens, token_counter)
        if not projection.allowed:
            return ToolResult(unresolved=(projection.status,), cost=cost,
                              reason="state_projection_unavailable")
        if (projection.store["context_sha256"] != projection.context_hash
                or projection.policy_id != MAX_SERIAL_POLICY):
            return ToolResult(unresolved=("state_projection_binding_changed",), cost=cost,
                              reason="projection_mismatch")
        runtime = self.loader.fc("fc_generic_semantic_runtime")
        cost["native_executions"] = 1
        try:
            core, telemetry = runtime.execute_query_program(
                projection.store, question, program,
                lookup_budget=lookup_budget, max_candidates=max_candidates)
        except ValueError as error:
            return ToolResult(unresolved=(str(error),), cost=cost,
                              reason="native_program_rejected")
        cost["lookups_used"] = telemetry["lookups_used"]
        cost["candidates_inspected"] = telemetry["semantic_candidates_inspected"]
        closure = core["closure_receipt"]
        exact_ids = tuple(dict.fromkeys(closure["exact_evidence_claim_ids"]))
        families = tuple(core["families"])
        if any(not set(row["member_claim_ids"]).issubset(exact_ids) for row in families):
            return ToolResult(unresolved=("native_family_evidence_incomplete",), cost=cost,
                              reason="materialization_rejected")
        # Frozen contracts and maps retain the construction binding.  Validate
        # each materialized source locally without a query-time corpus rehash.
        claims = projection.claim_by_id
        sources = projection.source_by_key
        requested: dict[EvidenceRef, tuple[str, Mapping[str, Any]]] = {}
        try:
            for native_id in exact_ids:
                native = projection.store["claims_by_id"][native_id]
                record_id = native["record_id"]
                claim_id = projection.record_to_claim[record_id]
                claim = claims[claim_id]
                ref = projection.record_to_ref[record_id]
                source = sources[ref.source_key]
                witness = native["exact_witness"]
                if (claim.ref.source_key != ref.source_key
                        or ref != source.ref(0, len(source.raw_text))
                        or witness["exact_text_sha256"] != ref.span_sha256
                        or witness["exact_text"] != source.raw_text
                        or any(native[f"{name}_key"] != getattr(claim, f"{name}_key")
                               for name in ("subject", "relation", "value"))):
                    raise ValueError("native Claim no longer matches projected exact source")
                requested[ref] = (claim_id, native)
        except (KeyError, ValueError) as error:
            return ToolResult(unresolved=(str(error),), cost=cost,
                              reason="materialization_rejected")
        total_bytes = sum(len(sources[ref.source_key].raw_text.encode("utf-8"))
                          for ref in requested)
        total_tokens = sum(tokens(sources[ref.source_key].raw_text) for ref in requested)
        if (len(requested) > max_reads or total_bytes > max_bytes
                or (max_tokens is not None and total_tokens > max_tokens)):
            return ToolResult(unresolved=("state_family_read_budget",), cost=cost,
                              reason="materialization_budget")
        evidence: list[ReadEvidence] = []
        for ref, (claim_id, native) in requested.items():
            cost["read_events"] += 1
            try:
                text = sources[ref.source_key].read(ref)
                if text != native["exact_witness"]["exact_text"]:
                    raise ValueError("materialized source differs from native witness")
            except (KeyError, ValueError) as error:
                # Nothing from this execution is emitted before the whole proof
                # is read, even if a later source fails validation.
                return ToolResult(unresolved=(str(error),), cost=cost,
                                  reason="materialization_rejected")
            cost["evidence_bytes"] += len(text.encode("utf-8"))
            cost["read_bytes"] += len(text.encode("utf-8"))
            cost["read_tokens"] += tokens(text)
            evidence.append(ReadEvidence(ref, text, (claim_id,), claims[claim_id].owner_id))
        cost["families_activated"] = len(families)
        complete = closure["complete"] is True
        return ToolResult(
            tuple(evidence), tuple(row["family_id"] for row in families),
            () if complete else (str(telemetry.get("failure_reason") or "state_route_open"),),
            cost, "complete" if complete else "state_route_open",
            self._state_proof(projection, question, program, requested_scope, core, telemetry),
        )
