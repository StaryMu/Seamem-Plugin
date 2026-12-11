"""Producer-neutral semantic compiler/runtime for FC-style state questions.

This module is deliberately independent of the FC teacher and benchmark
metadata.  A query-blind producer submits one strictly allow-listed proposal
disposition for each record it inspected.  Only exact-record-bound, complete
subject/relation/value triples become Claims.  The ingest receipt preserves a
disposition for *every* record in the envelope; state resolution is permitted
only when that coverage is complete.

At query time a strictly allow-listed QueryProgram is executed through a
persistent ``(subject_key, relation_key)`` index.  Each later hop is addressed
with the preceding Claim's ``value_key``.  No record id, Claim id, task label,
gold answer, teacher surface, or batch position is accepted by the program.
The runtime emits the existing producer-neutral semantic-core schema and calls
its existing verifier, then applies stronger executable checks for revision
ordering, directed joins, obligations, atomic Families, coverage, and budget.

Canonical entity/relation/value keys and the mapping from exact question cue
spans to relation keys remain query-blind producer assertions.  This
deterministic layer proves their exact-span provenance, normalized shape, and
execution consistency; it cannot prove that the producer understood their
meaning.  Producer accuracy therefore remains a later empirical gate.

There are no provider, Reader, Judge, dataset, or network entry points here.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping as RuntimeMapping
from copy import deepcopy
import json
import re
from types import MappingProxyType
from typing import Any, Mapping, Sequence

try:  # Package import.
    from .fc_generic_shadow import (
        GENERIC_SEMANTIC_CORE_SCHEMA_ID,
        GENERIC_SHADOW_ORDERING_POLICY,
        canonical_sha256,
        text_sha256,
        verify_semantic_core,
    )
except ImportError:  # Direct import from this directory.
    from fc_generic_shadow import (
        GENERIC_SEMANTIC_CORE_SCHEMA_ID,
        GENERIC_SHADOW_ORDERING_POLICY,
        canonical_sha256,
        text_sha256,
        verify_semantic_core,
    )


SEMANTIC_PROPOSAL_BUNDLE_SCHEMA_ID = (
    "seamem_semantic_proposal_bundle_v2"
)
SEMANTIC_RUNTIME_STORE_SCHEMA_ID = (
    "seamem_generic_semantic_store_v2"
)
SEMANTIC_COVERAGE_RECEIPT_SCHEMA_ID = (
    "seamem_semantic_coverage_receipt_v2"
)
SEMANTIC_QUERY_PROGRAM_SCHEMA_ID = (
    "seamem_semantic_query_program_v2"
)
SEMANTIC_RUNTIME_TELEMETRY_SCHEMA_ID = (
    "seamem_semantic_runtime_telemetry_v2"
)
SEMANTIC_RUNTIME_VERIFICATION_SCHEMA_ID = (
    "seamem_semantic_runtime_verification_v2"
)
SEMANTIC_RUNTIME_EXECUTION_SEAL_SCHEMA_ID = (
    "seamem_semantic_runtime_execution_seal_v2"
)
SEMANTIC_RUNTIME_SEAL_VERIFICATION_SCHEMA_ID = (
    "seamem_semantic_runtime_seal_verification_v2"
)
SEMANTIC_RUNTIME_ANSWER_SCHEMA_ID = (
    "seamem_semantic_runtime_answer_v1"
)
SEMANTIC_RUNTIME_PRODUCER_KIND = "query_blind_producer_neutral_semantic_runtime"
MAX_NUMERIC_RECORD_SERIAL_POLICY = GENERIC_SHADOW_ORDERING_POLICY
MAX_RUNTIME_LOOKUP_BUDGET = 4096
MAX_RUNTIME_CANDIDATE_BUDGET = 4096
_STORE_FACTORY_TOKEN = object()


class GenericSemanticRuntimeBoundaryError(ValueError):
    """Raised when an ingest, query, provenance, or execution boundary fails."""


class CompiledSemanticStore(RuntimeMapping[str, Any]):
    """Process-local marker for an already validated and sealed semantic store."""

    __slots__ = ("__data", "__trusted_store_sha256", "__locked")

    def __init__(
        self,
        data: Mapping[str, Any],
        trusted_store_sha256: str,
        *,
        _factory_token: object | None = None,
    ) -> None:
        if _factory_token is not _STORE_FACTORY_TOKEN:
            raise GenericSemanticRuntimeBoundaryError(
                "semantic stores can only be created by the verified compiler"
            )
        object.__setattr__(self, "_CompiledSemanticStore__locked", False)
        object.__setattr__(
            self, "_CompiledSemanticStore__data", _freeze(deepcopy(dict(data)))
        )
        object.__setattr__(
            self,
            "_CompiledSemanticStore__trusted_store_sha256",
            trusted_store_sha256,
        )
        object.__setattr__(self, "_CompiledSemanticStore__locked", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_CompiledSemanticStore__locked", False):
            raise AttributeError("compiled semantic stores are immutable")
        object.__setattr__(self, name, value)

    @property
    def _data(self) -> Mapping[str, Any]:
        return self.__data

    @property
    def trusted_store_sha256(self) -> str:
        return self.__trusted_store_sha256

    def __getitem__(self, key: str) -> Any:
        return _thaw(self.__data[key])

    def __iter__(self) -> Iterator[str]:
        return iter(self.__data)

    def __len__(self) -> int:
        return len(self.__data)


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(child) for key, child in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(child) for child in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return [_thaw(child) for child in value]
    return value


_RECORD_FIELDS = {"record_id", "serial", "text", "text_sha256"}
_BUNDLE_FIELDS = {
    "schema_id",
    "producer_kind",
    "query_blind",
    "context_sha256",
    "record_envelope_sha256",
    "state_policy",
    "record_proposals",
}
_PROPOSAL_FIELDS = {
    "proposal_id",
    "record_id",
    "serial",
    "record_text_sha256",
    "disposition",
    "claim",
}
_PROPOSAL_CLAIM_FIELDS = {
    "subject",
    "subject_key",
    "relation",
    "relation_key",
    "value",
    "value_key",
}
_SPAN_FIELDS = {"surface", "start", "end"}
_PROGRAM_FIELDS = {
    "schema_id",
    "question_sha256",
    "state_policy",
    "anchors",
    "steps",
    "answer_cardinality",
}
_ANCHOR_FIELDS = {"surface", "start", "end", "entity_key"}
_STEP_FIELDS = {
    "step_index",
    "direction",
    "required_relation_keys",
    "acceptable_relation_keys",
    "cue_spans",
    "cardinality",
}
_CUE_FIELDS = {"surface", "start", "end"}
_TELEMETRY_FIELDS = {
    "schema_id",
    "query_program_sha256",
    "coverage_receipt_sha256",
    "state_policy",
    "lookup_budget",
    "max_candidates",
    "lookups_used",
    "subject_relation_lookup_count",
    "budget_exhausted",
    "candidate_budget_exhausted",
    "seed_lookup_count",
    "bridge_lookup_count",
    "revision_proof_lookup_count",
    "semantic_candidates_inspected",
    "semantic_candidates_admitted",
    "exact_records_read",
    "full_index_scan_per_query",
    "expansion_rounds",
    "failure_reason",
}
_ROUND_FIELDS = {
    "step_index",
    "frontier_keys",
    "relation_keys",
    "subject_relation_lookup_count",
    "matched_claim_ids",
    "selected_claim_id",
    "status",
}
_EXECUTION_SEAL_FIELDS = {
    "schema_id",
    "store_sha256",
    "proposal_bundle_sha256",
    "record_envelope_sha256",
    "component_spans_sha256",
    "coverage_receipt_sha256",
    "query_program_sha256",
    "core_sha256",
    "telemetry_sha256",
    "runtime_verification_sha256",
    "query_program",
    "core",
    "telemetry",
    "seal_sha256",
}
_FORBIDDEN_QUERY_KEYS = {
    "answer",
    "batch_position",
    "claim_id",
    "endpoint",
    "gold",
    "gold_answer",
    "mode",
    "opaque_batch_position",
    "qa_pair_id",
    "query_id",
    "record_id",
    "scale",
    "source",
    "task",
    "task_label",
    "teacher",
    "teacher_ir",
}


def _deep_plain(value: Any, field: str) -> Any:
    try:
        return json.loads(
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        )
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise GenericSemanticRuntimeBoundaryError(
            f"{field} must be isolated canonical JSON"
        ) from error


def _object(value: Any, field: str, fields: set[str]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise GenericSemanticRuntimeBoundaryError(f"{field} must be an object")
    row = dict(value)
    if set(row) != fields:
        raise GenericSemanticRuntimeBoundaryError(
            f"{field} fields mismatch; "
            f"missing={sorted(fields - set(row))}, "
            f"unknown={sorted(set(row) - fields)}"
        )
    return row


def _list(value: Any, field: str) -> list[Any]:
    if not isinstance(value, list):
        raise GenericSemanticRuntimeBoundaryError(f"{field} must be a list")
    return value


def _string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise GenericSemanticRuntimeBoundaryError(
            f"{field} must be a non-empty string"
        )
    return value


def _integer(value: Any, field: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise GenericSemanticRuntimeBoundaryError(
            f"{field} must be an integer >= {minimum}"
        )
    return value


def _sha256(value: Any, field: str) -> str:
    if not (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    ):
        raise GenericSemanticRuntimeBoundaryError(
            f"{field} must be a lowercase sha256"
        )
    return value


def _string_list(value: Any, field: str, *, nonempty: bool = False) -> list[str]:
    rows = _list(value, field)
    if nonempty and not rows:
        raise GenericSemanticRuntimeBoundaryError(f"{field} cannot be empty")
    if any(not isinstance(item, str) or not item for item in rows):
        raise GenericSemanticRuntimeBoundaryError(
            f"{field} must contain non-empty strings"
        )
    if len(rows) != len(set(rows)):
        raise GenericSemanticRuntimeBoundaryError(f"{field} must be unique")
    return [str(item) for item in rows]


def _normal_key(value: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", value.casefold(), flags=re.UNICODE))


def _index_key(subject_key: str, relation_key: str) -> str:
    return f"{subject_key}\0{relation_key}"


def _derived_id(kind: str, payload: Mapping[str, Any]) -> str:
    return f"generic-{kind}:" + canonical_sha256(payload)[:24]


def _validate_records(
    records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise GenericSemanticRuntimeBoundaryError("records must be a sequence")
    clean: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    serials: set[int] = set()
    for index, raw_record in enumerate(records):
        record = _object(raw_record, f"records[{index}]", _RECORD_FIELDS)
        record_id = _string(record["record_id"], f"records[{index}].record_id")
        serial = _integer(record["serial"], f"records[{index}].serial")
        text = _string(record["text"], f"records[{index}].text")
        digest = _sha256(record["text_sha256"], f"records[{index}].text_sha256")
        if text_sha256(text) != digest:
            raise GenericSemanticRuntimeBoundaryError(
                f"record text digest mismatch: {record_id}"
            )
        if record_id in by_id or serial in serials:
            raise GenericSemanticRuntimeBoundaryError(
                "record ids and serials must both be unique"
            )
        normalized = {
            "record_id": record_id,
            "serial": serial,
            "text": text,
            "text_sha256": digest,
        }
        clean.append(normalized)
        by_id[record_id] = normalized
        serials.add(serial)
    if not clean:
        raise GenericSemanticRuntimeBoundaryError("record envelope cannot be empty")
    clean.sort(key=lambda row: (row["serial"], row["record_id"]))
    return clean, by_id


def _validate_span(raw: Any, text: str, field: str) -> dict[str, Any]:
    span = _object(raw, field, _SPAN_FIELDS)
    surface = _string(span["surface"], f"{field}.surface")
    start = _integer(span["start"], f"{field}.start")
    end = _integer(span["end"], f"{field}.end", minimum=1)
    if start >= end or end > len(text) or text[start:end] != surface:
        raise GenericSemanticRuntimeBoundaryError(
            f"{field} is not exactly bound to the record text"
        )
    if not _normal_key(surface):
        raise GenericSemanticRuntimeBoundaryError(f"{field} has no normalized key")
    return {"surface": surface, "start": start, "end": end}


def _claim_from_proposal(
    proposal: Mapping[str, Any], record: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_claim = _object(
        proposal["claim"], "record_proposal.claim", _PROPOSAL_CLAIM_FIELDS
    )
    spans = {
        name: _validate_span(raw_claim[name], str(record["text"]), f"claim.{name}")
        for name in ("subject", "relation", "value")
    }
    asserted_keys = {
        name: _string(raw_claim[f"{name}_key"], f"claim.{name}_key")
        for name in ("subject", "relation", "value")
    }
    if any(_normal_key(value) != value for value in asserted_keys.values()):
        raise GenericSemanticRuntimeBoundaryError(
            "producer-asserted canonical Claim keys must already be normalized"
        )
    intervals = sorted((row["start"], row["end"], name) for name, row in spans.items())
    if any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
        raise GenericSemanticRuntimeBoundaryError(
            "subject, relation, and value spans must not overlap"
        )
    claim: dict[str, Any] = {
        "claim_id": "pending",
        "record_id": record["record_id"],
        "serial": record["serial"],
        "subject": spans["subject"]["surface"],
        "subject_key": asserted_keys["subject"],
        "relation": spans["relation"]["surface"],
        "relation_key": asserted_keys["relation"],
        "value": spans["value"]["surface"],
        "value_key": asserted_keys["value"],
        "state_role": "unknown",
        "exact_witness": {
            "record_id": record["record_id"],
            "serial": record["serial"],
            "exact_text": record["text"],
            "exact_text_sha256": record["text_sha256"],
            "source_observation_id": proposal["proposal_id"],
            "source_alias": record["record_id"],
            "alias_start": 0,
            "alias_end": len(str(record["text"])),
            "character_offsets_asserted": True,
        },
    }
    claim["claim_id"] = _derived_id(
        "claim",
        {
            "proposal_id": proposal["proposal_id"],
            "record_id": record["record_id"],
            "serial": record["serial"],
            "subject_key": claim["subject_key"],
            "relation_key": claim["relation_key"],
            "value_key": claim["value_key"],
            "exact_text_sha256": record["text_sha256"],
        },
    )
    component_spans = {
        "record_id": record["record_id"],
        "record_text_sha256": record["text_sha256"],
        "subject": spans["subject"],
        "relation": spans["relation"],
        "value": spans["value"],
        "producer_asserted_canonical_keys": asserted_keys,
    }
    component_spans["component_spans_sha256"] = canonical_sha256(component_spans)
    return claim, component_spans


def compile_semantic_proposal_bundle(
    records: Sequence[Mapping[str, Any]],
    proposal_bundle: Mapping[str, Any],
    *,
    expected_context_sha256: str,
) -> CompiledSemanticStore:
    """Compile a query-blind proposal bundle into a sealed addressed store."""

    clean_records, record_by_id = _validate_records(records)
    bundle = _object(
        _deep_plain(proposal_bundle, "proposal_bundle"),
        "proposal_bundle",
        _BUNDLE_FIELDS,
    )
    if bundle["schema_id"] != SEMANTIC_PROPOSAL_BUNDLE_SCHEMA_ID:
        raise GenericSemanticRuntimeBoundaryError("unexpected proposal bundle schema")
    _string(bundle["producer_kind"], "proposal_bundle.producer_kind")
    if bundle["query_blind"] is not True:
        raise GenericSemanticRuntimeBoundaryError("proposal bundle must be query blind")
    context_sha256 = _sha256(bundle["context_sha256"], "bundle.context_sha256")
    expected_context_sha256 = _sha256(
        expected_context_sha256, "expected_context_sha256"
    )
    if context_sha256 != expected_context_sha256:
        raise GenericSemanticRuntimeBoundaryError(
            "proposal bundle context identity mismatch"
        )
    envelope_sha256 = _sha256(
        bundle["record_envelope_sha256"], "bundle.record_envelope_sha256"
    )
    if envelope_sha256 != canonical_sha256(clean_records):
        raise GenericSemanticRuntimeBoundaryError(
            "proposal bundle record envelope digest mismatch"
        )
    if bundle["state_policy"] != MAX_NUMERIC_RECORD_SERIAL_POLICY:
        raise GenericSemanticRuntimeBoundaryError("unsupported explicit state policy")

    proposals_by_record: dict[str, dict[str, Any]] = {}
    proposal_ids: set[str] = set()
    for index, raw_proposal in enumerate(
        _list(bundle["record_proposals"], "bundle.record_proposals")
    ):
        field = f"bundle.record_proposals[{index}]"
        proposal = _object(raw_proposal, field, _PROPOSAL_FIELDS)
        proposal_id = _string(proposal["proposal_id"], f"{field}.proposal_id")
        record_id = _string(proposal["record_id"], f"{field}.record_id")
        serial = _integer(proposal["serial"], f"{field}.serial")
        digest = _sha256(
            proposal["record_text_sha256"], f"{field}.record_text_sha256"
        )
        if proposal_id in proposal_ids or record_id in proposals_by_record:
            raise GenericSemanticRuntimeBoundaryError(
                "proposal ids and proposed record ids must be unique"
            )
        if record_id not in record_by_id:
            raise GenericSemanticRuntimeBoundaryError(
                f"proposal references an unknown record: {record_id}"
            )
        record = record_by_id[record_id]
        if serial != record["serial"] or digest != record["text_sha256"]:
            raise GenericSemanticRuntimeBoundaryError(
                f"proposal record binding mismatch: {record_id}"
            )
        disposition = proposal["disposition"]
        if disposition not in {"claim", "producer_asserted_nonclaim", "unknown"}:
            raise GenericSemanticRuntimeBoundaryError(
                f"unsupported proposal disposition: {disposition!r}"
            )
        if disposition == "claim" and not isinstance(proposal["claim"], Mapping):
            raise GenericSemanticRuntimeBoundaryError(
                "claim disposition requires a complete claim object"
            )
        if disposition != "claim" and proposal["claim"] is not None:
            raise GenericSemanticRuntimeBoundaryError(
                "nonclaim and unknown dispositions require claim=null"
            )
        proposals_by_record[record_id] = proposal
        proposal_ids.add(proposal_id)

    claims_by_id: dict[str, dict[str, Any]] = {}
    component_spans_by_claim_id: dict[str, dict[str, Any]] = {}
    dispositions: list[dict[str, Any]] = []
    for record in clean_records:
        record_id = str(record["record_id"])
        proposal = proposals_by_record.get(record_id)
        claim_id: str | None = None
        if proposal is None:
            disposition = "missing"
        else:
            disposition = str(proposal["disposition"])
            if disposition == "claim":
                claim, component_spans = _claim_from_proposal(proposal, record)
                claim_id = str(claim["claim_id"])
                if claim_id in claims_by_id:
                    raise GenericSemanticRuntimeBoundaryError(
                        "derived claim ids must be unique"
                    )
                claims_by_id[claim_id] = claim
                component_spans_by_claim_id[claim_id] = component_spans
                disposition = "admitted_exact_bound_full_claim"
        dispositions.append(
            {
                "record_id": record_id,
                "serial": record["serial"],
                "disposition": disposition,
                "claim_id": claim_id,
                "exact_bound_full_claim": claim_id is not None,
            }
        )

    coverage_complete = bool(dispositions) and all(
        row["exact_bound_full_claim"] is True for row in dispositions
    )
    groups: dict[str, list[str]] = {}
    for claim_id, claim in claims_by_id.items():
        groups.setdefault(
            _index_key(str(claim["subject_key"]), str(claim["relation_key"])), []
        ).append(claim_id)
    for claim_ids in groups.values():
        claim_ids.sort(
            key=lambda item: (
                int(claims_by_id[item]["serial"]),
                str(claims_by_id[item]["record_id"]),
            )
        )
        if coverage_complete:
            latest_serial = max(int(claims_by_id[item]["serial"]) for item in claim_ids)
            for claim_id in claim_ids:
                claims_by_id[claim_id]["state_role"] = (
                    "current"
                    if int(claims_by_id[claim_id]["serial"]) == latest_serial
                    else "stale"
                )

    resolution_index: dict[str, dict[str, Any]] = {}
    for group_key, claim_ids in sorted(groups.items()):
        chain_commitment = [
            {
                "claim_id": claim_id,
                "serial": claims_by_id[claim_id]["serial"],
                "value_key": claims_by_id[claim_id]["value_key"],
            }
            for claim_id in claim_ids
        ]
        current_claim_ids: list[str] = []
        compact_proof_claim_ids: list[str] = []
        if coverage_complete:
            current_id = claim_ids[-1]
            current_claim_ids = [current_id]
            current_value_key = claims_by_id[current_id]["value_key"]
            predecessor_id = next(
                (
                    claim_id
                    for claim_id in reversed(claim_ids[:-1])
                    if claims_by_id[claim_id]["value_key"] != current_value_key
                ),
                None,
            )
            compact_proof_claim_ids = (
                [predecessor_id, current_id]
                if predecessor_id is not None
                else [current_id]
            )
        resolution_index[group_key] = {
            "current_claim_ids": current_claim_ids,
            "compact_proof_claim_ids": compact_proof_claim_ids,
            "chain_count": len(claim_ids),
            "chain_sha256": canonical_sha256(chain_commitment),
            "state_resolved": coverage_complete,
        }

    coverage_receipt: dict[str, Any] = {
        "schema_id": SEMANTIC_COVERAGE_RECEIPT_SCHEMA_ID,
        "state_policy": MAX_NUMERIC_RECORD_SERIAL_POLICY,
        "record_envelope_sha256": envelope_sha256,
        "record_envelope_count": len(clean_records),
        "proposal_count": len(proposals_by_record),
        "admitted_full_claim_count": len(claims_by_id),
        "dispositions": dispositions,
        "complete_for_state_resolution": coverage_complete,
        "receipt_sha256": "pending",
    }
    coverage_receipt["receipt_sha256"] = canonical_sha256(
        {
            key: value
            for key, value in coverage_receipt.items()
            if key != "receipt_sha256"
        }
    )
    store: dict[str, Any] = {
        "schema_id": SEMANTIC_RUNTIME_STORE_SCHEMA_ID,
        "producer_kind": str(bundle["producer_kind"]),
        "context_sha256": context_sha256,
        "record_envelope_sha256": envelope_sha256,
        "state_policy": MAX_NUMERIC_RECORD_SERIAL_POLICY,
        "claims_by_id": {
            claim_id: claims_by_id[claim_id] for claim_id in sorted(claims_by_id)
        },
        "component_spans_by_claim_id": {
            claim_id: component_spans_by_claim_id[claim_id]
            for claim_id in sorted(component_spans_by_claim_id)
        },
        "component_spans_sha256": canonical_sha256(
            {
                claim_id: component_spans_by_claim_id[claim_id]
                for claim_id in sorted(component_spans_by_claim_id)
            }
        ),
        "subject_relation_index": resolution_index,
        "coverage_receipt": coverage_receipt,
        "proposal_bundle_sha256": canonical_sha256(bundle),
        "store_sha256": "pending",
    }
    store["store_sha256"] = canonical_sha256(
        {key: value for key, value in store.items() if key != "store_sha256"}
    )
    return CompiledSemanticStore(
        store,
        str(store["store_sha256"]),
        _factory_token=_STORE_FACTORY_TOKEN,
    )


def _validate_store(store: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(store, CompiledSemanticStore):
        raise GenericSemanticRuntimeBoundaryError(
            "query requires a store compiled in this worker process"
        )
    row = store._data
    if row.get("schema_id") != SEMANTIC_RUNTIME_STORE_SCHEMA_ID:
        raise GenericSemanticRuntimeBoundaryError("unexpected semantic store schema")
    digest = _sha256(row.get("store_sha256"), "store.store_sha256")
    # The compiler computed the full seal once.  Query execution checks the
    # process-local trust marker instead of reserializing every stored Claim;
    # that would turn a targeted lookup into a hidden full-index scan.
    if store.trusted_store_sha256 != digest:
        raise GenericSemanticRuntimeBoundaryError("semantic store seal mismatch")
    receipt = row.get("coverage_receipt")
    if not isinstance(receipt, Mapping):
        raise GenericSemanticRuntimeBoundaryError("coverage receipt is missing")
    _sha256(receipt.get("receipt_sha256"), "coverage.receipt_sha256")
    return row


def _reject_query_metadata(value: Any, path: str = "query_program") -> None:
    if isinstance(value, Mapping):
        for raw_key, child in value.items():
            key = str(raw_key)
            if key.casefold() in _FORBIDDEN_QUERY_KEYS:
                raise GenericSemanticRuntimeBoundaryError(
                    f"forbidden query metadata field at {path}.{key}"
                )
            _reject_query_metadata(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_query_metadata(child, f"{path}[{index}]")


def _validate_query_program(
    question_text: str,
    query_program: Mapping[str, Any],
    state_policy: str,
) -> dict[str, Any]:
    question_text = _string(question_text, "question_text")
    plain = _deep_plain(query_program, "query_program")
    _reject_query_metadata(plain)
    program = _object(plain, "query_program", _PROGRAM_FIELDS)
    if program["schema_id"] != SEMANTIC_QUERY_PROGRAM_SCHEMA_ID:
        raise GenericSemanticRuntimeBoundaryError("unexpected query program schema")
    question_digest = _sha256(program["question_sha256"], "program.question_sha256")
    if question_digest != text_sha256(question_text):
        raise GenericSemanticRuntimeBoundaryError("query program question hash mismatch")
    if program["state_policy"] != state_policy:
        raise GenericSemanticRuntimeBoundaryError("query state policy mismatch")
    if program["answer_cardinality"] != "one":
        raise GenericSemanticRuntimeBoundaryError(
            "only answer_cardinality=one is supported"
        )

    anchors: list[dict[str, Any]] = []
    entity_keys: set[str] = set()
    for index, raw_anchor in enumerate(_list(program["anchors"], "program.anchors")):
        field = f"program.anchors[{index}]"
        anchor = _object(raw_anchor, field, _ANCHOR_FIELDS)
        surface = _string(anchor["surface"], f"{field}.surface")
        start = _integer(anchor["start"], f"{field}.start")
        end = _integer(anchor["end"], f"{field}.end", minimum=1)
        entity_key = _string(anchor["entity_key"], f"{field}.entity_key")
        if (
            start >= end
            or end > len(question_text)
            or question_text[start:end] != surface
            or _normal_key(entity_key) != entity_key
        ):
            raise GenericSemanticRuntimeBoundaryError(
                f"{field} is not exactly bound to the question"
            )
        if entity_key in entity_keys:
            raise GenericSemanticRuntimeBoundaryError("anchor entity keys must be unique")
        anchors.append(
            {"surface": surface, "start": start, "end": end, "entity_key": entity_key}
        )
        entity_keys.add(entity_key)
    if not anchors:
        raise GenericSemanticRuntimeBoundaryError("query program requires an anchor")

    steps: list[dict[str, Any]] = []
    for index, raw_step in enumerate(_list(program["steps"], "program.steps")):
        field = f"program.steps[{index}]"
        step = _object(raw_step, field, _STEP_FIELDS)
        if _integer(step["step_index"], f"{field}.step_index") != index:
            raise GenericSemanticRuntimeBoundaryError(
                "query step indices must be contiguous from zero"
            )
        if step["direction"] != "subject_to_value":
            raise GenericSemanticRuntimeBoundaryError("unsupported query direction")
        if step["cardinality"] != "one":
            raise GenericSemanticRuntimeBoundaryError(
                "only per-step cardinality=one is supported"
            )
        required = _string_list(
            step["required_relation_keys"],
            f"{field}.required_relation_keys",
            nonempty=True,
        )
        if len(required) != 1:
            raise GenericSemanticRuntimeBoundaryError(
                "the first runtime version requires exactly one required relation key"
            )
        acceptable = _string_list(
            step["acceptable_relation_keys"],
            f"{field}.acceptable_relation_keys",
        )
        if set(required) & set(acceptable):
            raise GenericSemanticRuntimeBoundaryError(
                "required and acceptable relation keys must be disjoint"
            )
        if any(_normal_key(key) != key for key in [*required, *acceptable]):
            raise GenericSemanticRuntimeBoundaryError(
                "query relation keys must already be normalized"
            )
        cue_spans: list[dict[str, Any]] = []
        for cue_index, raw_cue in enumerate(
            _list(step["cue_spans"], f"{field}.cue_spans")
        ):
            cue_field = f"{field}.cue_spans[{cue_index}]"
            cue = _object(raw_cue, cue_field, _CUE_FIELDS)
            surface = _string(cue["surface"], f"{cue_field}.surface")
            start = _integer(cue["start"], f"{cue_field}.start")
            end = _integer(cue["end"], f"{cue_field}.end", minimum=1)
            if (
                start >= end
                or end > len(question_text)
                or question_text[start:end] != surface
            ):
                raise GenericSemanticRuntimeBoundaryError(
                    f"{cue_field} is not exactly bound to the question"
                )
            cue_spans.append({"surface": surface, "start": start, "end": end})
        if not cue_spans:
            raise GenericSemanticRuntimeBoundaryError(
                "every query step requires at least one exact-bound cue span"
            )
        steps.append(
            {
                "step_index": index,
                "direction": "subject_to_value",
                "required_relation_keys": required,
                "acceptable_relation_keys": acceptable,
                "cue_spans": cue_spans,
                "cardinality": "one",
            }
        )
    if not steps:
        raise GenericSemanticRuntimeBoundaryError("query program requires at least one step")
    return {
        "schema_id": SEMANTIC_QUERY_PROGRAM_SCHEMA_ID,
        "question_sha256": question_digest,
        "state_policy": state_policy,
        "anchors": anchors,
        "steps": steps,
        "answer_cardinality": "one",
    }


def _revision_for_group(
    claim_ids: list[str], claims_by_id: Mapping[str, Mapping[str, Any]], state_policy: str
) -> dict[str, Any]:
    ordered = sorted(
        claim_ids,
        key=lambda item: (
            int(claims_by_id[item]["serial"]),
            str(claims_by_id[item]["record_id"]),
        ),
    )
    latest_serial = max(int(claims_by_id[item]["serial"]) for item in ordered)
    current = [
        item for item in ordered if int(claims_by_id[item]["serial"]) == latest_serial
    ]
    stale = [item for item in ordered if item not in current]
    revision: dict[str, Any] = {
        "revision_id": "pending",
        "ordering_policy": state_policy,
        "member_claim_ids": ordered,
        "current_claim_ids": current,
        "stale_claim_ids": stale,
        "proof_witness_claim_ids": ordered,
        "proof_complete": True,
    }
    revision["revision_id"] = _derived_id(
        "revision",
        {key: value for key, value in revision.items() if key != "revision_id"},
    )
    return revision


def _family(
    *, kind: str, source_object_id: str, member_claim_ids: list[str]
) -> dict[str, Any]:
    family: dict[str, Any] = {
        "family_id": "pending",
        "kind": kind,
        "source_object_id": source_object_id,
        "member_claim_ids": list(member_claim_ids),
        "atomicity": "all_members_or_none",
        "materialization_complete": True,
    }
    family["family_id"] = _derived_id(
        "family", {key: value for key, value in family.items() if key != "family_id"}
    )
    return family


def _obligation(step: Mapping[str, Any], supporting: list[str], addressed: bool) -> dict[str, Any]:
    obligation: dict[str, Any] = {
        "obligation_id": "pending",
        "kind": "required_route_relation",
        "required_keys": list(step["required_relation_keys"]),
        "acceptable_keys": list(step["acceptable_relation_keys"]),
        "supporting_claim_ids": supporting,
        "status": "addressed" if addressed else "open",
    }
    obligation["obligation_id"] = _derived_id(
        "obligation",
        {
            "step_index": step["step_index"],
            **{
                key: value
                for key, value in obligation.items()
                if key != "obligation_id"
            },
        },
    )
    return obligation


def _execute_unverified(
    store_row: Mapping[str, Any],
    program: Mapping[str, Any],
    lookup_budget: int,
    max_candidates: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    claims_by_id = store_row["claims_by_id"]
    index = store_row["subject_relation_index"]
    coverage = store_row["coverage_receipt"]
    coverage_complete = coverage["complete_for_state_resolution"] is True
    state_policy = str(store_row["state_policy"])

    candidate_ids: list[str] = []
    route_ids: list[str] = []
    revisions: list[dict[str, Any]] = []
    joins: list[dict[str, Any]] = []
    families: list[dict[str, Any]] = []
    obligations: list[dict[str, Any]] = []
    rounds: list[dict[str, Any]] = []
    emitted_revision_groups: set[str] = set()
    lookups_used = 0
    budget_exhausted = False
    candidate_budget_exhausted = False
    failure_reason: str | None = None
    frontier = [str(row["entity_key"]) for row in program["anchors"]]

    for step_index, step in enumerate(program["steps"]):
        relation_keys = [
            *step["required_relation_keys"],
            *step["acceptable_relation_keys"],
        ]
        matched_ids: list[str] = []
        current_matches: list[str] = []
        round_lookups = 0
        step_exhausted = False
        for subject_key in frontier:
            for relation_key in relation_keys:
                if lookups_used >= lookup_budget:
                    budget_exhausted = True
                    step_exhausted = True
                    failure_reason = "lookup_budget_exhausted"
                    break
                lookups_used += 1
                round_lookups += 1
                resolution = index.get(_index_key(subject_key, relation_key))
                if resolution is None:
                    continue
                if not isinstance(resolution, Mapping):
                    raise GenericSemanticRuntimeBoundaryError(
                        "subject-relation resolution entry is malformed"
                    )
                group_ids = resolution.get("compact_proof_claim_ids", ())
                current_ids = resolution.get("current_claim_ids", ())
                if not isinstance(group_ids, (list, tuple)) or not isinstance(
                    current_ids, (list, tuple)
                ):
                    raise GenericSemanticRuntimeBoundaryError(
                        "subject-relation resolution entry is malformed"
                    )
                new_ids = [
                    str(claim_id)
                    for claim_id in group_ids
                    if str(claim_id) not in candidate_ids
                ]
                if len(candidate_ids) + len(new_ids) > max_candidates:
                    candidate_budget_exhausted = True
                    step_exhausted = True
                    failure_reason = "candidate_budget_exhausted"
                    break
                for claim_id in group_ids:
                    if claim_id not in claims_by_id:
                        raise GenericSemanticRuntimeBoundaryError(
                            "subject-relation posting references an unknown claim"
                        )
                    if claim_id not in candidate_ids:
                        candidate_ids.append(claim_id)
                    if claim_id not in matched_ids:
                        matched_ids.append(claim_id)
                current_matches.extend(str(claim_id) for claim_id in current_ids)
            if step_exhausted:
                break

        selected_id: str | None = None
        current_matches = list(dict.fromkeys(current_matches))
        if not step_exhausted and not coverage_complete:
            failure_reason = "record_coverage_incomplete"
        elif not step_exhausted and len(current_matches) == 1:
            selected_id = current_matches[0]
        elif not step_exhausted and not current_matches:
            failure_reason = "addressed_claim_missing"
        elif not step_exhausted:
            failure_reason = "addressed_claim_ambiguous"

        addressed = selected_id is not None
        obligations.append(
            _obligation(step, [selected_id] if selected_id else [], addressed)
        )
        rounds.append(
            {
                "step_index": step_index,
                "frontier_keys": list(frontier),
                "relation_keys": list(relation_keys),
                "subject_relation_lookup_count": round_lookups,
                "matched_claim_ids": matched_ids,
                "selected_claim_id": selected_id,
                "status": "addressed" if addressed else "open",
            }
        )
        if selected_id is None:
            break

        selected = claims_by_id[selected_id]
        group_key = _index_key(
            str(selected["subject_key"]), str(selected["relation_key"])
        )
        group_ids = list(index[group_key]["compact_proof_claim_ids"])
        if group_key not in emitted_revision_groups:
            revision = _revision_for_group(group_ids, claims_by_id, state_policy)
            revisions.append(revision)
            families.append(
                _family(
                    kind="revision",
                    source_object_id=str(revision["revision_id"]),
                    member_claim_ids=list(revision["member_claim_ids"]),
                )
            )
            emitted_revision_groups.add(group_key)

        if route_ids:
            left_id = route_ids[-1]
            left = claims_by_id[left_id]
            bridge_key = str(left["value_key"])
            if bridge_key != selected["subject_key"]:
                failure_reason = "value_to_subject_bridge_broken"
                obligations[-1] = _obligation(step, [], False)
                rounds[-1]["selected_claim_id"] = None
                rounds[-1]["status"] = "open"
                break
            join: dict[str, Any] = {
                "join_id": "pending",
                "left_claim_id": left_id,
                "right_claim_id": selected_id,
                "direction": "left_value_to_right_subject",
                "bridge_key": bridge_key,
                "proof_complete": True,
            }
            join["join_id"] = _derived_id(
                "join", {key: value for key, value in join.items() if key != "join_id"}
            )
            joins.append(join)
            families.append(
                _family(
                    kind="directed_join",
                    source_object_id=str(join["join_id"]),
                    member_claim_ids=[left_id, selected_id],
                )
            )
        route_ids.append(selected_id)
        frontier = [str(selected["value_key"])]

    while len(obligations) < len(program["steps"]):
        obligations.append(_obligation(program["steps"][len(obligations)], [], False))

    route_complete = len(route_ids) == len(program["steps"])
    obligations_complete = all(row["status"] == "addressed" for row in obligations)
    revision_complete = coverage_complete and bool(revisions) and all(
        row["proof_complete"] is True for row in revisions
    )
    complete = route_complete and obligations_complete and revision_complete
    if complete:
        failure_reason = None
    endpoint_claim_id = route_ids[-1] if complete else None
    endpoint_key = claims_by_id[endpoint_claim_id]["value_key"] if endpoint_claim_id else None
    endpoint_surface = claims_by_id[endpoint_claim_id]["value"] if endpoint_claim_id else None
    required_proof = list(
        dict.fromkeys(
            claim_id
            for revision in revisions
            for claim_id in revision["proof_witness_claim_ids"]
        )
    )
    available_proof = list(required_proof) if coverage_complete else []
    exact_evidence = list(dict.fromkeys([*candidate_ids, *required_proof, *route_ids]))

    execution = {
        "candidate_claim_ids": list(candidate_ids),
        "inspected_claim_ids": list(candidate_ids),
        "route_claim_ids": list(route_ids),
        "endpoint_claim_id": endpoint_claim_id,
        "endpoint_key": endpoint_key,
        "endpoint_surface": endpoint_surface,
        "status": "closed" if complete else "open",
    }
    closure: dict[str, Any] = {
        "route_complete": route_complete,
        "revision_proof_complete": revision_complete,
        "obligations_complete": obligations_complete,
        "complete": complete,
        "status": "closed" if complete else "open",
        "route_claim_ids": list(route_ids),
        "required_revision_proof_claim_ids": required_proof,
        "available_revision_proof_claim_ids": available_proof,
        "endpoint_key": endpoint_key,
        "endpoint_surface": endpoint_surface,
        "exact_evidence_claim_ids": exact_evidence,
        "receipt_sha256": "pending",
    }
    closure["receipt_sha256"] = canonical_sha256(
        {key: value for key, value in closure.items() if key != "receipt_sha256"}
    )
    core = {
        "schema_id": GENERIC_SEMANTIC_CORE_SCHEMA_ID,
        "producer_kind": SEMANTIC_RUNTIME_PRODUCER_KIND,
        "context_sha256": store_row["context_sha256"],
        "question_sha256": program["question_sha256"],
        "claims": [_thaw(claims_by_id[claim_id]) for claim_id in candidate_ids],
        "revisions": revisions,
        "joins": joins,
        "obligations": obligations,
        "families": families,
        "execution": execution,
        "closure_receipt": closure,
    }
    telemetry = {
        "schema_id": SEMANTIC_RUNTIME_TELEMETRY_SCHEMA_ID,
        "query_program_sha256": canonical_sha256(program),
        "coverage_receipt_sha256": coverage["receipt_sha256"],
        "state_policy": state_policy,
        "lookup_budget": lookup_budget,
        "max_candidates": max_candidates,
        "lookups_used": lookups_used,
        "subject_relation_lookup_count": lookups_used,
        "budget_exhausted": budget_exhausted,
        "candidate_budget_exhausted": candidate_budget_exhausted,
        "seed_lookup_count": rounds[0]["subject_relation_lookup_count"] if rounds else 0,
        "bridge_lookup_count": sum(
            row["subject_relation_lookup_count"] for row in rounds[1:]
        ),
        "revision_proof_lookup_count": len(revisions),
        "semantic_candidates_inspected": len(candidate_ids),
        "semantic_candidates_admitted": len(candidate_ids),
        "exact_records_read": len(candidate_ids),
        "full_index_scan_per_query": False,
        "expansion_rounds": rounds,
        "failure_reason": failure_reason,
    }
    return core, telemetry


def _semantic_checks(
    store_row: Mapping[str, Any],
    program: Mapping[str, Any],
    core: Mapping[str, Any],
    telemetry: Mapping[str, Any],
) -> dict[str, bool]:
    claims = {str(row["claim_id"]): row for row in core.get("claims", [])}
    store_claims = store_row["claims_by_id"]
    coverage_complete = (
        store_row["coverage_receipt"]["complete_for_state_resolution"] is True
    )

    claim_binding = all(
        claim_id in store_claims and row == store_claims[claim_id]
        for claim_id, row in claims.items()
    )
    revision_state_policy = True
    revision_members_by_id: dict[str, set[str]] = {}
    for revision in core.get("revisions", []):
        member_ids = list(revision.get("member_claim_ids", []))
        members = [claims.get(str(claim_id)) for claim_id in member_ids]
        valid_members = bool(members) and all(member is not None for member in members)
        if valid_members:
            subject_relations = {
                (member["subject_key"], member["relation_key"])
                for member in members
                if member is not None
            }
            latest = max(int(member["serial"]) for member in members if member is not None)
            expected_current = {
                str(member["claim_id"])
                for member in members
                if member is not None and int(member["serial"]) == latest
            }
            expected_stale = set(member_ids) - expected_current
        else:
            subject_relations = set()
            expected_current = set()
            expected_stale = set()
        valid = (
            valid_members
            and len(subject_relations) == 1
            and revision.get("ordering_policy") == store_row["state_policy"]
            and set(revision.get("current_claim_ids", [])) == expected_current
            and set(revision.get("stale_claim_ids", [])) == expected_stale
            and set(revision.get("proof_witness_claim_ids", [])) == set(member_ids)
            and revision.get("proof_complete") is coverage_complete
        )
        revision_state_policy = revision_state_policy and valid
        if isinstance(revision.get("revision_id"), str):
            revision_members_by_id[str(revision["revision_id"])] = set(member_ids)

    join_bridge_semantics = True
    join_members_by_id: dict[str, set[str]] = {}
    joins_by_pair: set[tuple[str, str]] = set()
    for join in core.get("joins", []):
        left_id = str(join.get("left_claim_id"))
        right_id = str(join.get("right_claim_id"))
        left = claims.get(left_id)
        right = claims.get(right_id)
        valid = (
            left is not None
            and right is not None
            and join.get("direction") == "left_value_to_right_subject"
            and left["value_key"] == join.get("bridge_key") == right["subject_key"]
            and join.get("proof_complete") is True
        )
        join_bridge_semantics = join_bridge_semantics and valid
        if isinstance(join.get("join_id"), str):
            join_members_by_id[str(join["join_id"])] = {left_id, right_id}
        joins_by_pair.add((left_id, right_id))

    route = list(core.get("execution", {}).get("route_claim_ids", []))
    anchor_keys = {str(row["entity_key"]) for row in program["anchors"]}
    route_program_semantics = len(route) <= len(program["steps"])
    for position, claim_id in enumerate(route):
        claim = claims.get(str(claim_id))
        allowed = set(program["steps"][position]["required_relation_keys"]) | set(
            program["steps"][position]["acceptable_relation_keys"]
        )
        route_program_semantics = route_program_semantics and claim is not None
        if claim is None:
            continue
        route_program_semantics = route_program_semantics and claim["relation_key"] in allowed
        if position == 0:
            route_program_semantics = (
                route_program_semantics and claim["subject_key"] in anchor_keys
            )
        else:
            route_program_semantics = route_program_semantics and (
                (str(route[position - 1]), str(claim_id)) in joins_by_pair
            )
    if core.get("closure_receipt", {}).get("complete") is True:
        route_program_semantics = route_program_semantics and len(route) == len(
            program["steps"]
        )

    obligation_semantics = len(core.get("obligations", [])) == len(program["steps"])
    for position, obligation in enumerate(core.get("obligations", [])):
        step = program["steps"][position]
        support = list(obligation.get("supporting_claim_ids", []))
        addressed = obligation.get("status") == "addressed"
        obligation_semantics = obligation_semantics and (
            obligation.get("required_keys") == step["required_relation_keys"]
            and obligation.get("acceptable_keys") == step["acceptable_relation_keys"]
            and addressed == (position < len(route))
            and support == ([route[position]] if position < len(route) else [])
        )

    family_atomicity = True
    expected_family_sources = {**revision_members_by_id, **join_members_by_id}
    seen_sources: set[str] = set()
    for family in core.get("families", []):
        source = family.get("source_object_id")
        members = set(family.get("member_claim_ids", []))
        family_atomicity = family_atomicity and (
            isinstance(source, str)
            and source in expected_family_sources
            and source not in seen_sources
            and members == expected_family_sources.get(source)
            and family.get("atomicity") == "all_members_or_none"
            and family.get("materialization_complete") is True
        )
        if isinstance(source, str):
            seen_sources.add(source)
    family_atomicity = family_atomicity and seen_sources == set(expected_family_sources)

    closed = core.get("closure_receipt", {}).get("complete") is True
    coverage_gate = not closed or coverage_complete
    budget_gate = (
        isinstance(telemetry.get("lookups_used"), int)
        and isinstance(telemetry.get("lookup_budget"), int)
        and isinstance(telemetry.get("max_candidates"), int)
        and telemetry["lookups_used"] <= telemetry["lookup_budget"]
        and 1 <= telemetry["lookup_budget"] <= MAX_RUNTIME_LOOKUP_BUDGET
        and 1 <= telemetry["max_candidates"] <= MAX_RUNTIME_CANDIDATE_BUDGET
        and telemetry.get("semantic_candidates_admitted", 0)
        <= telemetry["max_candidates"]
        and (
            not closed
            or (
                telemetry.get("budget_exhausted") is False
                and telemetry.get("candidate_budget_exhausted") is False
            )
        )
        and telemetry.get("full_index_scan_per_query") is False
    )
    return {
        "claim_store_binding": claim_binding,
        "revision_state_policy": revision_state_policy,
        "join_bridge_semantics": join_bridge_semantics,
        "route_program_semantics": route_program_semantics,
        "obligation_relation_semantics": obligation_semantics,
        "family_atomicity": family_atomicity,
        "coverage_gate": coverage_gate,
        "budget_gate": budget_gate,
    }


def verify_runtime_semantics(
    store: Mapping[str, Any],
    question_text: str,
    query_program: Mapping[str, Any],
    core: Mapping[str, Any],
    telemetry: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify base schema plus executable state, relation, and budget semantics."""

    checks: dict[str, bool] = {}
    errors: list[str] = []
    base_verification: dict[str, Any]
    try:
        store_row = _validate_store(store)
        program = _validate_query_program(
            question_text, query_program, str(store_row["state_policy"])
        )
        telemetry_row = _object(
            _deep_plain(telemetry, "telemetry"), "telemetry", _TELEMETRY_FIELDS
        )
        if telemetry_row["schema_id"] != SEMANTIC_RUNTIME_TELEMETRY_SCHEMA_ID:
            raise GenericSemanticRuntimeBoundaryError("unexpected telemetry schema")
        rounds = _list(telemetry_row["expansion_rounds"], "telemetry.expansion_rounds")
        for index, row in enumerate(rounds):
            _object(row, f"telemetry.expansion_rounds[{index}]", _ROUND_FIELDS)
        base_verification = verify_semantic_core(core)
        checks["base_semantic_core"] = base_verification.get("valid") is True
        if not checks["base_semantic_core"]:
            errors.extend(str(value) for value in base_verification.get("errors", []))

        semantic = _semantic_checks(store_row, program, core, telemetry_row)
        checks.update(semantic)
        expected_core, expected_telemetry = _execute_unverified(
            store_row,
            program,
            int(telemetry_row["lookup_budget"]),
            int(telemetry_row["max_candidates"]),
        )
        checks["deterministic_runtime_replay"] = (
            _deep_plain(core, "core") == expected_core
            and telemetry_row == expected_telemetry
        )
        checks["runtime_bindings"] = (
            core.get("context_sha256") == store_row["context_sha256"]
            and core.get("question_sha256") == program["question_sha256"]
            and core.get("producer_kind") == SEMANTIC_RUNTIME_PRODUCER_KIND
            and telemetry_row["query_program_sha256"] == canonical_sha256(program)
            and telemetry_row["coverage_receipt_sha256"]
            == store_row["coverage_receipt"]["receipt_sha256"]
            and telemetry_row["state_policy"] == store_row["state_policy"]
        )
        for name, passed in checks.items():
            if not passed:
                errors.append(f"runtime verification failed: {name}")
    except (GenericSemanticRuntimeBoundaryError, KeyError, TypeError, ValueError) as error:
        base_verification = {
            "schema_id": "unavailable",
            "valid": False,
            "checks": {},
            "errors": [str(error)],
        }
        checks["well_formed"] = False
        errors.append(str(error))
    return {
        "schema_id": SEMANTIC_RUNTIME_VERIFICATION_SCHEMA_ID,
        "valid": bool(checks) and all(checks.values()) and not errors,
        "checks": checks,
        "errors": errors,
        "base_verification": base_verification,
    }


def compile_query_program(
    store: Mapping[str, Any],
    question_text: str,
    query_program_proposal: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and isolate a question-bound, answer-address-free program.

    Cue spans are exact evidence that the producer inspected the question;
    their asserted canonical relation meaning is not independently inferred by
    this deterministic compiler.
    """

    store_row = _validate_store(store)
    program = _validate_query_program(
        question_text,
        query_program_proposal,
        str(store_row["state_policy"]),
    )
    return deepcopy(program)


def execute_query_program(
    store: Mapping[str, Any],
    question_text: str,
    query_program: Mapping[str, Any],
    *,
    lookup_budget: int,
    max_candidates: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute an addressed relation program and return verified core + telemetry."""

    store_row = _validate_store(store)
    budget = _integer(lookup_budget, "lookup_budget", minimum=1)
    if budget > MAX_RUNTIME_LOOKUP_BUDGET:
        raise GenericSemanticRuntimeBoundaryError("lookup budget exceeds its maximum")
    candidate_budget = _integer(max_candidates, "max_candidates", minimum=1)
    if candidate_budget > MAX_RUNTIME_CANDIDATE_BUDGET:
        raise GenericSemanticRuntimeBoundaryError(
            "candidate budget exceeds its maximum"
        )
    program = compile_query_program(store, question_text, query_program)
    core, telemetry = _execute_unverified(
        store_row, program, budget, candidate_budget
    )

    # Explicitly retain the existing producer-neutral verifier as the common
    # schema/evidence boundary before accepting the stronger runtime receipt.
    base_verification = verify_semantic_core(core)
    if base_verification.get("valid") is not True:
        raise GenericSemanticRuntimeBoundaryError(
            "semantic core verification failed: "
            + "; ".join(str(value) for value in base_verification.get("errors", []))
        )
    runtime_verification = verify_runtime_semantics(
        store, question_text, program, core, telemetry
    )
    if runtime_verification["valid"] is not True:
        raise GenericSemanticRuntimeBoundaryError(
            "runtime semantic verification failed: "
            + "; ".join(runtime_verification["errors"])
        )
    return deepcopy(core), deepcopy(telemetry)


def seal_runtime_execution(
    store: Mapping[str, Any],
    question_text: str,
    query_program: Mapping[str, Any],
    core: Mapping[str, Any],
    telemetry: Mapping[str, Any],
) -> dict[str, Any]:
    """Create a durable seal binding store, program, result, and verification."""

    store_row = _validate_store(store)
    program = compile_query_program(store, question_text, query_program)
    core_row = _deep_plain(core, "core")
    telemetry_row = _deep_plain(telemetry, "telemetry")
    verification = verify_runtime_semantics(
        store, question_text, program, core_row, telemetry_row
    )
    if verification["valid"] is not True:
        raise GenericSemanticRuntimeBoundaryError(
            "cannot seal an invalid runtime execution: "
            + "; ".join(verification["errors"])
        )
    seal: dict[str, Any] = {
        "schema_id": SEMANTIC_RUNTIME_EXECUTION_SEAL_SCHEMA_ID,
        "store_sha256": store_row["store_sha256"],
        "proposal_bundle_sha256": store_row["proposal_bundle_sha256"],
        "record_envelope_sha256": store_row["record_envelope_sha256"],
        "component_spans_sha256": store_row["component_spans_sha256"],
        "coverage_receipt_sha256": store_row["coverage_receipt"][
            "receipt_sha256"
        ],
        "query_program_sha256": canonical_sha256(program),
        "core_sha256": canonical_sha256(core_row),
        "telemetry_sha256": canonical_sha256(telemetry_row),
        "runtime_verification_sha256": canonical_sha256(verification),
        "query_program": program,
        "core": core_row,
        "telemetry": telemetry_row,
        "seal_sha256": "pending",
    }
    seal["seal_sha256"] = canonical_sha256(
        {key: value for key, value in seal.items() if key != "seal_sha256"}
    )
    return deepcopy(seal)


def verify_runtime_execution_seal(
    store: Mapping[str, Any],
    question_text: str,
    seal: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify a durable execution seal without trusting its embedded receipt."""

    checks: dict[str, bool] = {}
    errors: list[str] = []
    runtime_verification: dict[str, Any] = {
        "schema_id": SEMANTIC_RUNTIME_VERIFICATION_SCHEMA_ID,
        "valid": False,
        "checks": {},
        "errors": ["runtime verification was not reached"],
        "base_verification": {},
    }
    try:
        store_row = _validate_store(store)
        row = _object(
            _deep_plain(seal, "execution_seal"),
            "execution_seal",
            _EXECUTION_SEAL_FIELDS,
        )
        checks["schema"] = row["schema_id"] == SEMANTIC_RUNTIME_EXECUTION_SEAL_SCHEMA_ID
        for field in (
            "store_sha256",
            "proposal_bundle_sha256",
            "record_envelope_sha256",
            "component_spans_sha256",
            "coverage_receipt_sha256",
            "query_program_sha256",
            "core_sha256",
            "telemetry_sha256",
            "runtime_verification_sha256",
            "seal_sha256",
        ):
            _sha256(row[field], f"execution_seal.{field}")
        program = compile_query_program(store, question_text, row["query_program"])
        runtime_verification = verify_runtime_semantics(
            store,
            question_text,
            program,
            row["core"],
            row["telemetry"],
        )
        checks["store_bindings"] = (
            row["store_sha256"] == store_row["store_sha256"]
            and row["proposal_bundle_sha256"]
            == store_row["proposal_bundle_sha256"]
            and row["record_envelope_sha256"]
            == store_row["record_envelope_sha256"]
            and row["component_spans_sha256"]
            == store_row["component_spans_sha256"]
            and row["coverage_receipt_sha256"]
            == store_row["coverage_receipt"]["receipt_sha256"]
        )
        checks["payload_bindings"] = (
            row["query_program_sha256"] == canonical_sha256(program)
            and row["core_sha256"] == canonical_sha256(row["core"])
            and row["telemetry_sha256"] == canonical_sha256(row["telemetry"])
            and row["runtime_verification_sha256"]
            == canonical_sha256(runtime_verification)
        )
        checks["runtime_verification"] = runtime_verification["valid"] is True
        checks["seal_digest"] = row["seal_sha256"] == canonical_sha256(
            {key: value for key, value in row.items() if key != "seal_sha256"}
        )
        for name, passed in checks.items():
            if not passed:
                errors.append(f"execution seal verification failed: {name}")
    except (GenericSemanticRuntimeBoundaryError, KeyError, TypeError, ValueError) as error:
        checks["well_formed"] = False
        errors.append(str(error))
    return {
        "schema_id": SEMANTIC_RUNTIME_SEAL_VERIFICATION_SCHEMA_ID,
        "valid": bool(checks) and all(checks.values()) and not errors,
        "checks": checks,
        "errors": errors,
        "runtime_verification": runtime_verification,
    }


def materialize_runtime_answer(
    store: Mapping[str, Any],
    question_text: str,
    execution_seal: Mapping[str, Any],
    *,
    unknown_sentinel: str = "UNKNOWN",
) -> dict[str, Any]:
    """Materialize one answer from a verified, closed semantic execution.

    The function does not infer, summarize, or repair a route.  A verified
    closed execution exposes its exact endpoint surface; every open execution
    fails closed to the caller-supplied sentinel.
    """

    if not isinstance(unknown_sentinel, str) or not unknown_sentinel.strip():
        raise GenericSemanticRuntimeBoundaryError(
            "unknown sentinel must be a non-blank string"
        )
    verification = verify_runtime_execution_seal(
        store, question_text, execution_seal
    )
    if verification.get("valid") is not True:
        raise GenericSemanticRuntimeBoundaryError(
            "cannot materialize an unverified runtime execution: "
            + "; ".join(str(value) for value in verification.get("errors", []))
        )

    seal = _object(
        _deep_plain(execution_seal, "execution_seal"),
        "execution_seal",
        _EXECUTION_SEAL_FIELDS,
    )
    core = _deep_plain(seal["core"], "execution_seal.core")
    execution = _object(
        core.get("execution"),
        "execution_seal.core.execution",
        {
            "candidate_claim_ids",
            "inspected_claim_ids",
            "route_claim_ids",
            "endpoint_claim_id",
            "endpoint_key",
            "endpoint_surface",
            "status",
        },
    )
    closure = _object(
        core.get("closure_receipt"),
        "execution_seal.core.closure_receipt",
        {
            "route_complete",
            "revision_proof_complete",
            "obligations_complete",
            "complete",
            "status",
            "route_claim_ids",
            "required_revision_proof_claim_ids",
            "available_revision_proof_claim_ids",
            "endpoint_key",
            "endpoint_surface",
            "exact_evidence_claim_ids",
            "receipt_sha256",
        },
    )
    complete = closure["complete"] is True
    endpoint_surface = execution.get("endpoint_surface")
    if complete and (
        not isinstance(endpoint_surface, str) or not endpoint_surface.strip()
    ):
        raise GenericSemanticRuntimeBoundaryError(
            "closed runtime execution lacks a non-blank endpoint surface"
        )
    answer = endpoint_surface if complete else unknown_sentinel.strip()
    result: dict[str, Any] = {
        "schema_id": SEMANTIC_RUNTIME_ANSWER_SCHEMA_ID,
        "status": "answered_from_closed_endpoint" if complete else "unknown_open_route",
        "answer": answer,
        "answer_sha256": text_sha256(answer),
        "complete": complete,
        "store_sha256": seal["store_sha256"],
        "question_sha256": text_sha256(question_text),
        "query_program_sha256": seal["query_program_sha256"],
        "execution_seal_sha256": seal["seal_sha256"],
        "closure_receipt_sha256": closure["receipt_sha256"],
        "route_claim_ids": list(closure["route_claim_ids"]),
        "exact_evidence_claim_ids": list(closure["exact_evidence_claim_ids"]),
        "endpoint_claim_id": execution.get("endpoint_claim_id") if complete else None,
        "policy_boundary": {
            "closed_endpoint_copied_without_rewrite": complete,
            "open_route_returns_unknown": not complete,
            "gold_used": False,
            "teacher_used": False,
            "query_id_used": False,
            "task_label_used": False,
            "reader_calls": 0,
            "judge_calls": 0,
            "provider_calls": 0,
            "network_calls": 0,
        },
        "receipt_sha256": "pending",
    }
    result["receipt_sha256"] = canonical_sha256(
        {key: value for key, value in result.items() if key != "receipt_sha256"}
    )
    return result


__all__ = [
    "CompiledSemanticStore",
    "GenericSemanticRuntimeBoundaryError",
    "MAX_NUMERIC_RECORD_SERIAL_POLICY",
    "MAX_RUNTIME_LOOKUP_BUDGET",
    "MAX_RUNTIME_CANDIDATE_BUDGET",
    "SEMANTIC_COVERAGE_RECEIPT_SCHEMA_ID",
    "SEMANTIC_PROPOSAL_BUNDLE_SCHEMA_ID",
    "SEMANTIC_QUERY_PROGRAM_SCHEMA_ID",
    "SEMANTIC_RUNTIME_PRODUCER_KIND",
    "SEMANTIC_RUNTIME_STORE_SCHEMA_ID",
    "SEMANTIC_RUNTIME_TELEMETRY_SCHEMA_ID",
    "SEMANTIC_RUNTIME_VERIFICATION_SCHEMA_ID",
    "SEMANTIC_RUNTIME_EXECUTION_SEAL_SCHEMA_ID",
    "SEMANTIC_RUNTIME_ANSWER_SCHEMA_ID",
    "SEMANTIC_RUNTIME_SEAL_VERIFICATION_SCHEMA_ID",
    "compile_query_program",
    "compile_semantic_proposal_bundle",
    "execute_query_program",
    "materialize_runtime_answer",
    "seal_runtime_execution",
    "verify_runtime_execution_seal",
    "verify_runtime_semantics",
]
