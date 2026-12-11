"""Independent producer-neutral semantic shadow worker.

The worker deliberately uses only the Python standard library.  It validates
an already-created, query-blind construction cache, binds admitted proposal
spans to an explicit numbered-record envelope, builds a persistent posting
index once, and answers a question only through that index.  It does not know
about, import, or inspect any task-specific teacher.

The historical proposal surface is intentionally treated as partial.  Exact
claims may be retained, but absent revision, join, obligation, family, or route
semantics stay open rather than being invented from the benchmark question.
"""

from __future__ import annotations

from copy import deepcopy
from collections.abc import Iterator, Mapping as RuntimeMapping
import hashlib
import json
import re
import sys
from typing import Any, Mapping, Sequence


GENERIC_SEMANTIC_CORE_SCHEMA_ID = (
    "seamem_producer_neutral_semantic_core_v1"
)
GENERIC_SHADOW_STORE_SCHEMA_ID = (
    "seamem_generic_shadow_store_v1"
)
GENERIC_SHADOW_REQUEST_SCHEMA_ID = (
    "seamem_generic_shadow_request_v1"
)
GENERIC_SHADOW_SEAL_SCHEMA_ID = (
    "seamem_generic_shadow_seal_v1"
)
GENERIC_SHADOW_VERIFICATION_SCHEMA_ID = (
    "seamem_generic_shadow_verification_v1"
)
GENERIC_CORE_COMPARISON_SCHEMA_ID = (
    "seamem_semantic_core_comparison_v1"
)
GENERIC_SHADOW_CACHE_SCHEMA_ID = (
    "seamem_v2_e009_construction_replay_v1"
)
GENERIC_SHADOW_ORDERING_POLICY = "max_numeric_record_serial"
GENERIC_SHADOW_MAX_CANDIDATES_LIMIT = 256


class GenericShadowBoundaryError(ValueError):
    """Raised when provenance, schema, isolation, or sealing fails closed."""


class _CompiledShadowStore(RuntimeMapping[str, Any]):
    """Process-local marker proving that store verification ran at ingest.

    The marker lets the query path avoid re-serializing every stored claim just
    to recompute the already-checked store digest.  It is intentionally private
    and is created only by ``compile_historical_semantic_store``.
    """

    __slots__ = ("_data", "trusted_store_sha256")

    def __init__(self, value: Mapping[str, Any], trusted_store_sha256: str) -> None:
        self._data = deepcopy(dict(value))
        self.trusted_store_sha256 = trusted_store_sha256

    def __getitem__(self, key: str) -> Any:
        return deepcopy(self._data[key])

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def canonical_json(value: Any) -> str:
    """Return the one canonical JSON representation used by every seal."""

    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise GenericShadowBoundaryError(
            "value is not canonical-JSON serializable"
        ) from error


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _deep_plain(value: Any) -> Any:
    try:
        return json.loads(canonical_json(value))
    except (json.JSONDecodeError, TypeError, ValueError) as error:
        raise GenericShadowBoundaryError(
            "value must be isolated canonical JSON"
        ) from error


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _expect_sha256(value: Any, field: str) -> str:
    if not _is_sha256(value):
        raise GenericShadowBoundaryError(f"{field} must be a lowercase sha256")
    return str(value)


def _expect_object(
    value: Any,
    field: str,
    required_fields: set[str],
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise GenericShadowBoundaryError(f"{field} must be an object")
    row = dict(value)
    actual = set(row)
    if actual != required_fields:
        missing = sorted(required_fields - actual)
        unknown = sorted(actual - required_fields)
        raise GenericShadowBoundaryError(
            f"{field} fields mismatch; missing={missing}, unknown={unknown}"
        )
    return row


def _expect_list(value: Any, field: str) -> list[Any]:
    if not isinstance(value, list):
        raise GenericShadowBoundaryError(f"{field} must be a list")
    return value


def _expect_string(value: Any, field: str, *, nullable: bool = False) -> str | None:
    if nullable and value is None:
        return None
    if not isinstance(value, str) or not value:
        raise GenericShadowBoundaryError(f"{field} must be a non-empty string")
    return value


def _expect_int(
    value: Any,
    field: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise GenericShadowBoundaryError(f"{field} must be an integer")
    if minimum is not None and value < minimum:
        raise GenericShadowBoundaryError(f"{field} is below its minimum")
    if maximum is not None and value > maximum:
        raise GenericShadowBoundaryError(f"{field} exceeds its maximum")
    return value


def _expect_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise GenericShadowBoundaryError(f"{field} must be a boolean")
    return value


def _expect_string_list(value: Any, field: str) -> list[str]:
    rows = _expect_list(value, field)
    if any(not isinstance(item, str) or not item for item in rows):
        raise GenericShadowBoundaryError(
            f"{field} must contain non-empty strings"
        )
    if len(rows) != len(set(rows)):
        raise GenericShadowBoundaryError(f"{field} must be unique")
    return [str(item) for item in rows]


def _normal_key(value: str) -> str:
    return " ".join(
        re.findall(r"[^\W_]+", value.casefold(), flags=re.UNICODE)
    )


_GENERIC_STOP_TOKENS = frozenset(
    {
        "and",
        "are",
        "for",
        "from",
        "how",
        "the",
        "this",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whose",
        "with",
    }
)


def _tokens(value: str) -> list[str]:
    return sorted(
        {
            token
            for token in re.findall(
                r"[^\W_]+", value.casefold(), flags=re.UNICODE
            )
            if len(token) >= 3 and token not in _GENERIC_STOP_TOKENS
        }
    )


_RECORD_FIELDS = {"record_id", "serial", "text", "text_sha256"}
_CACHE_ROOT_FIELDS = {
    "context_identity",
    "model_id",
    "provider_kind",
    "responses",
    "schema_id",
}
_EXCHANGE_FIELDS = {
    "request",
    "request_sha256",
    "response",
    "response_sha256",
}
_REQUEST_FIELDS = {
    "candidate_refs",
    "max_output_tokens",
    "payload",
    "prompt",
    "prompt_version",
    "purpose",
    "query_blind",
    "response_schema",
}
_REQUEST_PAYLOAD_FIELDS = {"observations"}
_REQUEST_OBSERVATION_FIELDS = {"aliases", "observation_id"}
_REQUEST_ALIAS_FIELDS = {
    "alias",
    "excerpt_end",
    "excerpt_sha256",
    "excerpt_start",
    "excerpt_text",
    "owner_id",
    "payload_sha256",
    "source_id",
    "source_ordinal",
}
_RESPONSE_FIELDS = {"groups", "observations", "relations"}
_RESPONSE_OBSERVATION_FIELDS = {"observation_id", "units"}
_UNIT_FIELDS = {
    "alias",
    "canonical_keys",
    "claim_key",
    "claim_value",
    "descriptor",
    "end",
    "roles",
    "start",
    "support_spans",
    "unit_ref",
}
_SUPPORT_SPAN_FIELDS = {"alias", "end", "observation_id", "start"}
_RELATION_FIELDS = {"directed", "kind", "source_ref", "target_ref"}
_GROUP_FIELDS = {"kind", "members", "ordered"}
_GROUP_MEMBER_FIELDS = {"role", "unit_ref"}


def _validate_record_envelope(
    records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise GenericShadowBoundaryError("records must be a sequence")
    clean: list[dict[str, Any]] = []
    by_text: dict[str, list[dict[str, Any]]] = {}
    record_ids: set[str] = set()
    serials: set[int] = set()
    for index, raw_record in enumerate(records):
        record = _expect_object(raw_record, f"records[{index}]", _RECORD_FIELDS)
        record_id = _expect_string(record["record_id"], f"records[{index}].record_id")
        serial = _expect_int(record["serial"], f"records[{index}].serial", minimum=0)
        text = _expect_string(record["text"], f"records[{index}].text")
        digest = _expect_sha256(
            record["text_sha256"], f"records[{index}].text_sha256"
        )
        if record_id in record_ids:
            raise GenericShadowBoundaryError("record ids must be unique")
        if serial in serials:
            raise GenericShadowBoundaryError("record serials must be unique")
        if text_sha256(str(text)) != digest:
            raise GenericShadowBoundaryError(
                f"record text digest mismatch: {record_id}"
            )
        normalized = {
            "record_id": str(record_id),
            "serial": serial,
            "text": str(text),
            "text_sha256": digest,
        }
        record_ids.add(str(record_id))
        serials.add(serial)
        clean.append(normalized)
        by_text.setdefault(str(text), []).append(normalized)
    if not clean:
        raise GenericShadowBoundaryError("record envelope cannot be empty")
    clean.sort(key=lambda row: (row["serial"], row["record_id"]))
    return clean, by_text


def _validate_alias(
    raw_alias: Mapping[str, Any],
    *,
    field: str,
    context_sha256: str,
) -> dict[str, Any]:
    alias = _expect_object(raw_alias, field, _REQUEST_ALIAS_FIELDS)
    alias_name = _expect_string(alias["alias"], f"{field}.alias")
    excerpt = _expect_string(alias["excerpt_text"], f"{field}.excerpt_text")
    start = _expect_int(alias["excerpt_start"], f"{field}.excerpt_start", minimum=0)
    end = _expect_int(alias["excerpt_end"], f"{field}.excerpt_end", minimum=1)
    excerpt_digest = _expect_sha256(
        alias["excerpt_sha256"], f"{field}.excerpt_sha256"
    )
    payload_digest = _expect_sha256(
        alias["payload_sha256"], f"{field}.payload_sha256"
    )
    _expect_string(alias["owner_id"], f"{field}.owner_id")
    source_id = _expect_string(alias["source_id"], f"{field}.source_id")
    _expect_int(alias["source_ordinal"], f"{field}.source_ordinal", minimum=0)
    if end - start != len(str(excerpt)):
        raise GenericShadowBoundaryError(f"{field} excerpt offsets mismatch")
    actual_digest = text_sha256(str(excerpt))
    if excerpt_digest != actual_digest or payload_digest != actual_digest:
        raise GenericShadowBoundaryError(f"{field} excerpt digest mismatch")
    expected_source = f"mab-{context_sha256[:20]}"
    if source_id != expected_source:
        raise GenericShadowBoundaryError(f"{field} context source binding mismatch")
    return {
        **alias,
        "alias": str(alias_name),
        "excerpt_text": str(excerpt),
    }


def _span(
    alias: Mapping[str, Any],
    start: Any,
    end: Any,
    field: str,
) -> str:
    start_int = _expect_int(start, f"{field}.start", minimum=0)
    end_int = _expect_int(end, f"{field}.end", minimum=1)
    excerpt = str(alias["excerpt_text"])
    if start_int >= end_int or end_int > len(excerpt):
        raise GenericShadowBoundaryError(f"{field} alias offsets are out of bounds")
    return excerpt[start_int:end_int]


_NUMBERED_PREFIX = re.compile(r"^(\d+)\.\s+")


def _bind_primary_span(
    span: str,
    span_start: int,
    by_text: Mapping[str, list[dict[str, Any]]],
) -> tuple[dict[str, Any], int, int] | None:
    stripped = span.strip()
    leading_whitespace = len(span) - len(span.lstrip())
    body = stripped
    prefix_length = 0
    prefix = _NUMBERED_PREFIX.match(body)
    if prefix is not None:
        prefix_length = prefix.end()
        body = body[prefix_length:]
    if "\n" in body or "\r" in body:
        return None
    matches = by_text.get(body, [])
    if len(matches) != 1:
        return None
    record = matches[0]
    if prefix is not None and int(prefix.group(1)) != record["serial"]:
        return None
    local_start = leading_whitespace + prefix_length
    local_end = local_start + len(body)
    if span[local_start:local_end] != record["text"]:
        return None
    return record, span_start + local_start, span_start + local_end


def _semantic_fields(
    *,
    exact_text: str,
    canonical_keys: list[str],
    claim_key: str | None,
    claim_value: str | None,
) -> dict[str, str | None]:
    relation = claim_key if claim_key and claim_key in exact_text else None
    value = claim_value if claim_value and claim_value in exact_text else None
    subject: str | None = None
    if len(canonical_keys) >= 3:
        proposed = canonical_keys[0]
        if (
            proposed in exact_text
            and proposed != claim_key
            and proposed != claim_value
        ):
            subject = proposed
    return {
        "subject": subject,
        "subject_key": _normal_key(subject) if subject else None,
        "relation": relation,
        "relation_key": _normal_key(relation) if relation else None,
        "value": value,
        "value_key": _normal_key(value) if value else None,
    }


def _claim_id(claim: Mapping[str, Any], unit_source: Mapping[str, str]) -> str:
    identity = {
        "record_id": claim["record_id"],
        "serial": claim["serial"],
        "subject_key": claim["subject_key"],
        "relation_key": claim["relation_key"],
        "value_key": claim["value_key"],
        "exact_text_sha256": claim["exact_witness"]["exact_text_sha256"],
        **unit_source,
    }
    return "generic-claim:" + canonical_sha256(identity)[:24]


def compile_historical_semantic_store(
    cache_utf8: str | bytes,
    expected_cache_sha256: str,
    context_sha256: str,
    records: Sequence[Mapping[str, Any]],
) -> _CompiledShadowStore:
    """Compile a verified historical proposal cache into a persistent store."""

    expected_cache_sha256 = _expect_sha256(
        expected_cache_sha256, "expected_cache_sha256"
    )
    context_sha256 = _expect_sha256(context_sha256, "context_sha256")
    _, records_by_text = _validate_record_envelope(records)
    if isinstance(cache_utf8, str):
        cache_bytes = cache_utf8.encode("utf-8")
    elif isinstance(cache_utf8, bytes):
        cache_bytes = cache_utf8
        try:
            decoded_cache = cache_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            raise GenericShadowBoundaryError(
                "construction cache bytes are not exact UTF-8"
            ) from error
        if decoded_cache.encode("utf-8") != cache_bytes:
            raise GenericShadowBoundaryError(
                "construction cache UTF-8 round trip mismatch"
            )
    else:
        raise GenericShadowBoundaryError(
            "construction cache must be exact UTF-8 text or bytes"
        )
    actual_cache_sha256 = hashlib.sha256(cache_bytes).hexdigest()
    if actual_cache_sha256 != expected_cache_sha256:
        raise GenericShadowBoundaryError("construction cache surface hash mismatch")
    try:
        raw_cache = json.loads(cache_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise GenericShadowBoundaryError(
            "construction cache is not canonical UTF-8 JSON"
        ) from error
    cache = _expect_object(raw_cache, "construction_cache", _CACHE_ROOT_FIELDS)
    if cache["schema_id"] != GENERIC_SHADOW_CACHE_SCHEMA_ID:
        raise GenericShadowBoundaryError("unexpected construction cache schema")
    _expect_string(cache["context_identity"], "construction_cache.context_identity")
    _expect_string(cache["model_id"], "construction_cache.model_id")
    _expect_string(cache["provider_kind"], "construction_cache.provider_kind")
    if not isinstance(cache["responses"], Mapping):
        raise GenericShadowBoundaryError("construction_cache.responses must be an object")

    claims_by_id: dict[str, dict[str, Any]] = {}
    claim_search_tokens: dict[str, list[str]] = {}
    unit_to_claim: dict[str, str] = {}
    relations: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    rejection_counts: dict[str, int] = {
        "primary_span_not_one_numbered_record": 0,
        "relation_missing_admitted_claim": 0,
        "group_missing_admitted_claim": 0,
    }
    proposal_count = 0
    response_relation_count = 0
    response_group_count = 0
    exchange_digests: list[dict[str, str]] = []

    for exchange_key in sorted(cache["responses"]):
        _expect_sha256(exchange_key, "construction_cache response key")
        exchange = _expect_object(
            cache["responses"][exchange_key],
            f"responses.{exchange_key}",
            _EXCHANGE_FIELDS,
        )
        request_digest = _expect_sha256(
            exchange["request_sha256"], f"responses.{exchange_key}.request_sha256"
        )
        response_digest = _expect_sha256(
            exchange["response_sha256"], f"responses.{exchange_key}.response_sha256"
        )
        request = _expect_object(
            exchange["request"], f"responses.{exchange_key}.request", _REQUEST_FIELDS
        )
        response = _expect_object(
            exchange["response"], f"responses.{exchange_key}.response", _RESPONSE_FIELDS
        )
        if canonical_sha256(request) != request_digest or exchange_key != request_digest:
            raise GenericShadowBoundaryError(
                f"construction request digest mismatch: {exchange_key}"
            )
        if canonical_sha256(response) != response_digest:
            raise GenericShadowBoundaryError(
                f"construction response digest mismatch: {exchange_key}"
            )
        if request["query_blind"] is not True:
            raise GenericShadowBoundaryError("construction request must be query blind")
        _expect_string(request["prompt"], "construction request prompt")
        _expect_string(request["prompt_version"], "construction prompt_version")
        _expect_string(request["purpose"], "construction purpose")
        _expect_int(request["max_output_tokens"], "construction max_output_tokens", minimum=1)
        if not isinstance(request["response_schema"], Mapping):
            raise GenericShadowBoundaryError("construction response_schema must be an object")
        payload = _expect_object(
            request["payload"], "construction request payload", _REQUEST_PAYLOAD_FIELDS
        )

        aliases: dict[tuple[str, str], dict[str, Any]] = {}
        request_observation_ids: set[str] = set()
        expected_candidate_refs: set[str] = set()
        for observation_index, raw_observation in enumerate(
            _expect_list(payload["observations"], "construction payload observations")
        ):
            field = f"request.observations[{observation_index}]"
            observation = _expect_object(
                raw_observation, field, _REQUEST_OBSERVATION_FIELDS
            )
            observation_id = _expect_string(
                observation["observation_id"], f"{field}.observation_id"
            )
            if observation_id in request_observation_ids:
                raise GenericShadowBoundaryError("request observation ids must be unique")
            request_observation_ids.add(str(observation_id))
            for alias_index, raw_alias in enumerate(
                _expect_list(observation["aliases"], f"{field}.aliases")
            ):
                alias = _validate_alias(
                    raw_alias,
                    field=f"{field}.aliases[{alias_index}]",
                    context_sha256=context_sha256,
                )
                alias_key = (str(observation_id), str(alias["alias"]))
                if alias_key in aliases:
                    raise GenericShadowBoundaryError("request aliases must be unique")
                aliases[alias_key] = alias
                expected_candidate_refs.add(f"{observation_id}:{alias['alias']}")
        candidate_refs = _expect_string_list(
            request["candidate_refs"], "construction request candidate_refs"
        )
        if set(candidate_refs) != expected_candidate_refs:
            raise GenericShadowBoundaryError("candidate refs do not match aliases")

        response_observation_ids: set[str] = set()
        exchange_units: set[str] = set()
        for observation_index, raw_observation in enumerate(
            _expect_list(response["observations"], "construction response observations")
        ):
            field = f"response.observations[{observation_index}]"
            observation = _expect_object(
                raw_observation, field, _RESPONSE_OBSERVATION_FIELDS
            )
            observation_id = _expect_string(
                observation["observation_id"], f"{field}.observation_id"
            )
            if observation_id not in request_observation_ids:
                raise GenericShadowBoundaryError(
                    "response observation is absent from request"
                )
            if observation_id in response_observation_ids:
                raise GenericShadowBoundaryError("response observation ids must be unique")
            response_observation_ids.add(str(observation_id))
            for unit_index, raw_unit in enumerate(
                _expect_list(observation["units"], f"{field}.units")
            ):
                proposal_count += 1
                unit_field = f"{field}.units[{unit_index}]"
                unit = _expect_object(raw_unit, unit_field, _UNIT_FIELDS)
                unit_ref = _expect_string(unit["unit_ref"], f"{unit_field}.unit_ref")
                full_unit_ref = f"{observation_id}:{unit_ref}"
                if full_unit_ref in exchange_units or full_unit_ref in unit_to_claim:
                    raise GenericShadowBoundaryError("unit refs must be globally unique")
                exchange_units.add(full_unit_ref)
                alias_name = _expect_string(unit["alias"], f"{unit_field}.alias")
                alias_key = (str(observation_id), str(alias_name))
                if alias_key not in aliases:
                    raise GenericShadowBoundaryError("unit alias is absent from request")
                alias = aliases[alias_key]
                start = _expect_int(unit["start"], f"{unit_field}.start", minimum=0)
                end = _expect_int(unit["end"], f"{unit_field}.end", minimum=1)
                primary_span = _span(alias, start, end, unit_field)
                _expect_string(unit["descriptor"], f"{unit_field}.descriptor")
                roles = _expect_string_list(unit["roles"], f"{unit_field}.roles")
                canonical_keys = _expect_string_list(
                    unit["canonical_keys"], f"{unit_field}.canonical_keys"
                )
                del roles
                claim_key = _expect_string(
                    unit["claim_key"], f"{unit_field}.claim_key", nullable=True
                )
                claim_value = _expect_string(
                    unit["claim_value"], f"{unit_field}.claim_value", nullable=True
                )
                if (claim_key is None) != (claim_value is None):
                    raise GenericShadowBoundaryError(
                        "claim_key and claim_value must both be null or strings"
                    )
                primary_interval = (start, end, alias_key)
                support_intervals: list[tuple[int, int, tuple[str, str]]] = []
                for support_index, raw_support in enumerate(
                    _expect_list(unit["support_spans"], f"{unit_field}.support_spans")
                ):
                    support_field = f"{unit_field}.support_spans[{support_index}]"
                    support = _expect_object(
                        raw_support, support_field, _SUPPORT_SPAN_FIELDS
                    )
                    support_observation = _expect_string(
                        support["observation_id"],
                        f"{support_field}.observation_id",
                    )
                    support_alias = _expect_string(
                        support["alias"], f"{support_field}.alias"
                    )
                    support_key = (str(support_observation), str(support_alias))
                    if support_key not in aliases:
                        raise GenericShadowBoundaryError(
                            "support span alias is absent from request"
                        )
                    support_start = _expect_int(
                        support["start"], f"{support_field}.start", minimum=0
                    )
                    support_end = _expect_int(
                        support["end"], f"{support_field}.end", minimum=1
                    )
                    _span(
                        aliases[support_key],
                        support_start,
                        support_end,
                        support_field,
                    )
                    support_intervals.append(
                        (support_start, support_end, support_key)
                    )
                intervals = [primary_interval, *support_intervals]
                for left_index, left in enumerate(intervals):
                    for right in intervals[left_index + 1 :]:
                        if left[2] == right[2] and max(left[0], right[0]) < min(
                            left[1], right[1]
                        ):
                            raise GenericShadowBoundaryError(
                                "primary and support spans cannot overlap"
                            )

                binding = _bind_primary_span(primary_span, start, records_by_text)
                if binding is None:
                    rejection_counts["primary_span_not_one_numbered_record"] += 1
                    continue
                record, exact_start, exact_end = binding
                semantic = _semantic_fields(
                    exact_text=record["text"],
                    canonical_keys=canonical_keys,
                    claim_key=claim_key,
                    claim_value=claim_value,
                )
                exact_witness = {
                    "record_id": record["record_id"],
                    "serial": record["serial"],
                    "exact_text": record["text"],
                    "exact_text_sha256": record["text_sha256"],
                    "source_observation_id": str(observation_id),
                    "source_alias": str(alias_name),
                    "alias_start": exact_start,
                    "alias_end": exact_end,
                    "character_offsets_asserted": True,
                }
                claim: dict[str, Any] = {
                    "claim_id": "pending",
                    "record_id": record["record_id"],
                    "serial": record["serial"],
                    **semantic,
                    "state_role": "unknown",
                    "exact_witness": exact_witness,
                }
                claim["claim_id"] = _claim_id(
                    claim,
                    {
                        "exchange_sha256": exchange_key,
                        "unit_ref": full_unit_ref,
                    },
                )
                claim_id = str(claim["claim_id"])
                if claim_id in claims_by_id:
                    raise GenericShadowBoundaryError("derived claim ids must be unique")
                claims_by_id[claim_id] = claim
                unit_to_claim[full_unit_ref] = claim_id
                searchable = " ".join(
                    str(value)
                    for value in [
                        record["text"],
                        unit["descriptor"],
                        *canonical_keys,
                        claim_key or "",
                        claim_value or "",
                    ]
                )
                claim_search_tokens[claim_id] = _tokens(searchable)

        if response_observation_ids != request_observation_ids:
            raise GenericShadowBoundaryError(
                "response observations do not exactly match the request"
            )

        for relation_index, raw_relation in enumerate(
            _expect_list(response["relations"], "construction response relations")
        ):
            response_relation_count += 1
            field = f"response.relations[{relation_index}]"
            relation = _expect_object(raw_relation, field, _RELATION_FIELDS)
            kind = _expect_string(relation["kind"], f"{field}.kind")
            source_ref = _expect_string(relation["source_ref"], f"{field}.source_ref")
            target_ref = _expect_string(relation["target_ref"], f"{field}.target_ref")
            directed = _expect_bool(relation["directed"], f"{field}.directed")
            if source_ref not in exchange_units or target_ref not in exchange_units:
                raise GenericShadowBoundaryError("relation references an unknown unit")
            if source_ref not in unit_to_claim or target_ref not in unit_to_claim:
                rejection_counts["relation_missing_admitted_claim"] += 1
                continue
            relations.append(
                {
                    "kind": str(kind),
                    "source_claim_id": unit_to_claim[str(source_ref)],
                    "target_claim_id": unit_to_claim[str(target_ref)],
                    "directed": directed,
                }
            )

        for group_index, raw_group in enumerate(
            _expect_list(response["groups"], "construction response groups")
        ):
            response_group_count += 1
            field = f"response.groups[{group_index}]"
            group = _expect_object(raw_group, field, _GROUP_FIELDS)
            kind = _expect_string(group["kind"], f"{field}.kind")
            ordered = _expect_bool(group["ordered"], f"{field}.ordered")
            member_rows: list[dict[str, str]] = []
            missing = False
            for member_index, raw_member in enumerate(
                _expect_list(group["members"], f"{field}.members")
            ):
                member_field = f"{field}.members[{member_index}]"
                member = _expect_object(
                    raw_member, member_field, _GROUP_MEMBER_FIELDS
                )
                unit_ref = _expect_string(
                    member["unit_ref"], f"{member_field}.unit_ref"
                )
                role = _expect_string(member["role"], f"{member_field}.role")
                if unit_ref not in exchange_units:
                    raise GenericShadowBoundaryError("group references an unknown unit")
                if unit_ref not in unit_to_claim:
                    missing = True
                else:
                    member_rows.append(
                        {"claim_id": unit_to_claim[str(unit_ref)], "role": str(role)}
                    )
            if missing:
                rejection_counts["group_missing_admitted_claim"] += 1
                continue
            groups.append(
                {
                    "kind": str(kind),
                    "ordered": ordered,
                    "members": member_rows,
                }
            )
        exchange_digests.append(
            {
                "request_sha256": request_digest,
                "response_sha256": response_digest,
            }
        )

    postings: dict[str, list[str]] = {}
    for claim_id in sorted(claim_search_tokens):
        for token in claim_search_tokens[claim_id]:
            postings.setdefault(token, []).append(claim_id)
    postings = {
        token: sorted(claim_ids)
        for token, claim_ids in sorted(postings.items())
    }
    sorted_relations = sorted(
        relations,
        key=lambda row: (
            row["kind"], row["source_claim_id"], row["target_claim_id"]
        ),
    )
    sorted_groups = sorted(groups, key=canonical_json)
    relations_by_claim_id: dict[str, list[dict[str, Any]]] = {}
    for relation in sorted_relations:
        for claim_id in {
            str(relation["source_claim_id"]),
            str(relation["target_claim_id"]),
        }:
            relations_by_claim_id.setdefault(claim_id, []).append(relation)
    groups_by_claim_id: dict[str, list[dict[str, Any]]] = {}
    for group in sorted_groups:
        for claim_id in {
            str(member["claim_id"]) for member in group["members"]
        }:
            groups_by_claim_id.setdefault(claim_id, []).append(group)
    sorted_claims = {
        claim_id: claims_by_id[claim_id] for claim_id in sorted(claims_by_id)
    }
    store: dict[str, Any] = {
        "schema_id": GENERIC_SHADOW_STORE_SCHEMA_ID,
        "producer_kind": "historical_query_blind_semantic_proposals",
        "context_sha256": context_sha256,
        "construction_cache_sha256": actual_cache_sha256,
        "construction_cache_schema_id": str(cache["schema_id"]),
        "construction_context_identity": str(cache["context_identity"]),
        "exchange_digests": exchange_digests,
        "claims_by_id": sorted_claims,
        "relations": sorted_relations,
        "groups": sorted_groups,
        "postings": postings,
        "relations_by_claim_id": {
            claim_id: rows
            for claim_id, rows in sorted(relations_by_claim_id.items())
        },
        "groups_by_claim_id": {
            claim_id: rows
            for claim_id, rows in sorted(groups_by_claim_id.items())
        },
        "ingest_receipt": {
            "construction_exchange_count": len(exchange_digests),
            "semantic_unit_proposal_count": proposal_count,
            "admitted_claim_count": len(sorted_claims),
            "rejected_claim_count": (
                rejection_counts["primary_span_not_one_numbered_record"]
            ),
            "semantic_relation_proposal_count": response_relation_count,
            "admitted_relation_count": len(relations),
            "semantic_group_proposal_count": response_group_count,
            "admitted_group_count": len(groups),
            "rejection_counts": rejection_counts,
            "all_cache_digests_recomputed": True,
            "all_alias_offsets_validated": True,
            "all_admitted_witnesses_context_bound": True,
            "full_record_envelope_scan_at_ingest_only": True,
        },
        "store_sha256": "pending",
    }
    store["store_sha256"] = canonical_sha256(
        {key: value for key, value in store.items() if key != "store_sha256"}
    )
    return _CompiledShadowStore(store, str(store["store_sha256"]))


_CLAIM_FIELDS = {
    "claim_id",
    "record_id",
    "serial",
    "subject",
    "subject_key",
    "relation",
    "relation_key",
    "value",
    "value_key",
    "state_role",
    "exact_witness",
}
_WITNESS_FIELDS = {
    "record_id",
    "serial",
    "exact_text",
    "exact_text_sha256",
    "source_observation_id",
    "source_alias",
    "alias_start",
    "alias_end",
    "character_offsets_asserted",
}
_REVISION_FIELDS = {
    "revision_id",
    "ordering_policy",
    "member_claim_ids",
    "current_claim_ids",
    "stale_claim_ids",
    "proof_witness_claim_ids",
    "proof_complete",
}
_JOIN_FIELDS = {
    "join_id",
    "left_claim_id",
    "right_claim_id",
    "direction",
    "bridge_key",
    "proof_complete",
}
_OBLIGATION_FIELDS = {
    "obligation_id",
    "kind",
    "required_keys",
    "acceptable_keys",
    "supporting_claim_ids",
    "status",
}
_FAMILY_FIELDS = {
    "family_id",
    "kind",
    "source_object_id",
    "member_claim_ids",
    "atomicity",
    "materialization_complete",
}
_EXECUTION_FIELDS = {
    "candidate_claim_ids",
    "inspected_claim_ids",
    "route_claim_ids",
    "endpoint_claim_id",
    "endpoint_key",
    "endpoint_surface",
    "status",
}
_CLOSURE_FIELDS = {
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
}
_CORE_FIELDS = {
    "schema_id",
    "producer_kind",
    "context_sha256",
    "question_sha256",
    "claims",
    "revisions",
    "joins",
    "obligations",
    "families",
    "execution",
    "closure_receipt",
}


def verify_semantic_core(core: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly verify a producer-neutral core without consulting its producer."""

    checks: dict[str, bool] = {}
    errors: list[str] = []

    def check(name: str, passed: bool, message: str) -> None:
        checks[name] = checks.get(name, True) and bool(passed)
        if not passed:
            errors.append(message)

    try:
        bundle = _expect_object(_deep_plain(core), "semantic_core", _CORE_FIELDS)
        check(
            "schema",
            bundle["schema_id"] == GENERIC_SEMANTIC_CORE_SCHEMA_ID,
            "unexpected semantic core schema",
        )
        _expect_string(bundle["producer_kind"], "semantic_core.producer_kind")
        _expect_sha256(bundle["context_sha256"], "semantic_core.context_sha256")
        _expect_sha256(bundle["question_sha256"], "semantic_core.question_sha256")
        claim_by_id: dict[str, dict[str, Any]] = {}
        record_ids: set[str] = set()
        for index, raw_claim in enumerate(
            _expect_list(bundle["claims"], "semantic_core.claims")
        ):
            field = f"semantic_core.claims[{index}]"
            claim = _expect_object(raw_claim, field, _CLAIM_FIELDS)
            claim_id = _expect_string(claim["claim_id"], f"{field}.claim_id")
            record_id = _expect_string(claim["record_id"], f"{field}.record_id")
            serial = _expect_int(claim["serial"], f"{field}.serial", minimum=0)
            for semantic_field in (
                "subject",
                "subject_key",
                "relation",
                "relation_key",
                "value",
                "value_key",
            ):
                _expect_string(
                    claim[semantic_field],
                    f"{field}.{semantic_field}",
                    nullable=True,
                )
            if claim["state_role"] not in {"current", "stale", "unknown"}:
                raise GenericShadowBoundaryError(f"{field}.state_role is invalid")
            if claim_id in claim_by_id:
                raise GenericShadowBoundaryError("claim ids must be unique")
            if record_id in record_ids:
                raise GenericShadowBoundaryError(
                    "a semantic core may admit at most one claim per record"
                )
            witness = _expect_object(
                claim["exact_witness"], f"{field}.exact_witness", _WITNESS_FIELDS
            )
            witness_record = _expect_string(
                witness["record_id"], f"{field}.exact_witness.record_id"
            )
            witness_serial = _expect_int(
                witness["serial"], f"{field}.exact_witness.serial", minimum=0
            )
            exact_text = _expect_string(
                witness["exact_text"], f"{field}.exact_witness.exact_text"
            )
            exact_digest = _expect_sha256(
                witness["exact_text_sha256"],
                f"{field}.exact_witness.exact_text_sha256",
            )
            asserted = _expect_bool(
                witness["character_offsets_asserted"],
                f"{field}.exact_witness.character_offsets_asserted",
            )
            alias_values = [
                witness["source_observation_id"],
                witness["source_alias"],
                witness["alias_start"],
                witness["alias_end"],
            ]
            if asserted:
                _expect_string(alias_values[0], f"{field}.source_observation_id")
                _expect_string(alias_values[1], f"{field}.source_alias")
                alias_start = _expect_int(
                    alias_values[2], f"{field}.alias_start", minimum=0
                )
                alias_end = _expect_int(alias_values[3], f"{field}.alias_end", minimum=1)
                check(
                    "witness_offset_order",
                    alias_start < alias_end,
                    f"witness offsets are not ordered: {claim_id}",
                )
            elif any(value is not None for value in alias_values):
                raise GenericShadowBoundaryError(
                    "unasserted witness offsets and aliases must all be null"
                )
            check(
                "witness_identity",
                witness_record == record_id
                and witness_serial == serial
                and text_sha256(str(exact_text)) == exact_digest,
                f"exact witness mismatch: {claim_id}",
            )
            claim_by_id[str(claim_id)] = claim
            record_ids.add(str(record_id))

        claim_ids = set(claim_by_id)
        revision_ids: set[str] = set()
        required_proof: set[str] = set()
        revision_object_proof_flags: list[bool] = []
        for index, raw_revision in enumerate(
            _expect_list(bundle["revisions"], "semantic_core.revisions")
        ):
            field = f"semantic_core.revisions[{index}]"
            revision = _expect_object(raw_revision, field, _REVISION_FIELDS)
            revision_id = _expect_string(
                revision["revision_id"], f"{field}.revision_id"
            )
            _expect_string(revision["ordering_policy"], f"{field}.ordering_policy")
            members = _expect_string_list(
                revision["member_claim_ids"], f"{field}.member_claim_ids"
            )
            current = _expect_string_list(
                revision["current_claim_ids"], f"{field}.current_claim_ids"
            )
            stale = _expect_string_list(
                revision["stale_claim_ids"], f"{field}.stale_claim_ids"
            )
            proof = _expect_string_list(
                revision["proof_witness_claim_ids"],
                f"{field}.proof_witness_claim_ids",
            )
            object_proof_complete = _expect_bool(
                revision["proof_complete"], f"{field}.proof_complete"
            )
            check(
                "revision_references",
                set(members).issubset(claim_ids)
                and set(current).issubset(members)
                and set(stale).issubset(members)
                and set(proof).issubset(members)
                and set(current).isdisjoint(stale),
                f"revision references are invalid: {revision_id}",
            )
            check(
                "revision_role_and_proof_semantics",
                all(claim_by_id[claim_id]["state_role"] == "current" for claim_id in current)
                and all(
                    claim_by_id[claim_id]["state_role"] == "stale"
                    for claim_id in stale
                )
                and (not object_proof_complete or bool(proof)),
                f"revision role or proof semantics are invalid: {revision_id}",
            )
            if revision_id in revision_ids:
                raise GenericShadowBoundaryError("revision ids must be unique")
            revision_ids.add(str(revision_id))
            required_proof.update(proof)
            revision_object_proof_flags.append(object_proof_complete)

        join_ids: set[str] = set()
        for index, raw_join in enumerate(
            _expect_list(bundle["joins"], "semantic_core.joins")
        ):
            field = f"semantic_core.joins[{index}]"
            join = _expect_object(raw_join, field, _JOIN_FIELDS)
            join_id = _expect_string(join["join_id"], f"{field}.join_id")
            left = _expect_string(join["left_claim_id"], f"{field}.left_claim_id")
            right = _expect_string(join["right_claim_id"], f"{field}.right_claim_id")
            _expect_string(join["direction"], f"{field}.direction")
            _expect_string(join["bridge_key"], f"{field}.bridge_key", nullable=True)
            _expect_bool(join["proof_complete"], f"{field}.proof_complete")
            check(
                "join_references",
                left in claim_ids and right in claim_ids and left != right,
                f"join references are invalid: {join_id}",
            )
            if join_id in join_ids:
                raise GenericShadowBoundaryError("join ids must be unique")
            join_ids.add(str(join_id))

        obligation_ids: set[str] = set()
        obligation_semantics: list[tuple[str, list[str]]] = []
        for index, raw_obligation in enumerate(
            _expect_list(bundle["obligations"], "semantic_core.obligations")
        ):
            field = f"semantic_core.obligations[{index}]"
            obligation = _expect_object(raw_obligation, field, _OBLIGATION_FIELDS)
            obligation_id = _expect_string(
                obligation["obligation_id"], f"{field}.obligation_id"
            )
            _expect_string(obligation["kind"], f"{field}.kind")
            _expect_string_list(obligation["required_keys"], f"{field}.required_keys")
            _expect_string_list(
                obligation["acceptable_keys"], f"{field}.acceptable_keys"
            )
            support = _expect_string_list(
                obligation["supporting_claim_ids"],
                f"{field}.supporting_claim_ids",
            )
            if obligation["status"] not in {"open", "addressed"}:
                raise GenericShadowBoundaryError(f"{field}.status is invalid")
            check(
                "obligation_references",
                set(support).issubset(claim_ids),
                f"obligation references are invalid: {obligation_id}",
            )
            if obligation_id in obligation_ids:
                raise GenericShadowBoundaryError("obligation ids must be unique")
            obligation_ids.add(str(obligation_id))
            obligation_semantics.append((str(obligation["status"]), support))

        family_ids: set[str] = set()
        source_object_ids = revision_ids | join_ids
        for index, raw_family in enumerate(
            _expect_list(bundle["families"], "semantic_core.families")
        ):
            field = f"semantic_core.families[{index}]"
            family = _expect_object(raw_family, field, _FAMILY_FIELDS)
            family_id = _expect_string(family["family_id"], f"{field}.family_id")
            _expect_string(family["kind"], f"{field}.kind")
            source_object = _expect_string(
                family["source_object_id"],
                f"{field}.source_object_id",
                nullable=True,
            )
            members = _expect_string_list(
                family["member_claim_ids"], f"{field}.member_claim_ids"
            )
            _expect_string(family["atomicity"], f"{field}.atomicity")
            materialized = _expect_bool(
                family["materialization_complete"],
                f"{field}.materialization_complete",
            )
            check(
                "family_references",
                set(members).issubset(claim_ids)
                and (source_object is None or source_object in source_object_ids)
                and materialized == set(members).issubset(claim_ids),
                f"family references are invalid: {family_id}",
            )
            if family_id in family_ids:
                raise GenericShadowBoundaryError("family ids must be unique")
            family_ids.add(str(family_id))

        execution = _expect_object(
            bundle["execution"], "semantic_core.execution", _EXECUTION_FIELDS
        )
        candidates = _expect_string_list(
            execution["candidate_claim_ids"], "execution.candidate_claim_ids"
        )
        inspected = _expect_string_list(
            execution["inspected_claim_ids"], "execution.inspected_claim_ids"
        )
        route = _expect_string_list(
            execution["route_claim_ids"], "execution.route_claim_ids"
        )
        endpoint_claim = _expect_string(
            execution["endpoint_claim_id"],
            "execution.endpoint_claim_id",
            nullable=True,
        )
        endpoint_key = _expect_string(
            execution["endpoint_key"], "execution.endpoint_key", nullable=True
        )
        endpoint_surface = _expect_string(
            execution["endpoint_surface"],
            "execution.endpoint_surface",
            nullable=True,
        )
        if execution["status"] not in {"open", "closed"}:
            raise GenericShadowBoundaryError("execution.status is invalid")
        check(
            "execution_references",
            set(inspected).issubset(claim_ids)
            and set(candidates).issubset(inspected)
            and set(route).issubset(candidates)
            and (endpoint_claim is None or endpoint_claim in route)
            and ((endpoint_key is None) == (endpoint_surface is None)),
            "execution references are invalid",
        )

        receipt = _expect_object(
            bundle["closure_receipt"],
            "semantic_core.closure_receipt",
            _CLOSURE_FIELDS,
        )
        route_complete = _expect_bool(receipt["route_complete"], "receipt.route_complete")
        revision_complete = _expect_bool(
            receipt["revision_proof_complete"], "receipt.revision_proof_complete"
        )
        obligations_complete = _expect_bool(
            receipt["obligations_complete"], "receipt.obligations_complete"
        )
        complete = _expect_bool(receipt["complete"], "receipt.complete")
        if receipt["status"] not in {"open", "closed"}:
            raise GenericShadowBoundaryError("receipt.status is invalid")
        receipt_route = _expect_string_list(
            receipt["route_claim_ids"], "receipt.route_claim_ids"
        )
        required = _expect_string_list(
            receipt["required_revision_proof_claim_ids"],
            "receipt.required_revision_proof_claim_ids",
        )
        available = _expect_string_list(
            receipt["available_revision_proof_claim_ids"],
            "receipt.available_revision_proof_claim_ids",
        )
        exact = _expect_string_list(
            receipt["exact_evidence_claim_ids"],
            "receipt.exact_evidence_claim_ids",
        )
        receipt_endpoint_key = _expect_string(
            receipt["endpoint_key"], "receipt.endpoint_key", nullable=True
        )
        receipt_endpoint_surface = _expect_string(
            receipt["endpoint_surface"],
            "receipt.endpoint_surface",
            nullable=True,
        )
        receipt_digest = _expect_sha256(
            receipt["receipt_sha256"], "receipt.receipt_sha256"
        )
        expected_receipt_digest = canonical_sha256(
            {key: value for key, value in receipt.items() if key != "receipt_sha256"}
        )
        check(
            "closure_receipt",
            receipt_route == route
            and set(required).issubset(claim_ids)
            and set(available).issubset(required)
            and set(exact).issubset(claim_ids)
            and receipt_endpoint_key == endpoint_key
            and receipt_endpoint_surface == endpoint_surface
            and complete
            == (route_complete and revision_complete and obligations_complete)
            and (receipt["status"] == "closed") == complete
            and (execution["status"] == "closed") == complete
            and required_proof.issubset(set(required))
            and receipt_digest == expected_receipt_digest,
            "closure receipt is inconsistent",
        )
        route_semantics_sufficient = (
            bool(route)
            and endpoint_claim == route[-1]
            and endpoint_key is not None
            and endpoint_surface is not None
            and claim_by_id[route[-1]]["value_key"] == endpoint_key
            and claim_by_id[route[-1]]["value"] == endpoint_surface
            and set(route).issubset(set(exact))
        )
        revision_semantics_sufficient = (
            bool(required)
            and set(required) == set(available)
            and set(required).issubset(claim_ids)
            and set(required) == required_proof
            and bool(revision_object_proof_flags)
            and all(revision_object_proof_flags)
        )
        obligation_semantics_sufficient = (
            bool(obligation_semantics)
            and all(status == "addressed" for status, _ in obligation_semantics)
            and all(bool(support) for _, support in obligation_semantics)
            and all(
                set(support).issubset(set(exact))
                for _, support in obligation_semantics
            )
        )
        check(
            "route_closure_semantics",
            not route_complete or route_semantics_sufficient,
            "route closure lacks an exact-evidence-bound endpoint route",
        )
        check(
            "revision_closure_semantics",
            not revision_complete or revision_semantics_sufficient,
            "revision closure lacks complete required proof",
        )
        check(
            "obligation_closure_semantics",
            not obligations_complete or obligation_semantics_sufficient,
            "obligation closure lacks addressed exact-evidence support",
        )
    except (GenericShadowBoundaryError, KeyError, TypeError, ValueError) as error:
        errors.append(str(error))
        checks["well_formed"] = False

    return {
        "schema_id": GENERIC_SHADOW_VERIFICATION_SCHEMA_ID,
        "valid": bool(checks) and not errors and all(checks.values()),
        "checks": checks,
        "errors": errors,
    }


def _open_obligation(question_sha256: str) -> dict[str, Any]:
    obligation = {
        "obligation_id": "pending",
        "kind": "answer_route",
        "required_keys": [],
        "acceptable_keys": [],
        "supporting_claim_ids": [],
        "status": "open",
    }
    obligation["obligation_id"] = (
        "generic-obligation:"
        + canonical_sha256(
            {"question_sha256": question_sha256, "kind": "answer_route"}
        )[:24]
    )
    return obligation


def build_generic_shadow_core(
    store: Mapping[str, Any],
    question_text: str,
    opaque_batch_position: int,
    max_candidates: int,
    ordering_policy: str = GENERIC_SHADOW_ORDERING_POLICY,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Retrieve a partial core through persistent posting lists only."""

    if not isinstance(store, _CompiledShadowStore):
        raise GenericShadowBoundaryError(
            "query requires a store verified in this worker process"
        )
    store_row = store._data
    if store_row.get("schema_id") != GENERIC_SHADOW_STORE_SCHEMA_ID:
        raise GenericShadowBoundaryError("unexpected generic shadow store schema")
    stored_digest = _expect_sha256(store_row.get("store_sha256"), "store.store_sha256")
    if store.trusted_store_sha256 != stored_digest:
        raise GenericShadowBoundaryError("generic shadow store trust marker mismatch")
    context_sha256 = _expect_sha256(
        store_row.get("context_sha256"), "store.context_sha256"
    )
    question_text = _expect_string(question_text, "question_text") or ""
    _expect_int(opaque_batch_position, "opaque_batch_position", minimum=0)
    max_candidates = _expect_int(
        max_candidates,
        "max_candidates",
        minimum=1,
        maximum=GENERIC_SHADOW_MAX_CANDIDATES_LIMIT,
    )
    if ordering_policy != GENERIC_SHADOW_ORDERING_POLICY:
        raise GenericShadowBoundaryError("unsupported ordering policy")
    claims_by_id = store_row.get("claims_by_id")
    postings = store_row.get("postings")
    relations_by_claim_id = store_row.get("relations_by_claim_id")
    groups_by_claim_id = store_row.get("groups_by_claim_id")
    if not isinstance(claims_by_id, Mapping) or not isinstance(postings, Mapping):
        raise GenericShadowBoundaryError("store indices are malformed")
    if not isinstance(relations_by_claim_id, Mapping) or not isinstance(
        groups_by_claim_id, Mapping
    ):
        raise GenericShadowBoundaryError("store semantic adjacency is malformed")

    scores: dict[str, int] = {}
    query_tokens = _tokens(str(question_text))
    posting_lookups = 0
    for token in query_tokens:
        posting_lookups += 1
        claim_ids = postings.get(token, [])
        if not isinstance(claim_ids, list):
            raise GenericShadowBoundaryError("store posting list is malformed")
        for claim_id in claim_ids:
            if claim_id not in claims_by_id:
                raise GenericShadowBoundaryError("posting references an unknown claim")
            scores[str(claim_id)] = scores.get(str(claim_id), 0) + 1
    ranked_ids = sorted(
        scores,
        key=lambda claim_id: (
            -scores[claim_id],
            int(claims_by_id[claim_id]["serial"]),
            claim_id,
        ),
    )
    admitted_ids = ranked_ids[:max_candidates]
    admitted = [deepcopy(claims_by_id[claim_id]) for claim_id in admitted_ids]
    selected_set = set(admitted_ids)

    revisions: list[dict[str, Any]] = []
    joins: list[dict[str, Any]] = []
    claim_by_id = {str(row["claim_id"]): row for row in admitted}
    selected_relations: dict[str, Mapping[str, Any]] = {}
    for claim_id in admitted_ids:
        adjacent = relations_by_claim_id.get(claim_id, [])
        if not isinstance(adjacent, list):
            raise GenericShadowBoundaryError("store relation adjacency is malformed")
        for relation in adjacent:
            if not isinstance(relation, Mapping):
                raise GenericShadowBoundaryError("store relation is malformed")
            selected_relations[canonical_sha256(relation)] = relation
    for relation in selected_relations.values():
        source = relation.get("source_claim_id")
        target = relation.get("target_claim_id")
        if source not in selected_set or target not in selected_set:
            continue
        if relation.get("kind") == "state_update" and relation.get("directed") is True:
            claim_by_id[str(source)]["state_role"] = "stale"
            claim_by_id[str(target)]["state_role"] = "current"
            revision = {
                "revision_id": "pending",
                "ordering_policy": ordering_policy,
                "member_claim_ids": [str(source), str(target)],
                "current_claim_ids": [str(target)],
                "stale_claim_ids": [str(source)],
                "proof_witness_claim_ids": [str(source), str(target)],
                "proof_complete": True,
            }
            revision["revision_id"] = (
                "generic-revision:"
                + canonical_sha256(
                    {key: value for key, value in revision.items() if key != "revision_id"}
                )[:24]
            )
            revisions.append(revision)
        elif relation.get("kind") == "mapping" and relation.get("directed") is True:
            join = {
                "join_id": "pending",
                "left_claim_id": str(source),
                "right_claim_id": str(target),
                "direction": "source_to_target",
                "bridge_key": None,
                "proof_complete": True,
            }
            join["join_id"] = (
                "generic-join:"
                + canonical_sha256(
                    {key: value for key, value in join.items() if key != "join_id"}
                )[:24]
            )
            joins.append(join)

    families: list[dict[str, Any]] = []
    selected_groups: dict[str, Mapping[str, Any]] = {}
    for claim_id in admitted_ids:
        adjacent = groups_by_claim_id.get(claim_id, [])
        if not isinstance(adjacent, list):
            raise GenericShadowBoundaryError("store group adjacency is malformed")
        for group in adjacent:
            if not isinstance(group, Mapping):
                raise GenericShadowBoundaryError("store group is malformed")
            selected_groups[canonical_sha256(group)] = group
    for group in selected_groups.values():
        if not isinstance(group, Mapping) or not isinstance(group.get("members"), list):
            raise GenericShadowBoundaryError("store group is malformed")
        member_ids = [
            str(member.get("claim_id"))
            for member in group["members"]
            if isinstance(member, Mapping)
        ]
        if not member_ids or not set(member_ids).issubset(selected_set):
            continue
        family = {
            "family_id": "pending",
            "kind": str(group.get("kind")),
            "source_object_id": None,
            "member_claim_ids": member_ids,
            "atomicity": "all_members_or_none",
            "materialization_complete": True,
        }
        family["family_id"] = (
            "generic-family:"
            + canonical_sha256(
                {key: value for key, value in family.items() if key != "family_id"}
            )[:24]
        )
        families.append(family)

    question_digest = text_sha256(str(question_text))
    obligations = [_open_obligation(question_digest)]
    execution = {
        "candidate_claim_ids": admitted_ids,
        "inspected_claim_ids": admitted_ids,
        "route_claim_ids": [],
        "endpoint_claim_id": None,
        "endpoint_key": None,
        "endpoint_surface": None,
        "status": "open",
    }
    closure: dict[str, Any] = {
        "route_complete": False,
        "revision_proof_complete": False,
        "obligations_complete": False,
        "complete": False,
        "status": "open",
        "route_claim_ids": [],
        "required_revision_proof_claim_ids": sorted(
            {
                claim_id
                for revision in revisions
                for claim_id in revision["proof_witness_claim_ids"]
            }
        ),
        "available_revision_proof_claim_ids": sorted(
            {
                claim_id
                for revision in revisions
                for claim_id in revision["proof_witness_claim_ids"]
            }
        ),
        "endpoint_key": None,
        "endpoint_surface": None,
        "exact_evidence_claim_ids": admitted_ids,
        "receipt_sha256": "pending",
    }
    closure["receipt_sha256"] = canonical_sha256(
        {key: value for key, value in closure.items() if key != "receipt_sha256"}
    )
    core = {
        "schema_id": GENERIC_SEMANTIC_CORE_SCHEMA_ID,
        "producer_kind": "historical_query_blind_generic_shadow",
        "context_sha256": context_sha256,
        "question_sha256": question_digest,
        "claims": admitted,
        "revisions": sorted(revisions, key=lambda row: row["revision_id"]),
        "joins": sorted(joins, key=lambda row: row["join_id"]),
        "obligations": obligations,
        "families": sorted(families, key=lambda row: row["family_id"]),
        "execution": execution,
        "closure_receipt": closure,
    }
    verification = verify_semantic_core(core)
    if verification["valid"] is not True:
        raise GenericShadowBoundaryError(
            "generic shadow core failed verification: "
            + "; ".join(verification["errors"])
        )
    telemetry = {
        "full_index_scan_per_query": False,
        "posting_list_lookup_count": posting_lookups,
        "unique_posting_claim_count": len(scores),
        "semantic_candidates_inspected": len(scores),
        "semantic_candidates_admitted": len(admitted_ids),
        "exact_records_read": len(admitted_ids),
    }
    return core, telemetry


_TELEMETRY_FIELDS = {
    "full_index_scan_per_query",
    "posting_list_lookup_count",
    "unique_posting_claim_count",
    "semantic_candidates_inspected",
    "semantic_candidates_admitted",
    "exact_records_read",
}
_SEAL_FIELDS = {
    "schema_id",
    "request_sha256",
    "store_sha256",
    "core_sha256",
    "verification",
    "telemetry",
    "core",
    "seal_sha256",
}


def seal_generic_shadow(
    core: Mapping[str, Any],
    store_sha256: str,
    request_sha256: str,
    telemetry: Mapping[str, Any],
) -> dict[str, Any]:
    """Seal a verified shadow result before any teacher-side construction."""

    store_sha256 = _expect_sha256(store_sha256, "store_sha256")
    request_sha256 = _expect_sha256(request_sha256, "request_sha256")
    verification = verify_semantic_core(core)
    if verification["valid"] is not True:
        raise GenericShadowBoundaryError("cannot seal an invalid semantic core")
    telemetry_row = _expect_object(
        _deep_plain(telemetry), "telemetry", _TELEMETRY_FIELDS
    )
    if telemetry_row["full_index_scan_per_query"] is not False:
        raise GenericShadowBoundaryError("per-query full index scans are forbidden")
    for field in _TELEMETRY_FIELDS - {"full_index_scan_per_query"}:
        _expect_int(telemetry_row[field], f"telemetry.{field}", minimum=0)
    if telemetry_row["unique_posting_claim_count"] != telemetry_row[
        "semantic_candidates_inspected"
    ]:
        raise GenericShadowBoundaryError("candidate inspection telemetry mismatch")
    if telemetry_row["semantic_candidates_admitted"] != len(core["claims"]):
        raise GenericShadowBoundaryError("candidate admission telemetry mismatch")
    if telemetry_row["exact_records_read"] != len(core["claims"]):
        raise GenericShadowBoundaryError("exact record telemetry mismatch")
    core_copy = _deep_plain(core)
    seal: dict[str, Any] = {
        "schema_id": GENERIC_SHADOW_SEAL_SCHEMA_ID,
        "request_sha256": request_sha256,
        "store_sha256": store_sha256,
        "core_sha256": canonical_sha256(core_copy),
        "verification": verification,
        "telemetry": telemetry_row,
        "core": core_copy,
        "seal_sha256": "pending",
    }
    seal["seal_sha256"] = canonical_sha256(
        {key: value for key, value in seal.items() if key != "seal_sha256"}
    )
    return seal


def verify_generic_shadow_seal(
    seal: Mapping[str, Any],
    *,
    expected_request_sha256: str | None = None,
) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    errors: list[str] = []
    try:
        row = _expect_object(_deep_plain(seal), "shadow_seal", _SEAL_FIELDS)
        checks["schema"] = row["schema_id"] == GENERIC_SHADOW_SEAL_SCHEMA_ID
        request_digest = _expect_sha256(row["request_sha256"], "seal.request_sha256")
        _expect_sha256(row["store_sha256"], "seal.store_sha256")
        core_digest = _expect_sha256(row["core_sha256"], "seal.core_sha256")
        seal_digest = _expect_sha256(row["seal_sha256"], "seal.seal_sha256")
        verification = verify_semantic_core(row["core"])
        checks["core"] = verification["valid"] is True
        checks["core_hash"] = canonical_sha256(row["core"]) == core_digest
        checks["embedded_verification"] = row["verification"] == verification
        checks["seal_hash"] = canonical_sha256(
            {key: value for key, value in row.items() if key != "seal_sha256"}
        ) == seal_digest
        checks["request_hash"] = (
            expected_request_sha256 is None
            or request_digest == expected_request_sha256
        )
        _expect_object(row["telemetry"], "seal.telemetry", _TELEMETRY_FIELDS)
        if not all(checks.values()):
            errors.extend(
                f"seal verification failed: {name}"
                for name, passed in checks.items()
                if not passed
            )
    except (GenericShadowBoundaryError, KeyError, TypeError, ValueError) as error:
        errors.append(str(error))
        checks["well_formed"] = False
    return {
        "schema_id": GENERIC_SHADOW_VERIFICATION_SCHEMA_ID,
        "valid": bool(checks) and not errors and all(checks.values()),
        "checks": checks,
        "errors": errors,
    }


_WORKER_REQUEST_FIELDS = {
    "schema_id",
    "context_sha256",
    "records",
    "construction_cache_utf8",
    "construction_cache_sha256",
    "question",
    "ordering_policy",
    "max_candidates",
}
_QUESTION_FIELDS = {"opaque_batch_position", "text"}


def run_generic_shadow_request(request: Mapping[str, Any]) -> dict[str, Any]:
    """Execute the complete independent worker request and return one seal."""

    row = _expect_object(
        _deep_plain(request), "worker_request", _WORKER_REQUEST_FIELDS
    )
    if row["schema_id"] != GENERIC_SHADOW_REQUEST_SCHEMA_ID:
        raise GenericShadowBoundaryError("unexpected worker request schema")
    context_sha256 = _expect_sha256(
        row["context_sha256"], "worker_request.context_sha256"
    )
    cache_utf8 = _expect_string(
        row["construction_cache_utf8"],
        "worker_request.construction_cache_utf8",
    )
    cache_sha256 = _expect_sha256(
        row["construction_cache_sha256"],
        "worker_request.construction_cache_sha256",
    )
    ordering_policy = _expect_string(
        row["ordering_policy"], "worker_request.ordering_policy"
    )
    max_candidates = _expect_int(
        row["max_candidates"],
        "worker_request.max_candidates",
        minimum=1,
        maximum=GENERIC_SHADOW_MAX_CANDIDATES_LIMIT,
    )
    question = _expect_object(
        row["question"], "worker_request.question", _QUESTION_FIELDS
    )
    position = _expect_int(
        question["opaque_batch_position"],
        "worker_request.question.opaque_batch_position",
        minimum=0,
    )
    question_text = _expect_string(
        question["text"], "worker_request.question.text"
    )
    records = _expect_list(row["records"], "worker_request.records")
    request_sha256 = canonical_sha256(row)
    store = compile_historical_semantic_store(
        str(cache_utf8),
        cache_sha256,
        context_sha256,
        records,
    )
    core, telemetry = build_generic_shadow_core(
        store,
        str(question_text),
        position,
        max_candidates,
        str(ordering_policy),
    )
    return seal_generic_shadow(
        core,
        str(store["store_sha256"]),
        request_sha256,
        telemetry,
    )


def _metric_counts(reference: set[Any], candidate: set[Any]) -> dict[str, Any]:
    true_positive = len(reference & candidate)
    precision = true_positive / len(candidate) if candidate else (1.0 if not reference else 0.0)
    recall = true_positive / len(reference) if reference else (1.0 if not candidate else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "reference_count": len(reference),
        "candidate_count": len(candidate),
        "intersection_count": true_positive,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _claim_map(core: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {str(row["claim_id"]): row for row in core["claims"]}


def _record_for_claims(
    claim_map: Mapping[str, Mapping[str, Any]], claim_ids: Sequence[str]
) -> tuple[str, ...]:
    return tuple(str(claim_map[claim_id]["record_id"]) for claim_id in claim_ids)


def compare_semantic_cores(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare producer-neutral objects without comparing producer-only metadata."""

    reference_verification = verify_semantic_core(reference)
    candidate_verification = verify_semantic_core(candidate)
    errors: list[str] = []
    if reference_verification["valid"] is not True:
        errors.append("reference semantic core is invalid")
    if candidate_verification["valid"] is not True:
        errors.append("candidate semantic core is invalid")
    if errors:
        return {
            "schema_id": GENERIC_CORE_COMPARISON_SCHEMA_ID,
            "equivalent": False,
            "metrics": {},
            "errors": errors,
            "reference_verification": reference_verification,
            "candidate_verification": candidate_verification,
        }
    ref = _deep_plain(reference)
    cand = _deep_plain(candidate)
    ref_claims = _claim_map(ref)
    cand_claims = _claim_map(cand)
    ref_records = {str(row["record_id"]) for row in ref["claims"]}
    cand_records = {str(row["record_id"]) for row in cand["claims"]}
    ref_aligned = {
        (
            row["record_id"],
            row["serial"],
            row["subject"],
            row["subject_key"],
            row["relation"],
            row["relation_key"],
            row["value"],
            row["value_key"],
            row["state_role"],
            row["exact_witness"]["record_id"],
            row["exact_witness"]["serial"],
            row["exact_witness"]["exact_text"],
            row["exact_witness"]["exact_text_sha256"],
            row["exact_witness"]["source_observation_id"],
            row["exact_witness"]["source_alias"],
            row["exact_witness"]["alias_start"],
            row["exact_witness"]["alias_end"],
            row["exact_witness"]["character_offsets_asserted"],
        )
        for row in ref["claims"]
    }
    cand_aligned = {
        (
            row["record_id"],
            row["serial"],
            row["subject"],
            row["subject_key"],
            row["relation"],
            row["relation_key"],
            row["value"],
            row["value_key"],
            row["state_role"],
            row["exact_witness"]["record_id"],
            row["exact_witness"]["serial"],
            row["exact_witness"]["exact_text"],
            row["exact_witness"]["exact_text_sha256"],
            row["exact_witness"]["source_observation_id"],
            row["exact_witness"]["source_alias"],
            row["exact_witness"]["alias_start"],
            row["exact_witness"]["alias_end"],
            row["exact_witness"]["character_offsets_asserted"],
        )
        for row in cand["claims"]
    }

    def revision_signature(
        row: Mapping[str, Any],
        claim_map: Mapping[str, Mapping[str, Any]],
    ) -> tuple[Any, ...]:
        return (
            row["ordering_policy"],
            _record_for_claims(claim_map, row["member_claim_ids"]),
            _record_for_claims(claim_map, row["current_claim_ids"]),
            _record_for_claims(claim_map, row["stale_claim_ids"]),
            _record_for_claims(claim_map, row["proof_witness_claim_ids"]),
            row["proof_complete"],
        )

    def revision_signatures(
        core: Mapping[str, Any], claim_map: Mapping[str, Mapping[str, Any]]
    ) -> set[Any]:
        return {
            revision_signature(row, claim_map)
            for row in core["revisions"]
        }

    def join_signature(
        row: Mapping[str, Any],
        claim_map: Mapping[str, Mapping[str, Any]],
    ) -> tuple[Any, ...]:
        return (
            claim_map[row["left_claim_id"]]["record_id"],
            claim_map[row["right_claim_id"]]["record_id"],
            row["direction"],
            row["bridge_key"],
            row["proof_complete"],
        )

    def join_signatures(
        core: Mapping[str, Any], claim_map: Mapping[str, Mapping[str, Any]]
    ) -> set[Any]:
        return {
            join_signature(row, claim_map)
            for row in core["joins"]
        }

    def obligation_signatures(
        core: Mapping[str, Any], claim_map: Mapping[str, Mapping[str, Any]]
    ) -> set[Any]:
        return {
            (
                row["kind"],
                tuple(row["required_keys"]),
                tuple(row["acceptable_keys"]),
                _record_for_claims(claim_map, row["supporting_claim_ids"]),
                row["status"],
            )
            for row in core["obligations"]
        }

    def family_signatures(
        core: Mapping[str, Any], claim_map: Mapping[str, Mapping[str, Any]]
    ) -> set[Any]:
        source_signatures = {
            row["revision_id"]: ("revision", revision_signature(row, claim_map))
            for row in core["revisions"]
        }
        source_signatures.update(
            {
                row["join_id"]: ("join", join_signature(row, claim_map))
                for row in core["joins"]
            }
        )
        return {
            (
                row["kind"],
                source_signatures.get(row["source_object_id"]),
                _record_for_claims(claim_map, row["member_claim_ids"]),
                row["atomicity"],
                row["materialization_complete"],
            )
            for row in core["families"]
        }

    ref_route = _record_for_claims(
        ref_claims, ref["execution"]["route_claim_ids"]
    )
    cand_route = _record_for_claims(
        cand_claims, cand["execution"]["route_claim_ids"]
    )
    ref_execution_candidates = _record_for_claims(
        ref_claims, ref["execution"]["candidate_claim_ids"]
    )
    cand_execution_candidates = _record_for_claims(
        cand_claims, cand["execution"]["candidate_claim_ids"]
    )
    ref_execution_inspected = _record_for_claims(
        ref_claims, ref["execution"]["inspected_claim_ids"]
    )
    cand_execution_inspected = _record_for_claims(
        cand_claims, cand["execution"]["inspected_claim_ids"]
    )
    ref_exact_evidence = set(
        _record_for_claims(
            ref_claims,
            ref["closure_receipt"]["exact_evidence_claim_ids"],
        )
    )
    cand_exact_evidence = set(
        _record_for_claims(
            cand_claims,
            cand["closure_receipt"]["exact_evidence_claim_ids"],
        )
    )
    ref_required_revision_evidence = set(
        _record_for_claims(
            ref_claims,
            ref["closure_receipt"][
                "required_revision_proof_claim_ids"
            ],
        )
    )
    cand_required_revision_evidence = set(
        _record_for_claims(
            cand_claims,
            cand["closure_receipt"][
                "required_revision_proof_claim_ids"
            ],
        )
    )
    ref_available_revision_evidence = set(
        _record_for_claims(
            ref_claims,
            ref["closure_receipt"][
                "available_revision_proof_claim_ids"
            ],
        )
    )
    cand_available_revision_evidence = set(
        _record_for_claims(
            cand_claims,
            cand["closure_receipt"][
                "available_revision_proof_claim_ids"
            ],
        )
    )
    ref_obligation_signatures = obligation_signatures(ref, ref_claims)
    cand_obligation_signatures = obligation_signatures(cand, cand_claims)
    closed_semantics_match_reference = (
        ref["closure_receipt"]["complete"] is True
        and ref_route == cand_route
        and (
            ref["execution"]["endpoint_key"],
            ref["execution"]["endpoint_surface"],
        )
        == (
            cand["execution"]["endpoint_key"],
            cand["execution"]["endpoint_surface"],
        )
        and ref_required_revision_evidence
        == cand_required_revision_evidence
        and ref_available_revision_evidence
        == cand_available_revision_evidence
        and ref_obligation_signatures == cand_obligation_signatures
    )
    metrics = {
        "context_identity_agreement": (
            ref["context_sha256"] == cand["context_sha256"]
        ),
        "question_identity_agreement": (
            ref["question_sha256"] == cand["question_sha256"]
        ),
        "claim_record_set": _metric_counts(ref_records, cand_records),
        "aligned_claim_semantics": _metric_counts(ref_aligned, cand_aligned),
        "revisions": _metric_counts(
            revision_signatures(ref, ref_claims),
            revision_signatures(cand, cand_claims),
        ),
        "directed_joins": _metric_counts(
            join_signatures(ref, ref_claims), join_signatures(cand, cand_claims)
        ),
        "evidence_obligations": _metric_counts(
            ref_obligation_signatures,
            cand_obligation_signatures,
        ),
        "families": _metric_counts(
            family_signatures(ref, ref_claims),
            family_signatures(cand, cand_claims),
        ),
        "exact_route_sequence_agreement": ref_route == cand_route,
        "execution_candidate_sequence_agreement": (
            ref_execution_candidates == cand_execution_candidates
        ),
        "execution_inspected_sequence_agreement": (
            ref_execution_inspected == cand_execution_inspected
        ),
        "execution_status_agreement": (
            ref["execution"]["status"] == cand["execution"]["status"]
        ),
        "endpoint_agreement": (
            ref["execution"]["endpoint_key"],
            ref["execution"]["endpoint_surface"],
        )
        == (
            cand["execution"]["endpoint_key"],
            cand["execution"]["endpoint_surface"],
        ),
        "route_closure_agreement": ref["closure_receipt"]["route_complete"]
        == cand["closure_receipt"]["route_complete"],
        "revision_closure_agreement": ref["closure_receipt"][
            "revision_proof_complete"
        ]
        == cand["closure_receipt"]["revision_proof_complete"],
        "obligation_closure_agreement": ref["closure_receipt"][
            "obligations_complete"
        ]
        == cand["closure_receipt"]["obligations_complete"],
        "complete_closure_agreement": ref["closure_receipt"]["complete"]
        == cand["closure_receipt"]["complete"],
        "exact_evidence_closure_agreement": (
            ref_exact_evidence == cand_exact_evidence
        ),
        "required_revision_proof_evidence_agreement": (
            ref_required_revision_evidence
            == cand_required_revision_evidence
        ),
        "available_revision_proof_evidence_agreement": (
            ref_available_revision_evidence
            == cand_available_revision_evidence
        ),
        "false_shadow_closure_count": int(
            cand["closure_receipt"]["complete"] is True
            and ref["closure_receipt"]["complete"] is False
        ),
        "incorrect_closed_count": int(
            cand["closure_receipt"]["complete"] is True
            and not closed_semantics_match_reference
        ),
    }
    equivalent = (
        all(
            metrics[name]["precision"] == 1.0
            and metrics[name]["recall"] == 1.0
            for name in (
                "claim_record_set",
                "aligned_claim_semantics",
                "revisions",
                "directed_joins",
                "evidence_obligations",
                "families",
            )
        )
        and all(
            metrics[name] is True
            for name in (
                "context_identity_agreement",
                "question_identity_agreement",
                "exact_route_sequence_agreement",
                "execution_candidate_sequence_agreement",
                "execution_inspected_sequence_agreement",
                "execution_status_agreement",
                "endpoint_agreement",
                "route_closure_agreement",
                "revision_closure_agreement",
                "obligation_closure_agreement",
                "complete_closure_agreement",
                "exact_evidence_closure_agreement",
                "required_revision_proof_evidence_agreement",
                "available_revision_proof_evidence_agreement",
            )
        )
        and metrics["false_shadow_closure_count"] == 0
        and metrics["incorrect_closed_count"] == 0
    )
    return {
        "schema_id": GENERIC_CORE_COMPARISON_SCHEMA_ID,
        "equivalent": equivalent,
        "metrics": metrics,
        "errors": [],
        "reference_verification": reference_verification,
        "candidate_verification": candidate_verification,
    }


def main() -> int:
    """Read one strict worker request from stdin and emit one canonical seal."""

    try:
        request = json.loads(sys.stdin.read())
        seal = run_generic_shadow_request(request)
    except (GenericShadowBoundaryError, json.JSONDecodeError) as error:
        sys.stderr.write(f"generic shadow boundary error: {error}\n")
        return 2
    sys.stdout.write(canonical_json(seal) + "\n")
    return 0


__all__ = [
    "GENERIC_CORE_COMPARISON_SCHEMA_ID",
    "GENERIC_SEMANTIC_CORE_SCHEMA_ID",
    "GENERIC_SHADOW_MAX_CANDIDATES_LIMIT",
    "GENERIC_SHADOW_ORDERING_POLICY",
    "GENERIC_SHADOW_REQUEST_SCHEMA_ID",
    "GENERIC_SHADOW_SEAL_SCHEMA_ID",
    "GENERIC_SHADOW_STORE_SCHEMA_ID",
    "GENERIC_SHADOW_VERIFICATION_SCHEMA_ID",
    "GenericShadowBoundaryError",
    "build_generic_shadow_core",
    "canonical_json",
    "canonical_sha256",
    "compare_semantic_cores",
    "compile_historical_semantic_store",
    "main",
    "run_generic_shadow_request",
    "seal_generic_shadow",
    "text_sha256",
    "verify_generic_shadow_seal",
    "verify_semantic_core",
]


if __name__ == "__main__":
    raise SystemExit(main())
