"""Deterministic relation-path proof over a shared immutable ClaimGraphView.

The question producer supplies semantic obligations, not an executable route.
This module deterministically reconciles those obligations with source-grounded
current Claims.  It certifies an answer only when every minimum-cost proof has
the same endpoint.  Multiple evidence paths to that endpoint are support, not
ambiguity; distinct endpoints remain fail-closed.

State selection is an explicit upstream input.  This resolver never interprets
arrival order or chooses a latest Claim.  Incomplete construction is scoped to
the Claims used by one proof.

There is no Provider, Reader, Judge, dataset, gold-answer, task-label, query-id,
or filesystem entry point in this module.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping as RuntimeMapping
from dataclasses import asdict, dataclass
from copy import deepcopy
import heapq
import json
import math
import re
from typing import Any, Mapping, Sequence

from .claim_graph import ClaimGraphView, conservative_aliases, normal_key
from .contracts import VerifiedProof, canonical_hash, text_hash
from .proofs import seal_proof
from .state_resolution import (
    CandidateSelectionReceipt, SelectionPolicy, StateCandidate, select_state_candidates,
)


SEMANTIC_PROFILED_QUESTION_REQUEST_SCHEMA_ID = (
    "seamem_semantic_profiled_question_request_v2"
)
SEMANTIC_PROFILED_QUESTION_RESPONSE_SCHEMA_ID = (
    "seamem_semantic_profiled_question_response_v2"
)
canonical_sha256 = canonical_hash
text_sha256 = text_hash
canonical_entity_surface_aliases = conservative_aliases
_normal_key = normal_key


def _pairs_without_duplicates(pairs):
    row = {}
    for key, value in pairs:
        if key in row:
            raise RelationProofError(f"duplicate JSON key: {key!r}")
        row[key] = value
    return row


def _load_response(exact_json_response: str | bytes) -> dict[str, Any]:
    if isinstance(exact_json_response, bytes):
        exact_json_response = exact_json_response.decode("utf-8")
    if not isinstance(exact_json_response, str):
        raise RelationProofError("exact_json_response must be text or bytes")
    try:
        value = json.loads(exact_json_response, object_pairs_hook=_pairs_without_duplicates)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RelationProofError("question proposal is not exact JSON") from exc
    if not isinstance(value, dict) or set(value) != {
            "schema_id", "request_sha256", "anchors", "steps", "answer_cardinality"}:
        raise RelationProofError("question proposal fields do not match schema")
    return value


def _all_exact_spans(text: str, surface: str) -> list[dict[str, Any]]:
    if not surface:
        return []
    return [{"surface": text[row.start():row.end()], "start": row.start(), "end": row.end()}
            for row in re.finditer(re.escape(surface), text, flags=re.IGNORECASE)]


def _asserted_exact_span(text: str, raw: Mapping[str, Any]) -> dict[str, Any] | None:
    surface, start, end = raw.get("surface"), raw.get("start"), raw.get("end")
    if (isinstance(surface, str) and type(start) is int and type(end) is int
            and 0 <= start < end <= len(text) and text[start:end] == surface):
        return {"surface": surface, "start": start, "end": end}
    return None


def _token_spans(text: str) -> list[tuple[int, int]]:
    return [(row.start(), row.end()) for row in re.finditer(r"[^\W_]+", text, re.UNICODE)]


def prepare_profiled_question_request(
    question_text: str, relation_profiles: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    request = {
        "schema_id": SEMANTIC_PROFILED_QUESTION_REQUEST_SCHEMA_ID,
        "question": question_text,
        "relation_profiles": deepcopy(list(relation_profiles)),
    }
    request["request_sha256"] = canonical_hash(request)
    return request


QUERY_LOCAL_PROOF_RECEIPT_SCHEMA_ID = (
    "seamem_query_local_proof_receipt_v1"
)
QUERY_LOCAL_PROOF_DECISION_SCHEMA_ID = (
    "seamem_query_local_proof_decision_v1"
)
QUERY_LOCAL_PROOF_PACKET_SCHEMA_ID = (
    "seamem_query_local_proof_packet_v1"
)


class RelationProofError(ValueError):
    """Raised when a proof input or certificate violates its exact boundary."""


@dataclass(frozen=True)
class RelationProofConfig:
    """One bounded search policy, not a benchmark-specific relation table."""

    max_route_hops: int = 6
    max_search_states: int = 16384
    max_total_cost: int = 12
    weak_projection_cost: int = 1
    connector_cost: int = 2
    deletion_cost: int = 2
    substitution_cost: int = 3
    allow_unverified_composite_anchor_compatibility: bool = False

    def validate(self) -> None:
        values = asdict(self)
        integer_values = {
            key: value for key, value in values.items()
            if key != "allow_unverified_composite_anchor_compatibility"
        }
        if (any(type(value) is not int for value in integer_values.values())
                or type(self.allow_unverified_composite_anchor_compatibility) is not bool):
            raise ValueError("query-local proof config values have invalid types")
        if not 1 <= self.max_route_hops <= 12:
            raise ValueError("max_route_hops must be in [1, 12]")
        if not 1 <= self.max_search_states <= 131072:
            raise ValueError("max_search_states must be in [1, 131072]")
        if not 0 <= self.max_total_cost <= 64:
            raise ValueError("max_total_cost must be in [0, 64]")
        costs = (
            self.weak_projection_cost,
            self.connector_cost,
            self.deletion_cost,
            self.substitution_cost,
        )
        if any(value < 1 for value in costs):
            raise ValueError("repair costs must be positive")
        if not (
            self.weak_projection_cost
            < self.connector_cost
            <= self.substitution_cost
        ):
            raise ValueError("repair costs must preserve semantic preference")


_STOP_TOKENS = {
    "a", "an", "and", "are", "as", "be", "been", "being",
    "did", "do", "does", "had", "has", "have", "he",
    "her", "his", "is", "it", "its", "or", "she",
    "subject", "that", "the", "their", "them", "they", "this",
    "value", "was", "were", "what", "when", "where", "which", "who",
    "whose",
}
_ROLE_TOKENS = {"at", "by", "for", "from", "in", "of", "on", "to", "with"}
_HASH_TOKEN = re.compile(r"^[0-9a-f]{16,}$")


def _plain(value: Any) -> Any:
    if isinstance(value, RuntimeMapping):
        return {str(key): _plain(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(child) for child in value]
    return value


def _stem(token: str) -> str:
    """Small language-neutral-ish morphology reducer for relation evidence.

    It intentionally does not contain a task vocabulary or synonym table.  The
    transformation only collapses common inflectional surface variants.
    """

    value = token
    if len(value) > 5 and value.endswith("ies"):
        value = value[:-3] + "y"
    elif len(value) > 5 and value.endswith("ied"):
        value = value[:-3] + "y"
    else:
        for suffix in ("ingly", "edly", "ing", "ed", "es", "s"):
            if len(value) > len(suffix) + 3 and value.endswith(suffix):
                value = value[: -len(suffix)]
                break
    if len(value) > 5 and value.endswith("e"):
        value = value[:-1]
    return value


def _semantic_tokens(*values: str) -> frozenset[str]:
    tokens: set[str] = set()
    for value in values:
        for token in re.findall(r"[^\W_]+", value.casefold(), flags=re.UNICODE):
            if token in _STOP_TOKENS or _HASH_TOKEN.fullmatch(token):
                continue
            stemmed = _stem(token)
            if stemmed and stemmed not in _STOP_TOKENS and stemmed != "frame":
                tokens.add(stemmed)
    return frozenset(tokens)


def _profile_tokens(profile: Mapping[str, Any]) -> frozenset[str]:
    key_tokens = set(_semantic_tokens(str(profile["relation_key"])))
    evidence = [
        _semantic_tokens(str(value))
        for value in [
            *profile["observed_relation_surfaces"],
            *profile["masked_clause_witnesses"],
        ]
    ]
    counts: dict[str, int] = defaultdict(int)
    for tokens in evidence:
        for token in tokens:
            counts[token] += 1
    # Repeated evidence tokens describe the predicate; one-off tokens are
    # commonly record arguments leaked into an observed clause surface.
    stable = {
        token
        for token, count in counts.items()
        if count >= 2 or len(evidence) == 1
    }
    return frozenset(key_tokens | stable)


def _profile_map(
    profiles: Sequence[Mapping[str, Any]], claims: Mapping[str, Mapping[str, Any]]
) -> tuple[tuple[dict[str, Any], ...], dict[str, dict[str, Any]]]:
    clean: list[dict[str, Any]] = []
    by_key: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(profiles):
        row = _plain(raw)
        if not isinstance(row, dict) or set(row) != {
            "relation_key", "direction", "observed_relation_surfaces",
            "masked_clause_witnesses",
        }:
            raise RelationProofError(f"relation profile {index} fields do not match schema")
        key = _normal_key(str(row["relation_key"]))
        if not key or key != row["relation_key"] or key in by_key:
            raise RelationProofError("relation profile keys must be normalized and unique")
        if row["direction"] != "subject_to_value":
            raise RelationProofError("relation profile direction is unsupported")
        if not all(
            isinstance(values, list) and all(isinstance(value, str) and value for value in values)
            for values in (row["observed_relation_surfaces"], row["masked_clause_witnesses"])
        ):
            raise RelationProofError("relation profile evidence must be non-empty text lists")
        clean.append(row)
        by_key[key] = row
    catalog = {str(claim["relation_key"]) for claim in claims.values()}
    if set(by_key) != catalog:
        raise RelationProofError("relation profiles do not cover the sealed store catalog")
    return tuple(clean), by_key


def _edge_row(
    claim: Mapping[str, Any], profile: Mapping[str, Any], *, from_key: str,
    projection: str, descriptor_surface: str | None = None,
) -> dict[str, Any]:
    relation_key = str(claim["relation_key"])
    semantic_tokens = (
        _semantic_tokens(descriptor_surface)
        if projection == "composite_subject_projection"
        and descriptor_surface is not None
        else _profile_tokens(profile) | _semantic_tokens(str(claim["relation"]))
    )
    row = {
        "edge_id": (
            str(claim["claim_id"])
            if projection == "direct_claim"
            else "descriptor-edge:"
            + canonical_sha256(
                {
                    "claim_id": claim["claim_id"],
                    "from_key": from_key,
                    "to_key": claim["value_key"],
                    "descriptor_surface": descriptor_surface,
                }
            )[:24]
        ),
        "claim_id": str(claim["claim_id"]),
        "claim_subject_key": str(claim["subject_key"]),
        "from_key": from_key,
        "to_key": str(claim["value_key"]),
        "relation_key": relation_key,
        "serial": int(claim["serial"]),
        "order_declared": bool(claim.get("order_declared", False)),
        "projection": projection,
        "descriptor_surface": descriptor_surface,
        "semantic_tokens": sorted(semantic_tokens),
    }
    return row


def _question_exact_cue(question: str, raw: Mapping[str, Any]) -> dict[str, Any]:
    if set(raw) != {"surface", "start", "end"}:
        raise RelationProofError("cue fields do not match schema")
    asserted = _asserted_exact_span(question, raw)
    if asserted is not None:
        return asserted
    surface = str(raw["surface"])
    spans = _all_exact_spans(question, surface)
    if len(spans) == 1:
        return spans[0]
    candidates: list[dict[str, Any]] = []
    tokens = _token_spans(surface)
    for left_index in range(len(tokens)):
        for right_index in range(left_index, len(tokens)):
            candidate = surface[tokens[left_index][0] : tokens[right_index][1]]
            exact = _all_exact_spans(question, candidate)
            if len(exact) == 1:
                candidates.append(exact[0])
    if not candidates:
        raise RelationProofError("cue has no unique question subspan")
    longest = max(row["end"] - row["start"] for row in candidates)
    winners = {
        (row["start"], row["end"]): row
        for row in candidates
        if row["end"] - row["start"] == longest
    }
    if len(winners) != 1:
        raise RelationProofError("cue canonical subspan is ambiguous")
    return next(iter(winners.values()))


class RelationProofResolver:
    """Resolve noisy obligations into one endpoint-equivalent proof class."""

    def __init__(
        self,
        graph: ClaimGraphView,
        *,
        active_claim_ids: Sequence[str] | None = None,
        state_policy: Mapping[str, Any] | None = None,
        config: RelationProofConfig | None = None,
    ) -> None:
        self.config = config or RelationProofConfig()
        self.config.validate()
        if not isinstance(graph, ClaimGraphView):
            raise RelationProofError("relation proof requires one ClaimGraphView")
        self.graph = graph
        self.proof_context = {
            "graph_sha256": graph.view_sha256,
            "state_policy": _plain(state_policy or {}),
        }
        try:
            self.selection_policy = (
                SelectionPolicy(**self.proof_context["state_policy"])
                if self.proof_context["state_policy"] else None)
        except (TypeError, ValueError) as exc:
            raise RelationProofError("state policy is not a sealed SelectionPolicy") from exc
        self.claims: dict[str, dict[str, Any]] = {
            claim.claim_id: claim.resolver_record() for claim in graph.claims
        }
        self.profiles, self.profile_by_key = _profile_map(
            graph.descriptor_records, self.claims
        )
        self.catalog = tuple(sorted(self.profile_by_key))
        self.entity_surfaces: dict[str, set[str]] = defaultdict(set)
        self.alias_support: dict[tuple[str, str], set[str]] = defaultdict(set)
        for alias in graph.entity_aliases:
            normalized = _normal_key(alias.surface)
            self.entity_surfaces[normalized].add(alias.entity_key)
            self.alias_support[(normalized, alias.entity_key)].update(
                alias.supporting_claim_ids)
        chosen = set(active_claim_ids) if active_claim_ids is not None else set(self.claims)
        if not chosen or not chosen.issubset(self.claims):
            raise RelationProofError("active Claim view is empty or references unknown Claims")
        self.active_claim_ids = frozenset(chosen)

        outgoing: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for claim_id in sorted(self.active_claim_ids):
            claim = self.claims[claim_id]
            outgoing[str(claim["subject_key"])].append(
                _edge_row(
                    claim,
                    self.profile_by_key[str(claim["relation_key"])],
                    from_key=str(claim["subject_key"]),
                    projection="direct_claim",
                )
            )
        self._add_descriptor_edges(outgoing)
        self.outgoing = {
            key: tuple(
                sorted(
                    rows,
                    key=lambda row: (
                        row["relation_key"], row["claim_id"],
                        row["projection"], row["from_key"], row["to_key"],
                    ),
                )
            )
            for key, rows in outgoing.items()
        }

    def _add_descriptor_edges(self, outgoing: dict[str, list[dict[str, Any]]]) -> None:
        """Project uniquely addressed inner entities from composite subjects.

        The projection adds no Claim and invents no relation label.  It is a
        query-time edge backed by the same exact Claim witness whose subject
        contains the inner entity as a unique exact subspan.
        """

        for claim_id in sorted(self.active_claim_ids):
            claim = self.claims[claim_id]
            subject = str(claim["subject"])
            subject_key = str(claim["subject_key"])
            tokens = _token_spans(subject)
            candidates: dict[str, tuple[int, int, str]] = {}
            for left_index, (start, _) in enumerate(tokens):
                for right_index in range(left_index, len(tokens)):
                    end = tokens[right_index][1]
                    surface = subject[start:end]
                    keys = self.entity_surfaces.get(_normal_key(surface), set())
                    if len(keys) != 1:
                        continue
                    key = next(iter(keys))
                    support = self.alias_support.get((_normal_key(surface), key), set())
                    if (key == subject_key or len(_normal_key(surface)) < 3
                            or not (support - {claim_id})):
                        continue
                    prior = candidates.get(key)
                    if prior is None or end - start > prior[1] - prior[0]:
                        candidates[key] = (start, end, surface)
            for inner_key, (start, end, surface) in sorted(candidates.items()):
                descriptor = subject[:start] + " <SUBJECT> " + subject[end:]
                edge = _edge_row(
                    claim,
                    self.profile_by_key[str(claim["relation_key"])],
                    from_key=inner_key,
                    projection="composite_subject_projection",
                    descriptor_surface=descriptor,
                )
                if not any(row["edge_id"] == edge["edge_id"] for row in outgoing[inner_key]):
                    outgoing[inner_key].append(edge)

    def _resolve_anchor(
        self, question: str, raw_anchor: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], tuple[dict[str, Any], ...]]:
        if set(raw_anchor) not in (
                {"surface", "start", "end"},
                {"surface", "start", "end", "entity_key"}):
            raise RelationProofError("anchor fields do not match schema")
        surface = str(raw_anchor["surface"])
        asserted = _asserted_exact_span(question, raw_anchor)
        exact_keys = self.entity_surfaces.get(_normal_key(surface), set())
        if asserted is not None and len(exact_keys) == 1:
            key = next(iter(exact_keys))
            return {**asserted, "entity_key": key}, {
                "operation": "exact_anchor",
                "proposed_surface": surface,
                "resolved_surface": asserted["surface"],
                "resolved_entity_key": key,
            }, ()
        spans = [asserted] if asserted is not None else _all_exact_spans(question, surface)
        if len(spans) != 1:
            raise RelationProofError("anchor surface is absent or ambiguous")
        outer = spans[0]
        if asserted is not None and not exact_keys:
            latent_edges = self._latent_anchor_edges(surface)
            if latent_edges:
                key = str(latent_edges[0]["from_key"])
                return {**asserted, "entity_key": key}, {
                    "operation": "composite_subject_anchor",
                    "proposed_surface": surface,
                    "resolved_surface": asserted["surface"],
                    "resolved_entity_key": key,
                    "supporting_descriptor_edge_count": len(latent_edges),
                }, latent_edges
        candidates: list[tuple[int, dict[str, Any], str]] = []
        tokens = _token_spans(surface)
        for left_index, (start, _) in enumerate(tokens):
            for right_index in range(left_index, len(tokens)):
                end = tokens[right_index][1]
                candidate_surface = surface[start:end]
                keys = self.entity_surfaces.get(_normal_key(candidate_surface), set())
                if len(keys) == 1:
                    candidates.append(
                        (
                            end - start,
                            {
                                "surface": question[outer["start"] + start : outer["start"] + end],
                                "start": outer["start"] + start,
                                "end": outer["start"] + end,
                            },
                            next(iter(keys)),
                        )
                    )
        if not candidates:
            raise RelationProofError("anchor has no canonical store subspan")
        longest = max(row[0] for row in candidates)
        winners = {
            (row[1]["start"], row[1]["end"], row[2]): row
            for row in candidates
            if row[0] == longest
        }
        if len(winners) != 1:
            raise RelationProofError("anchor canonical subspan is ambiguous")
        _, span, key = next(iter(winners.values()))
        return {**span, "entity_key": key}, {
            "operation": "canonical_subspan",
            "proposed_surface": surface,
            "resolved_surface": span["surface"],
            "resolved_entity_key": key,
        }, ()

    def _latent_anchor_edges(self, surface: str) -> tuple[dict[str, Any], ...]:
        """Recover a query anchor that exists only inside composite subjects."""

        anchor_key = _normal_key(surface)
        if len(_semantic_tokens(surface) - _ROLE_TOKENS) < 2:
            return ()
        canonical_keys = self.entity_surfaces.get(anchor_key, set())
        compatibility = self.config.allow_unverified_composite_anchor_compatibility
        if len(canonical_keys) != 1 and not compatibility:
            return ()
        canonical_key = next(iter(canonical_keys)) if len(canonical_keys) == 1 else anchor_key
        support = self.alias_support.get((anchor_key, canonical_key), set())
        rows: list[dict[str, Any]] = []
        for claim_id in sorted(self.active_claim_ids):
            claim = self.claims[claim_id]
            subject = str(claim["subject"])
            if _normal_key(subject) == anchor_key:
                continue
            if not (support - {claim_id}) and not compatibility:
                continue
            matches: list[tuple[int, int, str]] = []
            tokens = _token_spans(subject)
            for left_index, (start, _) in enumerate(tokens):
                for right_index in range(left_index, len(tokens)):
                    end = tokens[right_index][1]
                    candidate = subject[start:end]
                    if _normal_key(candidate) == anchor_key:
                        matches.append((start, end, candidate))
            if len(matches) != 1:
                continue
            start, end, candidate = matches[0]
            descriptor = subject[:start] + " <SUBJECT> " + subject[end:]
            rows.append(
                _edge_row(
                    claim,
                    self.profile_by_key[str(claim["relation_key"])],
                    from_key=canonical_key,
                    projection="composite_subject_projection",
                    descriptor_surface=descriptor,
                )
            )
        unique = {str(row["edge_id"]): row for row in rows}
        return tuple(unique[key] for key in sorted(unique))

    def _obligations(
        self, question: str, response: Mapping[str, Any]
    ) -> tuple[dict[str, Any], ...]:
        raw_steps = response["steps"]
        if not isinstance(raw_steps, list) or not raw_steps:
            raise RelationProofError("proposal requires at least one obligation")
        obligations: list[dict[str, Any]] = []
        for index, raw in enumerate(raw_steps):
            if not isinstance(raw, dict) or set(raw) != {
                "direction", "required_relation_keys", "acceptable_relation_keys",
                "cue_spans", "cardinality",
            }:
                raise RelationProofError("proposal obligation fields do not match schema")
            required = raw["required_relation_keys"]
            acceptable = raw["acceptable_relation_keys"]
            if (
                raw["direction"] != "subject_to_value"
                or raw["cardinality"] != "one"
                or not isinstance(required, list)
                or len(required) != 1
                or not isinstance(acceptable, list)
                or not all(isinstance(value, str) and value for value in [*required, *acceptable])
            ):
                raise RelationProofError("proposal obligation is outside runtime cardinality")
            raw_choices = tuple(
                dict.fromkeys(_normal_key(str(value)) for value in [*required, *acceptable])
            )
            catalog_choices = tuple(value for value in raw_choices if value in self.profile_by_key)
            raw_cues = raw["cue_spans"]
            if not isinstance(raw_cues, list) or not raw_cues:
                raise RelationProofError("proposal obligation requires a cue")
            cues = tuple(_question_exact_cue(question, cue) for cue in raw_cues)
            signature_values = [*raw_choices, *[str(cue["surface"]) for cue in cues]]
            signature_tokens = set(_semantic_tokens(*signature_values))
            for relation_key in catalog_choices:
                signature_tokens.update(_profile_tokens(self.profile_by_key[relation_key]))
            obligations.append(
                {
                    "obligation_index": index,
                    "raw_relation_choices": list(raw_choices),
                    "catalog_relation_choices": list(catalog_choices),
                    "cue_spans": [dict(cue) for cue in cues],
                    "semantic_tokens": sorted(signature_tokens),
                }
            )
        return tuple(obligations)

    def _edge_match(
        self, obligation: Mapping[str, Any], edge: Mapping[str, Any]
    ) -> tuple[int, float, str]:
        relation = str(edge["relation_key"])
        raw_choices = set(str(value) for value in obligation["raw_relation_choices"])
        catalog_choices = set(
            str(value) for value in obligation["catalog_relation_choices"]
        )
        if relation in raw_choices or relation in catalog_choices:
            return 0, 1.0, "exact_relation"
        obligation_tokens = set(str(value) for value in obligation["semantic_tokens"])
        edge_tokens = set(str(value) for value in edge["semantic_tokens"])
        intersection = obligation_tokens & edge_tokens
        union = obligation_tokens | edge_tokens
        similarity = len(intersection) / len(union) if union else 0.0
        obligation_roles = obligation_tokens & _ROLE_TOKENS
        edge_roles = edge_tokens & _ROLE_TOKENS
        role_conflict = bool(
            obligation_roles and edge_roles and not obligation_roles & edge_roles
        )
        overlap = (
            len(intersection) / min(len(obligation_tokens), len(edge_tokens))
            if obligation_tokens and edge_tokens
            else 0.0
        )
        if intersection and not role_conflict and overlap >= 0.5:
            return 0, similarity, "strong_store_projection"
        if intersection:
            return self.config.weak_projection_cost, similarity, "weak_store_projection"
        return self.config.substitution_cost, 0.0, "store_path_substitution"

    @staticmethod
    def _state_group(
        entity_key: str, obligation: Mapping[str, Any], tier: str,
    ) -> tuple[str, str]:
        relation_address = "relation-obligation:" + canonical_sha256({
            "obligation_index": obligation["obligation_index"],
            "raw_relation_choices": obligation["raw_relation_choices"],
            "catalog_relation_choices": obligation["catalog_relation_choices"],
            "cue_spans": obligation["cue_spans"],
            "tier": tier,
        })[:24]
        group_id = "state-address:" + canonical_sha256({
            "subject_address": entity_key,
            "relation_address": relation_address,
        })[:24]
        return group_id, relation_address

    def _verify_candidate_group(
        self,
        entity_key: str,
        obligation: Mapping[str, Any],
        tier: str,
        rows: Sequence[tuple[Mapping[str, Any], int, float, str]],
        receipt: CandidateSelectionReceipt,
    ) -> frozenset[str]:
        if self.selection_policy is None:
            raise RelationProofError("candidate selection lacks a sealed state policy")
        group_id, relation_address = self._state_group(entity_key, obligation, tier)
        candidates = tuple(StateCandidate(
            group_id, str(edge["edge_id"]), str(edge["claim_id"]),
            entity_key, relation_address, str(edge["to_key"]),
        ) for edge, _, _, _ in rows)
        expected = select_state_candidates(candidates, self.selection_policy)
        allowed = receipt.selected_candidate_ids_by_group.get(group_id)
        if (allowed is None
                or tuple(allowed)
                != expected.selected_candidate_ids_by_group.get(group_id)):
            raise RelationProofError("candidate selection does not replay under state policy")
        return frozenset(allowed)

    def state_candidates(
        self,
        question_text: str,
        prepared_request: Mapping[str, Any],
        exact_json_response: str | bytes,
    ) -> tuple[StateCandidate, ...]:
        """Expose query-local competing edges for an upstream policy selector."""
        expected_request = prepare_profiled_question_request(question_text, self.profiles)
        if _plain(prepared_request) != expected_request:
            raise RelationProofError("prepared request does not match graph profiles")
        response = _load_response(exact_json_response)
        if (response["schema_id"] != SEMANTIC_PROFILED_QUESTION_RESPONSE_SCHEMA_ID
                or response["request_sha256"] != expected_request["request_sha256"]
                or response["answer_cardinality"] != "one"):
            raise RelationProofError("proposal identity or cardinality mismatch")
        raw_anchors = response["anchors"]
        if (not isinstance(raw_anchors, list) or len(raw_anchors) != 1
                or not isinstance(raw_anchors[0], dict)):
            raise RelationProofError("proof resolver requires exactly one anchor")
        anchor, _, extra = self._resolve_anchor(question_text, raw_anchors[0])
        obligations = self._obligations(question_text, response)
        outgoing: dict[str, Sequence[Mapping[str, Any]]] = dict(self.outgoing)
        if extra:
            key = str(anchor["entity_key"])
            outgoing[key] = tuple((*outgoing.get(key, ()), *extra))
        candidates = {}
        for obligation in obligations:
            for entity_key in sorted(outgoing):
                scored = [
                    (edge, *self._edge_match(obligation, edge))
                    for edge in outgoing.get(entity_key, ())
                ]
                exact = [row for row in scored if row[3] == "exact_relation"]
                strong = [row for row in scored if row[1] == 0]
                tier = "exact_relation" if exact else ("strong_projection" if strong else None)
                rows = exact or strong
                if tier is None:
                    continue
                group_id, relation_address = self._state_group(
                    entity_key, obligation, tier)
                for edge, _, _, _ in rows:
                    candidate = StateCandidate(
                        group_id, str(edge["edge_id"]), str(edge["claim_id"]),
                        entity_key, relation_address, str(edge["to_key"]))
                    candidates[(group_id, candidate.candidate_id)] = candidate
        return tuple(candidates[key] for key in sorted(candidates))

    def _match_edges(
        self,
        entity_key: str,
        obligation: Mapping[str, Any],
        outgoing: Mapping[str, Sequence[Mapping[str, Any]]],
        candidate_selection: CandidateSelectionReceipt | None = None,
    ) -> tuple[tuple[dict[str, Any], int, float, str], ...]:
        scored = [
            (edge, *self._edge_match(obligation, edge))
            for edge in outgoing.get(entity_key, ())
        ]
        exact = [row for row in scored if row[3] == "exact_relation"]
        if exact:
            # Exact relation addresses outrank descriptor projection, but all
            # active Claims at that address remain visible.  State selection is
            # an explicit upstream proof and no record order is interpreted here.
            scored = exact
            if candidate_selection is not None:
                allowed = self._verify_candidate_group(
                    entity_key, obligation, "exact_relation", exact,
                    candidate_selection)
                scored = [row for row in scored if str(row[0]["edge_id"]) in allowed]
        elif candidate_selection is not None:
            strong = [row for row in scored if row[1] == 0]
            if strong:
                allowed = self._verify_candidate_group(
                    entity_key, obligation, "strong_projection", strong,
                    candidate_selection)
                scored = [
                    row for row in scored
                    if row[1] != 0 or str(row[0]["edge_id"]) in allowed
                ]
        return tuple(
            sorted(
                scored,
                key=lambda row: (
                    row[1], -row[2],
                    str(row[0]["edge_id"]),
                ),
            )
        )

    def _search(
        self,
        anchor_key: str,
        obligations: Sequence[Mapping[str, Any]],
        extra_anchor_edges: Sequence[Mapping[str, Any]] = (),
        candidate_selection: CandidateSelectionReceipt | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        outgoing: dict[str, Sequence[Mapping[str, Any]]] = dict(self.outgoing)
        if extra_anchor_edges:
            outgoing[anchor_key] = tuple(
                sorted(
                    [*outgoing.get(anchor_key, ()), *extra_anchor_edges],
                    key=lambda row: (
                        str(row["relation_key"]),
                        str(row["edge_id"]),
                    ),
                )
            )
        counter = 0
        start = {
            "entity_key": anchor_key,
            "obligation_index": 0,
            "path": (),
            "bindings": (),
            "deleted_obligations": (),
            "visited_entities": (anchor_key,),
            "cost": 0,
            "semantic_score": 0.0,
        }
        heap: list[tuple[int, float, int, int, dict[str, Any]]] = []
        heapq.heappush(heap, (0, 0.0, 0, counter, start))
        best_seen: dict[tuple[Any, ...], tuple[int, float]] = {}
        complete: list[dict[str, Any]] = []
        best_complete_cost: int | None = None
        states_popped = 0
        budget_exhausted = False

        while heap:
            cost, negative_score, _, _, state = heapq.heappop(heap)
            if best_complete_cost is not None and cost > best_complete_cost:
                break
            states_popped += 1
            if states_popped > self.config.max_search_states:
                budget_exhausted = True
                break
            if state["obligation_index"] == len(obligations):
                if state["path"]:
                    best_complete_cost = cost if best_complete_cost is None else best_complete_cost
                    complete.append(state)
                continue

            obligation_index = int(state["obligation_index"])
            obligation = obligations[obligation_index]
            entity_key = str(state["entity_key"])
            used_claims = {str(edge["claim_id"]) for edge in state["path"]}

            transitions: list[dict[str, Any]] = []
            if len(state["path"]) < self.config.max_route_hops:
                for edge, edge_cost, similarity, operation in self._match_edges(
                    entity_key, obligation, outgoing, candidate_selection
                ):
                    if (
                        edge["claim_id"] in used_claims
                        or edge["to_key"] in state["visited_entities"]
                    ):
                        continue
                    transitions.append(
                        {
                            **state,
                            "entity_key": edge["to_key"],
                            "obligation_index": obligation_index + 1,
                            "path": (*state["path"], edge),
                            "bindings": (
                                *state["bindings"],
                                {
                                    "edge_id": edge["edge_id"],
                                    "obligation_index": obligation_index,
                                    "operation": operation,
                                    "semantic_similarity": similarity,
                                },
                            ),
                            "visited_entities": (
                                *state["visited_entities"], edge["to_key"]
                            ),
                            "cost": cost + edge_cost,
                            "semantic_score": state["semantic_score"] + similarity,
                        }
                    )
                for edge in outgoing.get(entity_key, ()):
                    if (
                        edge["claim_id"] in used_claims
                        or edge["to_key"] in state["visited_entities"]
                    ):
                        continue
                    transitions.append(
                        {
                            **state,
                            "entity_key": edge["to_key"],
                            "path": (*state["path"], edge),
                            "bindings": (
                                *state["bindings"],
                                {
                                    "edge_id": edge["edge_id"],
                                    "obligation_index": None,
                                    "operation": "connector",
                                    "semantic_similarity": 0.0,
                                },
                            ),
                            "visited_entities": (
                                *state["visited_entities"], edge["to_key"]
                            ),
                            "cost": cost + self.config.connector_cost,
                        }
                    )
            transitions.append(
                {
                    **state,
                    "obligation_index": obligation_index + 1,
                    "deleted_obligations": (
                        *state["deleted_obligations"], obligation_index
                    ),
                    "cost": cost + self.config.deletion_cost,
                }
            )

            for candidate in transitions:
                new_cost = int(candidate["cost"])
                if new_cost > self.config.max_total_cost:
                    continue
                signature = (
                    candidate["entity_key"],
                    candidate["obligation_index"],
                    tuple(edge["edge_id"] for edge in candidate["path"]),
                    candidate["deleted_obligations"],
                )
                score = float(candidate["semantic_score"])
                prior = best_seen.get(signature)
                if prior is not None and (new_cost, -score) >= (prior[0], -prior[1]):
                    continue
                best_seen[signature] = (new_cost, score)
                counter += 1
                heapq.heappush(
                    heap,
                    (
                        new_cost,
                        -score,
                        len(candidate["path"]),
                        counter,
                        candidate,
                    ),
                )

        audit = {
            "states_popped": states_popped,
            "search_budget_exhausted": budget_exhausted,
            "minimum_complete_cost": best_complete_cost,
            "complete_candidate_count_before_semantic_tie_break": len(complete),
        }
        if budget_exhausted:
            return [], audit
        if not complete:
            return [], audit
        best_score = max(float(row["semantic_score"]) for row in complete)
        best = [
            row
            for row in complete
            if math.isclose(float(row["semantic_score"]), best_score, abs_tol=1e-12)
        ]
        audit["maximum_semantic_score_at_minimum_cost"] = best_score
        audit["best_candidate_count"] = len(best)
        return best, audit

    def resolve(
        self,
        question_text: str,
        prepared_request: Mapping[str, Any],
        exact_json_response: str | bytes,
        *,
        candidate_selection: CandidateSelectionReceipt | None = None,
    ) -> dict[str, Any]:
        expected_request = prepare_profiled_question_request(question_text, self.profiles)
        if _plain(prepared_request) != expected_request:
            raise RelationProofError(
                "prepared request does not match question and sealed store profiles"
            )
        response = _load_response(exact_json_response)
        if (
            response["schema_id"] != SEMANTIC_PROFILED_QUESTION_RESPONSE_SCHEMA_ID
            or response["request_sha256"] != expected_request["request_sha256"]
            or response["answer_cardinality"] != "one"
        ):
            raise RelationProofError("proposal identity or cardinality mismatch")
        raw_anchors = response["anchors"]
        if (
            not isinstance(raw_anchors, list)
            or len(raw_anchors) != 1
            or not isinstance(raw_anchors[0], dict)
        ):
            raise RelationProofError("proof resolver requires exactly one anchor")
        anchor, anchor_receipt, extra_anchor_edges = self._resolve_anchor(
            question_text, raw_anchors[0]
        )
        obligations = self._obligations(question_text, response)
        if candidate_selection is not None:
            policy_receipt = self.proof_context["state_policy"].get("receipt_sha256")
            if (not policy_receipt
                    or candidate_selection.policy_receipt_sha256 != policy_receipt):
                raise RelationProofError("candidate selection is not bound to state policy")
        candidates, search = self._search(
            anchor["entity_key"], obligations, extra_anchor_edges, candidate_selection
        )

        endpoint_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for candidate in candidates:
            endpoint_groups[str(candidate["entity_key"])].append(candidate)
        status = "unavailable"
        chosen: dict[str, Any] | None = None
        if endpoint_groups:
            if len(endpoint_groups) == 1:
                status = "certified"
                chosen = min(
                    next(iter(endpoint_groups.values())),
                    key=lambda row: (
                        tuple(edge["relation_key"] for edge in row["path"]),
                        tuple(edge["claim_id"] for edge in row["path"]),
                        tuple(edge["projection"] for edge in row["path"]),
                    ),
                )
            else:
                status = "ambiguous"

        route_edges = [
            {key: value for key, value in edge.items() if key != "semantic_tokens"}
            for edge in (chosen["path"] if chosen else ())
        ]
        receipt: dict[str, Any] = {
            "schema_id": QUERY_LOCAL_PROOF_RECEIPT_SCHEMA_ID,
            "status": status,
            "question_sha256": text_sha256(question_text),
            "request_sha256": expected_request["request_sha256"],
            "proposal_sha256": canonical_sha256(response),
            "store_sha256": self.proof_context["graph_sha256"],
            "state_policy": self.proof_context["state_policy"],
            "state_candidate_selection_sha256": (
                candidate_selection.receipt_sha256 if candidate_selection else None),
            "anchor": anchor,
            "anchor_resolution": anchor_receipt,
            "obligations": [
                {key: value for key, value in row.items() if key != "semantic_tokens"}
                for row in obligations
            ],
            "search": search,
            "endpoint_class_count": len(endpoint_groups),
            "endpoint_keys": sorted(endpoint_groups),
            "proof_path_count": len(candidates),
            "route_edges": route_edges,
            "route_bindings": list(chosen["bindings"]) if chosen else [],
            "deleted_obligation_indexes": (
                list(chosen["deleted_obligations"]) if chosen else []
            ),
            "endpoint_key": str(chosen["entity_key"]) if chosen else None,
            "endpoint_surface": (
                str(chosen["path"][-1]["to_key"]) if chosen else None
            ),
            "config": asdict(self.config),
            "receipt_sha256": "pending",
        }
        if chosen:
            endpoint_claim = self.claims[str(chosen["path"][-1]["claim_id"])]
            receipt["endpoint_surface"] = str(endpoint_claim["value"])
        receipt["receipt_sha256"] = canonical_sha256(
            {key: value for key, value in receipt.items() if key != "receipt_sha256"}
        )
        return receipt

    def prove_relation_path(
        self,
        question_text: str,
        request: Mapping[str, Any],
        *,
        dependency_proof_ids: Sequence[str] = (),
        candidate_selection: CandidateSelectionReceipt | None = None,
    ) -> tuple[VerifiedProof, dict[str, Any]]:
        """Validate one Planner proposal and return a sealed host proof."""
        prepared, response = self._planner_proposal(question_text, request)
        certificate = self.resolve(
            question_text, prepared,
            json.dumps(response, sort_keys=True, ensure_ascii=False, separators=(",", ":")),
            candidate_selection=candidate_selection,
        )
        issues: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for issue in self.graph.observation_issues:
            issues[issue.entity_key].append({
                "observation_id": issue.issue_id,
                "ordinal": issue.ordinal,
            })
        decision = apply_scoped_uncertainty(certificate, issues)
        packet = self.materialize(certificate)
        status = str(decision["status"])
        route = tuple(str(row["claim_id"]) for row in decision.get("route_edges", ()))
        witnesses = tuple(dict.fromkeys(self.graph.claim_map[claim_id].ref for claim_id in route))
        conclusion = ({
            "endpoint_key": decision["endpoint_key"],
            "endpoint_surface": decision["endpoint_surface"],
            "route_claim_ids": route,
        } if status in {"certified", "provisional"} else {
            "disposition": status,
        })
        seed = {
            "capability": "relation_path",
            "snapshot_hash": self.graph.snapshot_hash,
            "question_sha256": text_hash(question_text),
            "certificate_sha256": certificate["receipt_sha256"],
            "status": status,
        }
        proof = seal_proof(VerifiedProof(
            proof_id="proof:" + canonical_hash(seed)[:24],
            capability="relation_path",
            snapshot_hash=self.graph.snapshot_hash,
            question_sha256=text_hash(question_text),
            status=status,
            conclusion=conclusion,
            witness_refs=witnesses if status in {"certified", "provisional"} else (),
            dependency_proof_ids=tuple(dependency_proof_ids),
            policy_receipt_sha256=self.proof_context["state_policy"].get("receipt_sha256"),
            audit={
                "request": _plain(request),
                "active_claim_ids": tuple(sorted(self.active_claim_ids)),
                "candidate_selection": (
                    asdict(candidate_selection) if candidate_selection is not None else None),
                "certificate": certificate,
                "uncertainty_decision": decision,
                "materialized_packet": packet,
                "temporal_scope": request["temporal_scope"],
            },
        ))
        return proof, packet

    def _planner_proposal(
        self,
        question_text: str,
        request: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Bind the public Planner request to the exact legacy-neutral proposal."""
        if (not isinstance(request, Mapping)
                or set(request) != {"anchor", "steps", "answer_cardinality", "temporal_scope"}
                or request.get("answer_cardinality") != "one"
                or not isinstance(request.get("anchor"), Mapping)
                or not isinstance(request.get("steps"), list)
                or not request["steps"]):
            raise RelationProofError("relation proof request fields do not match schema")
        legacy_steps = []
        for raw in request["steps"]:
            if (not isinstance(raw, Mapping)
                    or set(raw) != {"direction", "relation_choices", "cue_spans"}
                    or raw.get("direction") != "subject_to_value"
                    or not isinstance(raw.get("relation_choices"), list)
                    or not isinstance(raw.get("cue_spans"), list)
                    or not raw["cue_spans"]):
                raise RelationProofError("relation proof step fields do not match schema")
            choices = list(dict.fromkeys(str(value) for value in raw["relation_choices"]
                                          if isinstance(value, str) and value.strip()))
            if not choices:
                choices = [str(raw["cue_spans"][0].get("surface", "")).strip()]
            if not choices[0]:
                raise RelationProofError("relation proof step has no relation proposal or cue")
            legacy_steps.append({
                "direction": "subject_to_value",
                "required_relation_keys": choices[:1],
                "acceptable_relation_keys": choices[1:],
                "cue_spans": list(raw["cue_spans"]),
                "cardinality": "one",
            })
        prepared = prepare_profiled_question_request(question_text, self.profiles)
        response = {
            "schema_id": SEMANTIC_PROFILED_QUESTION_RESPONSE_SCHEMA_ID,
            "request_sha256": prepared["request_sha256"],
            "anchors": [dict(request["anchor"])],
            "steps": legacy_steps,
            "answer_cardinality": "one",
        }
        return prepared, response

    def state_candidates_for_request(
        self,
        question_text: str,
        request: Mapping[str, Any],
    ) -> tuple[StateCandidate, ...]:
        """Expose competing query edges for an explicit upstream selector."""
        prepared, response = self._planner_proposal(question_text, request)
        return self.state_candidates(
            question_text,
            prepared,
            json.dumps(response, sort_keys=True, ensure_ascii=False, separators=(",", ":")),
        )

    def materialize(self, certificate: Mapping[str, Any]) -> dict[str, Any]:
        row = _plain(certificate)
        if row.get("schema_id") != QUERY_LOCAL_PROOF_RECEIPT_SCHEMA_ID:
            raise RelationProofError("unexpected proof certificate schema")
        digest = row.get("receipt_sha256")
        if digest != canonical_sha256(
            {key: value for key, value in row.items() if key != "receipt_sha256"}
        ):
            raise RelationProofError("proof certificate hash mismatch")
        if row.get("store_sha256") != self.proof_context["graph_sha256"]:
            raise RelationProofError("proof certificate store mismatch")
        if row.get("status") != "certified":
            return {
                "schema_id": QUERY_LOCAL_PROOF_PACKET_SCHEMA_ID,
                "status": row.get("status"),
                "complete": False,
                "answer": None,
                "route_claim_ids": [],
                "route_edges": [],
                "exact_witnesses": [],
                "certificate_sha256": digest,
            }
        edges = row.get("route_edges")
        if not isinstance(edges, list) or not edges:
            raise RelationProofError("certified proof lacks route edges")
        prior_to = None
        witnesses: list[dict[str, Any]] = []
        route_claim_ids: list[str] = []
        for index, edge in enumerate(edges):
            claim_id = str(edge["claim_id"])
            claim = self.claims.get(claim_id)
            if claim is None or claim_id not in self.active_claim_ids:
                raise RelationProofError("proof edge is not an active exact Claim")
            if str(edge["to_key"]) != str(claim["value_key"]):
                raise RelationProofError("proof edge target is not Claim-grounded")
            projection = str(edge["projection"])
            if projection == "direct_claim":
                if str(edge["from_key"]) != str(claim["subject_key"]):
                    raise RelationProofError("direct proof edge subject mismatch")
            elif projection == "composite_subject_projection":
                # from_key is canonical rather than a display surface; verify by
                # recomputing the already sealed descriptor edge identity.
                expected = {
                    candidate["edge_id"]
                    for candidate in [
                        *self.outgoing.get(str(edge["from_key"]), ()),
                        *self._latent_anchor_edges(str(edge["from_key"])),
                    ]
                    if candidate["claim_id"] == claim_id
                    and candidate["projection"] == projection
                }
                if str(edge["edge_id"]) not in expected:
                    # Canonical keys need not themselves be observed surfaces;
                    # edge-id membership is the exact projection proof.
                    raise RelationProofError("descriptor proof edge is not reproducible")
            else:
                raise RelationProofError("unknown proof edge projection")
            if prior_to is not None and prior_to != str(edge["from_key"]):
                raise RelationProofError("proof edge join is broken")
            witness = _plain(claim["exact_witness"])
            if text_sha256(str(witness["exact_text"])) != witness["exact_text_sha256"]:
                raise RelationProofError("proof exact witness hash mismatch")
            prior_to = str(edge["to_key"])
            if claim_id not in route_claim_ids:
                route_claim_ids.append(claim_id)
            witnesses.append(
                {
                    "step_index": index,
                    "claim_id": claim_id,
                    "record_id": claim["record_id"],
                    "serial": claim["serial"],
                    "exact_text": witness["exact_text"],
                    "exact_text_sha256": witness["exact_text_sha256"],
                }
            )
        endpoint_claim = self.claims[str(edges[-1]["claim_id"])]
        if (
            str(row["endpoint_key"]) != str(edges[-1]["to_key"])
            or str(row["endpoint_surface"]) != str(endpoint_claim["value"])
        ):
            raise RelationProofError("proof endpoint is not Claim-grounded")
        packet: dict[str, Any] = {
            "schema_id": QUERY_LOCAL_PROOF_PACKET_SCHEMA_ID,
            "status": "certified",
            "complete": True,
            "answer": row["endpoint_surface"],
            "endpoint_key": row["endpoint_key"],
            "route_claim_ids": route_claim_ids,
            "route_edges": edges,
            "exact_witnesses": witnesses,
            "certificate_sha256": digest,
            "packet_sha256": "pending",
        }
        packet["packet_sha256"] = canonical_sha256(
            {key: value for key, value in packet.items() if key != "packet_sha256"}
        )
        return packet


def verify_relation_path_proof(
    proof: VerifiedProof,
    graph: ClaimGraphView,
    question: str,
    *,
    selection_policy: SelectionPolicy | None = None,
) -> bool:
    """Replay the public request, active view, selector receipt and certificate."""
    if proof.capability != "relation_path":
        return False
    try:
        audit = proof.audit
        request = audit["request"]
        active_claim_ids = audit["active_claim_ids"]
        config = RelationProofConfig(**audit["certificate"]["config"])
        if proof.policy_receipt_sha256 is None:
            policy_row = None
            if selection_policy is not None:
                return False
        else:
            if (selection_policy is None
                    or selection_policy.receipt_sha256 != proof.policy_receipt_sha256):
                return False
            policy_row = asdict(selection_policy)
        raw_selection = audit.get("candidate_selection")
        candidate_selection = None
        if raw_selection is not None:
            candidate_selection = CandidateSelectionReceipt(
                policy_receipt_sha256=raw_selection["policy_receipt_sha256"],
                selected_candidate_ids_by_group={
                    key: tuple(values) for key, values
                    in raw_selection["selected_candidate_ids_by_group"].items()
                },
                competing_candidate_ids_by_group={
                    key: tuple(values) for key, values
                    in raw_selection["competing_candidate_ids_by_group"].items()
                },
                receipt_sha256=raw_selection["receipt_sha256"],
            )
        resolver = RelationProofResolver(
            graph,
            active_claim_ids=active_claim_ids,
            state_policy=policy_row,
            config=config,
        )
        replay, packet = resolver.prove_relation_path(
            question,
            request,
            dependency_proof_ids=proof.dependency_proof_ids,
            candidate_selection=candidate_selection,
        )
    except (KeyError, TypeError, ValueError):
        return False
    # JSON persistence changes tuples to lists, while the proof seal already
    # defines canonical content equality. Compare every field under that seal.
    return (canonical_hash(asdict(replay)) == canonical_hash(asdict(proof))
            and canonical_hash(packet) == canonical_hash(audit.get("materialized_packet")))


def apply_scoped_uncertainty(
    certificate: Mapping[str, Any],
    unresolved_by_entity: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Apply ``latest_observed`` uncertainty only to proof-relevant edges."""

    source = _plain(certificate)
    if source.get("schema_id") != QUERY_LOCAL_PROOF_RECEIPT_SCHEMA_ID:
        raise RelationProofError("unexpected proof certificate schema")
    if source.get("receipt_sha256") != canonical_sha256(
        {key: value for key, value in source.items() if key != "receipt_sha256"}
    ):
        raise RelationProofError("proof certificate hash mismatch")
    normalized: dict[str, tuple[dict[str, Any], ...]] = {}
    for raw_key, raw_rows in unresolved_by_entity.items():
        key = _normal_key(str(raw_key))
        rows: list[dict[str, Any]] = []
        for raw in raw_rows:
            if not isinstance(raw, Mapping) or set(raw) != {"observation_id", "ordinal"}:
                raise RelationProofError("unresolved observation fields do not match schema")
            observation_id = str(raw["observation_id"])
            ordinal = raw["ordinal"]
            if ordinal is not None and (type(ordinal) is not int or ordinal < 0):
                raise RelationProofError("unresolved ordinal must be non-negative or null")
            rows.append({"observation_id": observation_id, "ordinal": ordinal})
        normalized[key] = tuple(rows)

    dominated: dict[str, dict[str, Any]] = {}
    potential: dict[str, dict[str, Any]] = {}
    for edge in source.get("route_edges", ()):
        selected_ordinal = int(edge["serial"]) if edge.get("order_declared") else None
        relevant_keys = {
            _normal_key(str(edge["from_key"])),
            _normal_key(str(edge["claim_subject_key"])),
        }
        for key in relevant_keys:
            for observation in normalized.get(key, ()):
                row = {
                    **observation,
                    "matched_entity_key": key,
                    "selected_claim_id": edge["claim_id"],
                    "selected_claim_ordinal": selected_ordinal,
                    "selected_relation_key": edge["relation_key"],
                }
                ordinal = observation["ordinal"]
                if (selected_ordinal is not None and ordinal is not None
                        and ordinal < selected_ordinal):
                    dominated.setdefault(observation["observation_id"], row)
                else:
                    potential.setdefault(observation["observation_id"], row)
    status = str(source.get("status"))
    if status == "certified" and potential:
        status = "provisional"
    decision: dict[str, Any] = {
        "schema_id": QUERY_LOCAL_PROOF_DECISION_SCHEMA_ID,
        "status": status,
        "proof_status_before_uncertainty": source.get("status"),
        "state_policy": source.get("state_policy"),
        "endpoint_key": source.get("endpoint_key"),
        "endpoint_surface": source.get("endpoint_surface"),
        "route_edges": source.get("route_edges", []),
        "dominated_older_unresolved": sorted(
            dominated.values(), key=lambda row: row["observation_id"]
        ),
        "potential_competing_unresolved": sorted(
            potential.values(), key=lambda row: row["observation_id"]
        ),
        "certificate_sha256": source.get("receipt_sha256"),
        "policy": (
            "query-local exact entity mention; older observations are dominated; "
            "same-age, newer, or unorderable observations make the proof provisional"
        ),
        "receipt_sha256": "pending",
    }
    decision["receipt_sha256"] = canonical_sha256(
        {key: value for key, value in decision.items() if key != "receipt_sha256"}
    )
    return decision


__all__ = [
    "QUERY_LOCAL_PROOF_DECISION_SCHEMA_ID",
    "QUERY_LOCAL_PROOF_PACKET_SCHEMA_ID",
    "QUERY_LOCAL_PROOF_RECEIPT_SCHEMA_ID",
    "RelationProofConfig",
    "RelationProofError",
    "RelationProofResolver",
    "apply_scoped_uncertainty",
    "verify_relation_path_proof",
]
