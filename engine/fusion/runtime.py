"""A common source/need/tool loop with independently removable topologies."""
from __future__ import annotations

from collections import defaultdict
from bisect import bisect_left
from dataclasses import asdict, dataclass, field, replace
import re
from typing import Mapping

from .claim_graph import build_claim_graph_view
from .construction import (batch_windows, construction_plan, observation_receipt,
                           observation_vocabulary, VOCABULARY_INSTRUCTION)
from .contracts import (Claim, DerivedUnit, ReadEvidence, RelationProposal, Snapshot,
                        SourceEvidence, StatePolicyReceipt, ToolResult, VerifiedProof,
                        canonical_hash, text_hash)
from .family import FamilyCatalog, SUPPORTED_RELATION_KINDS
from .evidence_scheduler import EvidenceCandidate, schedule_evidence_reads
from .fc_kernel_adapter import FCStateAdapter
from .owner import AROwnerKernel, ReadBudget, compile_shared_space
from .obligations import (AnswerEquivalence, EvidenceContribution, EvidenceDismissal,
                          EvidenceObligation, ObligationLedger,
                          ProgressiveObligationLedger)
from .proofs import (SUPPORTING_PROOF_STATUSES, dependency_closure, verify_proof)
from .relation_proof import (RelationProofConfig, RelationProofError,
                             RelationProofResolver, verify_relation_path_proof)
from .semantic import (CallFailure, SearchInterrupted, SearchBudgetExhausted, OBSERVE_INSTRUCTION, SemanticBackend, SemanticRequest,
                       bind_observation)
from .synthesis import EvidenceSynthesisTool
from .source_structure import recover_source_structure
from .state_resolution import (SelectionPolicy, StateSelectionResolver,
                               select_state_candidates,
                               selection_policy_from_source_order,
                               verify_state_selection_proof)
from .temporal import (ground_temporal_constraint,
                       verify_temporal_constraint_proof)
from .tooling import ToolRegistry, ToolSpec
from .reader_admission import admit as admit_reader, failure_result
from .query_grounding import QueryGrounding, GROUNDING_INSTRUCTION
from . import query_operands
from .memory_content import ContentReads, NOTE_RULE
from .owner_memory import OwnerMemory, OwnerReads
from .query_delivery import QueryDelivery, DELIVERY_INSTRUCTION, compact_support, obligation_scope
from .residual import ResidualController, residual_scope, semantic_state, prerequisite_signature


READER_ABSTENTION = "Unable to determine from the available evidence."
READER_PROTOCOL_FAILURE = "No answer was produced because the Reader response was invalid."
ANSWER_STATUSES = frozenset({"answered", "abstained", "system_error"})


def totalize_reader_response(response) -> dict[str, object]:
    """Make every completed Reader call produce one nonempty typed outcome.

    Provider exceptions are totalized by answer() with evidence and retry metadata.
    This function handles only a completed call whose
    visible response violates or partially implements the answer protocol.
    """
    if not isinstance(response, Mapping):
        return {
            "answer": READER_PROTOCOL_FAILURE,
            "answer_status": "system_error",
            "answer_reason": "invalid_reader_object",
        }
    answer = response.get("answer")
    declared_status = response.get("answer_status")
    if not isinstance(answer, str) or not answer.strip():
        if declared_status == "abstained":
            return {
                "answer": READER_ABSTENTION,
                "answer_status": "abstained",
                "answer_reason": "reader_abstained_without_text",
            }
        return {
            "answer": READER_PROTOCOL_FAILURE,
            "answer_status": "system_error",
            "answer_reason": "missing_or_empty_answer",
        }
    normalized = dict(response)
    normalized["answer"] = answer.strip()
    if declared_status is not None and declared_status not in ANSWER_STATUSES:
        normalized["answer_status"] = "answered"
        normalized["answer_reason"] = "invalid_status_defaulted"
    return normalized


@dataclass(frozen=True)
class FusionConfig:
    owner_annotations: bool = False
    hierarchical_owner: bool = True
    family: bool = True
    recover_source_structure: bool = False
    preserve_source_partition: bool = False
    progressive_control: bool = False
    progressive_contestable_closure: bool = True
    marginal_evidence_scheduling: bool = True
    operator_tool_alignment: bool = True
    operator_alignment_activation_boundary: bool = True
    query_contract_bindings: bool = False
    require_complete_ingest: bool = False
    ingest_chunk_chars: int = 16000
    observation_window_chars: int = 1500
    observation_batch_items: int = 32
    construction_waves: bool = False
    observation_workers: int = 4
    max_ingest_calls: int = 128
    max_relation_pairs: int = 64
    max_rounds: int = 4
    max_owner_visits: int = 32
    owner_visits_per_locate: int = 8
    owner_routes_per_step: int = 1
    max_evidence: int = 24
    max_read_bytes: int = 32000
    max_read_tokens: int = 8192
    reads_per_locate: int = 4
    initial_reads_per_obligation: int = 2
    reads_per_collect: int = 8
    owner_flat_fallback_after_no_progress: int = 2
    relation_max_hops: int = 6
    relation_max_search_states: int = 16384
    relation_max_total_cost: int = 12
    relation_weak_projection_cost: int = 1
    relation_connector_cost: int = 2
    relation_deletion_cost: int = 2
    relation_substitution_cost: int = 3
    relation_unverified_composite_anchor_compatibility: bool = False
    legacy_state_tool_compatibility: bool = False
    stage_specific_delivery: bool = False
    residual_convergence: bool = False
    residual_model_tokens: int = 196608
    residual_model_calls: int = 12
    residual_atomic_tokens: int = 4096

    def __post_init__(self):
        boolean_fields = {
            "owner_annotations",
            "hierarchical_owner", "family", "progressive_control",
            "recover_source_structure", "preserve_source_partition",
            "progressive_contestable_closure", "marginal_evidence_scheduling",
            "operator_tool_alignment", "operator_alignment_activation_boundary",
            "query_contract_bindings",
            "require_complete_ingest",
            "construction_waves",
            "relation_unverified_composite_anchor_compatibility",
            "legacy_state_tool_compatibility",
            "stage_specific_delivery", "residual_convergence",
        }
        values = asdict(self)
        if (any(type(values[name]) is not bool for name in boolean_fields)
                or any(type(value) is not int or value <= 0
                       for name, value in values.items() if name not in boolean_fields)):
            raise ValueError("fusion bounds must be positive")
        if self.observation_workers > 16:
            raise ValueError('observation_workers must be at most 16')
        self.relation_proof_config().validate()

    def relation_proof_config(self) -> RelationProofConfig:
        return RelationProofConfig(
            max_route_hops=self.relation_max_hops,
            max_search_states=self.relation_max_search_states,
            max_total_cost=self.relation_max_total_cost,
            weak_projection_cost=self.relation_weak_projection_cost,
            connector_cost=self.relation_connector_cost,
            deletion_cost=self.relation_deletion_cost,
            substitution_cost=self.relation_substitution_cost,
            allow_unverified_composite_anchor_compatibility=(
                self.relation_unverified_composite_anchor_compatibility),
        )


@dataclass(frozen=True)
class QueryPacket:
    evidence: tuple[ReadEvidence, ...]
    open_needs: tuple[str, ...]
    trace: tuple[Mapping[str, object], ...]
    stop_reason: str
    snapshot_hash: str
    question_sha256: str
    planner_claimed_sufficient: bool
    relations: tuple[Mapping[str, object], ...] = ()
    state_proofs: tuple[Mapping[str, object], ...] = ()
    obligations: tuple[Mapping[str, object], ...] = ()
    derived_units: tuple[DerivedUnit, ...] = ()
    verified_proofs: tuple[VerifiedProof, ...] = ()
    terminal_state: str = "legacy"
    answer_card: Mapping[str, object] = field(default_factory=dict)
    support_summary: Mapping[str, object] = field(default_factory=dict)
    operator_lifecycle: Mapping[str, object] = field(default_factory=dict)
    memory_notes: tuple[Mapping[str, object], ...] = ()
    memory_content_sha256: str = ''


PLAN_INSTRUCTION = """Choose the next operation for an unresolved evidence obligation.
Return JSON {needs:[short missing-evidence descriptions],
action:{obligation_id,tool,args}}. Use only obligation IDs and tools listed in the
payload. Tool schemas are dynamically registered capabilities, not task categories.
New exact spans do not automatically satisfy an obligation. Inspect their content
before deciding progress. After locate has exposed relevant evidence, use collect to
broaden exact-source coverage for a list, count, aggregation, comparison, or multi-part
request; use expand for
incident cross-record relations, ground_temporal_constraints for a deterministic
time constraint, select_state for an explicit-authority state view,
prove_relation_path for an ordered relationship chain, and
evidence_synthesis for an answer that needs combination, semantic identification,
aggregation, explanation, or a best-supported relationship. Rewrite locate around the
specific missing entity or relation; do not repeat broad locate calls merely because
they return different spans. Evidence synthesis is a reduce operation, not a substitute
for finding missing source records. Do not select it while a required source fact is
still missing. For a list, count, aggregation, comparison, or multi-part request, search
the distinct missing parts first and do not treat a partial derived unit as closure.
You may switch tools across rounds. To finish, set needs=[] only when the supplied
exact evidence or provenance-bound derived units support every question part.
Otherwise retain the missing needs. Do not invent source handles, evidence IDs,
obligation IDs, or tool names. Tool failure preserves earlier valid evidence."""


QUESTION_CONTRACT_INSTRUCTION = """Propose contract={obligations:[{key,description,question_spans,
answer_slot,cardinality,required_operators,dependencies,essential}]}. question_spans
must contain surface,start,end and copy exact substrings and offsets from the original
question. cardinality is one, many, all, or count; count means counting a set of records,
not merely returning one number. required_operators are the minimal transformations the
answer itself needs: identity for semantic identification beyond a literal answer span,
relation for an ordered multi-record path, temporal for date/order/duration computation,
state for selection among explicitly ordered versions, aggregate for count/sum/comparison
over multiple facts, and inference for a conclusion composed from evidence. Leave the list
empty when one exact passage can directly answer. The host locks the first valid contract;
if contract_error is present, repair that exact schema error on the next round and never
rewrite a locked contract."""


LEGACY_PROGRESSIVE_PLAN_INSTRUCTION = """Choose the next evidence operation for the original question.
Return one JSON object with optional contract and required action. Do not assess evidence
in this response; newly read evidence is handled by a separate settlement step.
""" + QUESTION_CONTRACT_INSTRUCTION + """
Choose action={obligation_id,tool,args} for one host-listed deficit. locate, collect,
expand, proof tools, and evidence_synthesis are reusable capabilities rather than task
categories. Candidate hypotheses may guide a query but never replace a deficit. Use
request_finish when the best supported answer is stable or further bounded search is
unlikely to change it. A finish request with an unresolved essential deficit is deferred
while another bounded action remains. The host, not this response, decides the terminal
state. Do not invent source handles, evidence IDs, obligation IDs, slots, proofs,
DerivedUnits, or tool names."""


PROGRESSIVE_PLAN_INSTRUCTION = """Choose the next evidence operation for the original question.
Return one JSON object with optional contract and required action. Do not assess evidence
in this response; newly read evidence is handled by a separate settlement step.
""" + QUESTION_CONTRACT_INSTRUCTION + """
Choose action={obligation_id,tool,args} using a tool listed in
that obligation's operator_plan. Acquisition tools locate, collect, and expand find source
records; operator-bound tools fill only their declared operators. Every remaining required
operator must be completed before request_finish can verify the answer. Candidate hypotheses
may guide a query but never replace a deficit. Use request_finish when the best supported
answer is stable or further bounded search is unlikely to change it. The host, not this
response, decides the terminal state. Do not invent source handles, evidence IDs,
obligation IDs, slots, proofs, DerivedUnits, or tool names."""


PROGRESSIVE_SETTLE_INSTRUCTION = """Settle newly read exact evidence against the locked
question obligations. Return one JSON object with contributions, dismissals, and optional
equivalences. equivalences=[{obligation_id,values,witnesses,reason}] may group two or more
exact answer strings already in this obligation (including this response's contributions)
only when they express the SAME answer with the same scope, identity, time and quantity.
Bind the assessment to visible eN witnesses. Preserve genuinely different alternatives;
never equate a partial answer with a complete one or erase a contradiction. Original
values and evidence remain recorded; this is a semantic assessment, not a new fact.
contributions=[{obligation_id,polarity,candidate_value,filled_slots,witnesses,derived_id,
verified_proof_id}], where polarity is supports or contradicts and witnesses use visible
eN handles. A contribution must state the smallest candidate value supported by its exact
witnesses. Do not claim temporal, state, or relation slots without the corresponding
verified proof, or aggregate/inference slots without a listed DerivedUnit.
dismissals=[{obligation_id,witnesses,reason}] may account for pending evidence only when
it is semantically irrelevant to that obligation. A competing value, older/newer value,
different list member, or evidence bearing on completeness is not irrelevant. Assess each
listed pending handle exactly once when the evidence permits; leave it pending rather than
guessing when its role is unclear. Do not choose a tool, request finish, rewrite the
contract, or invent handles, obligation IDs, slots, proofs, or DerivedUnits."""


TOOL_SCOPE_SETTLE_INSTRUCTION = """Also assess the supplied tool results, even when no raw
evidence is pending. For a contribution using a proof or DerivedUnit, provide coverage, reason, and
remaining_requirements. Compare the actual request and conclusion with the locked
obligation's question spans, referents, relations, scope, and cardinality. A valid proof
certifies its requested operation; it does not certify that the request answers this
obligation. coverage=complete means the listed filled_slots are fully supported; explain
the match in reason and use remaining_requirements=[]. coverage=partial means useful
evidence with a remaining gap: use
filled_slots=[], candidate_value=null, and name the gap in remaining_requirements.
coverage=irrelevant also uses empty slots and no candidate; explain the mismatch.
Source witnesses may still support a separate ordinary evidence contribution. A single
result or a true premise does not establish an exhaustive set or the requested conclusion."""


class FusionMemory:
    def __init__(self, frozen, backend: SemanticBackend, config: FusionConfig | None = None):
        self.frozen = frozen
        self.backend = backend
        self.config = config or FusionConfig()
        self.owner = AROwnerKernel(frozen, owner_enabled=self.config.hierarchical_owner)
        encoding = frozen.ar("ar_p006_pair_family")._ENCODING
        self.token_counter = lambda text: len(encoding.encode(text, disallowed_special=()))
        self.state_adapter = (FCStateAdapter(frozen)
                              if self.config.legacy_state_tool_compatibility else None)
        self.snapshot = None
        self.indexes = {}
        self.ingest_receipt = {}
        self.projection = None
        self.claim_graph = None
        self.selection_policy = None
        self.state_selector = None
        self.owner_space = {}

    def _source_chunks(self, source):
        """Prefer declared turns and sentence ends; overlap unavoidable long cuts."""
        text, limit = source.raw_text, min(self.config.ingest_chunk_chars,
                                         self.config.observation_window_chars)
        natural = {m.end() for m in re.finditer(r"\n\s*\n|[.!?](?:\s+|$)", text)}
        natural.update(turn.end for turn in source.declared_metadata.turns)
        natural.add(len(text))
        chunks, start = [], 0
        while start < len(text):
            upper = min(start + limit, len(text))
            ends = [end for end in natural if start < end <= upper]
            end = max(ends) if ends else upper
            chunks.append((start, end))
            if end == len(text):
                break
            # Preserve the context at hard cuts, without changing source offsets.
            start = end if ends else end - min(limit-1, 512, max(1, limit // 4))
        return chunks

    def _construction_batches(self, sources):
        return batch_windows(sources, self._source_chunks,
                             max_chars=self.config.ingest_chunk_chars,
                             max_items=self.config.observation_batch_items)

    def plan_ingest(self, sources):
        """Provider-free preflight using exactly the execution window builder."""
        if not sources or len({s.key for s in sources}) != len(sources):
            raise ValueError("ingest needs unique nonempty sources")
        if self.config.recover_source_structure:
            sources = tuple(recover_source_structure(s, self.frozen) for s in sources)
        return construction_plan(self._construction_batches(sources),
            call_cap=self.config.max_ingest_calls, family=self.config.family)

    def ingest(self, sources: tuple[SourceEvidence, ...], *,
               state_policy: StatePolicyReceipt | None = None,
               selection_policy: SelectionPolicy | None = None) -> Snapshot:
        if not sources or len({s.key for s in sources}) != len(sources):
            raise ValueError("ingest needs unique nonempty sources")
        if state_policy is not None and selection_policy is not None:
            raise ValueError("ingest accepts one explicit selection policy boundary")
        if selection_policy is not None and not isinstance(selection_policy, SelectionPolicy):
            raise ValueError("selection policy must be a sealed shared policy")
        input_sources = {source.key: source for source in sources}
        if self.config.recover_source_structure:
            sources = tuple(recover_source_structure(source, self.frozen)
                            for source in sources)
        batches = self._construction_batches(sources)
        plan = construction_plan(batches, call_cap=self.config.max_ingest_calls,
                                 family=self.config.family)
        if self.config.construction_waves and not callable(getattr(self.backend, 'complete_many', None)):
            raise ValueError('construction_waves_require_a_bounded_batch_backend')
        if self.config.require_complete_ingest and not plan['fits_call_cap']:
            raise ValueError('construction_call_cap_insufficient:required=' +
                             str(plan['max_calls_required']) + ':configured=' +
                             str(self.config.max_ingest_calls))
        # Enrichment supplies evidence annotations, not an implicit repartition
        # request. Keep input-declared geometry for routing/ranking/exact reads;
        # attach the enriched source for Claim and Reader provenance instead.
        indexes = {s.key: replace(self.owner.build_source(
            input_sources[s.key] if self.config.preserve_source_partition else s),
            source=s) for s in sources}
        indexes, owner_space = compile_shared_space(indexes, self.frozen)
        claims, errors, inspected = [], [], defaultdict(int)
        self._pair_receipt = {}
        required, calls = {}, 0
        observation_windows, observation_bindings = [], []
        failed_units, failed_refs = [], []
        for batch in batches:
            for source, _, _ in batch:
                required[source.key] = required.get(source.key, 0) + 1
        def request_for(batch, vocabulary):
            handles = {f"s{index}": source for index, (source, _, _) in enumerate(batch)}
            bounds = {f"s{index}": (start, end) for index, (_, start, end) in enumerate(batch)}
            instruction = (OBSERVE_INSTRUCTION + '\n' + VOCABULARY_INSTRUCTION
                           if self.config.construction_waves else OBSERVE_INSTRUCTION)
            return SemanticRequest("observe", instruction,
                {"sources": [{"source": key, "text": source.raw_text[bounds[key][0]:bounds[key][1]],
                              "source_id": source.source_id, "source_version": source.source_version,
                              "source_start": bounds[key][0],
                              "declared_metadata": asdict(source.metadata_for_ref(source.ref(*bounds[key])))}
                             for key, source in handles.items()],
                 **vocabulary, "query_blind": True})

        def observe_batches():
            width = self.config.observation_workers if self.config.construction_waves else 1
            admitted = batches[:self.config.max_ingest_calls]
            # One ordinary first batch establishes shared naming examples;
            # subsequent independent batches use that frozen wave vocabulary.
            ranges = ([(0, 1)] + [(i, i+width) for i in range(1, len(admitted), width)]
                      if self.config.construction_waves and admitted else
                      [(i, i+1) for i in range(len(admitted))])
            for start, end in ranges:
                wave = admitted[start:end]
                vocabulary = (observation_vocabulary(claims, wave) if self.config.construction_waves else
                    {'known_keys': sorted({key for claim in claims for key in
                         (claim.subject_key, claim.relation_key, claim.value_key)})[:128]})
                requests = tuple(request_for(batch, vocabulary) for batch in wave)
                partial = getattr(self.backend, 'complete_many_results', None)
                responses = (partial(requests, workers=width) if callable(partial) else
                             self.backend.complete_many(requests, workers=width)
                             if self.config.construction_waves else
                             (self.backend.complete(requests[0]),))
                if len(responses) != len(wave):
                    raise ValueError('construction_wave_response_count_mismatch')
                yield from zip(wave, responses)

        for batch, response in observe_batches():
            handles = {f"s{index}": source for index, (source, _, _) in enumerate(batch)}
            bounds = {f"s{index}": (start, end) for index, (_, start, end) in enumerate(batch)}
            calls += 1
            if isinstance(response, CallFailure):
                if response.global_stop or response.details.get('admission_stop'):
                    raise response
                refs = [asdict(source.ref(start, end)) for source, start, end in batch]
                failed_refs.extend(refs)
                failed_units.append({'stage': 'observe', 'call': calls, 'reason': str(response),
                    'details': response.details, 'refs': refs, 'retry_requires_approval': True})
                errors.append('construction_unit_failed:' + str(response))
                continue
            binding_rows = []
            bound, complete, rejected = bind_observation(handles, response, bounds,
                                                        binding_rows=binding_rows)
            observed = observation_receipt(handles, bounds, response, bound, rejected,
                                            call=calls, binding_rows=binding_rows)
            observation_windows.extend(observed['windows'])
            observation_bindings.extend({'call': calls, **row} for row in binding_rows)
            errors.extend(rejected)
            for key in complete:
                inspected[key] += 1
            claims.extend(replace(claim, owner_id=indexes[claim.ref.source_key].owner_for_ref(claim.ref))
                          for claim in bound)
        if calls < len(batches):
            errors.append('ingest_call_budget_exhausted')
        undelivered_refs = failed_refs + [asdict(source.ref(start, end)) for batch in batches[calls:]
                                         for source, start, end in batch]
        from .availability import restrict_sources, is_available, coverage
        if undelivered_refs:
            sources = restrict_sources(sources, undelivered_refs)
            restricted = {s.key: s for s in sources}
            indexes = {s.key: self.owner.build_source(s) for s in sources}
            indexes, owner_space = compile_shared_space(indexes, self.frozen)
            # Keep observation-time owner IDs through relation replay. Rebind
            # query routing only after those exact historical inputs are consumed.
            claims = [c for c in claims if is_available(restricted[c.ref.source_key], c.ref)]
        source_coverage = coverage(sources)
        claims = tuple({claim.claim_id: claim for claim in claims}.values())
        snapshot = Snapshot(sources, claims, complete_source_keys=tuple(
            key for key in required if inspected[key] == required[key]))
        proposals = []
        relation_observation = {'status': 'disabled' if not self.config.family
                                else 'call_cap_exhausted', 'calls': 0}
        # Only Family formation may request pair semantics. Off never builds its sidecar.
        if self.config.family and calls < self.config.max_ingest_calls:
            pairs = self._candidate_pairs(claims)
            relation_observation['status'] = 'no_candidates'
            if pairs:
                by_id = snapshot.claim_map
                relation_request = SemanticRequest("relate",
                    "Inspect candidate claim pairs using both original quotes. Return JSON "
                    "{relations:[{left,right,kind}]}. Either endpoint may be left: direction must "
                    "follow the evidence, not the presentation order. Kinds: join,same_entity,supports,"
                    "contradicts,supersedes,predicate_alias. Similarity alone is not a relation. "
                    "supersedes needs explicit replacement evidence. No query is available.",
                    {"pairs": [{"left": left, "right": right,
                                "left_quote": snapshot.read(by_id[left].ref),
                                "right_quote": snapshot.read(by_id[right].ref),
                                "left_claim": asdict(by_id[left]), "right_claim": asdict(by_id[right]),
                                "left_metadata": asdict(snapshot.source_map[by_id[left].ref.source_key].metadata_for_ref(by_id[left].ref)),
                                "right_metadata": asdict(snapshot.source_map[by_id[right].ref.source_key].metadata_for_ref(by_id[right].ref))}
                               for left, right in pairs]})
                calls += 1
                relation_observation = {'status': 'completed', 'calls': 1,
                                        'candidate_pairs': len(pairs)}
                try:
                    response = self.backend.complete(relation_request)
                except CallFailure as exc:
                    if exc.global_stop or exc.details.get('admission_stop'):
                        raise
                    relation_observation.update(status='failed', reason=str(exc))
                    failed_units.append({'stage': 'relate', 'call': calls, 'reason': str(exc),
                        'details': exc.details, 'retry_requires_approval': True})
                    errors.append('construction_unit_failed:' + str(exc))
                    response = None
                relation_rows = response.get("relations", []) if isinstance(response, Mapping) else []
                if not isinstance(relation_rows, list):
                    relation_rows = []
                    errors.append("invalid_relation_list")
                for row in relation_rows:
                    try:
                        left, right = row["left"], row["right"]
                        if (left, right) not in pairs and (right, left) not in pairs:
                            raise ValueError("relation outside admitted candidate pairs")
                        if row["kind"] not in SUPPORTED_RELATION_KINDS:
                            raise ValueError("unsupported relation kind")
                        if row["kind"] in {"join", "directed_join"} and by_id[left].value_key != by_id[right].subject_key:
                            raise ValueError("join keys do not match; resolve identity first")
                        proposals.append(RelationProposal(row["kind"], left, right,
                                                          (by_id[left].ref, by_id[right].ref)))
                    except (TypeError, ValueError, KeyError) as exc:
                        errors.append(str(exc))
        if undelivered_refs:
            claims = tuple(replace(c, owner_id=indexes[c.ref.source_key].owner_for_ref(c.ref))
                           for c in claims)
        snapshot = replace(snapshot, claims=claims, relation_proposals=tuple(proposals))
        families = FamilyCatalog.build(snapshot, enabled=self.config.family)
        claim_graph = build_claim_graph_view(snapshot) if snapshot.claims else None
        shared_policy = selection_policy
        if state_policy is not None:
            shared_policy = selection_policy_from_source_order(snapshot, state_policy)
        if shared_policy is not None and not isinstance(shared_policy, SelectionPolicy):
            raise ValueError("selection policy must be a sealed shared policy")
        state_selector = (StateSelectionResolver(claim_graph)
                          if claim_graph is not None else None)
        projection = (self.state_adapter.compile(snapshot, state_policy)
                      if self.state_adapter is not None and state_policy is not None else None)
        receipt = {"calls": calls, "rejected_or_unobserved": errors,
                               "construction_execution": {
                                   "mode": "waves" if self.config.construction_waves else "serial",
                                   "wave_width": self.config.observation_workers if self.config.construction_waves else 1,
                                   "logical_calls": calls,
                                   "exact_requests_replayed": getattr(self.backend, 'replayed', 0)},
                               "construction_plan": plan,
                               "relation_observation": relation_observation,
                               "delivery_complete": not failed_units and not undelivered_refs and
                                   relation_observation['status'] != 'call_cap_exhausted',
                               "observation": {
                                   "planned_calls": len(batches),
                                   "planned_windows": sum(required.values()),
                                   "delivered_windows": len(observation_windows),
                                   "undelivered_windows": sum(required.values())-len(observation_windows),
                                   "undelivered_refs": undelivered_refs,
                                   "windows": observation_windows,
                                   "binding_rows": observation_bindings,
                                   "semantic_coverage_verified": False,
                                   "windows_with_rejections": sum(bool(r['rejected_claims'])
                                       for r in observation_windows),
                                   "producer_unresolved_windows": sum(bool(r['producer_unresolved'])
                                       for r in observation_windows),
                                   "unrepresented_windows": sum(row['status'] in {
                                       'unrepresented', 'binding_rejected'} for row in observation_windows)},
                               "sources": len(sources), "claims": len(claims),
                               "complete_sources": len(snapshot.complete_source_keys),
                               "hierarchical_owner": self.config.hierarchical_owner,
                               "owner_space": owner_space,
                               "owner_units": sum(len(index.units)
                                                  for index in indexes.values()),
                               "claims_with_owner": sum(
                                   claim.owner_id is not None for claim in claims),
                                "family": self.config.family,
                                "family_edges": len(families.edges),
                                "family_catalog_sha256": families.catalog_hash,
                                "family_truncated": families.truncated,
                                "declared_temporal_anchors": sum(
                                    len(source.declared_metadata.anchors)
                                    for source in sources),
                                "claim_graph_sha256": (
                                    claim_graph.view_sha256 if claim_graph is not None else None),
                                "selection_policy_receipt_sha256": (
                                    shared_policy.receipt_sha256 if shared_policy is not None else None),
                               "relation_candidates": getattr(self, "_pair_receipt", {}),
                               "unindexed_sources": [s.source.source_id for s in indexes.values()
                                                     if s.indexing_reason != "indexed"]}
        if failed_units:
            receipt['failed_units'] = failed_units
        (self.snapshot, self.indexes, self.families, self.projection,
         self.claim_graph, self.selection_policy, self.state_selector,
         self.ingest_receipt) = (
            snapshot, indexes, families, projection, claim_graph, shared_policy,
            state_selector, receipt)
        receipt['source_coverage'] = source_coverage
        receipt['answer_eligible'] = source_coverage['answer_eligible']
        receipt['construction_status'] = ('complete' if receipt['delivery_complete'] else
            'partial' if source_coverage['answer_eligible'] else 'unavailable')
        self.owner_space = owner_space
        self.memory_content = OwnerMemory(self) if self.config.owner_annotations else None
        return snapshot

    def _candidate_pairs(self, claims):
        # Candidate similarity proposes a review, never an identity or an edge.
        # Round-robin over anchors prevents a common early entity monopolizing
        # the entire call. Local neighbors permit review of disjoint alias keys.
        postings = defaultdict(list)
        candidates = {}
        for index, claim in enumerate(claims):
            keys = {claim.subject_key, claim.value_key, claim.relation_key}
            keys.update(re.findall(r"\w+", " ".join(keys)))
            candidates[claim.claim_id] = []
            for key in sorted(keys):
                postings[key].append(index)
        for index, claim in enumerate(claims):
            keys = {claim.subject_key, claim.value_key, claim.relation_key}
            keys.update(re.findall(r"\w+", " ".join(keys)))
            scores = defaultdict(int)
            for key in sorted(keys):
                # Bound posting work as well as output volume for common keys.
                neighbors = postings[key]
                position = bisect_left(neighbors, index)
                for other in neighbors[max(0, position-4):position+5]:
                    if other != index:
                        scores[other] += 1
            ordered = sorted(scores, key=lambda other: (-scores[other], abs(other-index), other))
            # Nearest contextual neighbor gets one independent proposal slot.
            if index + 1 < len(claims):
                ordered.insert(0, index + 1)
            candidates[claim.claim_id] = list(dict.fromkeys(claims[other].claim_id for other in ordered))
        anchors = sorted(candidates, key=canonical_hash)
        pairs, seen = [], set()
        depth = 0
        while any(depth < len(candidates[anchor]) for anchor in anchors):
            for anchor in anchors:
                if depth >= len(candidates[anchor]):
                    continue
                other = candidates[anchor][depth]
                identity = tuple(sorted((anchor, other)))
                if identity in seen:
                    continue
                seen.add(identity)
                pairs.append((anchor, other))
                if len(pairs) == self.config.max_relation_pairs:
                    self._pair_receipt = {"reviewed_candidates": len(pairs), "budget_reached": True,
                                          "claims": len(claims), "exhaustive": False}
                    return pairs
            depth += 1
        self._pair_receipt = {"reviewed_candidates": len(pairs), "budget_reached": False,
                              "claims": len(claims), "exhaustive": False}
        return pairs

    def _locate(self, query: str, visits_left: int, bytes_left: int, slots_left: int,
                tokens_left: int, *, obligation_id: str, broaden_flat: bool = False,
                excluded_refs=(), discovery_cache=None, read_limit: int | None = None,
                rounds_left: int = 1, obligation_attempts: int = 0,
                obligation_has_progress: bool = False,
                obligation_no_progress_count: int = 0,
                coverage_mode: bool = False,
                atomic_tokens_left: int = 0,
                ) -> ToolResult:
        config = self.config
        if not isinstance(query, str) or not query.strip():
            raise ValueError("locate requires a nonblank string query")
        cache = discovery_cache if discovery_cache is not None else {}
        excluded = set(excluded_refs)
        visits_left = min(visits_left, config.owner_visits_per_locate)
        ranked = []
        pressure = defaultdict(int)
        indexes = list(self.indexes.values())
        if config.hierarchical_owner:
            if self.owner_space.get('status') == 'shared_literal_space':
                vector = indexes[0].search_index.vectorizer.transform((query,)).tocsr()
                def root_score(index):
                    if index.hierarchy is None:
                        return 0.0
                    descriptor = index.descriptors.descriptors[index.hierarchy.root_owner_id]
                    return float((vector @ descriptor.T).toarray()[0, 0])
                indexes.sort(key=lambda index: -root_score(index))
                pressure['shared_descriptor_sources_scored'] = len(indexes)
            else:
                indexes.sort(key=lambda index: -sum(weight for term, weight in index.root_weighted_terms()
                                                    if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", query.casefold())))
            pressure["root_descriptors_exposed"] = len(indexes)
        pressure["candidate_inventory_total"] = sum(len(index.units) for index in indexes)
        for index in indexes:
            key = (index.source.key, obligation_id)
            state = cache.setdefault(key, {"width": 0, "queries": {}, "flat_used": False})
            cached = state["queries"].get(query)
            fully_exposed = len(state.get('exposed_units', ())) == len(index.units)
            reusable = cached is not None and (fully_exposed or (
                not broaden_flat and any(ref not in excluded for ref in cached.refs)))
            if reusable:
                batch = cached
                pressure["cached_candidate_batches"] += 1
            elif fully_exposed:
                batch = self.owner.rescore_exposed(index, query, state['exposed_units'])
                state['queries'][query] = batch
                pressure['cached_frontiers_rescored'] += 1
            else:
                if index.hierarchy is not None and visits_left <= 0 and not broaden_flat:
                    continue
                # Query rewrites share one obligation frontier.  Width advances
                # across phrasings instead of silently restarting at one child.
                width = state["width"] + config.owner_routes_per_step
                batch = self.owner.discover(index, query, max_owner_visits=max(0, visits_left),
                                            max_child_routes_per_owner=width,
                                            force_flat=broaden_flat)
                state["width"] = width
                state["queries"][query] = batch
                state["flat_used"] = state["flat_used"] or broaden_flat
                state['exposed_units'] = tuple(dict.fromkeys((
                    *state.get('exposed_units', ()), *batch.unit_ids)))
                for name, value in batch.pressure.items():
                    if isinstance(value, int):
                        pressure[name] += value
                visits = int(batch.pressure.get("owner_visits", batch.pressure.get("owner_visit_count", 0)))
                visits_left -= visits
            ranked.extend((score, index, unit_id) for score, unit_id in zip(batch.scores, batch.unit_ids)
                          if index.ref_by_unit[unit_id] not in excluded)
        ranked.sort(key=lambda row: (-row[0], row[2]))
        evidence = []
        used_bytes = used_tokens = 0
        read_limit = config.reads_per_locate if read_limit is None else read_limit
        scheduler_receipt = {}
        if config.marginal_evidence_scheduling:
            candidate_map = {}
            candidates = []
            for score, index, unit_id in ranked:
                candidate_id = canonical_hash((index.source.key, unit_id))
                candidate_map[candidate_id] = (score, index, unit_id)
                cost = index.read_cost_by_unit[unit_id]
                candidates.append(EvidenceCandidate(
                    candidate_id, max(0.0, float(score)), cost.raw_bytes,
                    cost.evidence_tokens, canonical_hash((
                        index.source.key, index.owner_by_unit.get(unit_id)))))
            all_costs = [cost for index in indexes
                         for cost in index.read_cost_by_unit.values()]
            schedule = schedule_evidence_reads(
                tuple(candidates), max_reads=read_limit,
                initial_read_limit=config.initial_reads_per_obligation,
                bytes_left=bytes_left, tokens_left=tokens_left,
                slots_left=slots_left, rounds_left=rounds_left,
                obligation_attempts=obligation_attempts,
                obligation_has_progress=obligation_has_progress,
                obligation_no_progress_count=obligation_no_progress_count,
                coverage_mode=coverage_mode,
                reserve_raw_bytes=max((row.raw_bytes for row in all_costs), default=0),
                reserve_evidence_tokens=max(
                    (row.evidence_tokens for row in all_costs), default=0))
            selected_rows = [candidate_map[candidate_id]
                             for candidate_id in schedule.candidate_ids]
            scheduler_receipt = schedule.receipt
            if not selected_rows and candidates and atomic_tokens_left > tokens_left:
                # A single relevant indivisible leaf may exceed the shrinking
                # step quota. It still spends the same residual raw allowance.
                eligible = [row for row in candidates if row.evidence_tokens <= atomic_tokens_left
                            and row.raw_bytes <= bytes_left and row.relevance > 0]
                if eligible and slots_left > 0:
                    atom = min(eligible, key=lambda row: (-row.relevance, row.candidate_id))
                    selected_rows = [candidate_map[atom.candidate_id]]
                    tokens_left = atom.evidence_tokens
                    scheduler_receipt = {**scheduler_receipt,
                        'residual_atomic_exception': True, 'atomic_candidate_id': atom.candidate_id,
                        'atomic_read_tokens': atom.evidence_tokens,
                        'atomic_reason': 'one relevant leaf does not fit the shrinking step quota'}
        else:
            selected_rows = ranked[:min(read_limit, slots_left)]
        for _, index, unit_id in selected_rows:
            if bytes_left <= used_bytes or tokens_left <= used_tokens:
                break
            read = self.owner.materialize(index, (unit_id,), budget=ReadBudget(
                max_exact_spans_materialized=1, max_raw_bytes_read=bytes_left-used_bytes,
                max_evidence_tokens_read=tokens_left-used_tokens))
            for item in read.evidence:
                ids = tuple(c.claim_id for c in self.snapshot.claims if c.ref.source_key == item.ref.source_key
                            and item.ref.start <= c.ref.start and c.ref.end <= item.ref.end)
                evidence.append(replace(item, claim_ids=ids))
                used_bytes += len(item.text.encode("utf-8"))
            used_tokens += int(read.receipt["evidence_tokens_read"])
        pressure.update({"read_bytes": used_bytes, "read_tokens": used_tokens,
                         "read_events": len(evidence)})
        pressure.update(scheduler_receipt)
        return ToolResult(tuple(self._bind_visible_claims(evidence)), cost=dict(pressure),
                          reason="complete" if evidence else "no_evidence_in_budget")

    def _bind_visible_claims(self, evidence):
        """Expose a Claim once its non-whitespace original text has been read."""
        by_source = defaultdict(list)
        for item in evidence:
            by_source[item.ref.source_key].append((item.ref.start, item.ref.end))
        visible = defaultdict(list)
        sources = self.snapshot.source_map
        for claim in self.snapshot.claims:
            cursor = claim.ref.start
            source = sources[claim.ref.source_key]
            for start, end in sorted(by_source[claim.ref.source_key]):
                if end <= cursor or start >= claim.ref.end:
                    continue
                if start > cursor and source.raw_text[cursor:start].strip():
                    break
                cursor = max(cursor, end)
            if cursor >= claim.ref.end or not source.raw_text[cursor:claim.ref.end].strip():
                visible[claim.ref.source_key].append(claim)
        return [replace(item, claim_ids=tuple(sorted({claim.claim_id
                    for claim in visible[item.ref.source_key]
                    if claim.ref.start < item.ref.end and item.ref.start < claim.ref.end})),
                        declared_metadata=sources[item.ref.source_key].metadata_for_ref(item.ref))
                for item in evidence]

    def _proof_evidence(self, refs):
        rows = []
        for ref in dict.fromkeys(refs):
            source = self.snapshot.source_map[ref.source_key]
            rows.append(ReadEvidence(
                ref,
                self.snapshot.read(ref),
                declared_metadata=source.metadata_for_ref(ref),
            ))
        return tuple(self._bind_visible_claims(rows))

    def _bounded_proof_result(
        self,
        proofs,
        admitted_evidence,
        *,
        remaining_slots,
        remaining_bytes,
        remaining_tokens,
        extra_cost=None,
    ):
        proofs = tuple(proofs)
        admitted_refs = set(admitted_evidence)
        missing_refs = tuple(dict.fromkeys(
            ref for proof in proofs for ref in proof.witness_refs
            if ref not in admitted_refs))
        rows = self._proof_evidence(missing_refs)
        read_bytes = sum(len(row.text.encode("utf-8")) for row in rows)
        read_tokens = sum(self.token_counter(row.text) for row in rows)
        cost = {
            "read_events": len(rows),
            "read_bytes": read_bytes,
            "read_tokens": read_tokens,
            "resolver_calls": 1,
            **dict(extra_cost or {}),
        }
        if (len(rows) > remaining_slots or read_bytes > remaining_bytes
                or read_tokens > remaining_tokens):
            return ToolResult(
                unresolved=("verified_proof_evidence_budget",),
                cost={key: 0 if key.startswith("read_") else value
                      for key, value in cost.items()},
                reason="verified_proof_evidence_budget",
            )
        available = admitted_refs | {row.ref for row in rows}
        if any(proof.status in SUPPORTING_PROOF_STATUSES
               and not set(proof.witness_refs).issubset(available) for proof in proofs):
            raise ValueError("supporting proof lacks packet witnesses")
        supporting = any(proof.status in SUPPORTING_PROOF_STATUSES for proof in proofs)
        reason = "complete" if supporting else (
            proofs[-1].status if proofs else "proof_unavailable")
        return ToolResult(
            evidence=rows,
            unresolved=() if supporting else tuple(
                f"{proof.capability}:{proof.status}" for proof in proofs),
            cost=cost,
            reason=reason,
            verified_proofs=proofs,
        )

    @staticmethod
    def _proof_by_id(proofs, proof_id, capability):
        proof = proofs.get(proof_id)
        if (not isinstance(proof, VerifiedProof) or proof.capability != capability
                or proof.status not in SUPPORTING_PROOF_STATUSES):
            raise ValueError(f"supporting {capability} proof is unavailable")
        return proof

    def _ground_temporal_tool(
        self, question, args, admitted_evidence,
        *, remaining_slots, remaining_bytes, remaining_tokens,
    ):
        proof = ground_temporal_constraint(
            question,
            self.snapshot.snapshot_hash,
            tuple(admitted_evidence.values()),
            args,
        )
        return self._bounded_proof_result(
            (proof,), admitted_evidence,
            remaining_slots=remaining_slots,
            remaining_bytes=remaining_bytes,
            remaining_tokens=remaining_tokens,
        )

    def _select_state_tool(
        self, question, args, admitted_evidence, verified_proofs,
        *, remaining_slots, remaining_bytes, remaining_tokens,
    ):
        if self.config.query_contract_bindings and "operands" in args:
            return query_operands.execute(
                self, "_select_state_tool", question, args, admitted_evidence, verified_proofs,
                remaining_slots=remaining_slots, remaining_bytes=remaining_bytes,
                remaining_tokens=remaining_tokens)
        if self.selection_policy is None or self.state_selector is None:
            return ToolResult(
                unresolved=("explicit_selection_policy_required",),
                reason="selection_policy_unavailable",
            )
        if set(args) - {"requested_addresses", "temporal_proof_id"}:
            raise ValueError("unsupported select_state arguments")
        temporal = None
        if args.get("temporal_proof_id") is not None:
            temporal = self._proof_by_id(
                verified_proofs, args["temporal_proof_id"], "temporal_constraints")
        result = self.state_selector.select(
            question,
            self.selection_policy,
            requested_addresses=args.get("requested_addresses"),
            temporal_proof=temporal,
        )
        return self._bounded_proof_result(
            (result.proof,), admitted_evidence,
            remaining_slots=remaining_slots,
            remaining_bytes=remaining_bytes,
            remaining_tokens=remaining_tokens,
            extra_cost={"state_addresses": len(result.address_decisions)},
        )

    def _prove_relation_tool(
        self, question, args, admitted_evidence, verified_proofs,
        *, remaining_slots, remaining_bytes, remaining_tokens,
    ):
        if self.config.query_contract_bindings:
            args = query_operands.bind_relation_request(question, args)
        scope = args.get("temporal_scope")
        prior = verified_proofs.get(scope.get("state_proof_id")) if isinstance(scope, Mapping) else None
        if self.config.query_contract_bindings and (
                "operands" in args or prior is not None and "query_local" in prior.audit):
            return query_operands.execute(
                self, "_prove_relation_tool", question, args, admitted_evidence, verified_proofs,
                remaining_slots=remaining_slots, remaining_bytes=remaining_bytes,
                remaining_tokens=remaining_tokens)
        if self.claim_graph is None:
            return ToolResult(
                unresolved=("claim_graph_unavailable",), reason="proof_unavailable")
        temporal_scope = args.get("temporal_scope")
        generated = []
        dependency_ids = []
        active_claim_ids = tuple(claim.claim_id for claim in self.claim_graph.claims)
        proof_policy = None
        if temporal_scope is not None:
            if self.selection_policy is None or self.state_selector is None:
                return ToolResult(
                    unresolved=("explicit_selection_policy_required",),
                    reason="selection_policy_unavailable",
                )
            if isinstance(temporal_scope, str):
                scope = {"mode": temporal_scope}
            elif isinstance(temporal_scope, Mapping):
                scope = dict(temporal_scope)
            else:
                raise ValueError("temporal_scope must be null, text, or an object")
            if set(scope) - {
                    "mode", "requested_addresses", "temporal_proof_id", "state_proof_id"}:
                raise ValueError("unsupported temporal scope fields")
            requested_mode = scope.get("mode")
            normalized_mode = "latest" if requested_mode in {"current", "latest"} else requested_mode
            if normalized_mode is not None and normalized_mode != self.selection_policy.mode:
                raise ValueError("temporal scope does not match the sealed selection policy")
            if scope.get("state_proof_id") is not None:
                state_proof = self._proof_by_id(
                    verified_proofs, scope["state_proof_id"], "state_selection")
                if state_proof.policy_receipt_sha256 != self.selection_policy.receipt_sha256:
                    raise ValueError("state proof uses another selection policy")
            else:
                temporal = None
                if scope.get("temporal_proof_id") is not None:
                    temporal = self._proof_by_id(
                        verified_proofs, scope["temporal_proof_id"],
                        "temporal_constraints")
                state_result = self.state_selector.select(
                    question,
                    self.selection_policy,
                    requested_addresses=scope.get("requested_addresses"),
                    temporal_proof=temporal,
                )
                state_proof = state_result.proof
                generated.append(state_proof)
                if state_proof.status not in SUPPORTING_PROOF_STATUSES:
                    return self._bounded_proof_result(
                        generated, admitted_evidence,
                        remaining_slots=remaining_slots,
                        remaining_bytes=remaining_bytes,
                        remaining_tokens=remaining_tokens,
                        extra_cost={"state_addresses": len(state_result.address_decisions)},
                    )
            active_claim_ids = tuple(state_proof.conclusion["active_claim_ids"])
            dependency_ids.append(state_proof.proof_id)
            proof_policy = self.selection_policy
        resolver = RelationProofResolver(
            self.claim_graph,
            active_claim_ids=active_claim_ids,
            state_policy=asdict(proof_policy) if proof_policy is not None else None,
            config=self.config.relation_proof_config(),
        )
        candidate_selection = None
        if proof_policy is not None:
            candidates = resolver.state_candidates_for_request(question, args)
            if candidates:
                candidate_selection = select_state_candidates(candidates, proof_policy)
        relation_proof, _ = resolver.prove_relation_path(
            question,
            args,
            dependency_proof_ids=tuple(dependency_ids),
            candidate_selection=candidate_selection,
        )
        generated.append(relation_proof)
        search = relation_proof.audit.get("certificate", {}).get("search", {})
        return self._bounded_proof_result(
            generated, admitted_evidence,
            remaining_slots=remaining_slots,
            remaining_bytes=remaining_bytes,
            remaining_tokens=remaining_tokens,
            extra_cost={"proof_search_states": int(search.get("states_popped", 0))},
        )

    def _verify_verified_proof(
        self, proof, question, proofs_by_id, packet_evidence,
    ):
        if (not verify_proof(proof, self.snapshot, question)
                or not set(proof.witness_refs).issubset({row.ref for row in packet_evidence})):
            return False
        if "query_local" in proof.audit:
            return query_operands.verify(self, proof, question, proofs_by_id, packet_evidence)
        if proof.capability == "temporal_constraints":
            return verify_temporal_constraint_proof(
                proof, self.snapshot, question, packet_evidence)
        if proof.capability == "state_selection":
            if (self.selection_policy is None or self.claim_graph is None
                    or proof.policy_receipt_sha256 != self.selection_policy.receipt_sha256):
                return False
            temporal = next((
                proofs_by_id[identity] for identity in proof.dependency_proof_ids
                if identity in proofs_by_id
                and proofs_by_id[identity].capability == "temporal_constraints"
            ), None)
            return verify_state_selection_proof(
                proof, self.claim_graph, question, self.selection_policy,
                temporal_proof=temporal,
            )
        if proof.capability == "relation_path":
            if self.claim_graph is None:
                return False
            state_dependencies = [
                proofs_by_id[identity] for identity in proof.dependency_proof_ids
                if identity in proofs_by_id
                and proofs_by_id[identity].capability == "state_selection"
            ]
            active = tuple(proof.audit.get("active_claim_ids", ()))
            if state_dependencies:
                if (proof.policy_receipt_sha256 is None
                        or len(state_dependencies) != 1
                        or state_dependencies[0].policy_receipt_sha256
                        != proof.policy_receipt_sha256
                        or tuple(state_dependencies[0].conclusion.get("active_claim_ids", ()))
                        != active):
                    return False
            elif (proof.policy_receipt_sha256 is not None
                  or set(active) != {claim.claim_id for claim in self.claim_graph.claims}):
                return False
            policy = self.selection_policy if proof.policy_receipt_sha256 is not None else None
            return verify_relation_path_proof(
                proof, self.claim_graph, question, selection_policy=policy)
        return False

    @staticmethod
    def _progressive_synthesis_obligation(ledger, obligation_id):
        spec = ledger.spec(obligation_id)
        state = ledger.state(obligation_id)
        return EvidenceObligation(
            obligation_id, spec.description, witness_refs=state.supporting_refs,
            derived_ids=state.derived_ids, verified_proof_ids=state.verified_proof_ids)

    @staticmethod
    def _progressive_contributions(response, ledger, evidence, derived_units,
                                   verified_proofs, allowed_handles=None):
        rows = response.get("contributions", []) if isinstance(response, Mapping) else []
        if not isinstance(rows, list):
            return (), ("contributions_not_list",)
        handles = {f"e{index}": item for index, item in enumerate(evidence.values())}
        if allowed_handles is not None:
            handles = {key: value for key, value in handles.items() if key in allowed_handles}
        accepted, errors = [], []
        proof_operators = {
            "temporal": {"temporal_constraints"},
            "state": {"state_selection", "state_resolution"},
            "relation": {"relation_path"},
        }
        for index, row in enumerate(rows):
            try:
                allowed = {"obligation_id", "polarity", "candidate_value",
                           "filled_slots", "witnesses", "derived_id",
                           "verified_proof_id", "coverage", "reason",
                           "remaining_requirements", "value_role"}
                if not isinstance(row, Mapping) or set(row) - allowed:
                    raise ValueError("unsupported contribution fields")
                obligation_id = row.get("obligation_id")
                spec = ledger.spec(obligation_id)
                witness_handles = row.get("witnesses", [])
                filled_slots = row.get("filled_slots", [])
                if (not isinstance(witness_handles, list)
                        or any(handle not in handles for handle in witness_handles)
                        or not isinstance(filled_slots, list)
                        or any(not isinstance(slot, str) for slot in filled_slots)):
                    raise ValueError("contribution handles or slots are invalid")
                if not set(filled_slots).issubset(spec.required_slots):
                    raise ValueError("contribution targets an undeclared slot")
                derived_id = row.get("derived_id")
                proof_id = row.get("verified_proof_id")
                if derived_id is not None and derived_id not in derived_units:
                    raise ValueError("contribution DerivedUnit is not visible")
                if proof_id is not None and proof_id not in verified_proofs:
                    raise ValueError("contribution proof is not visible")
                coverage = row.get("coverage", "complete")
                reason = row.get("reason", "")
                remaining = row.get("remaining_requirements", [])
                if not isinstance(remaining, list):
                    raise ValueError("remaining requirements must be a list")
                if derived_id is not None or proof_id is not None:
                    if ("coverage" not in row or "remaining_requirements" not in row
                            or not isinstance(reason, str) or not reason.strip()):
                        raise ValueError("tool contribution requires an explicit scope assessment")
                    if (proof_id is not None and coverage == "complete"
                            and verified_proofs[proof_id].status not in SUPPORTING_PROOF_STATUSES):
                        raise ValueError("non-supporting proof cannot complete a slot")
                    if (derived_id is not None and coverage == "complete"
                            and derived_units[derived_id].conclusion.get("coverage") != "complete"):
                        raise ValueError("partial DerivedUnit cannot complete a slot")
                for slot in filled_slots:
                    if slot in proof_operators:
                        if (proof_id is None
                                or verified_proofs[proof_id].capability
                                not in proof_operators[slot]):
                            raise ValueError(f"{slot} slot requires a matching proof")
                    if slot in {"aggregate", "inference"} and derived_id is None:
                        raise ValueError(f"{slot} slot requires a DerivedUnit")
                refs = tuple(dict.fromkeys(handles[handle].ref
                                            for handle in witness_handles))
                if derived_id is not None:
                    refs = tuple(dict.fromkeys((*refs, *derived_units[derived_id].witness_refs)))
                if proof_id is not None:
                    refs = tuple(dict.fromkeys((*refs, *verified_proofs[proof_id].witness_refs)))
                accepted.append(EvidenceContribution(
                    obligation_id, row.get("polarity"), row.get("candidate_value"),
                    tuple(filled_slots), refs, derived_id, proof_id,
                    coverage, reason, tuple(remaining), row.get("value_role", "answer")))
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"contribution_{index}:{exc}")
        return tuple(accepted), tuple(errors)

    @staticmethod
    def _progressive_dismissals(response, ledger, evidence, allowed_handles=None):
        rows = response.get("dismissals", []) if isinstance(response, Mapping) else []
        if not isinstance(rows, list):
            return (), ("dismissals_not_list",)
        handles = {f"e{index}": item for index, item in enumerate(evidence.values())}
        if allowed_handles is not None:
            handles = {key: value for key, value in handles.items() if key in allowed_handles}
        accepted, errors = [], []
        for index, row in enumerate(rows):
            try:
                allowed = {"obligation_id", "witnesses", "reason"}
                if not isinstance(row, Mapping) or set(row) - allowed:
                    raise ValueError("unsupported dismissal fields")
                obligation_id = row.get("obligation_id")
                ledger.spec(obligation_id)
                witness_handles = row.get("witnesses", [])
                if (not isinstance(witness_handles, list) or not witness_handles
                        or any(handle not in handles for handle in witness_handles)):
                    raise ValueError("dismissal handles are invalid")
                refs = tuple(dict.fromkeys(handles[handle].ref
                                            for handle in witness_handles))
                if not set(refs).issubset(ledger.state(obligation_id).pending_refs):
                    raise ValueError("dismissal evidence is not pending for this obligation")
                accepted.append(EvidenceDismissal(
                    obligation_id, refs, row.get("reason")))
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"dismissal_{index}:{exc}")
        return tuple(accepted), tuple(errors)

    def _settle_progressive(self, question, ledger, evidence, derived_units,
                            verified_proofs, *, trigger,
                            target_obligation_id=None, target_refs=(), tool_application=None):
        """Assess source evidence and new results, even over already settled witnesses."""
        pending_before = {
            spec.obligation_id: tuple(ledger.state(spec.obligation_id).pending_refs)
            for spec in ledger.specs
            if ledger.state(spec.obligation_id).pending_refs
        }
        if (not pending_before and not ledger.contestable_closure
                and target_obligation_id is not None and target_refs):
            pending_before = {target_obligation_id: tuple(dict.fromkeys(target_refs))}
        if (not pending_before and tool_application is None
                and not (trigger == "finish_recovery" and any(
                    row.support_level == "contested" for row in ledger.states))):
            return (), (), {
                "phase": "settle", "trigger": trigger, "called": False,
                "pending_before": 0, "pending_after": 0,
            }
        handle_by_ref = {
            item.ref: f"e{index}" for index, item in enumerate(evidence.values())
        }
        if any(ref not in handle_by_ref for refs in pending_before.values() for ref in refs):
            raise ValueError("pending progressive evidence is not visible")
        payload = {
            "control_phase": "settle",
            "question": question,
            "progressive_control": ledger.payload(),
            "candidate_evidence": [
                {"handle": f"e{index}", **asdict(item)}
                for index, item in enumerate(evidence.values())
            ],
            "pending_evidence": [
                {"obligation_id": obligation_id,
                 "handles": [handle_by_ref[ref] for ref in refs]}
                for obligation_id, refs in pending_before.items()
            ],
            "derived_units": [asdict(unit) for unit in derived_units.values()],
            "verified_proofs": [asdict(proof) for proof in verified_proofs.values()],
        }
        if tool_application is not None:
            payload["tool_application"] = tool_application
        delivered_handles = None
        delivery_receipt = {}
        if self.config.stage_specific_delivery:
            identities = set(pending_before)
            if target_obligation_id is not None:
                identities.add(target_obligation_id)
            if trigger == 'finish_recovery':
                identities.update(row.obligation_id for row in ledger.states
                                  if row.support_level == 'contested')
            refs, dids, pids = obligation_scope(ledger, identities, derived_units, verified_proofs)
            refs.update(ref for pending in pending_before.values() for ref in pending)
            if tool_application:
                dids.update(tool_application.get('derived_ids', ()))
                pids.update(tool_application.get('verified_proof_ids', ()))
            # Preserve every witness and transitive proof dependency of a new result.
            for identity in dids:
                refs.update(derived_units[identity].witness_refs)
            pending_proofs = list(pids)
            while pending_proofs:
                proof = verified_proofs[pending_proofs.pop()]
                refs.update(proof.witness_refs)
                for dependency in proof.dependency_proof_ids:
                    if dependency not in pids:
                        pids.add(dependency)
                        pending_proofs.append(dependency)
            selected_rows = [row for row, item in zip(payload['candidate_evidence'], evidence.values())
                             if item.ref in refs]
            delivered_handles = {row['handle'] for row in selected_rows}
            payload['progressive_control'] = compact_support(ledger.payload(), QueryDelivery.rows(evidence))
            payload['candidate_evidence'] = selected_rows
            payload['derived_units'] = [asdict(derived_units[i]) for i in sorted(dids)]
            payload['verified_proofs'] = [asdict(verified_proofs[i]) for i in sorted(pids)]
            delivery_receipt = {'delivered_handles': sorted(delivered_handles),
                'admitted_evidence_count': len(evidence),
                'scope_obligations': sorted(identities)}
        response = self.backend.complete(SemanticRequest(
            "plan", PROGRESSIVE_SETTLE_INSTRUCTION + (
                "\nvalue_role is answer or premise. candidate_value for answer is an alternative "
                "answer to the SAME requested slot. For a useful fact or complementary part "
                "that does not itself answer that slot, use value_role=premise, its statement "
                "as candidate_value, filled_slots=[], coverage=complete for that premise, "
                "with exact witnesses. reason may explain a raw premise's relevance but is optional; "
                "proof/derived assessments still require reason. Premises retain witnesses but cannot "
                "close an answer slot. Do not equate distinct complementary premises; compose "
                "them with evidence_synthesis when the required material has been collected."
                if self.config.query_contract_bindings else "") + (
                "\n" + TOOL_SCOPE_SETTLE_INSTRUCTION
                if derived_units or verified_proofs else "") + (
                DELIVERY_INSTRUCTION if self.config.stage_specific_delivery else ''), payload))
        if not isinstance(response, Mapping):
            errors = ("invalid_settlement_object",)
            return (), errors, {
                "phase": "settle", "trigger": trigger, "called": True,
                "pending_before": sum(map(len, pending_before.values())),
                "pending_after": sum(len(row.pending_refs) for row in ledger.states),
                "assessment_errors": list(errors),
                **({"tool_application": tool_application}
                   if tool_application is not None else {}),
            }
        contributions, contribution_errors = self._progressive_contributions(
            response, ledger, evidence,
            {k:v for k,v in derived_units.items() if not self.config.stage_specific_delivery or k in dids},
            {k:v for k,v in verified_proofs.items() if not self.config.stage_specific_delivery or k in pids},
            allowed_handles=delivered_handles)
        transitions = ledger.apply_contributions(contributions)
        equivalence_errors, equivalence_transitions = [], []
        equivalences = response.get("equivalences", [])
        if not isinstance(equivalences, list):
            equivalence_errors.append("equivalences_not_list")
            equivalences = []
        for index, row in enumerate(equivalences):
            try:
                if (not isinstance(row, Mapping)
                        or set(row) != {"obligation_id", "values", "witnesses", "reason"}
                        or not isinstance(row["values"], list)
                        or not isinstance(row["witnesses"], list)):
                    raise ValueError("invalid equivalence fields")
                ref_by_handle = {handle: ref for ref, handle in handle_by_ref.items()}
                if delivered_handles is not None:
                    ref_by_handle = {h: r for h, r in ref_by_handle.items() if h in delivered_handles}
                assessment = AnswerEquivalence(row["obligation_id"], tuple(row["values"]),
                    tuple(ref_by_handle[h] for h in row["witnesses"]), row["reason"])
                equivalence_transitions.extend(ledger.apply_equivalences((assessment,)))
            except (KeyError, TypeError, ValueError) as exc:
                equivalence_errors.append(f"equivalence_{index}:{exc}")
        # Parse dismissals after applying contributions so one ref cannot be
        # accepted as both evidence and irrelevant in the same settlement.
        if ledger.contestable_closure:
            dismissals, dismissal_errors = self._progressive_dismissals(
                response, ledger, evidence, allowed_handles=delivered_handles)
            dismissal_transitions = ledger.apply_dismissals(dismissals)
        else:
            dismissal_errors, dismissal_transitions = (), ()
        transitions = tuple(dict.fromkeys((*transitions, *dismissal_transitions,
                                          *equivalence_transitions)))
        errors = (*contribution_errors, *dismissal_errors, *equivalence_errors)
        pending_after = sum(len(row.pending_refs) for row in ledger.states)
        assessments = [
            {"obligation_id": row.obligation_id,
             "verified_proof_id": row.verified_proof_id,
             "derived_id": row.derived_id, "coverage": row.coverage,
             "filled_slots": list(row.filled_slots), "reason": row.reason,
             "remaining_requirements": list(row.remaining_requirements)}
            for row in contributions
            if row.verified_proof_id is not None or row.derived_id is not None]
        return transitions, errors, {
            "phase": "settle", "trigger": trigger, "called": True,
            **({'delivery': delivery_receipt} if delivery_receipt else {}),
            "pending_before": sum(map(len, pending_before.values())),
            "pending_after": pending_after,
            "support_transitions": list(transitions),
            "assessment_errors": list(errors),
            **({"tool_application": tool_application, "tool_assessments": assessments}
               if tool_application is not None or assessments else {}),
        }

    def query(self, question: str) -> QueryPacket:
        controller = None
        if self.config.residual_convergence:
            if not self.config.progressive_control:
                raise ValueError('residual convergence requires the existing progressive ledger')
            if not getattr(self.backend, 'residual_accounting_supported', False):
                raise ValueError('residual convergence requires actual wire usage accounting')
            controller = ResidualController(max_tokens=self.config.residual_model_tokens,
                max_calls=self.config.residual_model_calls,
                first_reads=self.config.initial_reads_per_obligation,
                atomic_reserve_tokens=self.config.residual_atomic_tokens)
        with residual_scope(controller):
            return self._query(question, controller)

    def _query(self, question: str, residual=None) -> QueryPacket:
        if self.ingest_receipt.get('answer_eligible') is False:
            raise CallFailure('construction_unavailable', stage='construction', request_sent=False)
        if self.snapshot is None or not question.strip():
            raise ValueError("query requires an ingested snapshot and nonempty question")
        evidence, trace, discovery_cache, state_proofs, derived_units = {}, [], {}, [], {}
        delivery = QueryDelivery() if self.config.stage_specific_delivery else None
        content = getattr(self, 'memory_content', None)
        content_reads = (OwnerReads(content, self.token_counter, self.backend) if isinstance(content, OwnerMemory)
                         else ContentReads(content, self.token_counter) if content is not None else None)
        verified_proofs = {}
        grounding = (QueryGrounding(question, self.snapshot.sources)
                     if self.config.query_contract_bindings else None)
        rejected_action_signatures = set()
        finish_recoveries = set()
        blocked_finish_state = None

        def support_signature(ledger):
            return canonical_hash([
                {k: v for k, v in row.payload().items()
                 if k not in {"attempts", "semantic_no_progress_count"}}
                for row in ledger.states])
        proposed_operators, executable_operators, completed_operators = set(), set(), set()
        activation_rounds = []
        alignment_fallback = False
        fallback_reasons = []
        progressive = (ProgressiveObligationLedger(
                           question,
                           contestable_closure=self.config.progressive_contestable_closure)
                       if self.config.progressive_control else None)
        ledger = progressive or ObligationLedger(question)
        needs = ("Find evidence for all question parts",)
        visits = read_bytes = read_tokens = 0
        if content_reads is not None and getattr(content, 'eager_overview', True):
            # Deliver bounded overviews once. Reserve at least half the read budget
            # for ordinary source acquisition; no note certifies support or closure.
            for root in getattr(content, 'overview_roots', content.roots):
                result = content_reads.read({'node_id': root},
                    bytes_left=max(0, self.config.max_read_bytes // 2 - read_bytes),
                    tokens_left=max(0, self.config.max_read_tokens // 2 - read_tokens),
                    slots_left=max(0, self.config.max_evidence // 2 - len(content_reads.notes)))
                read_bytes += result.cost.get('read_bytes', 0)
                read_tokens += result.cost.get('read_tokens', 0)
                trace.append({'tool': 'memory_overview', 'node_id': root,
                              'reason': result.reason, 'cost': dict(result.cost)})
        sufficient = False
        stop = "round_budget_exhausted"
        terminal_state = "legacy"
        answer_card: Mapping[str, object] = {}
        support_summary: Mapping[str, object] = {}

        try:
            for round_index in range(self.config.max_rounds):
                if residual is not None and round_index > 0:
                    residual.activate()
                    unresolved_ids = {row['obligation_id'] for row in progressive.deficits if row['essential']}
                    if unresolved_ids and unresolved_ids <= residual.blocked:
                        trace.append({'tool': 'residual_boundary', 'reason': 'no_progress_branches_exhausted',
                                      **residual.summary()})
                        break
                visible_ids = {cid for item in evidence.values() for cid in item.claim_ids}
                remaining_bytes = max(0, self.config.max_read_bytes-read_bytes)
                remaining_tokens = max(0, self.config.max_read_tokens-read_tokens)
                remaining_slots = max(0, self.config.max_evidence-len(evidence)
                                      - (len(content_reads.notes) if content_reads else 0))
                atomic_tokens_left = 0
                if residual is not None:
                    atomic_tokens_left = residual.atomic_allowance(remaining_tokens)
                    remaining_tokens, remaining_slots = residual.read_limits(remaining_tokens, remaining_slots)
                selected = {"obligation_id": (
                    progressive.resolve_action_id(None)
                    if progressive is not None else ledger.root_id)}

                def remaining_operators_for(obligation_id):
                    if progressive is None or not progressive.initialized:
                        return None
                    spec = progressive.spec(obligation_id)
                    missing = set(progressive.state(obligation_id).missing_slots)
                    return tuple(operator for operator in spec.required_operators
                                 if operator in missing)

                temporal_anchor_ids = tuple(sorted({
                    anchor.anchor_id for item in evidence.values()
                    for anchor in item.declared_metadata.anchors
                }))
                available_operator_capabilities = set()
                if (evidence and (not hasattr(self.backend, "supports")
                                  or self.backend.supports("resolve"))):
                    available_operator_capabilities.update(
                        {"identity", "aggregate", "inference"})
                if evidence and temporal_anchor_ids:
                    available_operator_capabilities.add("temporal")
                if (self.selection_policy is not None and (self.state_selector is not None
                        or self.config.query_contract_bindings and evidence)
                        and not self.config.legacy_state_tool_compatibility
                        and (min(remaining_bytes, remaining_tokens, remaining_slots) > 0
                             or self.config.query_contract_bindings and evidence)):
                    available_operator_capabilities.add("state")
                if ((self.claim_graph is not None or self.config.query_contract_bindings and evidence)
                        and (min(remaining_bytes, remaining_tokens, remaining_slots) > 0
                             or self.config.query_contract_bindings and evidence)):
                    available_operator_capabilities.add("relation")
                if (self.config.legacy_state_tool_compatibility
                        and self.projection is not None and self.projection.allowed):
                    available_operator_capabilities.add("state")
                proposed_now = set()
                if progressive is not None and progressive.initialized:
                    proposed_now = {
                        operator
                        for spec in progressive.specs
                        for operator in (remaining_operators_for(spec.obligation_id) or ())
                    }
                    proposed_operators.update(
                        operator for spec in progressive.specs
                        for operator in spec.required_operators)
                executable_now = proposed_now & available_operator_capabilities
                executable_operators.update(executable_now)
                alignment_enforced = bool(
                    self.config.operator_tool_alignment
                    and not alignment_fallback
                    and (not self.config.operator_alignment_activation_boundary
                         or progressive is None
                         or progressive.initialized and executable_now))
                if alignment_enforced and progressive is not None:
                    activation_rounds.append(round_index)

                def obligation_read_state() -> dict[str, int | bool]:
                    identity = selected["obligation_id"]
                    if progressive is not None:
                        state = progressive.state(identity)
                        return {
                            "obligation_attempts": state.attempts,
                            "obligation_has_progress": bool(
                                state.candidate_values or state.supporting_refs
                                or state.contradicting_refs or state.derived_ids
                                or state.verified_proof_ids or state.filled_slots),
                            "obligation_no_progress_count": (
                                state.semantic_no_progress_count),
                        }
                    row = ledger.get(identity)
                    return {
                        "obligation_attempts": row.attempts,
                        "obligation_has_progress": bool(
                            row.witness_refs or row.derived_ids
                            or row.verified_proof_ids),
                        "obligation_no_progress_count": row.no_progress_count,
                    }

                registry = ToolRegistry()
                if delivery is not None:
                    registry.register(ToolSpec('read_evidence',
                        'Reopen selected admitted exact passages from evidence_index for the next plan.',
                        {'handles': ['eN from evidence_index']}),
                        lambda args: delivery.read_evidence(args, evidence, bytes_left=remaining_bytes,
                            tokens_left=remaining_tokens, token_counter=self.token_counter))
                    registry.register(ToolSpec('inspect_catalog',
                        'Read one local relation/state catalog page for a specific unresolved need.',
                        {'kind': 'relations or states or vocabulary', 'query': 'relation/subject terms; empty to page',
                         'offset': 'nonnegative integer, default 0'}), delivery.inspect_catalog)
                    registry.register(ToolSpec('inspect_history',
                        'Recover one prior full audit event when current feedback is insufficient.',
                        {'offset': 'event index less than history_count'}), delivery.inspect_history)
                    if content_reads is not None:
                        registry.register(ToolSpec('read_note', 'Reopen one admitted Owner note from note_index.',
                            {'node_id': 'admitted note node_id'}),
                            lambda args: delivery.read_note(args, content_reads.notes,
                                bytes_left=remaining_bytes, tokens_left=remaining_tokens,
                                token_counter=self.token_counter))
                if content_reads is not None:
                    if isinstance(content_reads, OwnerReads):
                        registry.register(ToolSpec('read_owner',
                            'Read an existing Owner annotation, child directory, or immutable raw child; never generates a summary.',
                            {'node_id': 'Owner, page or raw child node_id from owner memory'}),
                            lambda args: content_reads.read(args, bytes_left=remaining_bytes,
                                tokens_left=remaining_tokens, slots_left=remaining_slots))
                        registry.register(ToolSpec('summarize_owner',
                            'Ask Constructor whether to attach a reusable summary to an existing Owner or its raw-child page. Original children remain available. Oversized Owners require descent or a page.',
                            {'node_id': 'Existing Owner oN or raw-child page oN@offset from owner memory'}),
                            lambda args: content_reads.summarize(args, bytes_left=remaining_bytes,
                                tokens_left=remaining_tokens, slots_left=remaining_slots))
                    else:
                        registry.register(ToolSpec('read_memory',
                        'Read a source-bound constructor interpretation at a listed root or child address; not a verified proof.',
                        {'node_id': 'root or child node_id from memory_content'}),
                        lambda args: content_reads.read(args, bytes_left=remaining_bytes,
                            tokens_left=remaining_tokens, slots_left=remaining_slots))
                def acquisition_query(args):
                    return (grounding.search_text(args, evidence) if grounding is not None
                            else args.get("query", question))
                query_schema = ({"query_spans": [{"handle": "question or eN",
                                 "surface": "exact task or read text", "start": "optional offset"}],
                                 "query_hint": "optional semantic expansion; not an identity or fact"}
                                if grounding is not None else {"query": "focused search text"})
                if grounding is not None:
                    registry.register(ToolSpec(
                        "inspect_source", "Read an addressed source interval, including sources with no Claim.",
                        {"source_handle": "sN from source_catalog", "start": "source offset, default 0"}),
                        lambda args: grounding.inspect(
                            args, evidence=evidence, bytes_left=remaining_bytes,
                            tokens_left=remaining_tokens, slots_left=remaining_slots,
                            token_counter=self.token_counter))
                registry.register(ToolSpec(
                    "locate", "Find exact source evidence for the selected obligation.",
                    query_schema),
                    lambda args: self._locate(
                        acquisition_query(args), self.config.max_owner_visits-visits,
                        remaining_bytes, remaining_slots, remaining_tokens,
                        obligation_id=selected["obligation_id"],
                        atomic_tokens_left=atomic_tokens_left,
                        broaden_flat=(self.config.hierarchical_owner
                            and (progressive.no_progress_count(selected["obligation_id"])
                                 if progressive is not None
                                 else ledger.get(selected["obligation_id"]).no_progress_count)
                            >= self.config.owner_flat_fallback_after_no_progress),
                        excluded_refs=evidence, discovery_cache=discovery_cache,
                        rounds_left=self.config.max_rounds-round_index,
                        **obligation_read_state()))
                registry.register(ToolSpec(
                    "collect",
                    "Broaden exact-source coverage for an exhaustive or multi-part obligation; use only when locate has exposed the subject but more distinct records may be missing.",
                    query_schema if grounding is not None else {"query": "focused collection query"}),
                    lambda args: self._locate(
                        acquisition_query(args), self.config.max_owner_visits-visits,
                        remaining_bytes, remaining_slots, remaining_tokens,
                        obligation_id=selected["obligation_id"], broaden_flat=True,
                        atomic_tokens_left=atomic_tokens_left,
                        excluded_refs=evidence, discovery_cache=discovery_cache,
                        read_limit=self.config.reads_per_collect,
                        rounds_left=self.config.max_rounds-round_index,
                        coverage_mode=True, **obligation_read_state()))
                expandable_seeds = (
                    self.families.expandable_claim_ids(sorted(visible_ids))
                    if (alignment_enforced and self.config.family
                        and visible_ids) else tuple(sorted(visible_ids)))
                if self.config.family and (
                        not alignment_enforced or expandable_seeds):
                    def expand(args):
                        seeds = args.get("claim_ids", list(expandable_seeds))
                        allowed_seeds = (set(expandable_seeds)
                                         if alignment_enforced
                                         else visible_ids)
                        if not isinstance(seeds, list) or not set(seeds).issubset(allowed_seeds):
                            raise ValueError(
                                "Family seeds must be visible Claims with incident edges"
                                if alignment_enforced
                                else "Family seeds must be visible evidence")
                        result = self.families.expand(
                            seeds, max_claims=max(1, len(visible_ids) + remaining_slots),
                            max_reads=remaining_slots, max_bytes=remaining_bytes,
                            max_tokens=remaining_tokens, token_counter=self.token_counter,
                            admitted_evidence=tuple(evidence.values()))
                        if (not any(item.ref not in evidence for item in result.evidence)
                                and atomic_tokens_left > remaining_tokens):
                            atom = self.families.expand(
                                seeds, max_claims=max(1, len(visible_ids) + 1),
                                max_reads=1, max_bytes=remaining_bytes,
                                max_tokens=atomic_tokens_left, token_counter=self.token_counter,
                                admitted_evidence=tuple(evidence.values()))
                            if any(item.ref not in evidence for item in atom.evidence):
                                result = replace(atom, cost={**atom.cost, 'residual_atomic_exception': True,
                                    'atomic_reason': 'one incident Family witness exceeds the step quota'})
                        return result
                    registry.register(ToolSpec(
                        "expand", "Read typed or exact-key candidate relations incident to visible claims.",
                        {"claim_ids": (list(expandable_seeds)
                                       if alignment_enforced
                                       else ["visible claim IDs"])}), expand)
                declared_temporal = any(
                    source.declared_metadata.anchors for source in self.snapshot.sources)
                temporal_available = (
                    bool(evidence and temporal_anchor_ids)
                    if alignment_enforced
                    else bool(evidence or declared_temporal))
                if temporal_available:
                    registry.register(ToolSpec(
                        "ground_temporal_constraints",
                        "Verify one exact temporal cue against admitted evidence and declared anchors. "
                        "For language outside the numeric before/after grammar, provide expression: "
                        "{operation:duration|calendar_period, unit:second|minute|hour|day|week|month|year, "
                        "offset:signed_integer, week_start:0..6 only for calendar weeks}. "
                        "Duration supports second through week; calendar_period supports day through year. "
                        "The model interpretation stays provisional; arithmetic is replayed. "
                        "Do not turn a period into an exact day or infer version precedence.",
                        {"relation": "declared_ordinal, at, before, after, interval, or relative_offset",
                         "cue": {"handle": "temporal evidence handle", "surface": "exact text",
                                 "start": "zero-based character offset", "end": "exclusive character offset",
                                 "coordinate_system": "evidence (default: within text) or source (within original source)"},
                         "expression": "optional for relative_offset: operation, unit, signed offset; week_start for calendar week",
                         "anchor_ids": (list(temporal_anchor_ids)
                                        if alignment_enforced
                                        else ["declared anchor IDs"])},
                        operators=(("temporal",)
                                   if alignment_enforced else ())),
                        lambda args: self._ground_temporal_tool(
                            question, args, evidence,
                            remaining_slots=remaining_slots,
                            remaining_bytes=remaining_bytes,
                            remaining_tokens=remaining_tokens))
                if (evidence and (not hasattr(self.backend, "supports")
                                  or self.backend.supports("resolve"))):
                    def selected_obligation():
                        if progressive is not None:
                            return self._progressive_synthesis_obligation(
                                progressive, selected["obligation_id"])
                        return ledger.get(selected["obligation_id"])
                    def synthesis_evidence():
                        if delivery is None or progressive is None:
                            return tuple(evidence.values())
                        refs, _, _ = obligation_scope(progressive, {selected['obligation_id']},
                                                      derived_units, verified_proofs)
                        return tuple(item for item in evidence.values() if item.ref in refs)
                    registry.register(ToolSpec(
                        "evidence_synthesis",
                        "Reduce admitted exact evidence into a complete or explicitly partial answer proposal; it cannot discover missing records.",
                        {}, operators=("identity", "aggregate", "inference"),
                        prerequisite_operators=("state", "temporal", "relation")),
                        lambda args: EvidenceSynthesisTool(self.backend).execute(
                            question, selected_obligation(), synthesis_evidence()))
                if (self.selection_policy is not None and (self.state_selector is not None
                        or self.config.query_contract_bindings and evidence)
                        and not self.config.legacy_state_tool_compatibility
                        and (min(remaining_bytes, remaining_tokens, remaining_slots) > 0
                             or self.config.query_contract_bindings and evidence)):
                    registry.register(ToolSpec(
                        "select_state",
                        "Select Claims within explicit subject/relation addresses under a sealed policy.",
                        {"requested_addresses": [["subject key", "relation key"]],
                         **({"operands": query_operands.OPERAND_SCHEMA} if grounding is not None else {}),
                         "temporal_proof_id": "optional verified temporal proof ID"},
                        operators=(("state",)
                                   if alignment_enforced else ()),
                        prerequisite_operators=("temporal",)),
                        lambda args: self._select_state_tool(
                            question, args, evidence, verified_proofs,
                            remaining_slots=remaining_slots,
                            remaining_bytes=remaining_bytes,
                            remaining_tokens=remaining_tokens))
                if ((self.claim_graph is not None or self.config.query_contract_bindings and evidence)
                        and (min(remaining_bytes, remaining_tokens, remaining_slots) > 0
                             or self.config.query_contract_bindings and evidence)):
                    registry.register(ToolSpec(
                        "prove_relation_path",
                        "Prove one ordered relation path over the immutable Claim graph.",
                        {"anchor": {"surface": "exact question text", "start": "integer",
                                    "end": "exclusive integer"},
                         "steps": [{"direction": "subject_to_value",
                                    "relation_choices": ["optional semantic proposals"],
                                    "cue_spans": [{"surface": "exact question text",
                                                   "start": ("only for repeated question text" if grounding is not None else "integer"),
                                                   "end": ("host computes from quote" if grounding is not None else "exclusive integer")}]}],
                          "answer_cardinality": "one",
                         **({"operands": query_operands.OPERAND_SCHEMA} if grounding is not None else {}),
                         "temporal_scope": (
                             "null, latest/current, or an explicit scope object"
                             if self.selection_policy is not None
                             else ("must be null because no state-selection policy is available"
                                   if alignment_enforced
                                   else "null, latest/current, or an explicit scope object"))},
                        operators=(("relation",)
                                   if alignment_enforced else ()),
                        prerequisite_operators=("state", "temporal")),
                        lambda args: self._prove_relation_tool(
                            question, args, evidence, verified_proofs,
                            remaining_slots=remaining_slots,
                            remaining_bytes=remaining_bytes,
                            remaining_tokens=remaining_tokens))
                if (self.config.legacy_state_tool_compatibility
                        and self.projection is not None and self.projection.allowed):
                    registry.register(ToolSpec(
                        "resolve_state", "Resolve current/latest state under an explicit source policy.",
                        {"temporal_scope": "current or latest", "program": "FC query program"},
                        operators=(("state",)
                                   if alignment_enforced else ())),
                        lambda args: self.state_adapter.execute(
                            self.projection, question, args["program"],
                            requested_scope=args.get("temporal_scope", "unspecified"),
                            # This flag belongs to the frozen compatibility oracle;
                            # Fusion Family remains independently disabled above.
                            family_enabled=True, max_candidates=self.config.max_evidence,
                            max_reads=remaining_slots, max_bytes=remaining_bytes,
                            max_tokens=remaining_tokens, token_counter=self.token_counter))
                finish_tool = "request_finish" if progressive is not None else "finish"
                if (progressive is None or support_signature(progressive) != blocked_finish_state
                        or progressive.terminal_state(request_finish=True) in {
                            "verified_complete", "best_supported_stable"}):
                    registry.register(ToolSpec(
                        finish_tool,
                        ("Request the best supported terminal state; the host decides."
                         if progressive is not None
                         else "Finish only after every required obligation is supported."), {}),
                        lambda args: ToolResult(reason="finish_requested"))

                def eligible_tools(obligation_id):
                    if not alignment_enforced:
                        return registry.names
                    return registry.names_for_operators(
                        remaining_operators_for(obligation_id))

                if progressive is not None and alignment_enforced:
                    plan_specs = tuple(
                        spec for spec in progressive.specs
                        if progressive.state(spec.obligation_id).support_level != "supported"
                    ) or progressive.specs[:1]
                    operator_plans = []
                    for spec in plan_specs:
                        remaining = remaining_operators_for(spec.obligation_id)
                        eligible = eligible_tools(spec.obligation_id)
                        registered_operators = {
                            operator for name in registry.names
                            for operator in registry.specs[name].operators
                        }
                        operator_plans.append({
                            "obligation_id": spec.obligation_id,
                            "required_operators": list(spec.required_operators),
                            "remaining_operators": list(remaining or ()),
                            "available_tools": list(eligible),
                            "preparatory_tools": [name for name in eligible
                                if registry.specs[name].operators and not set(remaining or ()).intersection(
                                    registry.specs[name].operators)],
                            "blocked_operators": [
                                operator for operator in (remaining or ())
                                if operator not in registered_operators],
                        })
                    allowed_names = tuple(
                        name for name in registry.names
                        if any(name in row["available_tools"] for row in operator_plans))
                else:
                    operator_plans = []
                    allowed_names = registry.names
                payload = {"question": question, "available_tools": list(allowed_names),
                           "tool_schemas": list(registry.describe(allowed_names)),
                           "evidence": [asdict(item) for item in evidence.values()],
                           "visible_claims": [asdict(self.snapshot.claim_map[cid]) for cid in sorted(visible_ids)],
                           "open_needs": list(needs), "previous_steps": trace,
                           "obligations": list(ledger.payload()),
                           "derived_units": [asdict(unit) for unit in derived_units.values()],
                           "verified_proofs": [asdict(proof) for proof in verified_proofs.values()],
                           "temporal_evidence": [
                               {"handle": f"e{index}", **asdict(item)}
                               for index, item in enumerate(evidence.values())],
                           "relations": self._read_relations(trace),
                           "state_proofs": state_proofs,
                           "rounds_left": self.config.max_rounds-round_index}
                if content_reads is not None:
                    payload['memory_content'] = content_reads.payload()
                if grounding is not None:
                    payload["acquisition_grounding"] = grounding.payload()
                    payload['operand_readiness'] = query_operands.readiness(
                        self, evidence, verified_proofs)
                    observation = self.ingest_receipt.get('observation', {})
                    payload['construction_status'] = {
                        key: observation.get(key) for key in (
                            'planned_windows', 'delivered_windows', 'unrepresented_windows',
                            'undelivered_windows', 'windows_with_rejections',
                            'producer_unresolved_windows', 'semantic_coverage_verified')}
                    payload['construction_status']['delivery_complete'] = self.ingest_receipt.get('delivery_complete')
                if progressive is not None:
                    payload.pop("open_needs", None)
                    payload.pop("obligations", None)
                    progressive_payload = progressive.payload()
                    if not alignment_enforced and not progressive_payload.get("contract_error"):
                        progressive_payload.pop("contract_error", None)
                    payload["progressive_control"] = progressive_payload
                    payload["deficits"] = list(progressive.deficits)
                    if support_signature(progressive) == blocked_finish_state:
                        payload["finish_blocked"] = {
                            "reason": "The same support state already failed completion and was reassessed.",
                            "next_action": "Use an available tool to address a stated deficit; another finish request cannot change this state."}
                    if alignment_enforced:
                        payload["operator_plans"] = operator_plans
                    payload["candidate_evidence"] = [
                        {"handle": f"e{index}", **asdict(item)}
                        for index, item in enumerate(evidence.values())]
                if "prove_relation_path" in allowed_names:
                    payload["relation_proof_contract"] = {
                        "answer_cardinality": "one",
                        "directions": ["subject_to_value"],
                        "relation_descriptors": [asdict(row) for row
                                                 in (self.claim_graph.relation_descriptors if self.claim_graph else ())],
                        "selection_policy_mode": (
                            self.selection_policy.mode if self.selection_policy is not None else None),
                        "rule": "relation choices propose intent; exact Claims and descriptors decide",
                    }
                if "select_state" in allowed_names:
                    payload["selection_policy_contract"] = {
                        "policy_id": self.selection_policy.policy_id,
                        "mode": self.selection_policy.mode,
                        "addresses": [list(address) for address
                                      in sorted(self.state_selector.addresses if self.state_selector else ())],
                    }
                if "resolve_state" in allowed_names:
                    payload["state_program_contract"] = {
                        "schema_id": self.frozen.fc("fc_generic_semantic_runtime").SEMANTIC_QUERY_PROGRAM_SCHEMA_ID,
                        "state_policy": self.frozen.fc("fc_generic_semantic_runtime").MAX_NUMERIC_RECORD_SERIAL_POLICY,
                        "temporal_scope": "current only; historical/as-of not supported by this tool",
                        "question_sha256": text_hash(question),
                        "anchors": [{"surface": "exact question text", "start": "integer character offset",
                                     "end": "exclusive character offset", "entity_key": "canonical entity key"}],
                        "steps": [{"step_index": 0, "direction": "subject_to_value",
                                   "required_relation_keys": ["one canonical relation key"],
                                   "acceptable_relation_keys": [],
                                   "cue_spans": [{"surface": "exact question text", "start": "integer",
                                                  "end": "exclusive integer"}], "cardinality": "one"}],
                        "answer_cardinality": "one"}
                    payload["state_relation_vocabulary"] = sorted({c.relation_key for c in self.snapshot.claims})
                instruction = (
                    (PROGRESSIVE_PLAN_INSTRUCTION
                     if alignment_enforced
                     else LEGACY_PROGRESSIVE_PLAN_INSTRUCTION)
                    if progressive is not None else PLAN_INSTRUCTION)
                if grounding is not None:
                    instruction += "\n" + GROUNDING_INSTRUCTION + "\n" + query_operands.OPERAND_INSTRUCTION
                if delivery is not None:
                    payload = delivery.plan(payload, evidence)
                    instruction += DELIVERY_INSTRUCTION
                if residual is not None:
                    payload['residual_control'] = residual.summary()
                    instruction += ('\nResidual retrieval is optional and only addresses unresolved answer-relevant '
                        'gaps. Work along relevant Owner/Family anchors. Do not choose a blocked obligation. '
                        'Changing wording or acquiring a reference alone is not progress. Preserve the original '
                        'question, required parts and unresolved status when stopping. Finish once sufficient.')
                response = self.backend.complete(SemanticRequest("plan", instruction, payload))
                if not isinstance(response, Mapping):
                    trace.append({"round": round_index, "tool": None, "reason": "invalid_planner_object"})
                    if residual is not None:
                        residual.invalid_response('invalid_planner_object')
                    continue
                if grounding is not None:
                    # The previous binding was visible to the planner; it must
                    # not be reported as a search that this action never made.
                    grounding.last_search = None
                    grounding.bind(response.get("query_target"))
                assessment_errors = ()
                support_transitions = ()
                pre_action_settlement = None
                if progressive is not None:
                    locked_now = progressive.initialize_contract(
                        response.get("contract"), inherited_refs=tuple(evidence))
                    if locked_now:
                        proposed_operators.update(
                            operator for spec in progressive.specs
                            for operator in spec.required_operators)
                    if locked_now and evidence:
                        support_transitions, assessment_errors, pre_action_settlement = (
                            self._settle_progressive(
                                question, progressive, evidence, derived_units,
                                verified_proofs, trigger="contract_locked"))
                        if trace:
                            trace[-1]["contract_settlement"] = pre_action_settlement
                        if pre_action_settlement.get("called") and not support_transitions:
                            finish_recoveries.add(support_signature(progressive))
                    needs = tuple(row["description"] for row in progressive.deficits)
                    if progressive.terminal_state(request_finish=False) == "verified_complete":
                        terminal_state = stop = "verified_complete"
                        sufficient = True
                        support_summary = progressive.payload()
                        answer_card = progressive.answer_card(terminal_state)
                        break
                else:
                    proposed_needs = response.get("needs", list(needs))
                    if (isinstance(proposed_needs, list)
                            and all(isinstance(n, str) for n in proposed_needs)):
                        needs = tuple(proposed_needs)
                action = response.get("action", {})
                if not isinstance(action, Mapping) or not isinstance(action.get("args", {}), Mapping):
                    trace.append({"round": round_index, "tool": None,
                                  "reason": "invalid_planner_action",
                                  "settlement": pre_action_settlement,
                                  "assessment_errors": list(assessment_errors)})
                    if residual is not None:
                        residual.invalid_response('invalid_planner_action')
                    continue
                tool, args = action.get("tool"), action.get("args", {})
                if progressive is not None:
                    selected["obligation_id"] = progressive.resolve_action_id(
                        action.get("obligation_id"))
                else:
                    active_need_ids = ledger.sync_needs(needs)
                    selected["obligation_id"] = ledger.resolve_action_id(
                        action.get("obligation_id"), active_need_ids)
                if (progressive is None
                        and tool in {"ground_temporal_constraints", "select_state",
                                     "prove_relation_path"}):
                    ledger.require_verified_proof(selected["obligation_id"])
                required_before = (
                    remaining_operators_for(selected["obligation_id"])
                    if (progressive is not None
                        and alignment_enforced) else None)
                action_eligible = eligible_tools(selected["obligation_id"])
                hard_available = isinstance(tool, str) and tool in registry.names
                tool_eligible = hard_available and tool in action_eligible
                tool_operators = (
                    registry.specs[tool].operators if hard_available else ())
                action_signature = canonical_hash({
                    "obligation_id": selected["obligation_id"],
                    "tool": tool,
                    "args": dict(args),
                })
                progress_before = semantic_state(progressive) if residual is not None else {}
                prerequisite = prerequisite_signature(args, evidence) if residual is not None else ''
                preparatory_read = tool in {'read_evidence', 'read_note', 'inspect_catalog', 'inspect_history'}
                if (residual is not None and tool != finish_tool
                        and not residual.allow_action(selected['obligation_id'], prerequisite,
                                                      preparatory=preparatory_read)):
                    trace.append({'round': round_index, 'tool': tool,
                        'obligation_id': selected['obligation_id'], 'reason': 'residual_branch_stopped',
                        'args': dict(args), **residual.summary()})
                    continue
                operator_alignment = ({
                    "required_operators_before": list(required_before or ()),
                    "tool_operators": list(tool_operators),
                    "tool_available": hard_available,
                    "tool_eligible": tool_eligible,
                    "tool_invoked": False,
                    "contributed_operators": [],
                } if (progressive is not None
                      and alignment_enforced) else None)
                if action_signature in rejected_action_signatures:
                    trace.append({
                        "round": round_index,
                        "obligation_id": selected["obligation_id"],
                        "tool": tool,
                        "args": dict(args),
                        "reason": "repeated_rejected_request",
                        **({"operator_alignment": operator_alignment}
                           if operator_alignment is not None else {}),
                        "settlement": pre_action_settlement,
                        "support_transitions": list(support_transitions),
                        "assessment_errors": list(assessment_errors),
                        "unresolved": [
                            "the same rejected action was requested without changed prerequisites"
                        ],
                    })
                    stop = "repeated_rejected_request"
                    break
                if progressive is not None and tool == "request_finish":
                    signature = support_signature(progressive)
                    recovery = None
                    if (signature not in finish_recoveries
                            and progressive.terminal_state(request_finish=True) == "bounded_unresolved"):
                        finish_recoveries.add(signature)
                        recovery_transitions, recovery_errors, recovery = self._settle_progressive(
                            question, progressive, evidence, derived_units, verified_proofs,
                            trigger="finish_recovery")
                        support_transitions = (*support_transitions, *recovery_transitions)
                        assessment_errors = (*assessment_errors, *recovery_errors)
                    requested_terminal = progressive.terminal_state(request_finish=True)
                    can_continue = (round_index + 1 < self.config.max_rounds
                                    and any(name != "request_finish" for name in registry.names))
                    accepted = requested_terminal in {
                        "verified_complete", "best_supported_stable"}
                    if not accepted:
                        blocked_finish_state = support_signature(progressive)
                        finish_recoveries.add(blocked_finish_state)
                    if accepted or not can_continue:
                        terminal_state = (requested_terminal if accepted
                                          else "bounded_unresolved")
                        sufficient = terminal_state == "verified_complete"
                        stop = terminal_state
                        support_summary = progressive.payload()
                        answer_card = progressive.answer_card(terminal_state)
                        needs = tuple(row["description"] for row in progressive.deficits)
                    trace.append({"round": round_index,
                                  "obligation_id": selected["obligation_id"],
                                  "tool": tool, "args": dict(args),
                                  "reason": (terminal_state if accepted or not can_continue
                                             else "finish_deferred"),
                                  "requested_terminal": requested_terminal,
                                  **({"operator_alignment": operator_alignment}
                                     if operator_alignment is not None else {}),
                                  "settlement": pre_action_settlement,
                                  "finish_recovery": recovery,
                                  "support_transitions": list(support_transitions),
                                  "assessment_errors": list(assessment_errors)})
                    if accepted or not can_continue:
                        break
                    if residual is not None:
                        residual.record_progress(selected['obligation_id'], prerequisite,
                                                 progress_before, semantic_state(progressive))
                    continue
                if progressive is None and tool == "finish":
                    sufficient = not needs and bool(evidence) and ledger.all_supported
                    stop = "planner_finished" if sufficient else "missing_evidence"
                    if not sufficient and not needs:
                        needs = ledger.unsupported_requirements
                    ledger.finish(sufficient=sufficient)
                    break
                if (tool_eligible and tool in {"locate", "collect", "expand", "select_state",
                             "prove_relation_path", "resolve_state"}
                        and min(remaining_bytes, remaining_tokens, remaining_slots) <= 0
                        and not (grounding is not None and evidence
                                 and tool in {"select_state", "prove_relation_path"})):
                    stop = "read_budget_exhausted"
                    break
                if not alignment_enforced:
                    try:
                        result = registry.invoke(tool, args)
                    except (ValueError, KeyError, TypeError) as exc:
                        result = ToolResult(
                            reason="invalid_tool_request", unresolved=(str(exc),))
                elif not hard_available:
                    result = ToolResult(
                        reason="tool_unavailable", unresolved=(str(tool),))
                elif not tool_eligible:
                    result = ToolResult(
                        reason="tool_not_required",
                        unresolved=(
                            f"{tool} cannot fill the selected obligation's remaining operators",
                        ))
                else:
                    if operator_alignment is not None:
                        operator_alignment["tool_invoked"] = True
                    try:
                        result = registry.invoke(tool, args)
                    except (ValueError, KeyError, TypeError) as exc:
                        result = ToolResult(reason="invalid_tool_request", unresolved=(str(exc),))
                if result.reason in {
                        "tool_unavailable", "tool_not_required", "invalid_tool_request"}:
                    rejected_action_signatures.add(action_signature)
                    if (alignment_enforced
                            and self.config.operator_alignment_activation_boundary):
                        alignment_fallback = True
                        fallback_reasons.append(
                            f"rejected:{tool}:{result.reason}")
                result_bytes = int(result.cost.get("read_bytes", sum(len(e.text.encode("utf-8")) for e in result.evidence)))
                result_tokens = int(result.cost.get("read_tokens", sum(self.token_counter(e.text) for e in result.evidence)))
                permitted_tokens = (max(remaining_tokens, atomic_tokens_left)
                    if result.cost.get('residual_atomic_exception') else remaining_tokens)
                if result_bytes > remaining_bytes or result_tokens > permitted_tokens:
                    raise ValueError("tool violated shared evidence budget")
                if (len(set(evidence) | {item.ref for item in result.evidence})
                        + (len(content_reads.notes) if content_reads else 0) > self.config.max_evidence):
                    # A Family may include a seed that is already in the packet.
                    # Count the unique union and preserve atomicity when it won't fit.
                    result = replace(result, evidence=(), relation_ids=(), state_proof=None,
                                     relation_views=(), derived_units=(), verified_proofs=(),
                                     unresolved=(*result.unresolved, "packet_unit_budget"),
                                     reason="packet_unit_budget")
                before_refs = set(evidence)
                for item in result.evidence:
                    if self.snapshot.read(item.ref) != item.text:
                        raise ValueError("tool returned mismatched exact evidence")
                    evidence[item.ref] = item
                evidence = {item.ref: item for item in self._bind_visible_claims(evidence.values())}
                for unit in result.derived_units:
                    if any(ref not in evidence or self.snapshot.read(ref) != evidence[ref].text
                           for ref in unit.witness_refs):
                        raise ValueError("derived unit lacks admitted exact witnesses")
                    derived_units[unit.derived_id] = unit
                combined_by_id = dict(verified_proofs)
                for proof in result.verified_proofs:
                    if proof.proof_id in combined_by_id and combined_by_id[proof.proof_id] != proof:
                        raise ValueError("verified proof identity collision")
                    combined_by_id[proof.proof_id] = proof
                if not dependency_closure(tuple(combined_by_id.values())):
                    raise ValueError("verified proof dependency closure is invalid")
                if any(not self._verify_verified_proof(
                        proof, question, combined_by_id, tuple(evidence.values()))
                       for proof in result.verified_proofs):
                    raise ValueError("tool returned an unbound verified proof")
                verified_proofs.update({proof.proof_id: proof for proof in result.verified_proofs})
                if any(not self.families.validate_relation_view(row) for row in result.relation_views):
                    raise ValueError("Family returned an invalid query relation view")
                if result.state_proof is not None:
                    if (self.state_adapter is None or self.projection is None
                            or not self.state_adapter.verify_state_proof(self.projection, question, result.state_proof,
                                                                 evidence_refs=tuple(evidence))):
                        raise ValueError("state tool returned an unbound proof")
                    state_proofs.append(result.state_proof)
                new_refs = tuple(ref for ref in evidence if ref not in before_refs)
                if delivery is not None:
                    delivery.focus_refs.update(new_refs)
                settlement = None
                if progressive is not None:
                    obligation = progressive.record_attempt(
                        selected["obligation_id"], new_refs)
                    if new_refs or result.derived_units or result.verified_proofs:
                        application = None
                        if result.derived_units or result.verified_proofs:
                            application = {
                                "contract_sha256": canonical_hash(asdict(progressive.contract)),
                                "obligation": asdict(progressive.spec(selected["obligation_id"])),
                                "tool": tool, "request": dict(args),
                                "reason": result.reason, "unresolved": list(result.unresolved),
                                "verified_proof_ids": [p.proof_id for p in result.verified_proofs],
                                "derived_ids": [u.derived_id for u in result.derived_units],
                            }
                        settlement_transitions, settlement_errors, settlement = (
                            self._settle_progressive(
                                question, progressive, evidence, derived_units,
                                verified_proofs, trigger=tool,
                                target_obligation_id=selected["obligation_id"],
                                target_refs=new_refs, tool_application=application))
                        support_transitions = tuple(dict.fromkeys(
                            (*support_transitions, *settlement_transitions)))
                        assessment_errors = (*assessment_errors, *settlement_errors)
                        if settlement.get("called") and not settlement_transitions:
                            finish_recoveries.add(support_signature(progressive))
                    obligation = progressive.state(selected["obligation_id"])
                    if operator_alignment is not None:
                        required_after = remaining_operators_for(selected["obligation_id"])
                        contributed_operators = tuple(
                            operator for operator in (required_before or ())
                            if operator not in (required_after or ()))
                        operator_alignment["contributed_operators"] = list(
                            contributed_operators)
                        completed_operators.update(contributed_operators)
                        preparatory = bool(tool_operators and not set(required_before or ()).intersection(tool_operators))
                        prepared = preparatory and any(
                            p.status in SUPPORTING_PROOF_STATUSES for p in result.verified_proofs)
                        if prepared:
                            operator_alignment['prepared_operators'] = list(tool_operators)
                        if (operator_alignment["tool_invoked"]
                                and tool_operators and not contributed_operators
                                and not prepared
                                and selected["obligation_id"] not in support_transitions
                                and self.config.operator_alignment_activation_boundary):
                            alignment_fallback = True
                            fallback_reasons.append(
                                f"no_contribution:{tool}:{result.reason}")
                else:
                    closing_derived_ids = (tuple(unit.derived_id for unit in result.derived_units)
                                           if result.reason == "complete" else ())
                    obligation = ledger.record_attempt(
                        selected["obligation_id"], new_refs,
                        closing_derived_ids, result.verified_proofs)
                visits += int(result.cost.get("owner_visits", result.cost.get("owner_visit_count", 0)))
                read_bytes += result_bytes
                read_tokens += result_tokens
                if residual is not None:
                    residual.record_reads(result_tokens, initial=round_index == 0)
                    if not preparatory_read or result.reason not in {
                            'evidence_reread', 'note_reread', 'catalog_page', 'history_event'}:
                        residual.record_progress(selected['obligation_id'], prerequisite,
                                                 progress_before, semantic_state(progressive))
                trace.append({"round": round_index, "obligation_id": selected["obligation_id"],
                              "tool": tool, "args": dict(args), "reason": result.reason,
                              **({"acquisition_binding": grounding.last_search}
                                 if grounding is not None and tool in {"locate", "collect"} else {}),
                              "cost": dict(result.cost), "relations": list(result.relation_ids),
                              **({'memory_node_id': getattr(content_reads, 'last_note_id', args.get('node_id'))}
                                 if tool in ('read_memory', 'read_owner', 'summarize_owner') and result.reason == 'memory_content_read' else {}),
                              "relation_views": list(result.relation_views),
                              "derived_units": [unit.derived_id for unit in result.derived_units],
                              "verified_proofs": [
                                  {"proof_id": proof.proof_id, "capability": proof.capability,
                                   "status": proof.status}
                                  for proof in result.verified_proofs],
                              "new_witnesses": [asdict(ref) for ref in new_refs],
                              "no_progress_count": (
                                  obligation.semantic_no_progress_count
                                  if progressive is not None else obligation.no_progress_count),
                              **({"operator_alignment": operator_alignment}
                                 if operator_alignment is not None else {}),
                              "settlement": settlement,
                              "support_transitions": list(support_transitions),
                              "assessment_errors": list(assessment_errors),
                              "unresolved": list(result.unresolved)})
                if (progressive is not None
                        and progressive.terminal_state(request_finish=False) == "verified_complete"):
                    terminal_state = stop = "verified_complete"
                    sufficient = True
                    support_summary = progressive.payload()
                    answer_card = progressive.answer_card(terminal_state)
                    needs = tuple(row["description"] for row in progressive.deficits)
                    break
        except (SearchBudgetExhausted, SearchInterrupted) as exc:
            # Search has ended; the same protected Reader keeps admitted evidence.
            # Global prohibitions never enter this recoverable boundary.
            trace.append({"tool": "resource_boundary", "reason": str(exc),
                          "reader_capacity_protected": True,
                          "failure_stage": getattr(exc, "stage", "search"),
                          "failure_details": getattr(exc, "details", {}),
                          "error_type": type(exc).__name__})
            stop = "search_budget_exhausted"
        except (ValueError, KeyError, TypeError) as exc:
            # A malformed plan or rejected tool result ends exploration, not the
            # delivery of already admitted evidence. Reader rechecks each item.
            trace.append({'tool': 'resource_boundary', 'reason': str(exc),
                          'failure_stage': 'search_validation', 'error_type': type(exc).__name__,
                          'reader_capacity_protected': True})
            stop = 'search_validation_failed'
        if progressive is not None:
            if terminal_state == "legacy":
                terminal_state = progressive.terminal_state(
                    request_finish=False, bounded=True)
                stop = terminal_state
                sufficient = terminal_state == "verified_complete"
                needs = tuple(row["description"] for row in progressive.deficits)
                support_summary = progressive.payload()
                answer_card = progressive.answer_card(terminal_state)
            obligation_payload = tuple(row.payload() for row in progressive.states)
        else:
            if not sufficient and any(row.status == "open" for row in ledger.rows):
                ledger.exhaust_open()
            obligation_payload = ledger.payload()
        lifecycle_state = (
            "disabled" if not self.config.operator_tool_alignment
            else "fallback" if alignment_fallback
            else "completed" if (proposed_operators
                                  and proposed_operators <= completed_operators)
            else "partially_completed" if completed_operators
            else "executable" if activation_rounds
            else "proposed" if proposed_operators
            else "inactive")
        operator_lifecycle = {
            "state": lifecycle_state,
            "proposed_operators": sorted(proposed_operators),
            "executable_operators": sorted(executable_operators),
            "completed_operators": sorted(completed_operators),
            "activation_rounds": list(dict.fromkeys(activation_rounds)),
            "fallback_reasons": list(dict.fromkeys(fallback_reasons)),
        }
        if delivery is not None:
            trace.append({'tool': 'delivery_audit', 'reason': 'host_views_recorded',
                          'requests': delivery.receipts})
        if residual is not None:
            trace.append({'tool': 'residual_audit', 'reason': 'query_allowance_closed',
                          **residual.summary(), 'events': residual.events})
        return QueryPacket(tuple(evidence.values()), needs, tuple(trace), stop,
                           self.snapshot.snapshot_hash, text_hash(question), sufficient,
                           tuple(self._read_relations(trace)), tuple(state_proofs),
                           obligation_payload, tuple(derived_units.values()),
                           tuple(verified_proofs.values()), terminal_state,
                           answer_card, support_summary, operator_lifecycle,
                           tuple(content_reads.notes.values()) if content_reads else (),
                           content.content_hash if content is not None else '')

    def _read_relations(self, trace):
        views = {row["family_id"]: row for step in trace
                 for row in step.get("relation_views", ())}
        ids = {identity for step in trace for identity in step.get("relations", ())}
        for edge in self.families.edges:
            if edge.family_id in ids:
                views.setdefault(edge.family_id, asdict(edge))
        return list(views.values())

    def answer(self, question: str, packet: QueryPacket, *, output_instruction: str = ""):
        admitted, rejected = admit_reader(self, question, packet)
        if admitted is None:
            return failure_result(rejected[0]['reason'], stage='packet', rejected=rejected)
        packet = admitted
        try:
            result = self._answer_admitted(question, packet, output_instruction=output_instruction)
        except CallFailure as exc:
            return {**failure_result(str(exc), stage='answer', evidence=packet.evidence,
                                     rejected=rejected, global_stop=exc.global_stop),
                    **({'valid_memory_notes': list(packet.memory_notes)} if packet.memory_notes else {}),
                    'failure_details': exc.details}
        if rejected:
            result['reader_admission'] = rejected
        if result.get('answer_status') == 'system_error':
            result.update(failure_stage='answer', valid_evidence=[asdict(e) for e in packet.evidence],
                          retry={'stage': 'answer', 'requires_approval': True}, scoring_status='not_eligible')
            if packet.memory_notes:
                result['valid_memory_notes'] = list(packet.memory_notes)
        return result

    def _answer_admitted(self, question, packet, *, output_instruction=''):
        common_payload = {
            "question": question, "evidence": [asdict(e) for e in packet.evidence],
            "relations": list(packet.relations), "state_proofs": list(packet.state_proofs),
            "derived_units": [asdict(unit) for unit in packet.derived_units],
            "verified_proofs": [asdict(proof) for proof in packet.verified_proofs],
        }
        if getattr(self, 'ingest_receipt', {}).get('construction_status') == 'partial':
            common_payload['source_coverage'] = self.ingest_receipt['source_coverage']
        if packet.memory_notes:
            common_payload['memory_content'] = {'rule': NOTE_RULE,
                'content_sha256': packet.memory_content_sha256, 'notes': list(packet.memory_notes)}
        # A later raw-evidence settlement may revise an existing tool result.
        # Keep that query-local review history, including its order, instead of
        # forwarding only the review attached to the original invocation.
        scope_reviews = [
            {**review, "assessment_round": step.get("round"), "assessment_phase": phase}
            for step in packet.trace
            for phase in ("pre_action_settlement", "settlement", "finish_recovery")
            if isinstance(step.get(phase), Mapping)
            for review in step[phase].get("tool_assessments", [])]
        applications = [
            {**step["settlement"]["tool_application"],
             "assessments": []}
            for step in packet.trace
            if isinstance(step.get("settlement"), Mapping)
            and step["settlement"].get("tool_application") is not None]
        for application in applications:
            application["assessments"] = [
                review for review in scope_reviews
                if review["obligation_id"] == application["obligation"]["obligation_id"]
                and (review.get("verified_proof_id") in application["verified_proof_ids"]
                     or review.get("derived_id") in application["derived_ids"])]
        if applications:
            common_payload["tool_applications"] = applications
        if packet.answer_card:
            response = self.backend.complete(SemanticRequest("answer",
                "Answer from the exact evidence, verified proofs, provenance-bound DerivedUnits, "
                "and the host AnswerCard. The AnswerCard contains only admitted support state; "
                "its terminal state is not evidence. Give the best-supported answer even when "
                "terminal_state is bounded_unresolved, provided a supported candidate or exact "
                "evidence answers the question. If pending_refs remain, inspect those exact spans "
                "before accepting candidate_values. Do not invent missing members, resolve a contested "
                "candidate without evidence, or treat topology and search history as proof. Return "
                "the shortest answer in the requested form; add explanation only when requested. "
                + ("Tool applications retain the requested scope and semantic assessments. "
                   "A certified proof establishes its own operation, not relevance to every "
                   "question constraint. Inspect remaining requirements and original witnesses; "
                   "scope assessments are semantic judgments, not new source facts. "
                   if applications else "")
                + output_instruction,
                {**common_payload, "answer_card": dict(packet.answer_card)}))
        else:
            response = self.backend.complete(SemanticRequest("answer",
                "Answer using the supplied original evidence and provenance-bound tool proposals. "
                "Open or exhausted obligations are retrieval-control diagnostics, not evidence "
                "that an answer is absent; they must not override answer-supporting content. "
                "Give the best-supported answer whenever the evidence supports one, including "
                "ordinary semantic identification or composition requested by the question. "
                "Report insufficiency only when the supplied content genuinely cannot support an answer. "
                "Return the shortest complete answer in the form the question requests; do not add "
                "dates, evidence summaries, or explanations unless the question asks for them. "
                "Source-declared speakers and times are provenance context. Relation objects "
                "and DerivedUnits are semantic proposals, while VerifiedProof objects have "
                "been deterministically replayed with their exact witnesses. Do not treat "
                "a semantic key or planner closure as proof. " + output_instruction,
                {**common_payload,
                 "obligations": list(packet.obligations),
                 "tool_diagnostics": [{"tool": row.get("tool"), "reason": row.get("reason"),
                                       "unresolved": row.get("unresolved", [])} for row in packet.trace],
                 "open_needs": list(packet.open_needs)}))
        return totalize_reader_response(response)
