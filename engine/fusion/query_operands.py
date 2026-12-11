"""Ephemeral, exact-source operands for the existing state/relation kernels.

LLM semantics remain provisional. No snapshot, alias table or persistent Claim is
edited; replay reconstructs the local view from admitted witnesses and host policy.
"""
from copy import copy
from dataclasses import asdict, replace
from collections.abc import Mapping

from .claim_graph import ClaimGraphView, GraphClaim, EntityAlias, RelationDescriptor, normal_key
from .contracts import EvidenceRef, canonical_hash, text_hash
from .proofs import seal_proof, SUPPORTING_PROOF_STATUSES
from .query_grounding import exact_span, bind_span
from .semantic import component_positions
from .state_resolution import create_selection_policy, StateSelectionResolver


OPERAND_SCHEMA = [{"handle": "visible eN", "subject": {"surface": "exact text", "start": "optional"},
                   "relation": {"surface": "exact text", "start": "optional"},
                   "value": {"surface": "exact text", "start": "optional"},
                   "relation_key": "local semantic relation name; preserve distinctions"}]
OPERAND_INSTRUCTION = """If a read fact has no stored Claim address, pass operands to
select_state or prove_relation_path. Each operand binds exact subject/relation/value
spans inside one eN and a semantic relation_key. Entity keys come from the exact full
subject/value surfaces; do not merge similar names or turn pronouns into global aliases.
Supply every read competing version of the chosen address. Order comes only from host
authority, never from a number you invent. These query-local interpretations do not
prove extraction correctness or that unread sources contain no later version.
Relation step cue_spans quote the ORIGINAL QUESTION, without an evidence handle;
operands quote the READ RECORD. They are different inputs, even for an intermediate hop."""


def bind_relation_request(question, args):
    """Materialize optional cue coordinates for the unchanged relation kernel.

    Cues describe the question's requested relation; source facts belong in
    operands. A fact absent from the question cannot become a question cue.
    """
    steps = args.get("steps")
    if not isinstance(steps, list):
        return args  # The existing kernel reports structural request errors.
    bound = []
    for step in steps:
        if not isinstance(step, Mapping) or not isinstance(step.get("cue_spans"), list):
            bound.append(step)
            continue
        try:
            # Full legacy cues retain the kernel's existing canonicalization.
            # Only the new quote-only form needs its coordinates materialized.
            cues = [dict(cue) if isinstance(cue, Mapping) and set(cue) == {"surface", "start", "end"}
                    else bind_span(question, cue) for cue in step["cue_spans"]]
        except (ValueError, TypeError) as exc:
            raise ValueError("relation cues must quote the original question; put read facts in operands: " + str(exc)) from exc
        bound.append({**step, "cue_spans": cues})
    return {**args, "steps": bound}


def bind_operands(raw, evidence):
    if not isinstance(raw, list) or not raw:
        raise ValueError("operands must be a nonempty list")
    handles = {f"e{i}": item for i, item in enumerate(evidence.values())}
    bindings = []
    for row in raw:
        if not isinstance(row, Mapping) or set(row) != {"handle", "subject", "relation", "value", "relation_key"}:
            raise ValueError("operand requires handle, exact components and relation_key")
        item = handles[row["handle"]]
        key = row["relation_key"]
        if not isinstance(key, str) or not normal_key(key):
            raise ValueError("operand relation key must be nonblank")
        if any(not isinstance(row[part], Mapping) or set(row[part]) - {'surface', 'start', 'end'}
               for part in ('subject', 'relation', 'value')):
            raise ValueError('operand component requires exact span fields')
        flat = {part: row[part]['surface'] for part in ('subject', 'relation', 'value')}
        flat.update({part + '_start': row[part].get('start') for part in ('subject', 'relation', 'value')})
        positions = component_positions(item.text, flat)
        spans = {part: {'surface': flat[part], 'start': start, 'end': start + len(flat[part])}
                 for part, start in zip(('subject', 'relation', 'value'), positions)}
        bindings.append({"ref": asdict(item.ref), "relation_key": normal_key(key), **spans})
    return bindings


def readiness(memory, evidence, proofs):
    """Describe available operands and missing interpretation without inventing any."""
    from collections import defaultdict
    addresses = defaultdict(lambda: {'handles': [], 'claim_ids': [], 'values': []})
    missing = []
    graph = memory.claim_graph.claim_map if memory.claim_graph is not None else {}
    for index, item in enumerate(evidence.values()):
        handle = f'e{index}'
        visible = [graph[cid] for cid in item.claim_ids if cid in graph]
        if not visible:
            missing.append(handle)
        for claim in visible:
            row = addresses[(claim.subject_key, claim.relation_key)]
            row['handles'].append(handle)
            row['claim_ids'].append(claim.claim_id)
            row['values'].append(claim.value_key)
    return {'known_addresses': [
                {'address': list(address), 'handles': list(dict.fromkeys(row['handles'])),
                 'claim_ids': list(dict.fromkeys(row['claim_ids'])),
                 'distinct_values': list(dict.fromkeys(row['values'])),
                 'state_tool_args': {'requested_addresses': [list(address)]}}
                for address, row in sorted(addresses.items())],
            'needs_operands': missing,
            'state_authority_available': memory.selection_policy is not None,
            'state_proof_ids': [p.proof_id for p in proofs.values()
                                if p.capability == 'state_selection'],
            'rule': 'needs_operands records remain exact evidence. Interpret their exact components '
                    'through the operands argument of the existing state/relation tool; do not guess '
                    'missing Claims or assume stored Claims cover every assertion in a read interval.'}


def local_memory(memory, question, bindings, evidence):
    refs = {item.ref for item in evidence}
    base = memory.claim_graph
    claims = list(base.claims) if base is not None else []
    aliases = list(base.entity_aliases) if base is not None else []
    descriptors = {r.relation_key: r for r in base.relation_descriptors} if base is not None else {}
    local_ids = []
    for row in bindings:
        if set(row) != {"ref", "relation_key", "subject", "relation", "value"}:
            raise ValueError("invalid persisted operand")
        ref = EvidenceRef(**row["ref"])
        if ref not in refs:
            raise ValueError("operand witness not admitted")
        text = memory.snapshot.read(ref)
        spans = {part: exact_span(text, row[part]) for part in ("subject", "relation", "value")}
        intervals = sorted((span["start"], span["end"]) for span in spans.values())
        if any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
            raise ValueError("operand components must occupy distinct source spans")
        key = normal_key(row["relation_key"])
        if not key or key != row["relation_key"]:
            raise ValueError("operand relation key changed")
        identity = "local:" + canonical_hash({"question": text_hash(question), "binding": row})
        if identity in local_ids:
            continue
        local_ids.append(identity)
        subject, relation, value = (spans[part]["surface"] for part in ("subject", "relation", "value"))
        claims.append(GraphClaim(identity, subject, relation, value, normal_key(subject), key,
                                 normal_key(value), ref, text, ref.source_id))
        aliases.append(EntityAlias(normal_key(subject), normal_key(subject), (identity,)))
        previous = descriptors.get(key)
        surfaces = tuple(dict.fromkeys((*(previous.observed_relation_surfaces if previous else ()), relation)))
        frames = tuple(dict.fromkeys((*(previous.masked_clause_witnesses if previous else ()),
                                      "<SUBJECT> " + relation + " <VALUE>")))
        descriptors[key] = RelationDescriptor(key, "subject_to_value", surfaces, frames)
    graph = ClaimGraphView(memory.snapshot.snapshot_hash, tuple(claims), tuple(descriptors.values()),
                           tuple(aliases), base.observation_issues if base else (),
                           {"query_local": True, "question_sha256": text_hash(question),
                            "base_view": base.view_sha256 if base else None, "bindings": bindings})
    policy = memory.selection_policy
    if policy is not None:
        parameters = dict(policy.parameters)
        # Only the adapter-sealed source-order receipt can extend precedence to new operands.
        source_order = {(r["source_id"], r["source_version"]): r["order"] for r in
                        parameters.get("source_order_receipt", {}).get("source_rows", ())}
        orders = dict(parameters.get("order_by_claim_id", {}))
        orders.update({c.claim_id: source_order[c.ref.source_key] for c in graph.claims
                       if c.claim_id in local_ids and c.ref.source_key in source_order})
        if orders:
            parameters["order_by_claim_id"] = orders
        policy = create_selection_policy(policy.policy_id, policy.authority, policy.mode, parameters)
    scoped = copy(memory)
    scoped.claim_graph, scoped.selection_policy = graph, policy
    scoped.state_selector = StateSelectionResolver(graph)
    scoped.config = replace(memory.config, query_contract_bindings=False)
    return scoped


def unwrap(proof):
    local = proof.audit.get("query_local")
    if local is None:
        return proof
    audit = {k: v for k, v in proof.audit.items() if k != "query_local"}
    conclusion = {k: v for k, v in proof.conclusion.items() if k != "operand_scope"}
    return seal_proof(replace(proof, proof_id=local["core_id"], status=local["core_status"],
                              witness_refs=tuple(EvidenceRef(**r) for r in local["core_refs"]),
                              dependency_proof_ids=tuple(local["core_dependencies"]),
                              conclusion=conclusion, audit=audit, proof_sha256=""))


def wrap(proof, bindings, scoped, id_map):
    local = {"bindings": bindings, "core_id": proof.proof_id, "core_status": proof.status,
             "core_refs": [asdict(r) for r in proof.witness_refs],
             "core_dependencies": list(proof.dependency_proof_ids)}
    conclusion = dict(proof.conclusion)
    if proof.status in SUPPORTING_PROOF_STATUSES:
        selected = set(conclusion.get("selected_claim_ids", ()))
        conclusion["operand_scope"] = {
            "semantics": "LLM interpretation of exact read spans; conditional result",
            "coverage": "stored Claims plus supplied read operands; unread records not certified",
            "selected_values": [{"subject": c.subject, "relation": c.relation_key, "value": c.value,
                                 "ref": asdict(c.ref)} for c in scoped.claim_graph.claims if c.claim_id in selected]}
    identity = "proof:" + canonical_hash({"core": proof.proof_sha256, "bindings": bindings})[:24]
    id_map[proof.proof_id] = identity
    return seal_proof(replace(proof, proof_id=identity,
        status="provisional" if proof.status in SUPPORTING_PROOF_STATUSES else proof.status,
        conclusion=conclusion, audit={**proof.audit, "query_local": local},
        witness_refs=tuple(dict.fromkeys((*proof.witness_refs, *(EvidenceRef(**r["ref"]) for r in bindings)))),
        dependency_proof_ids=tuple(id_map.get(k, k) for k in proof.dependency_proof_ids), proof_sha256=""))


def execute(memory, tool, question, args, evidence, proofs, **budget):
    raw = args.get("operands")
    bindings = bind_operands(raw, evidence) if raw is not None else None
    scope = args.get("temporal_scope")
    prior_id = scope.get("state_proof_id") if isinstance(scope, Mapping) else None
    prior = proofs.get(prior_id)
    prior_bindings = prior.audit.get("query_local", {}).get("bindings") if prior else None
    if bindings is None:
        bindings = prior_bindings
    if not bindings:
        raise ValueError("query-local tool requires operands or a local state proof")
    if prior_bindings and canonical_hash(prior_bindings) != canonical_hash(bindings):
        raise ValueError("state proof and relation operands use different local scopes")
    scoped = local_memory(memory, question, bindings, tuple(evidence.values()))
    core_proofs = {unwrap(p).proof_id: unwrap(p) for p in proofs.values()}
    core_args = {k: v for k, v in args.items() if k != "operands"}
    if prior_bindings:
        core_args["temporal_scope"] = {**scope, "state_proof_id": unwrap(prior).proof_id}
    result = getattr(scoped, tool)(question, core_args, evidence, core_proofs, **budget)
    ids = {unwrap(p).proof_id: p.proof_id for p in proofs.values()}
    wrapped = tuple(wrap(p, bindings, scoped, ids) for p in result.verified_proofs)
    return replace(result, verified_proofs=wrapped)


def verify(memory, proof, question, proofs, evidence):
    local = proof.audit["query_local"]
    scoped = local_memory(memory, question, local["bindings"], evidence)
    core = unwrap(proof)
    core_proofs = {unwrap(p).proof_id: unwrap(p) for p in proofs.values()}
    if not scoped._verify_verified_proof(core, question, core_proofs, evidence):
        return False
    ids = {unwrap(p).proof_id: p.proof_id for p in proofs.values() if p.proof_id != proof.proof_id}
    replay = wrap(core, local["bindings"], scoped, ids)
    return canonical_hash(asdict(replay)) == canonical_hash(asdict(proof))
