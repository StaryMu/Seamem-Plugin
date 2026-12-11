"""Item-level Reader admission. Never turn invalid proposals into raw facts."""
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, replace

from .contracts import canonical_hash, text_hash
from .proofs import verify_proof


def admit(memory, question, packet):
    rejected = []
    def reject(kind, identity, reason):
        rejected.append({'kind': kind, 'object': identity, 'reason': reason})

    if (packet.snapshot_hash != memory.snapshot.snapshot_hash
            or packet.question_sha256 != text_hash(question)):
        reject('packet', 'binding', 'snapshot_or_question_mismatch')
        return None, rejected
    content = getattr(memory, 'memory_content', None)
    expected_content_hash = content.content_hash if content is not None else ''
    if (packet.memory_content_sha256 != expected_content_hash
            or packet.memory_notes and content is None
            or content is not None and content.snapshot_hash != packet.snapshot_hash):
        reject('packet', 'memory_content', 'memory_content_binding_mismatch')
        return None, rejected
    notes, bad_notes = [], set()
    for row in packet.memory_notes:
        identity = row.get('node_id') if isinstance(row, Mapping) else None
        try:
            valid = identity not in {n['node_id'] for n in notes} and row == content.view(
                identity, include_summary=not row.get('summary_omitted', False))
        except (KeyError, TypeError, AttributeError, ValueError):
            valid = False
        if valid:
            notes.append(row)
        else:
            bad_notes.add(str(identity))
            reject('memory_note', str(identity), 'memory_note_changed_or_unavailable')
    evidence = []
    for item in packet.evidence:
        try:
            if memory.snapshot.read(item.ref) != item.text:
                reason = 'source_text_changed'
            elif item.declared_metadata != memory.snapshot.source_map[item.ref.source_key].metadata_for_ref(item.ref):
                reason = 'source_metadata_changed'
            else:
                evidence.append(item)
                continue
        except (ValueError, KeyError, IndexError):
            reason = 'source_ref_unavailable'
        reject('evidence', asdict(item.ref), reason)
    refs = {e.ref for e in evidence}
    removed_ref_hashes = {canonical_hash(asdict(e.ref)) for e in packet.evidence if e.ref not in refs}
    anchors = {a.anchor_id for e in evidence for a in e.declared_metadata.anchors}
    relations, states = [], []
    for index, row in enumerate(packet.relations):
        try:
            valid = (memory.families.validate_relation_view(row)
                     and not any(canonical_hash(ref) in removed_ref_hashes
                                 for ref in row.get('evidence_refs', ())))
        except (KeyError, TypeError, ValueError):
            valid = False
        if valid:
            relations.append(row)
        else:
            reject('relation', row.get('family_id', str(index)), 'relation_replay_failed')
    for index, row in enumerate(packet.state_proofs):
        try:
            valid = (memory.state_adapter is not None and memory.projection is not None
                     and memory.state_adapter.verify_state_proof(memory.projection, question, row,
                                                                evidence_refs=tuple(refs)))
        except (KeyError, TypeError, ValueError):
            valid = False
        if valid:
            states.append(row)
        else:
            reject('state_proof', str(index), 'compatibility_proof_replay_failed')
    counts = Counter(p.proof_id for p in packet.verified_proofs)
    proofs = {p.proof_id: p for p in packet.verified_proofs}
    def closed(proof, visited=frozenset()):
        if proof.proof_id in visited:
            return False
        return all(identity in proofs and closed(proofs[identity], visited | {proof.proof_id})
                   for identity in proof.dependency_proof_ids)
    bad = set()
    for proof in packet.verified_proofs:
        reason = None
        if counts[proof.proof_id] != 1:
            reason = 'duplicate_proof_id'
        elif not verify_proof(proof, memory.snapshot, question):
            reason = 'proof_seal_invalid'
        elif not set(proof.witness_refs) <= refs:
            reason = 'proof_witness_removed'
        elif not closed(proof):
            reason = 'proof_dependency_invalid'
        else:
            try:
                if not memory._verify_verified_proof(proof, question, proofs, tuple(evidence)):
                    reason = 'proof_replay_failed'
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                reason = 'proof_replay_' + type(exc).__name__
        if reason:
            bad.add(proof.proof_id)
            reject('proof', proof.proof_id, reason)
            rejected[-1]['capability'] = proof.capability
    while True:
        extra = {p.proof_id for p in packet.verified_proofs
                 if set(p.dependency_proof_ids) & bad} - bad
        if not extra:
            break
        for identity in sorted(extra):
            reject('proof', identity, 'dependency_removed')
        bad |= extra
    bad_derived = set()
    # DerivedUnit and proof siblings from one tool share the operation's validity.
    for step in packet.trace:
        app = (step.get('settlement') or {}).get('tool_application')
        if app and set(app.get('verified_proof_ids', ())) & bad:
            bad_derived.update(app.get('derived_ids', ()))
    derived = []
    for unit in packet.derived_units:
        if (unit.derived_id not in bad_derived and set(unit.witness_refs) <= refs
                and set(unit.anchor_ids) <= anchors):
            derived.append(unit)
        else:
            bad_derived.add(unit.derived_id)
            reject('derived', unit.derived_id, 'witness_anchor_or_sibling_proof_removed')
    if not rejected:
        return packet, []  # Preserve successful payload byte-for-byte.

    bad_ids = bad | bad_derived | bad_notes | {str(r['object']) for r in rejected if r['kind'] == 'relation'}
    removed_refs = removed_ref_hashes
    def affected(value):
        if isinstance(value, str):
            return value in bad_ids
        if isinstance(value, Mapping):
            if canonical_hash(value) in removed_refs:
                return True
            return any(affected(v) for v in value.values())
        if isinstance(value, (tuple, list)):
            return any(affected(v) for v in value)
        return False

    # Candidate strings cannot be split by provenance once their support row is
    # affected. Keep the obligation identity; let Reader use surviving originals.
    def clean_state(row):
        if not affected(row):
            return row
        return {k: v for k, v in row.items()
                if k in {'obligation_id', 'description', 'answer_slot', 'capability',
                         'essential', 'cardinality', 'parent_id'}}
    obligations = tuple(clean_state(row) for row in packet.obligations)
    card = dict(packet.answer_card)
    if card:
        card['support'] = [clean_state(row) for row in card.get('support', ())]
        card['terminal_state'] = 'bounded_unresolved'
    # Traces are diagnostic history, not a second channel for removed conclusions.
    trace = tuple(step for step in packet.trace if not affected(step))
    summary = {} if affected(packet.support_summary) else packet.support_summary
    return replace(packet, evidence=tuple(evidence), memory_notes=tuple(notes), relations=tuple(relations),
                   state_proofs=tuple(states), derived_units=tuple(derived),
                   verified_proofs=tuple(p for p in packet.verified_proofs if p.proof_id not in bad),
                   obligations=obligations, answer_card=card, support_summary=summary,
                   trace=trace, planner_claimed_sufficient=False,
                   terminal_state='bounded_unresolved'), rejected


def failure_result(reason, *, stage, evidence=(), rejected=(), global_stop=False):
    return {'answer': 'No model answer was produced because execution failed: ' + reason,
            'answer_status': 'system_error', 'answer_reason': reason,
            'failure_stage': stage, 'global_stop': global_stop,
            'valid_evidence': [asdict(e) for e in evidence],
            'reader_admission': list(rejected), 'scoring_status': 'not_eligible',
            'retry': {'stage': stage, 'requires_approval': True}}
