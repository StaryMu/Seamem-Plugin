"""Query-local model views; the host retains complete evidence and audit state.

These are purpose-specific inputs, not lossless compression. Handles remain
stable across views and explicit reads recover omitted material. Reader receives
the original packet. No task names, gold answers or new model calls are used.
"""
from collections.abc import Mapping
from dataclasses import asdict
import json
import re

from .contracts import ToolResult, canonical_hash


DELIVERY_INSTRUCTION = """
The host retains all admitted evidence and the full audit. evidence_index lists
stable eN addresses, not raw text. candidate_evidence contains only this step's
exact text. Use read_evidence(handles=[eN]) when an omitted passage is needed;
the next planning input supplies it. Do not assume memory of previous model
calls. Constructed Claims and Owner notes aid navigation but are not new proofs.
Support states retain conclusions and witnesses; unresolved conflicts, pending
evidence, cardinality and operator requirements remain binding. Reference eN
handles directly where an evidence reference is shown as an eN string.
inspect_catalog(kind=relations|states, query=..., offset=0) retrieves a local
catalog page. An empty delivered catalog does not mean the host has no entries.
inspect_history(offset=...) retrieves one prior host event. Use these only for
the selected answer-relevant gap. Each request still consumes the query budget.
read_note(node_id=...) reopens a previously read Owner note from note_index.
"""


def _ref_key(value):
    return canonical_hash(value)


def compact_support(payload, evidence_rows):
    """Reuse assessed values, preserving pending/conflict/dependency semantics."""
    handles = {_ref_key(row['ref']): row['handle'] for row in evidence_rows}

    def references(value):
        if isinstance(value, Mapping):
            if set(value) == {'source_id', 'source_version', 'start', 'end', 'source_sha256', 'span_sha256'}:
                return handles.get(_ref_key(value), dict(value))
            return {key: references(child) for key, child in value.items()}
        if isinstance(value, (list, tuple)):
            return [references(child) for child in value]
        return value

    view = references(payload)
    for state in view.get('states', ()):
        dismissals = state.pop('dismissals', [])
        if dismissals:
            state['dismissed_witnesses'] = list({canonical_hash(ref): ref
                for row in dismissals for ref in row['witness_refs']}.values())
            state['dismissal_count'] = len(dismissals)
        state.pop('attempts', None)
        state.pop('semantic_no_progress_count', None)
    return view


def obligation_scope(ledger, identities, derived_units, verified_proofs):
    """Retain all exact witnesses for the selected obligations and dependencies."""
    identities = set(identities)
    while True:
        before = set(identities)
        for identity in before:
            identities.update(ledger.spec(identity).dependencies)
        if before == identities:
            break
    refs, derived, proofs = set(), set(), set()
    for identity in identities:
        state = ledger.state(identity)
        refs.update((*state.pending_refs, *state.supporting_refs, *state.contradicting_refs))
        for premise in state.premises:
            refs.update(premise.witness_refs)
        derived.update(state.derived_ids)
        proofs.update(state.verified_proof_ids)
    for identity in derived:
        if identity in derived_units:
            refs.update(derived_units[identity].witness_refs)
    # Proof dependencies are followed from their sealed objects, not guessed text.
    pending = list(proofs)
    while pending:
        proof = verified_proofs.get(pending.pop())
        if proof is None:
            continue
        refs.update(proof.witness_refs)
        for dependency in proof.dependency_proof_ids:
            if dependency not in proofs:
                proofs.add(dependency)
                pending.append(dependency)
    return refs, derived, proofs


class QueryDelivery:
    def __init__(self):
        self.focus_refs = set()
        self.note_ids = set()
        self.requested_note_ids = set()
        self.catalogs = {}
        self.catalog_page = None
        self.history = []
        self.history_page = None
        self.receipts = []

    @staticmethod
    def rows(evidence):
        return [{'handle': f'e{i}', **asdict(item)} for i, item in enumerate(evidence.values())]

    def plan(self, payload, evidence):
        rows = self.rows(evidence)
        by_ref = {_ref_key(asdict(ref)) for ref in self.focus_refs}
        selected = [row for row in rows if _ref_key(row['ref']) in by_ref]
        view = dict(payload)
        for key in ('evidence', 'temporal_evidence', 'candidate_evidence'):
            view.pop(key, None)
        view['candidate_evidence'] = selected
        sources = list(dict.fromkeys((row['ref']['source_id'], row['ref']['source_version'],
                                      row['ref']['source_sha256']) for row in rows))
        source_handles = {source: f'src{i}' for i, source in enumerate(sources)}
        view['evidence_sources'] = [{'handle': source_handles[source], 'source_id': source[0],
            'source_version': source[1], 'source_sha256': source[2]} for source in sources]
        view['evidence_index'] = [{
            'handle': row['handle'], 'source': source_handles[(row['ref']['source_id'],
                row['ref']['source_version'], row['ref']['source_sha256'])],
            'start': row['ref']['start'], 'end': row['ref']['end'],
            'claim_ids': row['claim_ids'], 'owner_id': row['owner_id']} for row in rows]
        if 'progressive_control' in view:
            view['progressive_control'] = compact_support(view['progressive_control'], rows)
        self.history = list(payload.get('previous_steps', ()))
        view['previous_steps'] = [self._event(row) for row in self.history[-1:]]
        view['history_count'] = len(self.history)
        if self.history_page is not None:
            view['requested_history'] = self.history_page
            self.history_page = None
        for key, kind, field in (
                ('relation_proof_contract', 'relations', 'relation_descriptors'),
                ('selection_policy_contract', 'states', 'addresses')):
            if key in view:
                contract = dict(view[key])
                self.catalogs[kind] = list(contract.pop(field, ()))
                contract[field] = []
                contract['host_entry_count'] = len(self.catalogs[kind])
                contract['access_tool'] = 'inspect_catalog'
                view[key] = contract
        # The compatibility state program can use the same addressed catalog.
        if 'state_relation_vocabulary' in view:
            self.catalogs['vocabulary'] = list(view.pop('state_relation_vocabulary'))
        if self.catalog_page is not None:
            view['requested_catalog'] = self.catalog_page
            self.catalog_page = None
        if 'memory_content' in view:
            content = dict(view['memory_content'])
            notes = content.get('notes', [])
            owners = {item.owner_id for item in evidence.values() if item.ref in self.focus_refs}
            content['notes'] = [row for row in notes if row['node_id'] not in self.note_ids
                                or row['node_id'] in self.requested_note_ids
                                or row.get('owner_id') in owners]
            content['note_index'] = [{k: row[k] for k in
                ('node_id', 'label', 'owner_id', 'raw_owner_address') if k in row} for row in notes]
            self.note_ids.update(row['node_id'] for row in notes)
            self.requested_note_ids.clear()
            view['memory_content'] = content
        self.receipts.append({'phase': 'plan', 'admitted_evidence': len(rows),
            'delivered_handles': [row['handle'] for row in selected],
            'omitted_raw_handles': [row['handle'] for row in rows if row not in selected],
            'history_events_retained_locally': len(self.history),
            'host_catalog_counts': {k: len(v) for k, v in self.catalogs.items()},
            'recovery_tools': ['read_evidence', 'inspect_catalog', 'inspect_history']})
        self.focus_refs.clear()
        return view

    @staticmethod
    def _event(row):
        return {key: row[key] for key in (
            'round', 'obligation_id', 'tool', 'reason', 'unresolved',
            'assessment_errors', 'support_transitions', 'memory_node_id') if key in row}

    def inspect_catalog(self, args):
        kind, query, offset = args.get('kind'), args.get('query', ''), args.get('offset', 0)
        if (kind not in self.catalogs or not isinstance(query, str)
                or type(offset) is not int or offset < 0):
            raise ValueError('catalog requires a known kind, query text and nonnegative offset')
        terms = set(re.findall(r'\w+', query.casefold()))
        rows = self.catalogs[kind]
        if terms:
            scored = [(len(terms & set(re.findall(r'\w+', str(row).casefold()))), i, row)
                      for i, row in enumerate(rows)]
            rows = [row for score, _, row in sorted(scored, key=lambda x: (-x[0], x[1])) if score]
        page = rows[offset:offset + 16]
        self.catalog_page = {'kind': kind, 'query': query, 'offset': offset,
            'entries': page, 'matching_count': len(rows),
            'next_offset': offset + len(page) if offset + len(page) < len(rows) else None}
        return ToolResult(reason='catalog_page' if page else 'catalog_no_match')

    def inspect_history(self, args):
        offset = args.get('offset')
        if type(offset) is not int or not 0 <= offset < len(self.history):
            raise ValueError('history offset is outside the local event log')
        self.history_page = self.history[offset]
        return ToolResult(reason='history_event')

    def read_evidence(self, args, evidence, *, bytes_left, tokens_left, token_counter):
        handles = args.get('handles')
        by_handle = {f'e{i}': item for i, item in enumerate(evidence.values())}
        if (not isinstance(handles, list) or not handles or len(handles) > 16
                or any(not isinstance(h, str) or h not in by_handle for h in handles)):
            raise ValueError('read_evidence requires 1..16 admitted eN handles')
        items = tuple(by_handle[h] for h in dict.fromkeys(handles))
        size = sum(len(item.text.encode('utf-8')) for item in items)
        tokens = sum(token_counter(item.text) for item in items)
        if size > bytes_left or tokens > tokens_left:
            return ToolResult(reason='evidence_reread_budget', unresolved=('narrow the requested handles',))
        self.focus_refs.update(item.ref for item in items)
        return ToolResult(evidence=items, reason='evidence_reread',
                          cost={'read_bytes': size, 'read_tokens': tokens})

    def read_note(self, args, notes, *, bytes_left, tokens_left, token_counter):
        identity = args.get('node_id')
        if not isinstance(identity, str) or identity not in notes:
            raise ValueError('read_note requires a node_id from note_index')
        text = json.dumps(notes[identity], ensure_ascii=False, separators=(',', ':'))
        size, tokens = len(text.encode('utf-8')), token_counter(text)
        if size > bytes_left or tokens > tokens_left:
            return ToolResult(reason='note_reread_budget')
        self.requested_note_ids.add(identity)
        return ToolResult(reason='note_reread', cost={'read_bytes': size, 'read_tokens': tokens})
