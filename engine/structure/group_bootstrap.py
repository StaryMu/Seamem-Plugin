"""Bounded original delivery for field groups already in the first directory."""
from dataclasses import asdict, replace
from types import MethodType

import survey as survey
from harness.profiles.baseline.semantic_family import covering_handle


RECORDS_PER_GROUP = 3
BUDGET_DIVISOR = 32
VIEW_CONTRACT = (
    'Bodies below are admitted source originals; their handles and source references '
    'are in evidence_inventory. The matching Owner descriptions remain derived '
    'navigation, not original facts. This initial sample does not certify coverage '
    'or sufficiency. Existing actions and finish semantics are unchanged.'
)


def has_field_groups(artifact):
    return any(node['kind'] == 'field' for node in artifact['nodes'].values())


def distinct_keys(corpus, owner):
    keys = corpus.owner_units[owner]
    ranked = [k for k, _ in corpus.survey_index.rank(corpus.clean_query, allowed=keys)]
    if not ranked:
        ranked = [k for k, _ in corpus.survey_index.rank(corpus.describe(owner)['description'], allowed=keys)]
    ranked += [k for k in keys if k not in set(ranked)]
    seen, selected = set(), []
    for key in ranked:
        text = corpus.index.passages[key].text
        if text not in seen:
            seen.add(text)
            selected.append(key)
            if len(selected) == RECORDS_PER_GROUP:
                break
    return selected


class Driver(survey.Driver):
    def admit_catalog(self, catalog, evidence, key_handles, evidence_owners,
                      bytes_used, tokens_used, round_index):
        bytes_used, tokens_used = super().admit_catalog(catalog, evidence, key_handles,
            evidence_owners, bytes_used, tokens_used, round_index)
        if round_index != 0 or getattr(self, '_first_groups_done', False):
            return bytes_used, tokens_used
        self._first_groups_done = True
        m, c = self.memory, self.corpus
        owners = list(dict.fromkeys(e['handle'] for e in catalog['entries']
            if e.get('structure_kind') == 'field' and e.get('description_kind') == 'gd'))
        if not owners:
            return bytes_used, tokens_used
        count = len(owners)
        token_allowance = min(m.config.max_read_tokens // BUDGET_DIVISOR,
            m.config.max_read_tokens - m.config.max_read_tokens // 10 - tokens_used)
        byte_allowance = min(m.config.max_read_bytes // BUDGET_DIVISOR,
            m.config.max_read_bytes - m.config.max_read_bytes // 10 - bytes_used)
        reserved_slots = min(m.config.reads_per_locate, m.config.max_evidence // 10)
        per_tokens, per_bytes = max(0, token_allowance // count), max(0, byte_allowance // count)
        groups = []
        for owner in owners:
            keys = distinct_keys(c, owner)
            description = c.describe(owner)['description']
            existing = {key: covering_handle(evidence, c.addresses[key][2]) for key in keys}
            pending_keys = [key for key in keys if existing[key] is None]
            tokens = m.token_counter(description) + sum(m.token_counter(c.index.passages[k].text) for k in pending_keys)
            nbytes = len(description.encode('utf-8')) + sum(len(c.index.passages[k].text.encode('utf-8')) for k in pending_keys)
            if (not keys or tokens > per_tokens or nbytes > per_bytes
                    or len(evidence) + len(pending_keys) > m.config.max_evidence - reserved_slots):
                self.receipt(dict(event='bootstrap_group', issuer='host_initial_directory', owner=owner,
                    admitted=0, deferred=True, quota=RECORDS_PER_GROUP))
                continue
            pending = []
            for key in pending_keys:
                item = self.read_exact(key, per_bytes, per_tokens)
                if item is None:
                    raise RuntimeError('Preflight-fit initial group failed source materialization')
                pending.append((key, item))
            for key, item in pending:
                handle = 'e' + str(len(evidence))
                evidence[handle] = item
                key_handles[key] = existing[key] = handle
                evidence_owners[handle] = owner
                self.frontier.record_delivered([survey.Candidate(key, 'bootstrap_group', 0.0)])
            handles = list(dict.fromkeys(existing[key] for key in keys))
            assert all(h in evidence for h in handles)
            groups.append(dict(owner_handle=owner,
                originals=[dict(handle=h, text=evidence[h].text) for h in handles]))
            c.forwarded[owner] = dict(owner=owner, description=description,
                status='derived; admitted originals override', anchor_count=len(handles))
            bytes_used += nbytes
            tokens_used += tokens
            self.receipt(dict(event='bootstrap_group', issuer='host_initial_directory', owner=owner,
                admitted=len(pending), deferred=False, quota=RECORDS_PER_GROUP, handles=handles,
                source_refs=[asdict(evidence[h].ref) for h in handles],
                read_tokens=tokens, read_bytes=nbytes))
        m._initial_owner_groups = groups
        return bytes_used, tokens_used


class Backend:
    def __init__(self, base, memory):
        self.base, self.memory = base, memory

    def __getattr__(self, name):
        return getattr(self.base, name)

    def complete(self, request):
        groups = getattr(self.memory, '_initial_owner_groups', [])
        if request.stage == 'plan' and groups and not getattr(self.memory, '_initial_groups_shown', False):
            self.memory._initial_groups_shown = True
            request = replace(request, payload=dict(request.payload,
                initial_group_evidence=dict(contract=VIEW_CONTRACT, groups=groups)))
        return self.base.complete(request)


def query(memory, question):
    assert not memory._survey_fixed
    corpus = survey.Corpus(survey.baseline.Corpus(memory), memory._structure_overlay,
                          memory._survey_descriptions, question)
    memory._survey_corpus = corpus
    memory._initial_owner_groups, memory._initial_groups_shown = [], False
    native = memory._semantic_native
    memory._semantic_receipt(dict(event='semantic_query_start',
        question_sha256=native.text_hash(question), snapshot=memory.snapshot.snapshot_hash))
    return Driver(memory, native, corpus, memory._semantic_receipt).run(question)


def attach(memory, *, enabled=False):
    if not enabled or not has_field_groups(memory._structure_overlay):
        return memory
    # V1 still owns question projection; only its underlying delivery driver changes.
    memory._v1_original_query = MethodType(query, memory)
    memory.backend = Backend(memory.backend, memory)
    return memory
