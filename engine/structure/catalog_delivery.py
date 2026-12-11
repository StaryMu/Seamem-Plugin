"""Opt-in G repair: fresh catalog slots and operation-bound source admission."""
import inspect
import textwrap
from types import MethodType

import group_bootstrap as groups
import survey as survey


class UnreadCatalogIndex:
    def __init__(self, base, delivered):
        self.base, self.delivered, self.passages = base, delivered, base.passages

    def rank(self, query, *, allowed=None, excluded=()):
        return self.base.rank(query, allowed=allowed,
                              excluded=set(excluded) | set(self.delivered))


class Corpus(survey.Corpus):
    def catalog(self, query, owners=(), offset=0, limit=24):
        delivered = getattr(self, '_catalog_delivered', {})
        if owners or not query or not delivered:
            return super().catalog(query, owners, offset, limit)
        # Only this query-local directory lookup uses the filtered index. Reads,
        # review, structural membership and the frozen global index are unchanged.
        original = self.index
        self.index = UnreadCatalogIndex(original, delivered)
        try:
            return super().catalog(query, owners, offset, limit)
        finally:
            self.index = original


class Driver(groups.Driver):
    def __init__(self, *args):
        super().__init__(*args)
        self.corpus._catalog_delivered = self.frontier.delivered
        self._admitted_catalogs = {}

    def catalog_needs_admission(self, catalog, round_index):
        if round_index < 2:
            return True
        if id(catalog) in self._admitted_catalogs:
            return False
        # The inherited driver creates matched catalogs only during startup.
        # Later unranked browsing/surveys expose no match_ref and gain no reads.
        return any(e.get('match_ref') and not e.get('match_excerpt_truncated', True)
                   for e in catalog['entries'])

    def admit_catalog(self, catalog, evidence, key_handles, evidence_owners,
                      bytes_used, tokens_used, round_index):
        before = len(evidence)
        result = super().admit_catalog(catalog, evidence, key_handles,
            evidence_owners, bytes_used, tokens_used, round_index)
        self._admitted_catalogs[id(catalog)] = catalog
        self.receipt(dict(event='catalog_delivery', round=round_index,
            query=catalog.get('query'), added_originals=len(evidence)-before,
            delayed_startup_admission=round_index >= 2,
            read_bytes=result[0], read_tokens=result[1]))
        return result


ADMISSION = 'if round_index < 2:\n            bytes_used,tokens_used=self.admit_catalog('


def delivery_source(source):
    assert source.count(ADMISSION) == 1, 'Inherited catalog admission changed'
    return source.replace(ADMISSION,
        'if self.catalog_needs_admission(catalog, round_index):\n'
        '            bytes_used,tokens_used=self.admit_catalog(')


def repaired_run():
    # Reuse the exact inherited survey insertion and request validator. The
    # Planner decisions, finish rule and post-startup browse policy stay intact.
    source = textwrap.dedent(inspect.getsource(survey.patched_run))
    anchor = "    namespace=dict(vars(baseline));namespace['validate_request']=validate"
    assert source.count(anchor) == 1
    source = source.replace(anchor, '    source=delivery_source(source)\n' + anchor)
    namespace = dict(vars(survey), delivery_source=delivery_source)
    exec(compile(source, '<catalog-delivery-source>', 'exec'), namespace)
    return namespace['patched_run']()


Driver.run = repaired_run()


def query(memory, question):
    assert not memory._survey_fixed
    corpus = Corpus(survey.baseline.Corpus(memory), memory._structure_overlay,
                    memory._survey_descriptions, question)
    memory._survey_corpus = corpus
    memory._initial_owner_groups, memory._initial_groups_shown = [], False
    native = memory._semantic_native
    memory._semantic_receipt(dict(event='semantic_query_start',
        question_sha256=native.text_hash(question), snapshot=memory.snapshot.snapshot_hash))
    return Driver(memory, native, corpus, memory._semantic_receipt).run(question)


def attach(memory, *, enabled=False):
    if not enabled:
        return memory
    original = getattr(memory._v1_original_query, '__func__', memory._v1_original_query)
    if original not in (groups.query, survey.query):
        raise ValueError('Catalog repair requires frozen G without another query overlay')
    memory._v1_original_query = MethodType(query, memory)
    return memory
