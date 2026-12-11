"""Revision 3c: append structural scopes without replacing lexical routing."""
from copy import copy
from dataclasses import asdict
from types import MethodType

from chart_common import canonical, digest
import structure_query as legacy


class IndexView:
    def __init__(self, base, extras):
        self.base = base
        self.passages = dict(base.passages, **extras)

    def rank(self, query, *, allowed=None, excluded=()):
        if allowed is not None:
            allowed = set(allowed).intersection(self.base.passages)
        return self.base.rank(query, allowed=allowed, excluded=excluded)


class AdditiveCorpus(legacy.StructuralCorpus):
    def __init__(self, base, artifact):
        # Reuse validated structural membership, but retain every native object.
        structural = legacy.StructuralCorpus(base, artifact)
        self.__dict__.update(base.__dict__)
        self.structure = artifact
        self.owners = dict(base.owners)
        self.owner_units = {h:list(v) for h,v in base.owner_units.items()}
        self.children = {h:list(v) for h,v in base.children.items()}
        self.native_owners = {h:set(v) for h,v in base.native_owners.items()}
        self.claims_by_owner = {h:list(v) for h,v in base.claims_by_owner.items()}
        self.addresses = dict(base.addresses)
        self.unit_keys = structural.unit_keys
        self.positional = structural.positional
        self.positional_text = {}
        extras, aliases = {}, {}
        for key, text in structural.positional_text.items():
            address = structural.addresses[key]
            if address[2] == base.addresses[key][2]:
                aliases[key] = key
                continue
            alias = 'position-' + digest(canonical(asdict(address[2])))
            aliases[key] = alias
            self.addresses[alias] = address
            self.positional_text[alias] = text
            extras[alias] = legacy.Passage(alias, '', text)
        for handle, value in structural.owners.items():
            if handle in self.owners:
                raise ValueError('Structural/native handle collision')
            self.owners[handle] = value
            keys = structural.owner_units[handle]
            self.owner_units[handle] = [aliases.get(k,k) for k in keys] if handle in self.positional else list(keys)
            self.children[handle] = list(structural.children[handle])
            self.claims_by_owner[handle] = list(structural.claims_by_owner.get(handle,()))
        self.index = IndexView(base.index, extras)
        self.native_handles = set(base.owners)
        assert all(self.addresses[k] == v for k,v in base.addresses.items())
        assert all(self.index.passages[k] == v for k,v in base.index.passages.items())

    def describe(self, handle):
        if handle in self.native_handles:
            return legacy.baseline.Corpus.describe(self, handle)
        return super().describe(handle)


def query(memory, question):
    corpus = AdditiveCorpus(legacy.baseline.Corpus(memory), memory._structure_overlay)
    native = memory._semantic_native
    memory._semantic_receipt(dict(event='semantic_query_start',question_sha256=native.text_hash(question),
                                 snapshot=memory.snapshot.snapshot_hash))
    return legacy.StructuralDriver(memory,native,corpus,memory._semantic_receipt).run(question)


def attach(memory, *, enabled=False, artifact=None):
    if not enabled:
        return memory
    legacy.attach(memory,enabled=True,artifact=artifact)
    memory.query = MethodType(query,memory)
    return memory
