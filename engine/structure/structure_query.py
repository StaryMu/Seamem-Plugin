"""Opt-in routing and positional reads; no prompt, finish, Family or Reader changes."""
from dataclasses import asdict
from pathlib import Path
from types import MethodType
import inspect
import sys

from chart_common import REPO, canonical
from structure_owners import validate

sys.path.insert(0,str(REPO/'final/src'))
from harness.profiles.baseline import semantic_driver as baseline
from harness.profiles.baseline.semantic_retrieval import BM25Index, Passage, RetrievalFrontier, Candidate


class StructuralCorpus(baseline.Corpus):
    def __init__(self, base, artifact):
        self.__dict__.update(base.__dict__)
        validate(artifact,self.memory.snapshot.snapshot_hash)
        self.structure=artifact
        self.owners,self.owner_units,self.children,self.native_owners,self.claims_by_owner={},{},{},{},{}
        ref_keys={canonical(asdict(ref)):k for k,(_,_,ref) in self.addresses.items()}
        self.unit_keys={u['unit_id']:ref_keys[canonical(u['ref'])] for u in artifact['units']}
        if set(self.unit_keys.values())!=set(self.addresses):
            raise ValueError('Overlay must preserve every original native address')
        self.addresses=dict(self.addresses)
        self.positional_text={}
        for uid,u in artifact.get('positional_read_units',{}).items():
            key=self.unit_keys[uid]
            index,unit,old_ref=self.addresses[key]
            ref=type(old_ref)(**u['ref'])
            if index.source.read(ref)!=u['text']:
                raise ValueError('Positional read differs from immutable source')
            self.addresses[key]=(index,unit,ref)
            self.positional_text[key]=u['text']
        routes={}
        self.positional=set()
        for h,n in artifact['nodes'].items():
            keys=[self.unit_keys[u] for u in n['unit_ids']]
            index=self.addresses[keys[0]][0]
            self.owners[h]=(index,h)
            self.owner_units[h]=keys
            self.children[h]=n['children']
            if n['kind'] in ('source','session','position'):
                self.positional.add(h)
            if n['kind']!='lexical':
                routes.update({key:h for key in keys})
        self.index=BM25Index([Passage(key,routes[key],self.positional_text.get(key,passage.text))
                             for key,passage in base.index.passages.items()])
        source_keys={}
        scopes_by_key={key:[] for key in self.addresses}
        for h,keys in self.owner_units.items():
            for key in keys:
                scopes_by_key[key].append(h)
        for key,(_,_,ref) in self.addresses.items():
            source_keys.setdefault(ref.source_key,[]).append((key,ref))
        for claim in self.memory.snapshot.claims:
            touched_keys={key for key,ref in source_keys.get(claim.ref.source_key,[])
                          if ref.start<claim.ref.end and claim.ref.start<ref.end}
            touched={routes[key] for key in touched_keys}
            for h in touched:
                self.native_owners.setdefault(claim.owner_id,set()).add(h)
            for h in {h for key in touched_keys for h in scopes_by_key[key]}:
                self.claims_by_owner.setdefault(h,[]).append(claim.claim_id)

    def describe(self,handle):
        n=self.structure['nodes'][handle]
        index,owner=self.owners[handle]
        annotations=[a for a in getattr(index,'annotations',{}).values() if a.get('owner_id')==owner]
        if annotations:
            text=annotations[-1].get('summary','')
            kind='existing_owner_annotation'
        else:
            metadata=n['metadata']
            if n['kind']=='field':
                header=f"{metadata['field']}: {metadata['value']}\n"
            else:
                header=n['kind']+' '+str({k:v for k,v in metadata.items() if k!='structural_scope'})+'\n'
            text=header+'\n'.join(self.index.passages[k].text for k in self.owner_units[handle][:2])
            kind='declared_structure_and_exact_excerpt'
        return dict(handle=handle,description=text[:400],description_kind=kind,
            description_truncated=len(text)>400,units=len(self.owner_units[handle]),children=self.children[handle])


class StructuralFrontier(RetrievalFrontier):
    def __init__(self,corpus):
        super().__init__(corpus.index)
        self.by_owner.update(corpus.owner_units)
        self.positional=corpus.positional

    def propose(self,query,selected_owners,relation_owners=(),*,limit=8,include_global=True,global_limit=None):
        selected=list(dict.fromkeys(selected_owners))
        scopes=[h for h in selected if h in self.positional]
        if not scopes:
            return super().propose(query,selected,relation_owners,limit=limit,
                include_global=include_global,global_limit=global_limit)
        if not set(selected).issubset(self.by_owner):
            raise ValueError('Unknown structural Owner')
        # Preserve the existing global bootstrap lane, but read selected positional
        # scopes in source order instead of scattering their units by query score.
        ordered=[]
        seen=set(self.delivered)
        for h in scopes:
            for key in self.by_owner[h]:
                if key not in seen:
                    ordered.append(Candidate(key,'owner',0.0));seen.add(key)
        other=super().propose(query,[h for h in selected if h not in scopes],relation_owners,
            limit=limit,include_global=include_global,global_limit=global_limit)
        lanes=[iter(ordered),iter(other)]
        result=[];seen=set()
        while lanes and len(result)<limit:
            active=[]
            for lane in lanes:
                for candidate in lane:
                    if candidate.key not in seen:
                        result.append(candidate);seen.add(candidate.key);active.append(lane);break
                if len(result)==limit:
                    break
            lanes=active
        return tuple(result)


class StructuralDriver(baseline.SemanticDriver):
    def __init__(self,memory,native,corpus,receipt):
        super().__init__(memory,native,corpus,receipt)
        self.frontier=StructuralFrontier(corpus)

    def read_exact(self,key,bytes_left,tokens_left):
        if key not in self.corpus.positional_text:
            return super().read_exact(key,bytes_left,tokens_left)
        index,unit,ref=self.corpus.addresses[key]
        text=index.source.read(ref)
        if len(text.encode('utf-8'))>bytes_left or self.memory.token_counter(text)>tokens_left:
            return None
        return self.native.ReadEvidence(ref=ref,text=text,claim_ids=(),
            owner_id=index.owner_by_unit.get(unit),declared_metadata=index.source.metadata_for_ref(ref))


def query(memory,question):
    corpus=StructuralCorpus(baseline.Corpus(memory),memory._structure_overlay)
    native=memory._semantic_native
    memory._semantic_receipt(dict(event='semantic_query_start',question_sha256=native.text_hash(question),
                                 snapshot=memory.snapshot.snapshot_hash))
    return StructuralDriver(memory,native,corpus,memory._semantic_receipt).run(question)


def attach(memory,*,enabled=False,artifact=None):
    if not enabled:
        return memory
    original=getattr(memory.query,'__func__',memory.query)
    if Path(inspect.getfile(original)).resolve()!=Path(baseline.__file__).resolve():
        raise ValueError('Structural overlay requires the unchanged native query implementation')
    validate(artifact,memory.snapshot.snapshot_hash)
    memory._structure_overlay=artifact
    memory.query=MethodType(query,memory)
    return memory
