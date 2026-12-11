"""Opt-in stratified Owner reads, with unchanged native finish and Family logic."""
from dataclasses import asdict,replace
import inspect
import math
import re
import textwrap
from types import MethodType

import structure_additive as additive
from structure_query import baseline,StructuralDriver,BM25Index,Passage,Candidate
from harness.profiles.baseline.semantic_retrieval import RetrievalFrontier
from harness.profiles.baseline.semantic_family import covering_handle,compact_handles

INTERFACE='''Additional optional action: survey. Supply visible owners and an integer budget in tokens, at most survey_cap. The host reads a quota of best-matching distinct originals from each selected Owner, with its derived description. A source root surveys its children, not its prefix. Ranking uses clean_retrieval_query, or description anchors if it has no matches. Whole small scopes may fit. Each slice is atomic; deferred slices consume no read budget. Descriptions alone are not evidence. Existing retrieve, review, browse, Family and finish semantics are unchanged.'''


def quota(allowance,owners,mean_tokens):
    return max(1,math.floor(allowance/max(1,owners*mean_tokens)))


class LocalIndex:
    def __init__(self,base,all_index):self.base,self.all_index,self.passages=base,all_index,all_index.passages
    def rank(self,query,*,allowed=None,excluded=()):
        return (self.base if allowed is None else self.all_index).rank(query,allowed=allowed,excluded=excluded)


class Corpus(additive.AdditiveCorpus):
    def __init__(self,base,artifact,descriptions,query):
        super().__init__(base,artifact);self.gd=descriptions;self.clean_query=query;self.forwarded={}
        self.structural={h for h,n in artifact['nodes'].items() if n['kind']!='lexical'}
        self.survey_index=BM25Index(list(self.index.passages.values()))
        self.index=LocalIndex(base.index,self.survey_index)
        self.root_set=set(artifact['roots'])

    def describe(self,h):
        row=super().describe(h)
        if h in self.structural:
            n=self.structure['nodes'][h];row.update(structure_kind=n['kind'],structure_metadata=n['metadata'])
            if h in self.gd:
                d=self.gd[h];row.update(description=d['description'],description_kind='gd',description_truncated=False,
                    description_status='derived_navigation_not_original')
            row['read_semantics']='retrieve searches this scope; survey samples per Owner; a root surveys children.'
            if h in self.root_set:
                row['children_overview']=[dict(handle=c,kind=self.structure['nodes'][c]['kind'],units=len(self.owner_units[c]),
                    preview=self.gd.get(c,{}).get('description','')[:120]) for c in self.children[h]]
        return row

    def ranked_owners(self,handles):
        handles=list(dict.fromkeys(handles));ranked=self.survey_index.rank(self.clean_query)
        ranks={k:i for i,(k,_) in enumerate(ranked)}
        return sorted(handles,key=lambda h:min((ranks.get(k,len(ranks)) for k in self.owner_units[h]),default=len(ranks)))

    def catalog(self,query,owners=(),offset=0,limit=24):
        out=super().catalog(query,owners,offset,limit)
        if not owners:
            scopes=[h for h in self.structural if self.structure['nodes'][h]['kind'] in ('field','position','session')]
            scopes=self.ranked_owners(sorted(scopes))[:10]
            roots=self.ranked_owners(self.structure['roots'])[:4]
            known={e['handle'] for e in out['entries']}
            out['entries'] += [self.describe(h) for h in scopes+roots if h not in known]
        return out

    def expand(self,owners):
        return list(dict.fromkeys(c for h in owners for c in (self.children[h] if h in self.root_set and self.children[h] else [h])))


def validate(response,**kwargs):
    if not isinstance(response,dict) or response.get('action')!='survey':return baseline.validate_request(response,**kwargs)
    if response.get('families'):raise baseline.RequestError('survey does not select Families; use retrieve')
    if not response.get('owners'):raise baseline.RequestError('survey needs visible Owner handles')
    budget=response.get('budget')
    if type(budget) is not int or budget<=0:raise baseline.RequestError('survey budget must be a positive integer')
    r=baseline.validate_request(dict(response,action='retrieve',query='survey'),**kwargs)
    r.update(action='survey',budget=budget,signature=('survey',tuple(r['owners']),budget,tuple(r['retain'])))
    if r['signature']==kwargs['last_request'] and not r['reason'].strip():raise baseline.RequestError('repeat survey requires a changed operation or concrete reason')
    return r


class Driver(StructuralDriver):
    def __init__(self,*args):
        super().__init__(*args)
        self.frontier=RetrievalFrontier(self.corpus.index);self.frontier.by_owner.update(self.corpus.owner_units)

    def survey(self,owners,budget,evidence,key_handles,evidence_owners,working,bytes_used,tokens_used,round_index,global_used=False,issuer='agent'):
        c=self.corpus;m=self.memory;owners=c.expand(owners);new=[]
        reserve=0 if global_used else .1
        byte_left=int(m.config.max_read_bytes*(1-reserve))-bytes_used
        token_left=int(m.config.max_read_tokens*(1-reserve))-tokens_used
        slots=m.config.max_evidence-(0 if global_used else min(m.config.reads_per_locate,m.config.max_evidence//10))-len(evidence)
        allowance=min(budget,int(m.config.max_read_tokens*m._survey_fraction),token_left)
        sizes=[m.token_counter(c.index.passages[k].text) for h in owners for k in c.owner_units[h]]
        k=quota(allowance,len(owners),sum(sizes)/max(1,len(sizes)))
        n=max(1,len(owners));per_tokens=max(0,allowance//n);per_bytes=max(0,byte_left//n);per_slots=max(0,slots//n)
        self.receipt(dict(event='survey_action',issuer=issuer,round=round_index,owners=owners,budget=budget,
            allowance=allowance,quota=k,per_owner_slots=per_slots,per_owner_tokens=per_tokens))
        for owner in owners:
            keys=c.owner_units[owner];ranked=[x for x,s in c.survey_index.rank(c.clean_query,allowed=keys)]
            description=c.describe(owner)['description']
            if not ranked:ranked=[x for x,s in c.survey_index.rank(description,allowed=keys)]
            ranked += [x for x in keys if x not in set(ranked)]
            whole_fits=(min(k,per_slots)>=len(keys)
                and sum(m.token_counter(c.index.passages[x].text) for x in keys)+m.token_counter(description)<=per_tokens
                and sum(len(c.index.passages[x].text.encode('utf-8')) for x in keys)+len(description.encode('utf-8'))<=per_bytes)
            if whole_fits:ranked=sorted(keys,key=lambda x:(c.addresses[x][0].source.sequence,c.addresses[x][2].start))
            distinct=[];seen=set()
            for key in ranked:
                text=c.index.passages[key].text
                if text in seen:continue
                seen.add(text);distinct.append(key)
            selected=distinct[:min(k,per_slots)];pending=[];dt=m.token_counter(description);db=len(description.encode('utf-8'))
            used_t=dt;used_b=db;anchors=[]
            for key in selected:
                old=covering_handle(evidence,c.addresses[key][2])
                if old is not None:anchors.append(old);continue
                item=self.read_exact(key,per_bytes-used_b,per_tokens-used_t)
                if item is None:break
                used_t+=m.token_counter(item.text);used_b+=len(item.text.encode('utf-8'));pending.append((key,item))
            if not selected or not (pending or anchors) or used_t>per_tokens or used_b>per_bytes:
                self.receipt(dict(event='survey_group',issuer=issuer,round=round_index,owner=owner,admitted=0,deferred=True,quota=k));continue
            for key,item in pending:
                h='e'+str(len(evidence));evidence[h]=item;key_handles[key]=h;evidence_owners[h]=owner;new.append(h);anchors.append(h)
                self.frontier.record_delivered([Candidate(key,'survey',0)])
            if anchors:
                c.forwarded[owner]=dict(owner=owner,description=description,status='derived; admitted originals override',anchor_count=len(set(anchors)))
                working.extend(anchors);bytes_used+=used_b;tokens_used+=used_t
            self.receipt(dict(event='survey_group',issuer=issuer,round=round_index,owner=owner,
                kind=c.structure['nodes'].get(owner,{}).get('kind','lexical'),admitted=len(pending),anchors=anchors,
                quota=k,selected=len(selected),deferred=False,tokens=used_t,bytes=used_b))
        return bytes_used,tokens_used,new


def patched_run():
    source=textwrap.dedent(inspect.getsource(baseline.SemanticDriver.run))
    old='        is_global = action == \'global_search\''
    assert source.count(old)==1
    source=source.replace(old,"""        if action == 'survey':
            bytes_used,tokens_used,new=self.survey(owners,request['budget'],evidence,key_handles,
                evidence_owners,working,bytes_used,tokens_used,round_index,global_used)
            trace.append(dict(round=round_index,tool='survey',args=response,new_witnesses=[asdict(evidence[h].ref) for h in new],
                cost=dict(read_tokens=tokens_used,read_bytes=bytes_used)))
            handles=c.expand(owners)
            catalog=dict(entries=[c.describe(h) for h in handles[:24]],scope='surveyed',query=c.clean_query,
                offset=0,next_offset=None,total=len(handles),full_directory_available_by_browse=True)
            continue
"""+old)
    namespace=dict(vars(baseline));namespace['validate_request']=validate
    exec(compile(source,'<survey>','exec'),namespace)
    return namespace['run']


Driver.run=patched_run()


class Backend:
    def __init__(self,base,memory):self.base,self.memory=base,memory
    def __getattr__(self,name):return getattr(self.base,name)
    def complete(self,request):
        c=getattr(self.memory,'_survey_corpus',None)
        if request.stage=='plan':
            request=replace(request,instruction=request.instruction+'\n'+INTERFACE,
                payload=dict(request.payload,clean_retrieval_query=c.clean_query,
                    survey_cap=int(self.memory.config.max_read_tokens*self.memory._survey_fraction)))
        if request.stage=='answer' and c is not None:
            request=replace(request,payload=dict(request.payload,derived_owner_descriptions=list(c.forwarded.values())))
        return self.base.complete(request)


def query(memory,question):
    c=Corpus(baseline.Corpus(memory),memory._structure_overlay,memory._survey_descriptions,question)
    memory._survey_corpus=c;n=memory._semantic_native
    memory._semantic_receipt(dict(event='semantic_query_start',question_sha256=n.text_hash(question),snapshot=memory.snapshot.snapshot_hash))
    d=Driver(memory,n,c,memory._semantic_receipt)
    if not memory._survey_fixed:return d.run(question)
    roots=c.structure['roots'];owners=c.ranked_owners(c.expand(roots))
    if question:owners=owners[:10]
    evidence={};working=[]
    b,t,new=d.survey(owners,int(memory.config.max_read_tokens*memory._survey_fraction),evidence,{}, {},working,0,0,0,issuer='host_fixed')
    return n.QueryPacket(tuple(evidence.values()),(),(dict(tool='survey',issuer='host_fixed',owners=owners,cost=dict(read_tokens=t,read_bytes=b)),),
        'fixed_reference',memory.snapshot.snapshot_hash,n.text_hash(question),False,terminal_state='bounded_unresolved',
        support_summary=dict(candidate_answer=None,retained_handles=list(evidence),method='fixed_survey',semantic_verification=False))


def attach(memory,*,enabled=False,artifact=None,descriptions=None,fraction=1.,fixed=False):
    if not enabled:return memory
    assert fraction in (.5,1.)
    additive.attach(memory,enabled=True,artifact=artifact)
    memory._survey_descriptions=descriptions or {};memory._survey_fraction=fraction;memory._survey_fixed=fixed
    memory.query=MethodType(query,memory);memory.backend=Backend(memory.backend,memory)
    return memory
