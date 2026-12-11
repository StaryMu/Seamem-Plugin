"""Construction and MAB query execution over the frozen SeaMem components."""
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace,ModuleType,MappingProxyType

from seamem import ROOT,read,save,sha,wire,load_functions,FINAL_INSTRUCTION,code_version
from transport import Calls,Stopped,configured_request,within,run_lock

_CURRENT_BACKEND=ContextVar('seamem_query_backend')

class BackendProxy:
    def invoke(self,*args,**kwargs):return _CURRENT_BACKEND.get().invoke(*args,**kwargs)

class MemoryCache:
    """Restore built memories once; give each question a deep copy that shares immutable services."""
    def __init__(self,kernels,capacity=4):
        self.kernels=kernels;self.capacity=capacity;self.entries=OrderedDict();self.lock=threading.RLock()
        from copy import _deepcopy_dispatch
        _deepcopy_dispatch[ModuleType]=lambda obj,memo:obj
        _deepcopy_dispatch[MappingProxyType]=lambda obj,memo:MappingProxyType(deepcopy(dict(obj),memo))
    def restore(self,context,backend):
        from harness.memory import restore as frozen_restore
        from copy import _deepcopy_dispatch
        _CURRENT_BACKEND.set(backend)
        key=hashlib.sha256(json.dumps(context,sort_keys=True).encode()).hexdigest()
        with self.lock:
            template=self.entries.get(key)
            if template is None:
                spec=read(ROOT/context['restore'])
                for value in spec['historical_contexts'].values():value['snapshot_path']=str(ROOT/value['snapshot_path'])
                template=frozen_restore(self.kernels,BackendProxy(),spec,context['context_id'],read(ROOT/context['descriptor']),profile='baseline',arm='full')
                self.entries[key]=template
                while len(self.entries)>self.capacity:self.entries.popitem(last=False)
            self.entries.move_to_end(key)
            def copy_adapter(obj,memo):
                result=object.__new__(type(obj));memo[id(obj)]=result
                result.__dict__.update(deepcopy(obj.__dict__,memo));return result
            _deepcopy_dispatch[type(template)]=copy_adapter
        adapter=deepcopy(template,{id(self.kernels):self.kernels})
        from seamem import attach
        attach(adapter.memory,context)
        return adapter

def stage():
    from stage_query_bridge import load_stage
    return load_stage()

def sources(descriptor):
    c=stage()('contracts')
    return tuple(c.SourceEvidence(**{**row,'declared_metadata':c.source_metadata_from_dict(row.get('declared_metadata',{}))})
                 for row in descriptor['payload']['sources'])

def snapshot(raw):
    c=stage()('contracts')
    src=sources(dict(payload=raw))
    claims=tuple(c.Claim(**{**r,'ref':c.EvidenceRef(**r['ref']),**{k:c.TextSpan(**r[k]) for k in ('subject','relation','value')}}) for r in raw['claims'])
    relations=tuple(c.RelationProposal(**{**r,'evidence_refs':tuple(c.EvidenceRef(**e) for e in r['evidence_refs'])}) for r in raw['relation_proposals'])
    return c.Snapshot(src,claims,relations,tuple(tuple(k) for k in raw['complete_source_keys']))

def construction_wire(semantic,cap=65536):
    """Original DiagnosticBackend request builder, used by shared construction."""
    from fusion.request_views import compact_evidence_views,host_policy_wire_view,_json_bytes
    payload,compacted=compact_evidence_views(semantic['payload'])
    payload,policy=host_policy_wire_view(payload)
    instruction=semantic['instruction']
    if compacted:
        instruction+=('\nAn evidence view with same_items_as refers to that named evidence array '
            'in the payload, in the same order; omit_fields only removes the listed '
            'fields. Read the referenced original text and provenance; no evidence is omitted.')
    if policy:
        instruction+=('\nPolicy parameters marked host_only_inventory are local verification '
            'inventories referenced by digest, not answer evidence. The host retains '
            'the original sealed proof. Use the supplied proof status, conclusion, '
            'witnesses and policy mode; do not infer omitted inventory contents.')
    return dict(model='gpt-5.4-mini',reasoning_effort='medium',response_format=dict(type='json_object'),max_completion_tokens=cap,
        messages=[dict(role='system',content=instruction+'\nReturn one JSON object.'),
                  dict(role='user',content=_json_bytes(dict(stage=semantic['stage'],payload=payload)).decode('utf-8'))])

def ingest_memory(descriptor,backend,kernels):
    from fusion.adapters import _BackendBridge
    from stage_query_bridge import AccountingBridge
    modules=stage();c,runtime=modules('contracts'),modules('runtime')
    memory=runtime.FusionMemory(kernels,AccountingBridge(_BackendBridge(backend),modules),runtime.FusionConfig(**descriptor['config']))
    raw=descriptor['payload'].get('state_policy')
    policy=None if not raw else c.StatePolicyReceipt(raw['policy_id'],raw['authority'],
        {(r['source_id'],r['source_version']):r['serial'] for r in raw['source_serials']})
    memory.ingest(sources(descriptor),state_policy=policy)
    return memory

class SemanticBackend:
    def __init__(self,calls,logical,profile,*,construction=False):
        self.calls,self.logical,self.profile=calls,logical,profile
        self.construction=construction;self.cursor=0
    def invoke(self,operation,semantic):
        if operation!='fusion_'+semantic['stage']:raise ValueError('Unexpected semantic operation')
        self.cursor+=1
        if not self.construction and self.cursor>40:raise Stopped('Frozen 40-call question ceiling exceeded')
        request=(construction_wire if self.construction else wire)(semantic,65536)
        request=configured_request(request,self.profile)
        logical=self.logical+f'/steps/{self.cursor:03d}-'+semantic['stage']
        save(self.calls.root/'semantic'/logical.replace('/','__')/ 'semantic-request.json',semantic)
        content=self.calls.call(logical,request,self.profile)
        try:result=json.loads(content)
        except ValueError:return dict(invalid_json=True,raw_text=content)
        return result if isinstance(result,dict) else dict(invalid_json_type=True)

def windows_for(memory,context):
    from chart_spine_prepare import pack
    return pack(memory,read(ROOT/context['source_spans'])['spans'])

def descriptions(memory,context,artifact,calls,profile):
    from chart_spine_requests import semantic,bind_response
    from chart_common import canonical,digest
    from group_descriptions import word_limit,validate_response
    import tiktoken
    enc=tiktoken.get_encoding('o200k_base');count=lambda text:len(enc.encode(text,disallowed_special=()))
    gists=[]
    for window in windows_for(memory,context):
        request=wire(semantic(window),65536)
        value=json.loads(calls.call('descriptions/'+context['context_id']+'/'+window['window_id'],configured_request(request,profile),profile))
        gists.append(bind_response(value,window,digest(canonical(request)),model=profile['model']))
    # Retain the source-bound chronological root merge protocol as construction
    # evidence; the frozen D query consumes only eligible group descriptions.
    merge=load_functions('description_root.py.txt',
        ['ordered_gists','view','root_plan','bind_section','finish_root'],dict(canonical=canonical,digest=digest,
        INSTRUCTION=__import__('chart_spine_prepare').INSTRUCTION))
    plan=merge['root_plan'](gists,count);sections=[]
    for row in plan['merge_requests']:
        request=wire(row['semantic_request'],65536)
        response=json.loads(calls.call('descriptions/'+context['context_id']+'/merge/'+row['section_id'],configured_request(request,profile),profile))
        sections.append(merge['bind_section'](response,row,digest(canonical(request))))
    root=merge['finish_root'](plan,sections,count)
    units={u['unit_id']:u for u in artifact['units']};views={};unmatched=[]
    import ast
    path=ROOT/'engine/frozen/field_descriptions.py.txt'
    tree=ast.parse(path.read_text(encoding='utf-8'));assignment=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='UNORDERED' for t in n.targets))
    scope=dict(gd=SimpleNamespace(word_limit=word_limit),UNORDERED=ast.literal_eval(assignment.value))
    request_fn=load_functions('field_descriptions.py.txt',['request'],scope)['request']
    normalized=load_functions('description_binding.py.txt',['normalize','normalized_bind'],
        dict(unicodedata=__import__('unicodedata'),deepcopy=deepcopy,old=SimpleNamespace(gd=SimpleNamespace(validate_response=validate_response),canonical=canonical,digest=digest)))['normalized_bind']
    for handle,node in artifact['nodes'].items():
        if node['kind']=='field':
            members=[units[k] for k in node['unit_ids']];text='\n\n'.join(u['text'] for u in members);refs=[u['ref'] for u in members]
            sem=request_fn(node,text,count(text));request=wire(sem,16384)
            response=json.loads(calls.call('descriptions/'+context['context_id']+'/field/'+handle,configured_request(request,profile),profile))
            bound=normalized(response,sem,memory.snapshot_hash,refs,text)
            save(calls.root/'field-bindings'/context['context_id']/(handle+'.json'),bound)
            if bound['status']!='accepted':raise Stopped('Invalid source-bound group description; preserve response')
            views[handle]=dict(kind='gd',structure_type='unordered_declared_field_group',description=bound['response']['description'],
                entities=bound['response']['entities'],member_refs=refs,snapshot_hash=memory.snapshot_hash,query_blind=True,derived=True)
        elif node['kind']=='position':
            refs=[artifact['positional_read_units'].get(k,units[k])['ref'] for k in node['unit_ids']]
            matches=[g for g in gists if len(g['source_segments'])==1 and
                all(g['source_segments'][0]['ref'][k]==refs[0][k] for k in ('source_id','source_version','source_sha256')) and
                g['source_segments'][0]['ref']['start']==refs[0]['start'] and g['source_segments'][0]['ref']['end']==refs[-1]['end']]
            if not matches:unmatched.append(handle);continue
            if len(matches)!=1:raise Stopped('Ambiguous source-bound description')
            g=matches[0]
            views[handle]=dict(kind='gd',structure_type='ordered_section',description=g['gist'],entities=g['entities'],member_refs=refs,
                snapshot_hash=memory.snapshot_hash,query_blind=True,derived=True)
    return views,dict(gists=gists,root=root,unmatched_position_handles=unmatched)

def preconditions(args):
    from release_checks import verify
    verify()
    config=read(ROOT/args.config)
    for role in ('internal','judge'):
        profile=config[role]
        profile['model']=os.environ.get(profile.get('model_env','SEAMEM_MODEL'),profile['model'])
        if not isinstance(profile['limits']['inflight'],int) or profile['limits']['inflight']<1:raise ValueError('Invalid inflight limit')
        if args.execute:
            if not os.environ.get(profile['api_key_env']) or not os.environ.get(profile['base_url_env']):
                raise Stopped('Set provider endpoint and key environment variables before execution')
            if any(not isinstance(profile['prices_per_million'].get(k),(int,float)) for k in ('input','output')):
                raise Stopped('Set actual deployment prices in a server configuration copy')
    return config,read(ROOT/'data/membership.json')

def build(args):
    config,membership=preconditions(args);contexts={}
    for c in membership['contexts']:
        if c['context_id'] in contexts:
            old=contexts[c['context_id']]
            if sha(ROOT/old['descriptor'])!=sha(ROOT/c['descriptor']):raise Stopped('Context variants have different construction inputs')
        contexts[c['context_id']]=c
    selected=list(contexts.values())[:args.limit]
    output=within(args.memory)
    if not args.execute:
        print(json.dumps(dict(mode='build_preflight',provider_calls=0,memories=len(selected),model=config['internal']['model'],output=args.memory,
            requires_execute=True)));return 0
    from harness.kernels import BundledKernels
    from harness.kernels import preload as _preload_frozen
    import structure_owners
    with run_lock(output):
        save(output/'RUN.json',dict(config=config,manifest_sha256=code_version(),mode='build'))
        calls=Calls(config,args.memory)
        kernels=BundledKernels();_preload_frozen(kernels);items={}
        try:
            # Kernel import is shared; each construction owns its runtime state.
            def one(context):
                cid=context['context_id'];folder=output/'contexts'/cid
                complete=folder/'COMPLETE.json'
                if complete.exists():
                    receipt=read(complete)
                    for p,h in receipt['files'].items():
                        if sha(output/p)!=h:raise Stopped('Completed memory hash mismatch')
                    return cid,receipt['context']
                descriptor=read(ROOT/context['descriptor']);backend=SemanticBackend(calls,'ingest/'+cid,config['internal'],construction=True)
                if (folder/'restore.json').exists():
                    spec=read(folder/'restore.json');binding=spec['historical_contexts'][cid]
                    memory_snapshot=snapshot(read(ROOT/binding['snapshot_path']))
                else:
                    memory=ingest_memory(descriptor,backend,kernels);memory_snapshot=memory.snapshot
                    save(folder/'snapshot.json',asdict(memory_snapshot))
                    binding=dict(snapshot_path=(folder/'snapshot.json').relative_to(ROOT).as_posix(),snapshot_hash=memory_snapshot.snapshot_hash,
                        config=descriptor['config'],ingest=memory.ingest_receipt)
                    spec=dict(stage_root='engine/vendor/query_stage',stage_arm='reference',token_controls={},historical_contexts={cid:binding})
                    save(folder/'restore.json',spec)
                if (folder/'structure.json').exists():artifact=read(folder/'structure.json')
                else:
                    artifact=structure_owners.build(memory_snapshot,kernels,stage()('owner'),section_spans=read(ROOT/context['source_spans'])['spans'])
                    save(folder/'structure.json',artifact)
                views,details=descriptions(memory_snapshot,context,artifact,calls,config['internal'])
                save(folder/'descriptions.json',views);save(folder/'construction-details.json',details)
                result=dict(context,restore=(folder/'restore.json').relative_to(ROOT).as_posix(),structure=(folder/'structure.json').relative_to(ROOT).as_posix(),
                    descriptions=(folder/'descriptions.json').relative_to(ROOT).as_posix(),snapshot_hash=memory_snapshot.snapshot_hash,
                    construction_model=config['internal']['model'])
                files={p.relative_to(output).as_posix():sha(p) for p in folder.iterdir() if p.is_file() and p.name!='COMPLETE.json'}
                save(complete,dict(context=result,files=files))
                print(json.dumps(dict(event='memory_complete',context_id=cid)),flush=True)
                return cid,result
            with ThreadPoolExecutor(max_workers=config.get('build_workers',1)) as pool:
                for cid,result in pool.map(one,selected):items[cid]=result
        finally:kernels.close()
        save(output/('MEMORIES.json' if len(items)==len(contexts) else f'PARTIAL-{len(items)}.json'),dict(model=config['internal']['model'],complete=len(items)==len(contexts),contexts=items,
            manifest_sha256=code_version()))
        summary=calls.summary();save(output/('ACCOUNTING-'+hashlib.sha256(json.dumps(summary,sort_keys=True).encode()).hexdigest()[:16]+'.json'),summary)
    return 0

def query(args):
    config,membership=preconditions(args);jobs=membership['jobs']
    if args.pilot:
        selected=[]
        for task in dict.fromkeys(j['task'] for j in jobs):
            selected.extend(sorted([j for j in jobs if j['task']==task],key=lambda j:j['case_id'])[:5])
        jobs=selected
    if args.limit:jobs=jobs[:args.limit]
    if not args.execute:
        print(json.dumps(dict(mode='query_preflight',provider_calls=0,questions=len(jobs),tasks=len({j['task'] for j in jobs}),
            model=config['internal']['model'],judge=config['judge']['model'],requires_execute=True,memory=args.memory,run=args.run)));return 0
    from harness.kernels import BundledKernels
    from harness.kernels import preload as _preload_frozen
    import scoring as metrics
    memory=read(within(args.memory)/'MEMORIES.json')
    if memory['model']!=config['internal']['model']:raise Stopped('Construction/query model mismatch')
    if memory['manifest_sha256']!=code_version():raise Stopped('Memory was built by a different code version')
    output=within(args.run)
    if not args.pilot and not args.limit:
        pilot=read(output/'PILOT.json')
        if not pilot['complete'] or pilot['questions']!=70:raise Stopped('Run the 70-question pilot in this directory first')
    with run_lock(output):
        save(output/'RUN.json',dict(config=config,manifest_sha256=code_version(),memory_sha256=sha(within(args.memory)/'MEMORIES.json'),mode='query'))
        calls=Calls(config,args.run);kernels=BundledKernels();_preload_frozen(kernels)
        cache=MemoryCache(kernels,config.get('memory_cache_size',4))
        try:
            def one(job):
                if calls.stopped.is_set():raise Stopped('Provider stop prevents further admissions')
                folder=output/'questions'/job['key'];terminal=folder/'RESULT.json'
                if terminal.exists():return read(terminal)
                case=read(ROOT/job['case']);context=memory['contexts'][job['context_id']]
                if (folder/'ANSWER.json').exists():answer=read(folder/'ANSWER.json')
                else:
                    backend=SemanticBackend(calls,job['key'],config['internal'])
                    adapter=cache.restore(context,backend)
                    packet=adapter.query(case['question'])
                    # The frozen answer verifier supplies its original JSON protocol.
                    result=adapter.answer(case['question'],packet,output_instruction=FINAL_INSTRUCTION)
                    answer=asdict(result) if hasattr(result,'__dataclass_fields__') else result
                    save(folder/'SEARCH.json',asdict(packet));save(folder/'ANSWER.json',answer)
                prediction=answer['answer'] if isinstance(answer,dict) else str(answer)
                requests=metrics.judge_requests(case,prediction)
                scores={} if requests else metrics.offline_score(case,prediction);judged={}
                for kind,request in requests:
                    request=dict(request,model='gpt-5.4',reasoning_effort='medium',max_completion_tokens=4096 if kind=='longmem' else 65536)
                    content=calls.call(job['key']+'/judge/'+kind,configured_request(request,config['judge']),config['judge'])
                    judged[kind]=metrics.parse_judge(kind,content)
                scores=metrics.finalize(case,scores,judged)
                row=dict(case_id=job['case_id'],task=job['task'],key=job['key'],status='completed',answer=prediction,scores=scores)
                save(terminal,row);print(json.dumps(dict(event='query_complete',key=job['key'],task=job['task'])),flush=True)
                return row
            with ThreadPoolExecutor(max_workers=config.get('query_workers',4)) as pool:rows=list(pool.map(one,jobs))
        finally:kernels.close()
        filename='PILOT.json' if args.pilot else 'RESULTS.json' if not args.limit else f'PARTIAL-{len(rows)}.json'
        save(output/filename,dict(complete=len(rows)==(70 if args.pilot else 2071),questions=len(rows),expected=2071,rows=rows,manifest_sha256=code_version()))
        summary=calls.summary();save(output/('ACCOUNTING-'+hashlib.sha256(json.dumps(summary,sort_keys=True).encode()).hexdigest()[:16]+'.json'),summary)
    return 0
