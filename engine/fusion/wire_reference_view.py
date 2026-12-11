"""Query wire view; all facts are retained and host state is untouched."""
import json
from copy import deepcopy

REF_KEYS={'source_id','source_version','source_sha256','start','end','span_sha256'}
INSTRUCTION=('\nIn this request, an object {"$ref":N} refers to row N of ref_table. '
             'Each row is [source row,start,end,span_sha256]; source_table rows are '
             '[source_id,source_version,source_sha256]. A $rows table expands each '
             'row by its columns. These are exact in-request aliases, not missing evidence. '
             'Evidence handles and all text keep their original meanings.')

def encode(payload, refs=True, relations=True):
    source_ids={};sources=[];ref_ids={};reference=[]
    def walk(v):
        if isinstance(v,dict):
            if refs and set(v)==REF_KEYS:
                source=(v['source_id'],v['source_version'],v['source_sha256'])
                if source not in source_ids:source_ids[source]=len(sources);sources.append(list(source))
                ref=(source_ids[source],v['start'],v['end'],v['span_sha256'])
                if ref not in ref_ids:ref_ids[ref]=len(reference);reference.append(list(ref))
                return {'$ref':ref_ids[ref]}
            out={k:walk(x) for k,x in v.items()}
            rows=out.get('relation_descriptors')
            if relations and isinstance(rows,list) and len(rows)>1 and all(isinstance(x,dict) for x in rows):
                columns=sorted(rows[0])
                if all(sorted(row)==columns for row in rows):
                    out['relation_descriptors']={'$rows':[[row[k] for k in columns] for row in rows],'columns':columns}
            return out
        if isinstance(v,list):return [walk(x) for x in v]
        return v
    encoded=walk(payload)
    if reference:
        assert 'ref_table' not in encoded and 'source_table' not in encoded
        encoded['ref_table']=reference;encoded['source_table']=sources
    return encoded

def decode(payload):
    table=payload.get('ref_table',[]);sources=payload.get('source_table',[])
    def walk(v):
        if isinstance(v,dict):
            if set(v)=={'$ref'}:
                sid,start,end,span=table[v['$ref']];source,version,sha=sources[sid]
                return dict(source_id=source,source_version=version,source_sha256=sha,start=start,end=end,span_sha256=span)
            if set(v)=={'$rows','columns'}:
                return [dict(zip(v['columns'],[walk(x) for x in row])) for row in v['$rows']]
            return {k:walk(x) for k,x in v.items()}
        if isinstance(v,list):return [walk(x) for x in v]
        return v
    return walk({k:v for k,v in payload.items() if k not in {'ref_table','source_table'}})


def compact_request(request, encoding):
    """Use the view only when it is shorter, including its instruction cost."""
    message=request['messages'][1]
    envelope=json.loads(message['content'])
    if envelope.get('stage')!='plan':return request
    payload=envelope['payload']
    # Reserve the encoding namespace; unexpected input uses the original view.
    def collision(v):
        if isinstance(v,dict):
            return bool(set(v)&{'$ref','$rows','ref_table','source_table'}) or any(collision(x) for x in v.values())
        return isinstance(v,list) and any(collision(x) for x in v)
    if collision(payload):return request
    view=encode(payload)
    if view==payload:return request
    if decode(view)!=payload:raise ValueError('reference_view_roundtrip_failed')
    candidate=deepcopy(request)
    candidate['messages'][1]['content']=json.dumps({**envelope,'payload':view},ensure_ascii=False,sort_keys=True,separators=(',',':'))
    candidate['messages'][0]['content']+=INSTRUCTION+' Return the original response schema and evidence handles; do not use $ref or $rows in your output.'
    def length(r):return sum(len(encoding.encode(m['content'],disallowed_special=())) for m in r['messages'])
    return candidate if length(candidate)<length(request) else request
