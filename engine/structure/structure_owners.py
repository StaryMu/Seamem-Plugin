"""Query-blind structural routing overlay. Original units and claims stay frozen."""
from collections import defaultdict
from dataclasses import asdict

from chart_common import Unit, canonical, digest
from field_facet import fields


def source_units(source, frozen, owner):
    c = frozen.ar('contracts')
    observation = c.ObservationContext(
        observation_id='fusion-observation-'+owner.canonical_hash(
            (source.key,source.text_sha256,asdict(source.declared_metadata))),
        address=c.SourceAddress(source_id='fusion-source-'+owner.canonical_hash(source.key),
            source_version=source.source_version,char_start=0,char_end=len(source.raw_text),
            text_sha256=source.text_sha256),sequence=source.sequence,raw_text=source.raw_text,
        source_declared_metadata=owner._declared_metadata(source,c))
    substrate=frozen.ar('span_substrate').RawSpanSubstrateBuilder().build(observation)
    native=frozen.ar('ar_p003_semantic_owner').build_semantic_leaf_units(substrate)
    exact=[Unit(u.unit_id,asdict(source.ref(u.char_start,u.char_end)),
                source.raw_text[u.char_start:u.char_end]) for u in native]
    assert all(u.text_hash==n.text_sha256 for u,n in zip(exact,native))
    return exact,native


def facet_partition(units):
    candidates=defaultdict(dict)
    for unit in units:
        found=defaultdict(list)
        for field in fields(unit):
            found[field['key']].append(field)
        for key, rows in found.items():
            if len(rows)==1:
                candidates[key][unit.unit_id]=rows[0]['value']
    accepted=[]
    for key, mapping in candidates.items():
        values=set(mapping.values())
        if (len(mapping)>=.8*len(units) and 2<=len(values)<=min(1024,.5*len(units))
                and len(mapping)/len(values)>=2):
            accepted.append((key,mapping))
    # A partition cannot give a record two parents. No semantic preference for any field.
    return sorted(accepted,key=lambda x:(-len(x[1]),x[0]))[0] if accepted else None


def build(snapshot, frozen, owner, *, section_chars=64000, leaf_capacity=64, section_spans=None):
    nodes, all_units, roots, fits, read_units = {}, [], [], [], {}
    semantic=frozen.ar('ar_p003_semantic_owner')

    def node(kind, members, parent=None, **metadata):
        identity=digest(canonical([snapshot.snapshot_hash,kind,parent,
            [u.unit_id for u in members],metadata]))
        handle='s'+identity[:20]
        assert handle not in nodes
        nodes[handle]=dict(handle=handle,kind=kind,parent=parent,children=[],
            unit_ids=[u.unit_id for u in members],metadata=metadata)
        if parent:
            nodes[parent]['children'].append(handle)
        return handle

    def local_tree(members,native,parent):
        if len(members)<=leaf_capacity:
            return
        chosen={u.unit_id for u in members}
        local=tuple(u for u in native if u.unit_id in chosen)
        try:
            hierarchy=semantic.build_sparse_semantic_owner_hierarchy(local,
                semantic.SparseSemanticOwnerConfig(max_leaf_units=leaf_capacity,min_child_units=8))
        except ValueError as exc:
            if 'empty vocabulary' not in str(exc):
                raise
            fits.append(dict(scope=parent,units=len(local),status='empty_vocabulary_unsplit'))
            return
        fits.append(dict(scope=parent,units=len(local),status='fit_inside_structural_scope',
                         plan_sha256=hierarchy.plan_sha256))
        by_id={u.unit_id:u for u in members}
        def copy(native_id,parent_id):
            native_node=hierarchy.nodes[native_id]
            for child_id in native_node.child_owner_ids:
                child=hierarchy.nodes[child_id]
                rows=sorted((by_id[uid] for uid in child.subtree_unit_ids),key=lambda u:u.ref['start'])
                handle=node('lexical',rows,parent_id,structural_scope=parent)
                copy(child_id,handle)
            if native_node.child_owner_ids and native_node.direct_unit_ids:
                rows=sorted((by_id[uid] for uid in native_node.direct_unit_ids),key=lambda u:u.ref['start'])
                node('lexical',rows,parent_id,structural_scope=parent,direct_residual=True)
        copy(hierarchy.root_owner_id,parent)

    for source in snapshot.sources:
        units,native=source_units(source,frozen,owner)
        if not units:
            continue
        units=sorted(units,key=lambda u:(u.ref['start'],u.ref['end'],u.unit_id))
        all_units.extend(units)
        root=node('source',units,source_key=list(source.key),sequence=source.sequence,
                  start=0,end=len(source.raw_text))
        roots.append(root)
        sessions=source.declared_metadata.sessions
        scope_rows=[]
        if sessions:
            buckets=defaultdict(list)
            for u in units:
                matches=[s for s in sessions if s.start<=u.ref['start'] and u.ref['end']<=s.end]
                intersect=[s for s in sessions if s.start<u.ref['end'] and u.ref['start']<s.end]
                if intersect and len(matches)!=1:
                    raise ValueError('Declared session boundary cuts a frozen unit; do not silently recut it')
                buckets[matches[0].session_id if matches else None].append(u)
            for key, members in buckets.items():
                declared=next((s for s in sessions if s.session_id==key),None)
                h=node('session',members,root,session_id=key,
                    start=declared.start if declared else members[0].ref['start'],
                    end=declared.end if declared else members[-1].ref['end'])
                scope_rows.append((h,members))
        else:
            scope_rows=[(root,units)]
        for scope,members in scope_rows:
            partition=facet_partition(members)
            if partition:
                key,mapping=partition
                groups=defaultdict(list)
                for u in members:
                    groups[mapping.get(u.unit_id)].append(u)
                for value, rows in sorted(groups.items(),key=lambda x:(x[0] is None,x[0] or '')):
                    h=node('field' if value is not None else 'unassigned',rows,scope,field=key,value=value)
                    local_tree(rows,native,h)
            else:
                start,end=nodes[scope]['metadata']['start'],nodes[scope]['metadata']['end']
                cursor=start
                for ordinal,u in enumerate(members):
                    stop=end if ordinal==len(members)-1 else u.ref['end']
                    ref=asdict(source.ref(cursor,stop))
                    read_units[u.unit_id]=dict(unit_id=u.unit_id,ref=ref,text=source.raw_text[cursor:stop])
                    cursor=stop
                if end-start>section_chars:
                    prepared=[s for s in (section_spans or []) if tuple(s['source_key'])==source.key
                              and start<=s['start'] and s['end']<=end]
                    if prepared:
                        edges=[(s['start'],s['end']) for s in prepared]
                    else:
                        edges=[];begin=start;stop=start
                        for u in members:
                            if u.ref['end']-begin>section_chars and stop>begin:
                                edges.append((begin,stop));begin=stop
                            stop=u.ref['end']
                        edges.append((begin,end))
                    assert edges[0][0]==start and edges[-1][1]==end
                    for a,b in edges:
                        batch=[u for u in members if a<=u.ref['start'] and u.ref['end']<=b]
                        h=node('position',batch,scope,start=a,end=b)
                        local_tree(batch,native,h)
                else:
                    local_tree(members,native,scope)
    artifact=dict(schema=1,snapshot_hash=snapshot.snapshot_hash,roots=roots,nodes=nodes,
        units=[asdict(u) for u in all_units],positional_read_units=read_units,local_fits=fits,
        configuration=dict(section_chars=section_chars,leaf_capacity=leaf_capacity,
            multiple_fields='highest coverage then literal key order; no semantic preference',
            positional_reads='source-ordered unadmitted native units within the selected scope',
            query_blind=True,provider_calls=0))
    artifact['sidecar_sha256']=digest(canonical(artifact))
    validate(artifact,snapshot.snapshot_hash)
    return artifact


def validate(artifact,snapshot_hash):
    body={k:v for k,v in artifact.items() if k!='sidecar_sha256'}
    if artifact['snapshot_hash']!=snapshot_hash or artifact['sidecar_sha256']!=digest(canonical(body)):
        raise ValueError('Structural overlay hash mismatch')
    units={u['unit_id']:u for u in artifact['units']}
    assert len(units)==len(artifact['units'])
    nodes=artifact['nodes']
    for h,n in nodes.items():
        assert h==n['handle'] and n['unit_ids'] and len(set(n['unit_ids']))==len(n['unit_ids'])
        assert set(n['unit_ids'])<=units.keys()
        if n['children']:
            child_units=[u for child in n['children'] for u in nodes[child]['unit_ids']]
            assert len(child_units)==len(set(child_units)) and set(child_units)==set(n['unit_ids'])
            assert all(nodes[c]['parent']==h for c in n['children'])
        if n['kind']=='field':
            for uid in n['unit_ids']:
                field_rows=fields(Unit(**units[uid]))
                assert any(f['key']==n['metadata']['field'] and f['value']==n['metadata']['value'] for f in field_rows)
        if n['kind']=='position':
            refs=[artifact['positional_read_units'][u]['ref'] for u in n['unit_ids']]
            assert len({r['source_id'] for r in refs})==1
            assert all(a['end']==b['start'] for a,b in zip(refs,refs[1:])), 'Positional units have gaps'
            assert refs[0]['start']==n['metadata']['start'] and refs[-1]['end']==n['metadata']['end']
    root_units=[u for h in artifact['roots'] for u in nodes[h]['unit_ids']]
    assert len(root_units)==len(set(root_units))==len(units)
    assert all(digest(u['text'].encode())==u['ref']['span_sha256'] for u in units.values())
    assert all(digest(u['text'].encode())==u['ref']['span_sha256'] for u in artifact['positional_read_units'].values())
    return artifact
