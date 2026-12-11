"""Indexed execution of frozen AR span geometry, without changing its records.

The frozen module still defines partitioning, identities, receipts and validation.
Only duplicate-ID membership and exact materialization use hash indexes here.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass(frozen=True)
class IndexedSubstrate:
    raw: object
    by_id: object = field(repr=False, compare=False)
    hash_text: object = field(repr=False, compare=False)

    def __getattr__(self, name):
        return getattr(self.raw, name)

    def materialize(self, span_id):
        row = self.by_id[span_id]
        value = self.raw.source.raw_text[row.char_start:row.char_end]
        if self.hash_text(value) != row.text_sha256:
            raise ValueError('raw span materialization failed hash verification')
        return value


def build_indexed_substrate(module, observation):
    """Match RawSpanSubstrateBuilder.build output, including validation failures."""
    builder = module.RawSpanSubstrateBuilder()
    source = module.RawSource.from_observation(observation)
    root = module._SpanSpec(key='root', kind='document', char_start=0,
        char_end=len(source.raw_text), parent_key=None, origin='root')
    children = (builder._declared_specs(observation)
                if observation.source_declared_metadata.boundaries
                else builder._prose_specs(source.raw_text))
    specs = (root, *children)
    builder._validate_specs(specs, len(source.raw_text))
    ids, seen, pending = {}, set(), list(specs)
    while pending:
        remaining, progressed = [], False
        for row in pending:
            if row.parent_key is not None and row.parent_key not in ids:
                remaining.append(row)
                continue
            identity = 'span-' + module.canonical_sha256({
                'source_id': source.source_id, 'source_version': source.source_version,
                'kind': row.kind, 'char_start': row.char_start, 'char_end': row.char_end,
                'parent_span_id': ids.get(row.parent_key) if row.parent_key else None,
                'origin': row.origin, 'declared_boundary_id': row.declared_boundary_id})[:24]
            if identity in seen:
                raise ValueError('raw span identity collision')
            seen.add(identity)
            ids[row.key], progressed = identity, True
        if not progressed:
            raise ValueError('declared boundary hierarchy contains a cycle')
        pending = remaining
    children_by_parent = defaultdict(list)
    for row in specs:
        if row.parent_key is not None:
            children_by_parent[row.parent_key].append(row)
    siblings = {}
    for children in children_by_parent.values():
        ordered = sorted(children, key=lambda r: (r.char_start, r.char_end, r.kind, ids[r.key]))
        for i, row in enumerate(ordered):
            siblings[row.key] = (i, ids[ordered[i-1].key] if i else None,
                                ids[ordered[i+1].key] if i+1 < len(ordered) else None)
    built = []
    for row in specs:
        ordinal, previous, following = (0, None, None) if row.key == 'root' else siblings[row.key]
        built.append(module.RawSpanNode(span_id=ids[row.key], source_id=source.source_id,
            source_version=source.source_version, kind=row.kind, char_start=row.char_start,
            char_end=row.char_end, text_sha256=module.sha256_text(source.raw_text[row.char_start:row.char_end]),
            parent_span_id=ids[row.parent_key] if row.parent_key is not None else None,
            ordinal=ordinal, previous_span_id=previous, next_span_id=following,
            origin=row.origin, declared_boundary_id=row.declared_boundary_id,
            declared_role=row.declared_role, declared_time=row.declared_time))
    spans = tuple(sorted(built, key=lambda r: (0 if r.span_id == ids['root'] else 1,
                                              r.char_start, -r.char_end, r.kind, r.span_id)))
    structure = module._structure_sha256(source, ids['root'], spans)
    seed = module.canonical_sha256({'observation_id': source.observation_id,
        'source_id': source.source_id, 'source_text_sha256': source.raw_text_sha256,
        'structure_sha256': structure})
    receipt = module.ObservationReceipt(receipt_id='observation-receipt-' + seed[:20],
        observation_id=source.observation_id, source_id=source.source_id,
        source_text_sha256=source.raw_text_sha256, structure_sha256=structure,
        root_span_id=ids['root'], span_count=len(spans),
        span_kind_counts=tuple(sorted(Counter(r.kind for r in spans).items())))
    raw = module.RawSpanSubstrate(source=source, root_span_id=ids['root'], spans=spans,
                                  structure_sha256=structure, receipt=receipt)
    return IndexedSubstrate(raw, MappingProxyType({r.span_id: r for r in spans}), module.sha256_text)
