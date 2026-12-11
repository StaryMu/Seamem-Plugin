"""Keep original provenance while excluding undelivered construction spans.

Full sources retain their exact historic representation and hash. Partial
sources add an immutable availability boundary; no text is rewritten or retried.
"""
from dataclasses import dataclass

from .contracts import SourceEvidence, EvidenceRef


def merge_spans(spans):
    result = []
    for start, end in sorted(spans):
        if start >= end:
            raise ValueError('invalid_availability_interval')
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return tuple(result)


@dataclass(frozen=True)
class PartialSource(SourceEvidence):
    available_spans: tuple[tuple[int, int], ...] = ()

    def __post_init__(self):
        super().__post_init__()
        if (merge_spans(self.available_spans) != self.available_spans
                or any(type(a) is not int or type(b) is not int
                       or not 0 <= a < b <= len(self.raw_text)
                       for a, b in self.available_spans)):
            raise ValueError('invalid_source_availability')

    def read(self, ref):
        text = super().read(ref)
        if not any(a <= ref.start < ref.end <= b for a, b in self.available_spans):
            raise ValueError('source_span_unavailable')
        return text


def available_spans(source):
    return getattr(source, 'available_spans', ((0, len(source.raw_text)),))


def is_available(source, ref):
    return any(a <= ref.start < ref.end <= b for a, b in available_spans(source))


def restrict_sources(sources, undelivered_refs):
    gaps = {}
    source_map = {s.key: s for s in sources}
    for row in undelivered_refs:
        ref = EvidenceRef(**row)
        source_map[ref.source_key].read(ref)  # Validate original identity first.
        gaps.setdefault(ref.source_key, []).append((ref.start, ref.end))
    result = []
    for source in sources:
        if source.key not in gaps:
            result.append(source)
            continue
        cursor, allowed = 0, []
        for start, end in merge_spans(gaps[source.key]):
            if cursor < start:
                allowed.append((cursor, start))
            cursor = end
        if cursor < len(source.raw_text):
            allowed.append((cursor, len(source.raw_text)))
        result.append(PartialSource(source.source_id, source.source_version,
            source.raw_text, source.sequence, source.declared_metadata, tuple(allowed)))
    return tuple(result)


def partial_boundaries(source, contracts, substrate_module):
    """Intersect existing declared/prose leaves with usable spans before encoding.

    The full immutable source stays local. Failed text is absent from lexical
    features, Owner descriptors and leaf reads, including at a chunk boundary.
    """
    if source.declared_metadata.turns:
        geometry = [(t.start, t.end, t.speaker) for t in source.declared_metadata.turns]
    else:
        rows = substrate_module.RawSpanSubstrateBuilder()._prose_specs(source.raw_text)
        parent_keys = {row.parent_key for row in rows}
        geometry = [(row.char_start, row.char_end, None)
                    for row in rows if row.key not in parent_keys]
    if not geometry:
        geometry = [(0, len(source.raw_text), None)]
    spans = sorted({(max(start, a), min(end, b), role)
                    for start, end, role in geometry for a, b in available_spans(source)
                    if max(start, a) < min(end, b)
                    and source.raw_text[max(start, a):min(end, b)].strip()},
                   key=lambda row: (row[0], row[1], row[2] or ''))
    return contracts.SourceDeclaredMetadata(boundaries=tuple(
        contracts.DeclaredBoundary('available-' + str(i), 'turn', start, end,
                                   declared_role=role)
        for i, (start, end, role) in enumerate(spans)))


def coverage(sources):
    rows = [{'source_id': s.source_id, 'source_version': s.source_version,
             'source_sha256': s.text_sha256, 'total_characters': len(s.raw_text),
             'available_characters': sum(b-a for a, b in available_spans(s)),
             'available_spans': list(available_spans(s))} for s in sources]
    eligible = any(s.raw_text[a:b].strip() for s in sources for a, b in available_spans(s))
    return {'status': 'complete' if all(not isinstance(s, PartialSource) for s in sources)
            else 'partial' if eligible else 'unavailable',
            'answer_eligible': eligible, 'sources': rows,
            'semantic_completeness_verified': False}
