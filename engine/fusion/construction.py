"""Bound observation work and expose losses without certifying semantic coverage."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict

from .contracts import canonical_hash


VOCABULARY_INSTRUCTION = """The supplied known_relation_keys and known_entity_keys are examples,
not an allowed-value list. Reuse a key only when meaning and direction match.
If no key matches, create a new stable key and still extract the assertion.
Vocabulary absence is never a reason to omit a source or mark it unresolved."""


def observation_vocabulary(claims, batches, *, limit=128):
    """Protect relation names; use remaining space for locally relevant entities.

    These are suggestions to the semantic producer, never host-created aliases.
    A whole wave receives the same immutable vocabulary and commits in input
    order, so completion order cannot change subsequent requests.
    """
    import re
    relations = Counter(c.relation_key for c in claims)
    entities = Counter(k for c in claims for k in (c.subject_key, c.value_key))
    words = set(re.findall(r'\w+', ' '.join(s.raw_text[a:b] for batch in batches
                                          for s, a, b in batch).casefold()))
    relation_keys = sorted(relations, key=lambda k: (-relations[k], k))[:limit]
    entity_keys = sorted((k for k in entities if k not in relations),
                        key=lambda k: (-len(set(k.split()) & words), -entities[k], k))
    entity_keys = entity_keys[:max(0, limit-len(relation_keys))]
    return {'known_keys': relation_keys + entity_keys,
            'known_relation_keys': relation_keys, 'known_entity_keys': entity_keys,
            'new_keys_allowed': True}


def batch_windows(sources, chunker, *, max_chars, max_items):
    batches, batch, chars = [], [], 0
    for source in sources:
        for start, end in chunker(source):
            if batch and (chars + end - start > max_chars or len(batch) >= max_items):
                batches.append(batch)
                batch, chars = [], 0
            batch.append((source, start, end))
            chars += end - start
    if batch:
        batches.append(batch)
    return batches


def construction_plan(batches, *, call_cap, family):
    """Exact delivery work, with one possible relation call; not semantic coverage."""
    refs = [[asdict(source.ref(start, end)) for source, start, end in batch]
            for batch in batches]
    relation_calls = int(family and bool(batches))
    return {'observe_calls': len(batches), 'relation_call_allowance': relation_calls,
            'max_calls_required': len(batches) + relation_calls,
            'configured_call_cap': call_cap,
            'fits_call_cap': len(batches) + relation_calls <= call_cap,
            'windows': sum(map(len, batches)),
            'batch_refs_sha256': canonical_hash(refs),
            'semantic_coverage_verified': False}


def observation_receipt(handles, bounds, response, claims, errors, *, call, binding_rows=None):
    if binding_rows is None:
        from .semantic import bind_observation
        binding_rows = []
        bind_observation(handles, response, bounds, binding_rows=binding_rows)
    response = response if isinstance(response, Mapping) else {}
    rows = response.get('claims', [])
    proposed = Counter(r.get('source') for r in rows if isinstance(r, Mapping)
                       and isinstance(r.get('source'), str)) if isinstance(rows, list) else Counter()
    raw_no_assertions = response.get('no_assertions', [])
    no_assertions = {r['source']: r['reason'] for r in (raw_no_assertions if isinstance(raw_no_assertions, list) else [])
                     if isinstance(r, Mapping) and isinstance(r.get('source'), str)
                     and isinstance(r.get('reason'), str) and r['reason'].strip()}
    inspected = response.get('complete_sources', [])
    inspected = inspected if isinstance(inspected, list) else []
    unresolved = defaultdict(list)
    raw_unresolved = response.get('unresolved', [])
    for row in raw_unresolved if isinstance(raw_unresolved, list) else []:
        if (isinstance(row, Mapping) and isinstance(row.get('source'), str)
                and row['source'] in handles and isinstance(row.get('reason'), str)):
            unresolved[row['source']].append(row['reason'])
    accepted = {c.claim_id for c in claims}
    windows = []
    for handle, source in handles.items():
        start, end = bounds[handle]
        # Handle identity is essential: overlapping windows may contain the
        # same exact quote, but only one window may have proposed that Claim.
        local_rows = [r for r in binding_rows if r['source'] == handle]
        admitted = list(dict.fromkeys(r['claim_id'] for r in local_rows
                        if r['claim_id'] in accepted))
        status = ('represented' if admitted else
                  'producer_declared_no_assertions' if handle in no_assertions and not proposed[handle]
                  else 'binding_rejected' if proposed[handle] else 'unrepresented')
        windows.append({'call': call, 'handle': handle, 'ref': asdict(source.ref(start, end)),
                        'status': status, 'proposed_claims': proposed[handle],
                        'admitted_claim_ids': admitted,
                        'rejected_claims': sum(r['reason'] is not None for r in local_rows),
                        'producer_inspected': handle in inspected,
                        'producer_reason': no_assertions.get(handle),
                        'producer_unresolved': unresolved[handle]})
    return {'windows': windows, 'errors': list(errors), 'binding_rows': binding_rows,
            'semantics': 'represented means at least one bound assertion, not exhaustive extraction'}
