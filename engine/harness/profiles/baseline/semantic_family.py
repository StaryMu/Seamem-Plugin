"""Explicit, source-bound Family reads; no recursive neighbor activation."""


def covers(outer, inner):
    if outer == inner:
        return True
    fields = ('source_id', 'source_version', 'source_sha256', 'start', 'end')
    if not all(hasattr(ref, field) for ref in (outer, inner) for field in fields):
        return False
    return (all(getattr(outer, f) == getattr(inner, f) for f in fields[:3])
            and outer.start <= inner.start and outer.end >= inner.end)


def covering_handle(evidence, ref):
    return next((h for h, item in evidence.items() if covers(item.ref, ref)), None)


def compact_handles(handles, evidence):
    """Keep originals in storage but present each covered range only once."""
    handles = list(dict.fromkeys(handles))
    kept = []
    for handle in handles:
        ref = evidence[handle].ref
        if any(covers(evidence[h].ref, ref) for h in kept):
            continue
        kept = [h for h in kept if not covers(ref, evidence[h].ref)]
        kept.append(handle)
    return kept


class FamilyReads:
    def __init__(self, memory, corpus, native):
        self.memory, self.corpus, self.native = memory, corpus, native
        self.offered = {}
        self.handles = {}
        self.by_owner = {}
        for claim in getattr(memory.snapshot, 'claims', ()):
            self.by_owner.setdefault(claim.owner_id, []).append(claim)

    def choices(self, evidence, working, limit=24):
        """Only an actually read endpoint may anchor a displayed relation."""
        family = getattr(self.memory, 'families', None)
        if family is None or not family.enabled:
            return []
        claims = self.memory.snapshot.claim_map
        rows, seen = [], set()
        for handle in working:
            item = evidence[handle]
            for claim in self.by_owner.get(getattr(item, 'owner_id', None), ()):
                if not covers(item.ref, claim.ref):
                    continue
                for edge in family._incident_edges(claim.claim_id):
                    if edge.family_id in seen:
                        continue
                    seen.add(edge.family_id)
                    if all(covering_handle(evidence, ref) is not None for ref in edge.evidence_refs):
                        continue
                    other_id = edge.right_claim_id if edge.left_claim_id == claim.claim_id else edge.left_claim_id
                    other = claims[other_id]
                    key = self.handles.setdefault(edge.family_id, 'f'+str(len(self.handles)))
                    self.offered[key] = edge
                    rows.append(dict(handle=key, from_evidence=handle, kind=edge.kind,
                                     target_owners=sorted(self.corpus.native_owners.get(other.owner_id, ())),
                                     target_fact=dict(subject=other.subject_key, relation=other.relation_key,
                                                      value=other.value_key),
                                     status='navigation_only_until_selected'))
                    if len(rows) >= limit:
                        return rows
        return rows

    def prepare(self, handles, evidence, *, slots, reads, bytes_left, tokens_left):
        """Prepare each selected group's missing originals before committing it.

        A budget refusal does not admit half a group or mark it read. Source
        failures propagate as integrity errors. No Owner search happens here.
        """
        staged = dict(evidence)
        items, admitted, deferred = [], [], []
        claims = self.memory.snapshot.claim_map
        for handle in handles:
            edge = self.offered[handle]
            missing = [ref for ref in edge.evidence_refs if covering_handle(staged, ref) is None]
            texts = [self.memory.snapshot.read(ref) for ref in missing]
            size = sum(len(text.encode('utf-8')) for text in texts)
            tokens = sum(self.memory.token_counter(text) for text in texts)
            if len(missing) > min(slots, reads) or size > bytes_left or tokens > tokens_left:
                deferred.append(dict(handle=handle, reason='family_read_budget'))
                continue
            pending = []
            for ref, text in zip(missing, texts):
                members = tuple(cid for cid in (edge.left_claim_id, edge.right_claim_id)
                                if claims[cid].ref == ref)
                owners = {claims[cid].owner_id for cid in members}
                owner = next(iter(owners)) if len(owners) == 1 else None
                payload = dict(ref=ref, text=text, claim_ids=members, owner_id=owner)
                source = getattr(self.memory.snapshot, 'source_map', {}).get(getattr(ref, 'source_key', None))
                if source is not None:
                    payload['declared_metadata'] = source.metadata_for_ref(ref)
                pending.append(self.native.ReadEvidence(**payload))
            for item in pending:
                staged['pending:'+str(len(items))] = item
                items.append(item)
            slots -= len(pending)
            reads -= len(pending)
            bytes_left -= size
            tokens_left -= tokens
            admitted.append(handle)
        return items, admitted, deferred
