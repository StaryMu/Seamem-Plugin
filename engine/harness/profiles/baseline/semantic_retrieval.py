"""Query-local dual retrieval over existing exact passages and Owner identities.

No model calls or construction occur here. The caller supplies model-selected
Owners and existing relation destinations. Selection is not evidence delivery.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re


def terms(text):
    return re.findall(r'\w+', text.casefold(), flags=re.UNICODE)


@dataclass(frozen=True)
class Passage:
    key: str
    owner: str
    text: str


@dataclass(frozen=True)
class Candidate:
    key: str
    lane: str
    score: float


class BM25Index:
    """Sparse BM25 postings; immutable corpus and cached query scores."""

    def __init__(self, passages, *, k1=1.2, b=0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError('invalid BM25 parameters')
        self.passages = {}
        self.postings = defaultdict(list)
        self.lengths = {}
        self.k1, self.b = k1, b
        for passage in passages:
            if passage.key in self.passages:
                raise ValueError('duplicate exact passage identity')
            self.passages[passage.key] = passage
            counts = Counter(terms(passage.text))
            self.lengths[passage.key] = sum(counts.values())
            for term, count in counts.items():
                self.postings[term].append((passage.key, count))
        self.average_length = sum(self.lengths.values()) / max(1, len(self.lengths))
        self._query_cache = {}

    def rank(self, query, *, allowed=None, excluded=()):
        query_terms = tuple(sorted(set(terms(query))))
        if query_terms not in self._query_cache:
            scores = defaultdict(float)
            size = len(self.passages)
            for term in query_terms:
                postings = self.postings.get(term, ())
                idf = math.log1p((size - len(postings) + .5) / (len(postings) + .5))
                for key, count in postings:
                    norm = self.k1 * (1 - self.b + self.b * self.lengths[key] /
                                      max(self.average_length, 1))
                    scores[key] += idf * count * (self.k1 + 1) / (count + norm)
            self._query_cache[query_terms] = tuple(sorted(scores.items(), key=lambda row: (-row[1], row[0])))
        excluded = set(excluded)
        allowed = None if allowed is None else set(allowed)
        return tuple((key, score) for key, score in self._query_cache[query_terms]
                     if key not in excluded and (allowed is None or key in allowed))


class RetrievalFrontier:
    """Host-owned query state. No question state is shared across queries."""

    def __init__(self, index):
        self.index = index
        self.by_owner = defaultdict(list)
        for key, passage in index.passages.items():
            self.by_owner[passage.owner].append(key)
        self.delivered = {}

    def propose(self, query, selected_owners, relation_owners=(), *, limit=8, include_global=True, global_limit=None):
        if type(limit) is not int or limit < 1:
            raise ValueError('positive candidate limit required')
        selected, related = set(selected_owners), set(relation_owners)
        if not (selected | related).issubset(self.by_owner):
            raise ValueError('unknown Owner; do not silently replace model selection')
        selected_keys = {key for owner in selected for key in self.by_owner[owner]}
        scope = selected_keys | {key for owner in related for key in self.by_owner[owner]}
        # Local scopes remain readable even with zero query-word overlap: this
        # is precisely what semantic selection and relations can contribute.
        local_ranked = self.index.rank(query, allowed=scope, excluded=self.delivered)
        local_seen = {key for key, _ in local_ranked}
        local_ranked += tuple((key, 0.0) for key in sorted(scope - local_seen - self.delivered.keys()))
        local = [Candidate(key, 'owner' if key in selected_keys else 'family', score)
                 for key, score in local_ranked]
        # Complement uncovered passages, not just unselected Owners: a selected
        # large Owner may itself have unmaterialized relevant passages.
        global_rows = [Candidate(key, 'bm25', score) for key, score in
                       self.index.rank(query, excluded=self.delivered)]
        chosen, seen = [], set()
        lanes = [iter(local)] + ([iter(global_rows[:global_limit])] if include_global else [])
        while lanes and len(chosen) < limit:
            active = []
            for lane in lanes:
                for row in lane:
                    if row.key not in seen:
                        seen.add(row.key)
                        chosen.append(row)
                        active.append(lane)
                        break
                if len(chosen) == limit:
                    break
            lanes = active
        return tuple(chosen)

    def record_delivered(self, candidates):
        """Call only after exact reads succeed and enter the model evidence packet."""
        candidates = tuple(candidates)
        if any(row.key not in self.index.passages for row in candidates):
            raise ValueError('unknown exact passage')
        for row in candidates:
            self.delivered.setdefault(row.key, row)

    def review(self, keys):
        """Explicit reinspection preserves original text, never a summary substitute."""
        keys = tuple(keys)
        if any(key not in self.delivered for key in keys):
            raise ValueError('review requires previously delivered evidence')
        return tuple(self.index.passages[key] for key in keys)


def support_first(evidence, handles):
    """Stable permutation only: keep every original including counterevidence."""
    preferred=[]
    for handle in handles:
        if not isinstance(handle,str) or not handle.startswith('e') or not handle[1:].isdigit():
            raise ValueError('invalid retained evidence handle')
        index=int(handle[1:])
        if index>=len(evidence):raise ValueError('retained evidence is absent')
        if index not in preferred:preferred.append(index)
    return [evidence[i] for i in preferred]+[item for i,item in enumerate(evidence) if i not in preferred]
