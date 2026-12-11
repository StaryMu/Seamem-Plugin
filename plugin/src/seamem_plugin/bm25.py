"""Deterministic BM25 over mixed English and CJK text.

No external dependency: CJK runs become character bigrams, Latin runs become
lowercased words. The index is rebuilt from stored token strings on demand.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Iterable, Sequence

_WORD = re.compile(r'[a-z0-9_]+')
_CJK = re.compile(r'[㐀-䶿一-鿿぀-ヿ가-힯]+')
_SPLIT = re.compile(r'([㐀-䶿一-鿿぀-ヿ가-힯]+)')


def tokenize(text: str) -> list[str]:
    """Tokens for one document or query."""
    tokens: list[str] = []
    for chunk in _SPLIT.split(text.lower()):
        if not chunk:
            continue
        if _CJK.fullmatch(chunk):
            tokens.extend(chunk) if len(chunk) == 1 else None
            if len(chunk) > 1:
                tokens.extend(chunk[i:i + 2] for i in range(len(chunk) - 1))
        else:
            tokens.extend(word for word in _WORD.findall(chunk) if len(word) > 1)
    return tokens


@dataclass(frozen=True)
class Scored:
    index: int
    score: float


class BM25:
    """Okapi BM25 with the usual k1/b defaults."""

    def __init__(self, documents: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.documents = documents
        self.lengths = [len(document) for document in documents]
        self.average = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        frequencies: dict[str, int] = {}
        for document in documents:
            for token in set(document):
                frequencies[token] = frequencies.get(token, 0) + 1
        self.document_frequency = frequencies
        self.total = len(documents)

    def _idf(self, token: str) -> float:
        df = self.document_frequency.get(token, 0)
        if not df:
            return 0.0
        return math.log(1.0 + (self.total - df + 0.5) / (df + 0.5))

    def scores(self, query: Iterable[str]) -> list[float]:
        terms = [term for term in dict.fromkeys(query) if term in self.document_frequency]
        if not terms or not self.documents:
            return [0.0] * len(self.documents)
        idf = {term: self._idf(term) for term in terms}
        results: list[float] = []
        for document, length in zip(self.documents, self.lengths):
            counts: dict[str, int] = {}
            for token in document:
                if token in idf:
                    counts[token] = counts.get(token, 0) + 1
            if not counts:
                results.append(0.0)
                continue
            norm = self.k1 * (1.0 - self.b + self.b * (length / (self.average or 1.0)))
            score = 0.0
            for term, frequency in counts.items():
                score += idf[term] * (frequency * (self.k1 + 1.0)) / (frequency + norm)
            results.append(score)
        return results

    def top(self, query: Iterable[str], limit: int) -> list[Scored]:
        scored = [Scored(index, score) for index, score in enumerate(self.scores(query)) if score > 0.0]
        scored.sort(key=lambda item: (-item.score, item.index))
        return scored[:limit]
