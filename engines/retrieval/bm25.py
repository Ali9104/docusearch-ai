"""Okapi BM25 over passages (pure NumPy / SciPy-free implementation).

score(q, d) = Σ_t IDF(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))
IDF(t)      = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))      (Lucene variant, ≥ 0)
"""

import math
from collections import Counter

import numpy as np

from engines.retrieval.text import analyze


class BM25Index:
    """Inverted index with BM25 scoring."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("Invalid BM25 parameters.")

        self.k1 = k1
        self.b = b
        self.size = len(documents)

        tokenized = [analyze(text) for text in documents]
        self.lengths = np.array([len(tokens) for tokens in tokenized], dtype=float)
        self.avgdl = float(self.lengths.mean()) if self.size and self.lengths.sum() else 1.0

        # term -> (doc indices, term frequencies)
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for index, tokens in enumerate(tokenized):
            for term, frequency in Counter(tokens).items():
                docs, freqs = postings.setdefault(term, ([], []))
                docs.append(index)
                freqs.append(frequency)

        self.postings = {
            term: (np.array(docs, dtype=np.int64), np.array(freqs, dtype=float))
            for term, (docs, freqs) in postings.items()
        }
        self.idf = {
            term: math.log(1 + (self.size - len(docs) + 0.5) / (len(docs) + 0.5))
            for term, (docs, _) in self.postings.items()
        }

    # ---------------------------------------------------------------

    def vocabulary_coverage(self, query: str) -> float:
        """Share of query terms that exist in the index (0..1)."""
        terms = analyze(query)
        if not terms:
            return 0.0
        return sum(term in self.postings for term in terms) / len(terms)

    def mean_idf(self, query: str) -> float:
        """Average normalized IDF of known query terms (term specificity)."""
        terms = [term for term in analyze(query) if term in self.idf]
        if not terms or self.size == 0:
            return 0.0
        max_idf = math.log(1 + (self.size - 1 + 0.5) / 1.5)
        return float(np.mean([self.idf[t] for t in terms]) / max_idf) if max_idf else 0.0

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every passage for the query."""
        scores = np.zeros(self.size, dtype=float)
        if self.size == 0:
            return scores

        norm = self.k1 * (1 - self.b + self.b * self.lengths / self.avgdl)

        for term, query_frequency in Counter(analyze(query)).items():
            posting = self.postings.get(term)
            if posting is None:
                continue
            docs, freqs = posting
            gain = self.idf[term] * freqs * (self.k1 + 1) / (freqs + norm[docs])
            scores[docs] += gain * query_frequency

        return scores
