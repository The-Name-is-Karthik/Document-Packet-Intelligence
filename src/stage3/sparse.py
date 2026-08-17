from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

_WS = re.compile(r"\s+", re.UNICODE)


def char_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> list[str]:
    """Overlapping character n-grams. No whitespace tokenization (multilingual / OCR)."""
    s = _WS.sub(" ", (text or "").lower()).strip()
    if not s:
        return []
    grams: list[str] = []
    for n in range(n_min, n_max + 1):
        if len(s) < n:
            continue
        grams.extend(s[i : i + n] for i in range(len(s) - n + 1))
    return grams


class CharNgramBM25:
    """Okapi BM25 over character n-grams (language-agnostic sparse index)."""

    def __init__(self, n_min: int = 3, n_max: int = 5, k1: float = 1.5, b: float = 0.75):
        self.n_min = n_min
        self.n_max = n_max
        self.k1 = k1
        self.b = b
        self.n_docs = 0
        self.avgdl = 0.0
        self.doc_len: list[int] = []
        self.tf: list[Counter[str]] = []
        self.df: dict[str, int] = defaultdict(int)

    def fit(self, texts: list[str]) -> None:
        self.n_docs = len(texts)
        self.tf = []
        self.doc_len = []
        self.df = defaultdict(int)
        for text in texts:
            grams = char_ngrams(text, self.n_min, self.n_max)
            counts = Counter(grams)
            self.tf.append(counts)
            self.doc_len.append(len(grams))
            for g in counts:
                self.df[g] += 1
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0

    def _idf(self, gram: str) -> float:
        df = self.df.get(gram, 0)
        return math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def scores(self, query: str) -> list[float]:
        qgrams = char_ngrams(query, self.n_min, self.n_max)
        if not qgrams or self.n_docs == 0:
            return [0.0] * self.n_docs
        qset = set(qgrams)
        out = [0.0] * self.n_docs
        avgdl = self.avgdl or 1.0
        k1, b = self.k1, self.b
        for i, counts in enumerate(self.tf):
            dl = self.doc_len[i] or 1
            s = 0.0
            for g in qset:
                tf = counts.get(g, 0)
                if tf == 0:
                    continue
                idf = self._idf(g)
                denom = tf + k1 * (1.0 - b + b * dl / avgdl)
                s += idf * (tf * (k1 + 1.0)) / denom
            out[i] = s
        return out
