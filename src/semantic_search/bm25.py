"""Keyword search: BM25 over product names, as a shop search box does it.

Words are lower-cased letter or digit runs; English plurals are folded ("cakes" → "cake",
"boxes" → "box", "berries" → "berry") so that keyword search is not handicapped by grammar
it would have in any shop. `web/bm25.js` is the same code; `tests/bm25_cases.json` keeps them equal.
"""

from __future__ import annotations

import math
import re
from collections import Counter

WORD = re.compile(r"[^\W_]+")


def stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def terms(text: str) -> list[str]:
    return [stem(w) for w in WORD.findall(text.lower())]


class BM25:
    """Okapi BM25 with the usual k1 = 1.2, b = 0.75."""

    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(terms(d)) for d in docs]
        self.lengths = [sum(c.values()) for c in self.docs]
        self.avg = sum(self.lengths) / len(self.docs)
        df = Counter(t for c in self.docs for t in c)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = [t for t in dict.fromkeys(terms(query)) if t in self.idf]
        out = []
        for c, length in zip(self.docs, self.lengths, strict=True):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg)
            out.append(sum(self.idf[t] * c[t] * (self.k1 + 1) / (c[t] + norm) for t in q if t in c))
        return out

    def search(self, query: str, k: int = 10) -> list[int]:
        """The best `k` documents with a score above zero, best first; ties by index."""
        s = self.scores(query)
        hits = sorted((i for i, v in enumerate(s) if v > 0), key=lambda i: (-s[i], i))
        return hits[:k]
