"""Write tests/bm25_cases.json, the cases both BM25 implementations must agree on.

uv run python scripts/make_cases.py
"""

import json
from pathlib import Path

from semantic_search.bm25 import BM25, stem, terms
from semantic_search.catalogue import load_catalogue
from semantic_search.queries import LANGUAGES, load_queries

WORDS = ["cakes", "boxes", "berries", "glasses", "bus", "tennis", "dress", "is", "dishes", "Zürich"]
TEXTS = ["Set Of 3 Cake Tins Pantry Design", "Ölkännchen für die Küche", "T-Light Holder, 12 x 2"]

names = [c.name for c in load_catalogue()]
bm25 = BM25(names)
queries = [q.text[lang] for q in load_queries() for lang in LANGUAGES]
cases = {
    "stem": {w: stem(w) for w in WORDS},
    "terms": {t: terms(t) for t in TEXTS},
    "search": {q: bm25.search(q, 10) for q in queries},
}
path = Path("tests/bm25_cases.json")
path.write_text(
    json.dumps(cases, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
)
