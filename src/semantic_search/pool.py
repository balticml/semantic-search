"""Candidates to judge for each query, pooled from every system so that none is favoured.

    search-pool --models e5-small granite-107m minilm-l12 e5-base runs/<dir> ... --out <file>

For every query and language, the top `depth` products of keyword search and of each model go
into the pool, together with the products whose names contain one of the query's `sweep` words
(a broad keyword list written with the query, for recall). Every pooled product was judged by
hand against the query's `relevant` sentence; products outside the pool count as not relevant.
The committed `data/pool.json` ({query id: [catalogue ids]}) is what was judged, in two rounds:
the four published models first, then the fine-tuned runs as well; `--out` writes elsewhere so
that rebuilding it can be compared with the record instead of replacing it.
"""

from __future__ import annotations

import re
from pathlib import Path

from semantic_search.bm25 import BM25
from semantic_search.catalogue import load_catalogue
from semantic_search.cli import parser, prepare_console
from semantic_search.embed import Encoder
from semantic_search.files import write_json
from semantic_search.queries import LANGUAGES, load_queries


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--depth", type=int, default=15)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)

    catalogue = load_catalogue()
    names = [c.name for c in catalogue]
    queries = load_queries()
    pool: dict[str, set[int]] = {q.id: set() for q in queries}

    bm25 = BM25(names)
    for q in queries:
        for lang in LANGUAGES:
            pool[q.id].update(bm25.search(q.text[lang], a.depth))
        for word in q.sweep:
            pattern = re.compile(rf"\b{re.escape(word)}", re.IGNORECASE)
            pool[q.id].update(i for i, n in enumerate(names) if pattern.search(n))

    for name in a.models:
        enc = Encoder(name)
        docs = enc.encode(names, query=False)
        for lang in LANGUAGES:
            vecs = enc.encode([q.text[lang] for q in queries], query=True)
            for q, v in zip(queries, vecs, strict=True):
                pool[q.id].update(int(i) for i in (-(docs @ v)).argsort()[: a.depth])

    out = {qid: sorted(catalogue[i].id for i in ids) for qid, ids in pool.items()}
    write_json(a.out, out)
    print(f"{sum(len(v) for v in out.values())} products to judge over {len(out)} queries")


if __name__ == "__main__":
    main()
