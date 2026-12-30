"""The hand-written test queries (`data/queries.jsonl`) and their judgements (`data/labels.json`).

Each query is written once in English and translated into Polish, German, French and Spanish,
so the five languages ask for exactly the same products and share one set of judgements.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

from semantic_search.files import read_json

LANGUAGES = ("en", "pl", "de", "fr", "es")


class Query(NamedTuple):
    id: str
    kind: str  # "need": an everyday need or occasion; "words": a product named in other words
    text: dict[str, str]
    relevant: str  # the rule every pooled product was judged by
    sweep: tuple[str, ...]  # name prefixes added to the pool, for recall


def load_queries(path: str | Path = "data/queries.jsonl") -> list[Query]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        text = {lang: q[lang] for lang in LANGUAGES}
        out.append(Query(q["id"], q["kind"], text, q["relevant"], tuple(q.get("sweep", ()))))
    return out


def load_labels(path: str | Path = "data/labels.json") -> dict[str, set[str]]:
    return {qid: set(ids) for qid, ids in read_json(path).items()}
