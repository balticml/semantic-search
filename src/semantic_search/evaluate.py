"""Keyword search against the embedding models on the hand-judged queries.

    search-eval --models e5-small granite-107m minilm-l12 e5-base

Every system ranks the whole catalogue for every query in all five languages; the same
judgements apply to all of them. Writes `runs/<time>-eval/results.json` (scores per
system, language and kind of query) and `rankings.json` (the top ten, for reading the misses).
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from pathlib import Path

import numpy as np

from semantic_search.bm25 import BM25
from semantic_search.catalogue import load_catalogue
from semantic_search.cli import parser, prepare_console
from semantic_search.embed import Encoder
from semantic_search.files import new_run_dir, write_json
from semantic_search.metrics import summarise
from semantic_search.queries import LANGUAGES, Query, load_labels, load_queries

K = 10
Rank = Callable[[list[str]], list[list[int]]]  # query texts → catalogue indices, best first


def keyword(names: list[str]) -> Rank:
    bm25 = BM25(names)
    return lambda texts: [bm25.search(t, K) for t in texts]


def by_meaning(enc: Encoder, names: list[str]) -> Rank:
    docs = enc.encode(names, query=False)

    def rank(texts: list[str]) -> list[list[int]]:
        scores = enc.encode(texts, query=True) @ docs.T
        return [list(map(int, np.argsort(-s, kind="stable")[:K])) for s in scores]

    return rank


def meaning_system(model: str, names: list[str]) -> Rank:
    """Loaded only when its turn comes, so one model at a time sits on the GPU."""
    return by_meaning(Encoder(model), names)


def score(
    rank: Rank, queries: list[Query], ids: list[str], labels: dict[str, set[str]]
) -> tuple[dict[str, object], dict[str, dict[str, list[str]]]]:
    """Scores for all queries, per language and per kind; and the rankings themselves."""
    rankings = {
        lang: {
            q.id: [ids[i] for i in r]
            for q, r in zip(queries, rank([q.text[lang] for q in queries]), strict=True)
        }
        for lang in LANGUAGES
    }
    kinds = sorted({q.kind for q in queries})
    out: dict[str, object] = {}
    for lang, ranked in rankings.items():
        out[lang] = summarise(ranked, labels, K) | {
            kind: summarise({q.id: ranked[q.id] for q in queries if q.kind == kind}, labels, K)
            for kind in kinds
        }
    return out, rankings


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--models", nargs="*", default=[], help="names in embed.SPECS or run dirs")
    p.add_argument("--out", type=Path, default=Path("runs"))
    a = p.parse_args(argv)

    catalogue = load_catalogue()
    names, ids = [c.name for c in catalogue], [c.id for c in catalogue]
    queries, labels = load_queries(), load_labels()
    systems: dict[str, Callable[[], Rank]] = {"keyword": lambda: keyword(names)}
    for m in a.models:
        systems[Path(m).name] = functools.partial(meaning_system, m, names)

    run = new_run_dir(a.out, "eval")
    results, rankings = {}, {}
    for name, make in systems.items():
        results[name], rankings[name] = score(make(), queries, ids, labels)
        line = "  ".join(
            f"{lang} {results[name][lang]['hit']:.2f}/{results[name][lang]['precision']:.2f}"  # type: ignore[index]
            for lang in LANGUAGES
        )
        print(f"{name:<24} hit@10/precision@10  {line}")
    write_json(run / "results.json", results)
    write_json(run / "rankings.json", rankings)
    print(run)


if __name__ == "__main__":
    main()
