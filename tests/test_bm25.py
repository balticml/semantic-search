import json
from pathlib import Path

from semantic_search.bm25 import BM25, stem, terms
from semantic_search.catalogue import load_catalogue

CASES = json.loads(Path(__file__).with_name("bm25_cases.json").read_text(encoding="utf-8"))


def test_cases_match_the_code() -> None:
    """The shared cases come from this code (scripts/make_cases.py); web/bm25.test.js reads them."""
    assert {w: stem(w) for w in CASES["stem"]} == CASES["stem"]
    assert {t: terms(t) for t in CASES["terms"]} == CASES["terms"]
    bm25 = BM25([c.name for c in load_catalogue()])
    assert {q: bm25.search(q, 10) for q in CASES["search"]} == CASES["search"]


def test_plural_folding() -> None:
    assert [stem(w) for w in ("cakes", "boxes", "berries", "glass", "bus")] == [
        "cake",
        "box",
        "berry",
        "glass",
        "bus",
    ]


def test_ranks_by_matching_words_and_skips_non_matches() -> None:
    bm25 = BM25(["Red Cake Tin", "Blue Cake Stand", "Garden Gnome", "Cake Cake Cases"])
    assert bm25.search("cakes") == [3, 0, 1]
    assert bm25.search("watering can") == []
