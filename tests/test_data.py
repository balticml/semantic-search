"""The committed benchmark is consistent: all queries in all languages, judgements from the pool."""

from semantic_search.catalogue import load_catalogue
from semantic_search.files import read_json
from semantic_search.queries import LANGUAGES, load_labels, load_queries


def test_queries_and_judgements_agree() -> None:
    ids = {c.id for c in load_catalogue()}
    queries, labels, pool = load_queries(), load_labels(), read_json("data/pool.json")
    assert len(ids) == len(load_catalogue())
    assert [q.id for q in queries] == sorted(labels) == sorted(pool)
    for q in queries:
        assert all(q.text[lang].strip() for lang in LANGUAGES), q.id
        assert labels[q.id], f"{q.id} has no relevant product"
        assert labels[q.id] <= set(pool[q.id]) <= ids, q.id
