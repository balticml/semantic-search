import pytest

from semantic_search.metrics import hit_at, precision_at, reciprocal_rank, summarise


def test_list_metrics() -> None:
    ranked, relevant = ["a", "b", "c"], {"b", "x"}
    assert hit_at(ranked, relevant, 1) == 0.0
    assert hit_at(ranked, relevant, 2) == 1.0
    assert precision_at(ranked, relevant, 10) == pytest.approx(0.1)  # a short list counts as misses
    assert reciprocal_rank(ranked, relevant) == pytest.approx(0.5)
    assert reciprocal_rank([], relevant) == 0.0


def test_summary_averages_over_queries() -> None:
    s = summarise({"q1": ["a"], "q2": ["z"]}, {"q1": {"a"}, "q2": {"b"}}, 10)
    assert s == {"n": 2, "hit": 0.5, "precision": pytest.approx(0.05), "mrr": 0.5}
