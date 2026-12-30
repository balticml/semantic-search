"""What the benchmark reports for one ranked list of products, and the averages over queries.

hit@10: at least one relevant product among the first ten, the question a shopper asks of a
results page. precision@10: the share of the ten places that hold a relevant product (a list
shorter than ten counts the empty places as misses). reciprocal rank: 1 / the place of the first
relevant product, 0 when none is in the list.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def hit_at(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    return float(any(r in relevant for r in ranked[:k]))


def precision_at(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    return sum(r in relevant for r in ranked[:k]) / k


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    return next((1 / (i + 1) for i, r in enumerate(ranked) if r in relevant), 0.0)


def summarise(
    rankings: Mapping[str, Sequence[str]], labels: Mapping[str, set[str]], k: int = 10
) -> dict[str, float]:
    """Mean hit@k, precision@k and MRR over the queries in `rankings`."""
    n = len(rankings)
    return {
        "n": n,
        "hit": sum(hit_at(r, labels[q], k) for q, r in rankings.items()) / n,
        "precision": sum(precision_at(r, labels[q], k) for q, r in rankings.items()) / n,
        "mrr": sum(reciprocal_rank(r, labels[q]) for q, r in rankings.items()) / n,
    }
