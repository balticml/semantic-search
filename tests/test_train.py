import random

import pytest

from semantic_search.train import batches, schedule


def test_no_batch_holds_a_name_twice() -> None:
    pairs = [(f"q{i}", f"name {i % 7}") for i in range(200)]
    out = batches(pairs, 5, random.Random(0))
    assert out
    for b in out:
        assert len({pairs[i][1] for i in b}) == len(b) <= 5
    assert len({i for b in out for i in b}) >= 190  # only small leftovers are dropped


def test_schedule_rises_then_falls_to_zero() -> None:
    factors = [schedule(s, 100, 10) for s in range(100)]
    assert factors[0] == pytest.approx(0.1)
    assert factors[9] == 1.0
    assert factors[10] == 1.0
    assert max(factors) == 1.0
    assert factors[-1] == pytest.approx(1 / 90)
    assert factors == sorted(factors[:10]) + sorted(factors[10:], reverse=True)
