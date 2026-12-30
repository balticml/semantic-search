"""How latency is measured: the median wall time of repeated calls after a warm-up."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np


def median_ms(step: Callable[[], object], n: int = 20, warmup: int = 3) -> float:
    """Median wall time of `step` in ms after `warmup` calls."""
    for _ in range(warmup):
        step()
    times = []
    for _ in range(n):
        t = time.perf_counter()
        step()
        times.append((time.perf_counter() - t) * 1000)
    return round(float(np.median(times)), 2)
