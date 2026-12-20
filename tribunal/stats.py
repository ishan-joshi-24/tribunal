"""Small statistics helpers: bootstrap confidence intervals, no numpy needed."""
from __future__ import annotations

import random
from statistics import mean


def bootstrap_ci(
    values: list[float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """95% confidence interval for the mean, via bootstrap resampling.

    This is what lets tribunal say "verbosity bias: +0.9 [0.4, 1.4]" instead of
    a naked number, so you know whether a flag is real or just noise.
    """
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (values[0], values[0])

    rng = random.Random(seed)
    k = len(values)
    means = []
    for _ in range(n_resamples):
        sample = [values[rng.randrange(k)] for _ in range(k)]
        means.append(mean(sample))
    means.sort()
    lo = means[int((alpha / 2) * n_resamples)]
    hi = means[int((1 - alpha / 2) * n_resamples)]
    return (lo, hi)
