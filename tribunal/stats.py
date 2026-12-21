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


def cohens_kappa(a: list[bool], b: list[bool]) -> float:
    """Cohen's kappa for two binary raters: agreement beyond chance.

    1.0 = perfect agreement, 0.0 = only what you'd expect by chance, negative =
    worse than chance. We use it to compare the judge's pass/fail verdicts with a
    human's, so "80% agreement" isn't mistaken for skill when both sides almost
    always say pass anyway.
    """
    n = len(a)
    if n == 0:
        return 0.0
    po = sum(1 for x, y in zip(a, b) if x == y) / n   # observed agreement
    pa = sum(a) / n                                    # judge's rate of "pass"
    pb = sum(b) / n                                    # human's rate of "pass"
    pe = pa * pb + (1 - pa) * (1 - pb)                 # agreement expected by chance
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else 0.0
    return (po - pe) / (1 - pe)


def bootstrap_kappa_ci(
    a: list[bool],
    b: list[bool],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """95% confidence interval for Cohen's kappa, by resampling the paired cases."""
    n = len(a)
    if n < 2:
        k = cohens_kappa(a, b)
        return (k, k)
    rng = random.Random(seed)
    kappas = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        kappas.append(cohens_kappa([a[i] for i in idx], [b[i] for i in idx]))
    kappas.sort()
    lo = kappas[int((alpha / 2) * n_resamples)]
    hi = kappas[int((1 - alpha / 2) * n_resamples)]
    return (lo, hi)
