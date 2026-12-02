"""Small statistics helpers, standard library only."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

Z95 = 1.959963984540054


def rate(successes: int, total: int) -> float | None:
    return successes / total if total else None


def wilson_interval(successes: int, total: int, z: float = Z95) -> tuple[float, float] | None:
    """95% Wilson score interval for a proportion; stays inside [0, 1] even at 0/n and n/n."""
    if total <= 0:
        return None
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def pass_at_k(results: Sequence[bool], k: int) -> float | None:
    """Chance that at least one of k runs drawn without replacement passes (Chen et al., 2021)."""
    n, c = len(results), sum(results)
    if n == 0 or k < 1 or k > n:
        return None
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k(results: Sequence[bool], k: int) -> float | None:
    """Chance that all of k runs drawn without replacement pass (pass^k, as in tau-bench)."""
    n, c = len(results), sum(results)
    if n == 0 or k < 1 or k > n:
        return None
    return math.comb(c, k) / math.comb(n, k)


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float | None:
    """Agreement between two binary raters beyond chance. None when undefined."""
    if len(a) != len(b) or not a:
        return None
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    if expected == 1:
        return None  # both raters gave a single label to everything; kappa is undefined
    return (observed - expected) / (1 - expected)


def verdict(interval: tuple[float, float, float] | None) -> str:
    if interval is None:
        return "not measured"
    _, low, high = interval
    if low > 0:
        return "helps"
    if high < 0:
        return "hurts"
    return "no clear difference"


def paired_bootstrap_diff_ci(
    cases: Sequence[tuple[Sequence[bool], Sequence[bool]]],
    seed: int = 0,
    iterations: int = 10_000,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Mean per-case pass-rate difference (with minus without) and its percentile bootstrap interval.

    Each case holds the repetitions of both arms. The bootstrap resamples cases with replacement,
    keeping both arms of a case together, then resamples each arm's repetitions inside the case.
    Repetitions add precision to a case; they never count as extra cases.
    """
    if not cases or any(not a or not b for a, b in cases):
        raise ValueError("every case needs at least one result in each arm")
    rng = random.Random(seed)

    def mean(values: Sequence[bool]) -> float:
        return sum(values) / len(values)

    def resample(values: Sequence[bool]) -> float:
        return sum(rng.choice(values) for _ in values) / len(values)

    observed = sum(mean(a) - mean(b) for a, b in cases) / len(cases)
    diffs = []
    for _ in range(iterations):
        picks = [cases[rng.randrange(len(cases))] for _ in cases]
        diffs.append(sum(resample(a) - resample(b) for a, b in picks) / len(picks))
    diffs.sort()
    tail = (1 - confidence) / 2
    low = diffs[int(tail * iterations)]
    high = diffs[min(iterations - 1, int((1 - tail) * iterations))]
    return observed, low, high
