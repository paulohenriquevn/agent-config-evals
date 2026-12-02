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
    if not 1 <= k <= n:
        return None
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k(results: Sequence[bool], k: int) -> float | None:
    """Chance that all of k runs drawn without replacement pass (pass^k, as in tau-bench)."""
    n, c = len(results), sum(results)
    if not 1 <= k <= n:
        return None
    return math.comb(c, k) / math.comb(n, k)


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float | None:
    """Agreement between two binary raters beyond chance. None when undefined."""
    if len(a) != len(b) or not a:
        return None
    n = len(a)
    pairs = zip(a, b, strict=True)  # pragma: no mutate (lengths checked above)
    observed = sum(x == y for x, y in pairs) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    if expected == 1:
        return None  # both raters gave a single label to everything; kappa is undefined
    return (observed - expected) / (1 - expected)


def percentile_interval(sorted_values: Sequence[float], confidence: float) -> tuple[float, float]:
    """The central `confidence` share of already sorted values, by the nearest-rank percentile."""
    n = len(sorted_values)
    tail = (1 - confidence) / 2

    def rank(share: float) -> int:
        # Round away float noise first: (1 - 0.9) / 2 * 100 is 4.999999999999999, and the rank is 5.
        scaled = share * n
        rounded = round(scaled, 9)  # pragma: no mutate (10 digits behaves the same)
        return min(n - 1, int(rounded))

    return sorted_values[rank(tail)], sorted_values[rank(1 - tail)]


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
    # At 10,000 iterations the result barely moves with either default; tests check them on the signature.
    seed: int = 0,  # pragma: no mutate
    iterations: int = 10_000,  # pragma: no mutate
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
    low, high = percentile_interval(sorted(diffs), confidence)
    return observed, low, high
