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
    observed = sum(x == y for x, y in zip(a, b)) / n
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


def bootstrap_diff_ci(
    with_skill: list[bool],
    without_skill: list[bool],
    seed: int = 0,
    iterations: int = 10_000,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Pass-rate difference (with minus without) and its percentile bootstrap interval."""
    if not with_skill or not without_skill:
        raise ValueError("both arms need at least one decided result")
    rng = random.Random(seed)
    observed = sum(with_skill) / len(with_skill) - sum(without_skill) / len(without_skill)
    diffs = []
    for _ in range(iterations):
        a = [rng.choice(with_skill) for _ in with_skill]
        b = [rng.choice(without_skill) for _ in without_skill]
        diffs.append(sum(a) / len(a) - sum(b) / len(b))
    diffs.sort()
    tail = (1 - confidence) / 2
    low = diffs[int(tail * iterations)]
    high = diffs[min(iterations - 1, int((1 - tail) * iterations))]
    return observed, low, high
