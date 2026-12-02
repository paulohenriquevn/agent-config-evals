"""Small statistics helpers, standard library only."""
from __future__ import annotations

import random


def rate(successes: int, total: int) -> float | None:
    return successes / total if total else None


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
