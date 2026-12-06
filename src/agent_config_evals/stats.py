"""Small statistics helpers, standard library only."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from statistics import NormalDist

Z95 = 1.959963984540054
POWER = 0.8
ALPHA = 0.05
CONFIDENCE = 1 - ALPHA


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


Paired = Sequence[tuple[Sequence[bool], Sequence[bool]]]


def _no_hair(difference: float) -> float:
    """Zero for what binary floating point left of a sum of fractions that is zero; a real difference as it is."""
    return 0.0 if abs(difference) < 1e-12 else difference  # pragma: no mutate (any bound far under 1/cases works)


def paired_bootstrap(
    cases: Paired,
    # At 10,000 iterations the result barely moves with either default; tests check them on the signature.
    seed: int = 0,  # pragma: no mutate
    iterations: int = 10_000,  # pragma: no mutate
) -> tuple[float, list[float]]:
    """Mean per-case pass-rate difference (with minus without) and its sorted bootstrap replicates.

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

    observed = _no_hair(sum(mean(a) - mean(b) for a, b in cases) / len(cases))
    diffs = []
    for _ in range(iterations):
        picks = [cases[rng.randrange(len(cases))] for _ in cases]
        # Rounded, since a sum of thirds can land a hair above zero and a hair is enough for a verdict.
        diffs.append(round(sum(resample(a) - resample(b) for a, b in picks) / len(picks), 12))
    return observed, sorted(diffs)


def paired_bootstrap_diff_ci(
    cases: Paired,
    seed: int = 0,  # pragma: no mutate
    iterations: int = 10_000,  # pragma: no mutate
    confidence: float = CONFIDENCE,
) -> tuple[float, float, float]:
    """The difference of `paired_bootstrap` and its percentile interval."""
    observed, diffs = paired_bootstrap(cases, seed, iterations)
    low, high = percentile_interval(diffs, confidence)
    return observed, low, high


def two_sided_p_value(replicates: Sequence[float]) -> float:
    """How often the bootstrap puts the difference on the other side of zero, doubled.

    Never below one over the number of replicates: a bootstrap cannot show a probability smaller than that.
    """
    if not replicates:
        raise ValueError("a p-value needs at least one replicate")
    at_or_below = sum(value <= 0 for value in replicates)
    at_or_above = sum(value >= 0 for value in replicates)
    return min(1.0, max(1, 2 * min(at_or_below, at_or_above)) / len(replicates))


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm's step-down adjustment, in the order given: compare each result with the usual 5%.

    It keeps the chance of one false verdict among all the comparisons at the level of a single one.
    """
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for position, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - position) * p_values[index]))
        adjusted[index] = running
    return adjusted


# Resampling the repetitions inside each case counts their noise twice, so the interval of
# `paired_bootstrap` is about the square root of two wider than the plain one. A simulation test holds this.
_INTERVAL_REACH = Z95 * math.sqrt(2)


def detectable_difference(cases: int, runs: int, baseline: float = 0.5, power: float = POWER) -> float | None:
    """The smallest true gain over `baseline` the verdict would show in `power` of the experiments.

    None when no gain can: the cases and repetitions are too few even for a pass rate of 100%.
    The noise assumed is that of independent runs, so cases that differ a lot from each other need more.
    """
    if cases < 1 or runs < 1 or not 0 <= baseline < 1 or not 0 < power < 1:
        raise ValueError("needs at least one case and one run, a baseline in [0, 1) and a power in (0, 1)")
    reach = _INTERVAL_REACH + NormalDist().inv_cdf(power)

    def shortfall(gain: float) -> float:
        with_rate = baseline + gain
        noise = (with_rate * (1 - with_rate) + baseline * (1 - baseline)) / (runs * cases)
        return gain - reach * math.sqrt(noise)

    low, high = 0.0, 1 - baseline
    if shortfall(high) < 0:
        return None
    for _ in range(40):  # pragma: no mutate (halving 40 times is far past the precision shown)
        middle = (low + high) / 2
        low, high = (low, middle) if shortfall(middle) >= 0 else (middle, high)
    return high


def cases_for(gain: float, runs: int, baseline: float = 0.5, power: float = POWER) -> int:
    """How many cases `detectable_difference` needs before it reaches down to `gain`."""
    if runs < 1 or not 0 <= baseline < 1 or not 0 < gain <= 1 - baseline or not 0 < power < 1:
        raise ValueError(
            "needs at least one run, a baseline in [0, 1), a gain it leaves room for and a power in (0, 1)"
        )
    with_rate = baseline + gain
    noise = (with_rate * (1 - with_rate) + baseline * (1 - baseline)) / runs
    reach = _INTERVAL_REACH + NormalDist().inv_cdf(power)
    return max(1, math.ceil(reach**2 * noise / gain**2))


def cases_needed(cases: Paired, power: float = POWER) -> int | None:
    """About how many cases like these would turn the difference they show into a verdict.

    None when they show no difference at all: no number of cases makes a verdict out of zero.
    """
    if not cases or any(not a or not b for a, b in cases):
        raise ValueError("every case needs at least one result in each arm")
    differences, inside = [], 0.0
    for with_runs, without_runs in cases:
        with_rate, without_rate = sum(with_runs) / len(with_runs), sum(without_runs) / len(without_runs)
        differences.append(with_rate - without_rate)
        inside += with_rate * (1 - with_rate) / len(with_runs) + without_rate * (1 - without_rate) / len(without_runs)
    observed = _no_hair(sum(differences) / len(cases))
    if observed == 0:
        return None
    between = sum((difference - observed) ** 2 for difference in differences) / len(cases)
    # The interval sees the spread between cases plus the resampled noise inside them; the truth moves by the first.
    reach = Z95 * math.sqrt(between + inside / len(cases)) + NormalDist().inv_cdf(power) * math.sqrt(between)
    return math.ceil((reach / observed) ** 2)
