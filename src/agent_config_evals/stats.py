"""Small statistics helpers, standard library only."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from functools import cache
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


# With fewer runs per case than this, the bootstrap has nothing to resample inside a case and its interval is
# too narrow: with one run and no effect it gave a verdict to 7% to 12% of the simulated suites of 6 to 10 cases.
EXACT_UNDER = 3


def min_exact_cases(family: int = 1) -> int:
    """The fewest cases with which the sign-flip test can go under 5%, for one of `family` comparisons.

    The rarest result of n cases is 2 flips in 2**n, and Holm's adjustment multiplies it by the family.
    """
    return math.ceil(math.log2(2 * family / ALPHA))


MIN_EXACT_CASES = min_exact_cases()


def sign_flip_p_value(units: Sequence[int]) -> float:
    """Exact two-sided paired sign-flip test: the share of the ways of swapping the arms of each case that give
    a sum as far from zero as the one seen. With no effect every swap is as likely as the data.

    `units` are the differences of the cases as whole numbers (see `case_units`). The flips are counted
    without listing them: the product of (1 + x**u) over the cases has, at x**c, the number of flips whose
    positive part adds up to c. It is kept in one integer, with a slot of bits wide enough for the largest
    count per power of x, so hundreds of cases are still exact.
    """
    if not units:
        raise ValueError("a sign-flip test needs at least one case")
    moving = [abs(unit) for unit in units if unit]
    if not moving:
        return 1.0
    total, observed = sum(moving), abs(sum(units))
    slot = len(moving) + 1  # pragma: no mutate (a wider slot holds the same counts)
    counts = 1
    for unit in moving:
        counts += counts << (unit * slot)
    mask = (1 << slot) - 1
    # A flip whose positive part is c has the sum 2c - total.
    positive_parts = range(total + 1)  # pragma: no mutate (no flip adds up to more than the total; past it is zero)
    as_far = sum((counts >> (c * slot)) & mask for c in positive_parts if abs(2 * c - total) >= observed)
    return as_far / (1 << len(moving))


def case_units(cases: Paired) -> list[int]:
    """The difference of each case in whole numbers: its pass rates over a denominator every arm shares."""
    shared = math.lcm(*(len(runs) for case in cases for runs in case))
    return [
        sum(with_runs) * (shared // len(with_runs)) - sum(without_runs) * (shared // len(without_runs))
        for with_runs, without_runs in cases
    ]


def needs_exact_test(cases: Paired) -> bool:
    """True when a case has fewer than `EXACT_UNDER` runs in an arm."""
    return any(min(len(with_runs), len(without_runs)) < EXACT_UNDER for with_runs, without_runs in cases)


def paired_judgement(cases: Paired, observed: float, replicates: Sequence[float]) -> tuple[str, float]:
    """(verdict, p-value) of a paired comparison, before any adjustment for other comparisons.

    From the bootstrap when every case has `EXACT_UNDER` runs or more in each arm. With fewer, from the
    sign-flip test over the differences of the cases, which holds its error rate with any number of cases.
    """
    if not needs_exact_test(cases):
        return verdict((observed, *percentile_interval(replicates, CONFIDENCE))), two_sided_p_value(replicates)
    p_value = sign_flip_p_value(case_units(cases))
    if p_value > ALPHA or observed == 0:
        return "no clear difference", p_value
    gained = observed > 0  # pragma: no mutate (zero left above, so >= reads the same)
    return ("helps" if gained else "hurts"), p_value


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm's step-down adjustment, in the order given: compare each result with the usual 5%.

    It keeps the chance of one false verdict among all the comparisons at the level of a single one.
    """
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [0.0] * len(p_values)  # pragma: no mutate (every slot is written below)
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
    short_at_best = shortfall(high) < 0  # pragma: no mutate (only a shortfall of exactly 0.0 would tell <= apart)
    if short_at_best:
        return None
    for _ in range(40):  # pragma: no mutate (halving 40 times is far past the precision shown)
        middle = (low + high) / 2
        reaches = shortfall(middle) >= 0  # pragma: no mutate (an exact zero moves the answer by under 1e-12)
        low, high = (low, middle) if reaches else (middle, high)
    return high


def cases_for(gain: float, runs: int, baseline: float = 0.5, power: float = POWER) -> int:
    """How many cases `detectable_difference` needs before it reaches down to `gain`."""
    full = baseline >= 1  # pragma: no mutate (a baseline of 1 or more leaves no room for a gain, refused here too)
    if runs < 1 or baseline < 0 or full or not 0 < gain <= 1 - baseline or not 0 < power < 1:
        raise ValueError(
            "needs at least one run, a baseline in [0, 1), a gain it leaves room for and a power in (0, 1)"
        )
    with_rate = baseline + gain
    noise = (with_rate * (1 - with_rate) + baseline * (1 - baseline)) / runs
    reach = _INTERVAL_REACH + NormalDist().inv_cdf(power)
    return max(1, math.ceil(reach**2 * noise / gain**2))


@cache
def exact_test_power(
    cases: int,
    runs: int,
    baseline: float,
    gain: float,
    seed: int = 0,  # pragma: no mutate
    experiments: int = 500,  # pragma: no mutate
) -> float:
    """The share of simulated suites in which the sign-flip test ends in `helps`, for a true gain over `baseline`.

    The same random draws serve every gain, so a larger gain never passes fewer runs and the share only grows.
    """
    rng = random.Random(seed)
    with_rate = baseline + gain
    helped = 0
    for _ in range(experiments):
        units = []
        for _ in range(cases):
            with_it = sum(rng.random() < with_rate for _ in range(runs))
            units.append(with_it - sum(rng.random() < baseline for _ in range(runs)))
        helped += sum(units) > 0 and sign_flip_p_value(units) <= ALPHA
    return helped / experiments


@cache
def exact_detectable_difference(cases: int, runs: int, baseline: float = 0.5, power: float = POWER) -> float | None:
    """`detectable_difference` for the sign-flip test of fewer than `EXACT_UNDER` runs per case, by simulation."""
    if cases < 1 or runs < 1 or not 0 <= baseline < 1 or not 0 < power < 1:
        raise ValueError("needs at least one case and one run, a baseline in [0, 1) and a power in (0, 1)")
    low, high = 0.0, 1 - baseline
    if cases < MIN_EXACT_CASES or exact_test_power(cases, runs, baseline, high) < power:
        return None
    for _ in range(10):  # pragma: no mutate (halving 10 times is past the precision shown)
        middle = (low + high) / 2
        low, high = (low, middle) if exact_test_power(cases, runs, baseline, middle) >= power else (middle, high)
    return high


EXACT_SEARCH_LIMIT = 200  # cases past which `exact_cases_for` stops looking


@cache
def exact_cases_for(gain: float, runs: int, baseline: float = 0.5, power: float = POWER) -> int | None:
    """`cases_for` for the sign-flip test; None when `EXACT_SEARCH_LIMIT` cases are not enough."""
    if runs < 1 or not 0 <= baseline < 1 or not 0 < gain <= 1 - baseline or not 0 < power < 1:
        raise ValueError(
            "needs at least one run, a baseline in [0, 1), a gain it leaves room for and a power in (0, 1)"
        )

    def enough(cases: int) -> bool:
        return exact_test_power(cases, runs, baseline, gain) >= power

    if not enough(EXACT_SEARCH_LIMIT):
        return None
    low, high = MIN_EXACT_CASES - 1, EXACT_SEARCH_LIMIT  # `low` is never enough, `high` always is
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if enough(middle) else (middle, high)
    return high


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
