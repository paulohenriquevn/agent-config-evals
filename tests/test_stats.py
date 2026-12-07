from __future__ import annotations

import inspect
import random

import pytest

from agent_config_evals.stats import (
    case_units,
    cases_needed,
    cohen_kappa,
    detectable_difference,
    holm,
    min_exact_cases,
    paired_bootstrap,
    paired_bootstrap_diff_ci,
    paired_judgement,
    pass_at_k,
    pass_hat_k,
    percentile_interval,
    sign_flip_p_value,
    two_sided_p_value,
    verdict,
    wilson_interval,
)


def test_wilson_interval_known_value() -> None:
    low, high = wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-3)
    assert high == pytest.approx(0.9433, abs=1e-3)


def test_wilson_interval_stays_inside_bounds_at_extremes() -> None:
    low, high = wilson_interval(0, 5)
    assert low == 0.0 and 0 < high < 1
    low, high = wilson_interval(5, 5)
    assert 0 < low < 1 and high == 1.0
    assert wilson_interval(0, 0) is None


def test_pass_at_k_and_pass_hat_k() -> None:
    runs = [True, True, False, True]
    assert pass_at_k(runs, 1) == pytest.approx(0.75)
    assert pass_hat_k(runs, 1) == pytest.approx(0.75)
    # Two of four runs drawn: at least one passes unless both are the single failure, which cannot happen.
    assert pass_at_k(runs, 2) == 1.0
    assert pass_hat_k(runs, 2) == pytest.approx(3 / 6)
    assert pass_hat_k(runs, 4) == 0.0
    assert pass_at_k([False, False], 2) == 0.0
    assert pass_at_k(runs, 5) is None


def test_cohen_kappa() -> None:
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([True, False, True, False], [False, True, False, True]) == -1.0
    assert cohen_kappa([True, True], [True, True]) is None
    assert cohen_kappa([True], [True, False]) is None


@pytest.mark.parametrize(
    ("interval", "expected"),
    [
        ((0.5, 0.2, 0.8), "helps"),
        ((-0.5, -0.8, -0.2), "hurts"),
        ((0.1, -0.2, 0.4), "no clear difference"),
        (None, "not measured"),
    ],
)
def test_verdict(interval, expected) -> None:
    assert verdict(interval) == expected


def test_wilson_interval_of_a_single_run() -> None:
    assert wilson_interval(1, 1) is not None


def test_wilson_upper_bound_is_clamped_when_rounding_crosses_one() -> None:
    # At 16/16 the formula gives 1.0000000000000002 in floating point.
    assert wilson_interval(16, 16)[1] == 1.0


def test_pass_at_k_with_one_run_and_more_failures_than_k() -> None:
    assert pass_at_k([True], 1) == 1.0
    assert pass_hat_k([True], 1) == 1.0
    # One failure, two draws: some draw always passes.
    assert pass_at_k([True, False, True], 2) == 1.0
    assert pass_at_k([], 1) is None and pass_hat_k([], 1) is None
    assert pass_at_k([True], 0) is None and pass_hat_k([True], 0) is None


def test_percentile_interval_takes_the_central_share() -> None:
    values = [float(v) for v in range(100)]
    assert percentile_interval(values, 0.90) == (5.0, 95.0)
    assert percentile_interval(values, 0.50) == (25.0, 75.0)
    assert percentile_interval(values, 1.0) == (0.0, 99.0)  # the top index stays inside the list
    # A rank of exactly 3.5 floors to 3 (nearest rank); Python's round() alone would give 4.
    assert percentile_interval([float(v) for v in range(10)], 0.3)[0] == 3.0


def test_paired_bootstrap_observed_difference_is_the_mean_of_case_differences() -> None:
    # Case 1: 100% with, 0% without. Case 2: 50% with, 0% without. Mean of (1.0, 0.5) is 0.75.
    cases = [([True, True], [False, False]), ([True, False], [False, False])]
    observed, low, high = paired_bootstrap_diff_ci(cases, iterations=200)
    assert observed == pytest.approx(0.75)
    assert 0.0 <= low <= observed <= high <= 1.0


def test_paired_bootstrap_of_constant_cases_has_no_spread() -> None:
    # Every case always passes with the skill and always fails without it: every resample is exactly 1.0.
    assert paired_bootstrap_diff_ci([([True], [False])] * 3, iterations=50) == (1.0, 1.0, 1.0)
    assert paired_bootstrap_diff_ci([([False], [True])] * 3, iterations=50) == (-1.0, -1.0, -1.0)


def test_paired_bootstrap_interval_matches_the_binomial_spread() -> None:
    # 100 single-run cases, half with a difference of 1 and half of 0. The resampled mean is close to
    # Binomial(100, 0.5) / 100, whose central 95% is [0.40, 0.60] and central 50% is about [0.47, 0.53].
    cases = [([True], [False])] * 50 + [([True], [True])] * 50
    _, low, high = paired_bootstrap_diff_ci(cases, iterations=4000)
    assert (low, high) == (pytest.approx(0.40, abs=0.011), pytest.approx(0.60, abs=0.011))
    _, low, high = paired_bootstrap_diff_ci(cases, iterations=4000, confidence=0.5)
    assert (low, high) == (pytest.approx(0.47, abs=0.011), pytest.approx(0.53, abs=0.011))


def test_paired_bootstrap_is_reproducible_by_seed_and_defaults_to_seed_zero() -> None:
    cases = [([i % 2 == 0, i % 3 == 0, i % 5 == 0], [i % 7 == 0, i % 4 == 0]) for i in range(40)]
    first = paired_bootstrap_diff_ci(cases, seed=7, iterations=300)
    assert paired_bootstrap_diff_ci(cases, seed=7, iterations=300) == first
    assert paired_bootstrap_diff_ci(cases, seed=8, iterations=300) != first
    # At 10,000 iterations the interval barely depends on the seed, so the defaults that reports
    # record (seed 0, 10,000 iterations) are checked on the signature.
    defaults = {k: p.default for k, p in inspect.signature(paired_bootstrap_diff_ci).parameters.items()}
    assert (defaults["seed"], defaults["iterations"], defaults["confidence"]) == (0, 10_000, 0.95)


def test_bootstrap_replicates_are_rounded_to_twelve_decimal_places() -> None:
    # Three cases of three runs give ninths, which never end: what is reported is the twelve places kept.
    cases = [([True, True, False], [False, False, False])] * 3

    _, replicates = paired_bootstrap(cases, seed=0, iterations=50)

    assert replicates == [round(value, 12) for value in replicates]
    assert any(value != round(value, 11) for value in replicates)


def test_paired_bootstrap_rejects_a_case_missing_an_arm() -> None:
    with pytest.raises(ValueError, match=r"^every case needs at least one result in each arm$"):
        paired_bootstrap_diff_ci([([True], [])])
    with pytest.raises(ValueError, match=r"^every case needs at least one result in each arm$"):
        paired_bootstrap_diff_ci([])


def test_noise_from_adding_thirds_does_not_make_a_verdict() -> None:
    # Six cases with 2 of 3 against 1 of 3: some resamples add up to zero, and the sum has to be exactly zero.
    cases = [([True, True, False], [True, False, False])] * 6

    _, replicates = paired_bootstrap(cases, seed=0, iterations=2000)

    assert all(value == 0 or abs(value) > 1e-9 for value in replicates)
    assert 0.0 in replicates


def test_an_interval_that_ends_at_zero_is_not_a_verdict() -> None:
    # One case with 3 of 3 against 1 of 3 and three with 2 of 3 against 1 of 3: the lower limit is a sum of thirds
    # that is zero, and binary floating point made it 1.4e-17, which read as `helps`.
    cases = [([True, True, True], [True, False, False])] + [([True, True, False], [True, False, False])] * 3

    interval = paired_bootstrap_diff_ci(cases, seed=0)

    assert (interval[1], verdict(interval)) == (0.0, "no clear difference")


def test_cases_that_cancel_out_show_no_difference_and_ask_for_no_cases() -> None:
    # 3 of 3 against 2 of 3, and 1 of 3 against 2 of 3: the mean is zero, and floating point made it 2.8e-17.
    cases = [([True, True, True], [True, True, False]), ([True, False, False], [True, True, False])]

    observed, _ = paired_bootstrap(cases, seed=0, iterations=10)

    assert observed == 0.0
    assert cases_needed(cases) is None


# --- few runs per case: an exact test in place of the interval


@pytest.mark.parametrize(
    ("units", "expected"),
    [
        ([1] * 10, 2 / 1024),
        ([1, 1, 1], 0.25),
        ([-2] * 6, 2 / 64),
        ([1, -1], 1.0),
        ([0, 0, 0], 1.0),
        # A case with no difference cannot be flipped into one, so it does not make the result rarer.
        ([1] * 6 + [0], 2 / 64),
        # 3 and 1 against: every flip gives a sum as far from zero as 2.
        ([3, -1], 1.0),
        ([3, 1, 1], 0.25),
        # Thirty cases are counted, not sampled.
        ([1] * 30, 2 / 2**30),
        ([1, -1] * 15, 1.0),
    ],
)
def test_the_sign_flip_p_value_counts_the_flips_as_far_from_zero_as_the_data(units: list[int], expected: float) -> None:
    assert sign_flip_p_value(units) == expected


def test_the_sign_flip_p_value_is_what_listing_every_flip_gives() -> None:
    rng = random.Random(0)
    for _ in range(300):
        units = [rng.randint(-3, 3) for _ in range(rng.randint(1, 10))]
        observed = abs(sum(units))
        as_far = sum(
            abs(sum(unit if signs >> index & 1 else -unit for index, unit in enumerate(units))) >= observed
            for signs in range(2 ** len(units))
        )
        assert sign_flip_p_value(units) == as_far / 2 ** len(units), units


def test_the_differences_of_the_cases_become_whole_numbers_over_a_shared_denominator() -> None:
    cases = [([True, True, False], [False]), ([True], [True, False]), ([False, False], [True, True])]

    # Sixths: 2/3 - 0, 1 - 1/2, 0 - 1.
    assert case_units(cases) == [4, 3, -6]


@pytest.mark.parametrize(("family", "cases"), [(1, 6), (2, 7), (3, 7), (4, 8), (10, 9)])
def test_the_fewest_cases_for_a_verdict_grow_with_the_comparisons_read_together(family: int, cases: int) -> None:
    assert min_exact_cases(family) == cases
    assert family * 2 / 2**cases <= 0.05 < family * 2 / 2 ** (cases - 1)


def test_a_comparison_read_alone_needs_six_cases() -> None:
    assert min_exact_cases() == 6


def test_the_sign_flip_p_value_needs_a_case() -> None:
    with pytest.raises(ValueError, match="at least one case"):
        sign_flip_p_value([])


def judged(cases: list[tuple[list[bool], list[bool]]]) -> tuple[str, float]:
    observed, replicates = paired_bootstrap(cases, seed=0, iterations=2000)
    return paired_judgement(cases, observed, replicates)


@pytest.mark.parametrize("runs", [1, 2])
def test_with_one_or_two_runs_per_case_the_verdict_is_from_the_exact_test(runs: int) -> None:
    # Every case passes with the file and fails without it: the interval is [1, 1] with any number of cases.
    def perfect(cases: int) -> list[tuple[list[bool], list[bool]]]:
        return [([True] * runs, [False] * runs)] * cases

    assert judged(perfect(5)) == ("no clear difference", 2 / 32)
    assert judged(perfect(6)) == ("helps", 2 / 64)
    assert judged([(without, with_it) for with_it, without in perfect(6)]) == ("hurts", 2 / 64)


def test_a_p_value_exactly_at_the_level_is_a_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    # No share of flips is exactly 0.05, so the level is moved onto one: 2 flips in 64.
    monkeypatch.setattr("agent_config_evals.stats.ALPHA", 2 / 64)

    assert judged([([True], [False])] * 6) == ("helps", 2 / 64)


def test_with_three_runs_per_case_the_verdict_is_from_the_interval() -> None:
    cases = [([True] * 3, [False] * 3)] * 3

    assert judged(cases) == ("helps", 1 / 2000)


def test_one_case_with_fewer_than_three_runs_is_enough_for_the_exact_test() -> None:
    cases = [([True] * 3, [False] * 3)] * 2 + [([True, True], [False] * 3)]

    assert judged(cases) == ("no clear difference", 0.25)


def test_one_run_per_case_with_no_effect_rarely_gets_a_verdict() -> None:
    # The interval alone gave a verdict to 11.6% of 1,000 such experiments with 6 cases (#90).
    rng = random.Random(0)
    verdicts = 0
    for experiment in range(300):
        cases = []
        for _ in range(6):
            base = rng.uniform(0.2, 0.7)
            cases.append(([rng.random() < base], [rng.random() < base]))
        observed, replicates = paired_bootstrap(cases, seed=experiment, iterations=400)
        verdicts += paired_judgement(cases, observed, replicates)[0] != "no clear difference"

    assert verdicts / 300 <= 0.05


# --- several comparisons at once ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("replicates", "expected"),
    [
        ([1.0, 1.0, 1.0, 1.0], 0.25),  # never on the other side: no smaller than one replicate in four
        ([-1.0, 1.0, 1.0, 1.0], 0.5),
        ([-1.0, -1.0, -1.0, 1.0], 0.5),
        ([-1.0, -1.0, 1.0, 1.0], 1.0),
        ([0.0, 0.0], 1.0),
        ([-0.5] + [0.5] * 99, 0.02),
    ],
)
def test_the_p_value_doubles_the_share_of_replicates_on_the_other_side_of_zero(
    replicates: list[float], expected: float
) -> None:
    assert two_sided_p_value(replicates) == pytest.approx(expected)


def test_a_p_value_needs_replicates() -> None:
    with pytest.raises(ValueError, match=r"^a p-value needs at least one replicate$"):
        two_sided_p_value([])


def test_an_interval_that_excludes_zero_has_a_p_value_of_5_percent_or_less() -> None:
    rng = random.Random(3)
    told_apart = 0
    for seed in range(60):
        gain = rng.choice((0.0, 0.5, -0.5))
        cases = [
            ([rng.random() < 0.5 + gain / 2 for _ in range(3)], [rng.random() < 0.5 - gain / 2 for _ in range(3)])
            for _ in range(6)
        ]
        _, low, high = paired_bootstrap_diff_ci(cases, seed=seed, iterations=400)
        observed, replicates = paired_bootstrap(cases, seed=seed, iterations=400)
        assert observed == pytest.approx(paired_bootstrap_diff_ci(cases, seed=seed, iterations=1)[0])
        assert replicates == sorted(replicates) and len(replicates) == 400
        if low > 0 or high < 0:
            told_apart += 1
            assert two_sided_p_value(replicates) <= 0.05, (seed, low, high)
    assert told_apart >= 10


@pytest.mark.parametrize(
    ("p_values", "adjusted"),
    [
        ([], []),
        ([0.02], [0.02]),
        ([0.01, 0.04, 0.03], [0.03, 0.06, 0.06]),
        ([0.04, 0.01], [0.04, 0.02]),
        ([0.5, 0.9], [1.0, 1.0]),
        ([0.6, 0.9], [1.0, 1.0]),
        ([0.03, 0.03, 0.03], [0.09, 0.09, 0.09]),
    ],
)
def test_holm_multiplies_the_smallest_by_the_count_and_never_lets_a_larger_one_fall_below(
    p_values: list[float], adjusted: list[float]
) -> None:
    assert holm(p_values) == pytest.approx(adjusted)


# --- how much a suite can show -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cases", "runs", "baseline", "expected"),
    [
        (10, 3, 0.4, 0.413),
        (3, 3, 0.4, 0.596),
        (20, 3, 0.4, 0.311),
        (30, 1, 0.4, 0.413),
        (10, 3, 0.0, 0.303),  # d = k^2 (1 - d) / 30 with k = 3.613
        (1, 1, 0.5, None),
        (2, 1, 0.9, None),
    ],
)
def test_the_detectable_difference(cases: int, runs: int, baseline: float, expected: float | None) -> None:
    assert detectable_difference(cases, runs, baseline) == (expected and pytest.approx(expected, abs=0.001))


def test_the_detectable_difference_assumes_a_baseline_of_a_half() -> None:
    assert detectable_difference(10, 3) == detectable_difference(10, 3, 0.5)


def test_more_power_asks_for_a_larger_difference_and_the_default_is_80_percent() -> None:
    assert detectable_difference(10, 3, 0.4, power=0.8) == detectable_difference(10, 3, 0.4)
    assert detectable_difference(10, 3, 0.4, power=0.95) == pytest.approx(0.476, abs=0.001)


@pytest.mark.parametrize(
    ("cases", "runs", "baseline", "power"),
    [(0, 3, 0.5, 0.8), (3, 0, 0.5, 0.8), (3, 3, 1.0, 0.8), (3, 3, -0.1, 0.8), (3, 3, 0.5, 1.0), (3, 3, 0.5, 0.0)],
)
def test_the_detectable_difference_refuses_what_it_cannot_compute(
    cases: int, runs: int, baseline: float, power: float
) -> None:
    with pytest.raises(ValueError, match=r"^needs at least one case and one run, a baseline in \[0, 1\) and a power"):
        detectable_difference(cases, runs, baseline, power)


def _experiments(
    cases: int, runs: int, baseline: float, gain: float, count: int, seed: int
) -> list[tuple[float, float]]:
    """The interval of `count` simulated experiments whose true difference is `gain`."""
    rng = random.Random(seed)
    intervals = []
    for experiment in range(count):
        data = [
            ([rng.random() < baseline + gain for _ in range(runs)], [rng.random() < baseline for _ in range(runs)])
            for _ in range(cases)
        ]
        _, low, high = paired_bootstrap_diff_ci(data, seed=experiment, iterations=400)
        intervals.append((low, high))
    return intervals


def test_the_verdict_shows_the_detectable_difference_about_as_often_as_promised() -> None:
    gain = detectable_difference(6, 3, 0.4)
    assert gain is not None

    intervals = _experiments(6, 3, 0.4, gain, count=150, seed=1)

    shown = sum(low > 0 for low, _ in intervals) / len(intervals)
    assert 0.7 <= shown <= 0.95, shown


def test_the_interval_holds_the_truth_at_least_as_often_as_it_says() -> None:
    nothing = _experiments(8, 3, 0.5, 0.0, count=150, seed=2)
    something = _experiments(8, 3, 0.3, 0.3, count=150, seed=3)

    false_verdicts = sum(low > 0 or high < 0 for low, high in nothing) / len(nothing)
    covered = sum(low <= 0.3 <= high for low, high in something) / len(something)
    assert false_verdicts <= 0.05, false_verdicts
    assert covered >= 0.95, covered


def test_the_cases_needed_come_from_the_spread_between_cases_and_inside_them() -> None:
    settled, coin = ([True, True], [False, False]), ([True, False], [True, False])

    # Differences 1 and 0: mean 0.5, spread between 0.25, noise inside 0.25 over 2 cases.
    # (1.96 * sqrt(0.375) + 0.8416 * 0.5) / 0.5 = 3.242, squared 10.51.
    assert cases_needed([settled, coin]) == 11
    assert cases_needed([(settled[1], settled[0]), coin]) == 11
    assert cases_needed([settled, coin], power=0.5) == 6


def test_the_noise_inside_every_case_counts() -> None:
    # Both differences are 0.5, so nothing between the cases; each has 0.125 of noise inside.
    # (1.96 * sqrt(0.125) / 0.5) squared is 1.92. Counting only the last case would give 0.96.
    assert cases_needed([([True, False], [False, False]), ([True, True], [True, False])]) == 2


def test_no_number_of_cases_settles_a_difference_of_zero_and_none_is_needed_without_noise() -> None:
    assert cases_needed([([True, True], [True, True])]) is None
    assert cases_needed([([True], [False]), ([False], [True])]) is None
    assert cases_needed([([True, True], [False, False])]) == 0


def test_the_cases_needed_refuse_a_case_missing_an_arm() -> None:
    with pytest.raises(ValueError, match=r"^every case needs at least one result in each arm$"):
        cases_needed([([True], [])])
    with pytest.raises(ValueError, match=r"^every case needs at least one result in each arm$"):
        cases_needed([])
