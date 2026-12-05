from __future__ import annotations

import inspect

import pytest

from agent_config_evals.stats import (
    cohen_kappa,
    paired_bootstrap_diff_ci,
    pass_at_k,
    pass_hat_k,
    percentile_interval,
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


def test_paired_bootstrap_rejects_a_case_missing_an_arm() -> None:
    with pytest.raises(ValueError, match=r"^every case needs at least one result in each arm$"):
        paired_bootstrap_diff_ci([([True], [])])
    with pytest.raises(ValueError, match=r"^every case needs at least one result in each arm$"):
        paired_bootstrap_diff_ci([])
