from __future__ import annotations

import pytest

from skill_evals.stats import cohen_kappa, pass_at_k, pass_hat_k, verdict, wilson_interval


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
