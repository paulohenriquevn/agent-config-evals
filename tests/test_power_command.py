"""`power`: what the cases of a suite could show, before any run is paid for."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from agent_config_evals.cli import main, percent_up, power_lines
from agent_config_evals.spec import Check, OutcomeCase
from agent_config_evals.stats import (
    cases_for,
    detectable_difference,
    exact_cases_for,
    exact_detectable_difference,
    exact_test_power,
)

ASSUMED = (
    "assumed: without the file the agent passes {baseline} of the runs, and a gain counts as shown "
    "when 80% of the experiments would end in a verdict"
)


def cases(**counts: int) -> list[OutcomeCase]:
    return [
        OutcomeCase(f"{artifact}-{index}", "p", [Check("contains", "x")], artifact=f"{artifact}.md")
        for artifact, count in counts.items()
        for index in range(count)
    ]


def test_each_artifact_gets_the_gain_its_cases_can_show() -> None:
    assert power_lines(cases(a=10, b=1, c=3), runs=3, baseline=0.4) == [
        "  a.md  10 case(s) x 3 run(s): shows a gain of 42% or more",
        "  b.md  1 case(s) x 3 run(s): too few to show any gain",
        "  c.md  3 case(s) x 3 run(s): shows a gain of 60% or more",
        ASSUMED.format(baseline="40%"),
    ]


FEW_RUNS = (
    "with fewer than 3 runs per case the verdict is from an exact test, which needs 6 cases that differ "
    "between the arms, or more; the gains above are for that test"
)


@pytest.mark.parametrize("runs", [1, 2])
def test_with_one_or_two_runs_fewer_than_six_cases_show_nothing(runs: int) -> None:
    lines = power_lines(cases(a=5), runs=runs, baseline=0.0, gain=1.0)

    assert lines == [
        f"  a.md  5 case(s) x {runs} run(s): too few to show any gain",
        "    a gain of 100% needs about 6 cases",
        FEW_RUNS,
        ASSUMED.format(baseline="0%"),
    ]


def test_with_one_run_the_gain_shown_is_the_one_of_the_exact_test() -> None:
    lines = power_lines(cases(a=6), runs=1, baseline=0.0, gain=0.1)

    # The interval would have promised 69% with 6 cases, where the exact test finds it in 1 experiment of 10.
    assert lines == [
        "  a.md  6 case(s) x 1 run(s): shows a gain of 97% or more",
        "    a gain of 10% needs about 78 cases",
        FEW_RUNS,
        ASSUMED.format(baseline="0%"),
    ]


def test_with_one_run_several_artifacts_need_the_cases_their_adjustment_asks_for() -> None:
    lines = power_lines(cases(a=6, b=6, c=7), runs=1, baseline=0.0, gain=1.0)

    # `obey` gives no verdict to three files of 6 perfect cases: 3 * 2/64 is over 5%.
    assert lines == [
        "  a.md  6 case(s) x 1 run(s): too few to show any gain",
        "    a gain of 100% needs about 7 cases",
        "  b.md  6 case(s) x 1 run(s): too few to show any gain",
        "    a gain of 100% needs about 7 cases",
        "  c.md  7 case(s) x 1 run(s): shows a gain of 89% or more",
        (
            "with fewer than 3 runs per case the verdict is from an exact test, which needs 7 cases that differ "
            "between the arms, or more, with the 3 artifacts of this suite judged together; "
            "the gains above are for that test, each artifact on its own"
        ),
        ASSUMED.format(baseline="0%"),
    ]


def test_two_artifacts_are_already_judged_together() -> None:
    lines = power_lines(cases(a=7, b=7), runs=1, baseline=0.0)

    assert lines[2] == (
        "with fewer than 3 runs per case the verdict is from an exact test, which needs 7 cases that differ "
        "between the arms, or more, with the 2 artifacts of this suite judged together; "
        "the gains above are for that test, each artifact on its own"
    )


@pytest.mark.parametrize(
    ("count", "runs", "gain", "shown", "needed"), [(25, 1, 0.3, "31%", 26), (75, 3, 0.05, "6%", 83)]
)
def test_a_gain_a_hair_over_the_one_asked_for_is_not_printed_as_that_one(
    count: int, runs: int, gain: float, shown: str, needed: int
) -> None:
    lines = power_lines(cases(a=count), runs=runs, baseline=0.0, gain=gain)

    # 30.08% and 5.5% used to print as "30%" and "5%", over a line asking for more cases to show that same gain.
    assert lines[:2] == [
        f"  a.md  {count} case(s) x {runs} run(s): shows a gain of {shown} or more",
        f"    a gain of {gain:.0%} needs about {needed} cases",
    ]


def test_the_power_of_the_exact_test_is_what_simulated_suites_show() -> None:
    # 20 cases of 2 runs, from 45% to 75%: a separate simulation with baselines of 20% to 70% gave 73% (#90).
    assert exact_test_power(20, 2, 0.45, 0.3) == pytest.approx(0.67, abs=0.05)
    assert exact_test_power(20, 2, 0.45, 0.0) <= 0.05
    assert exact_test_power(5, 2, 0.0, 1.0) == 0.0
    assert exact_test_power(6, 1, 0.0, 1.0) == 1.0


def test_a_file_that_makes_the_agent_worse_is_never_counted_as_helping() -> None:
    # Ten cases that all pass without the file and fail with it: far from zero, on the wrong side.
    assert exact_test_power(10, 1, 1.0, -1.0) == 0.0


def test_six_cases_from_a_baseline_of_half_cannot_show_any_gain_with_one_run() -> None:
    # Six cases pass the floor, and with half the runs passing without the file they rarely all differ.
    assert exact_detectable_difference(6, 1, 0.5) is None
    assert power_lines(cases(a=6), runs=1, baseline=0.5)[0] == "  a.md  6 case(s) x 1 run(s): too few to show any gain"


def test_power_never_asks_for_cases_the_artifact_has() -> None:
    # The gain shown and the cases needed are estimated apart, and at 45 cases they disagreed by one.
    lines = power_lines(cases(a=45), runs=1, baseline=0.2, gain=0.3)

    assert lines[0] == "  a.md  45 case(s) x 1 run(s): shows a gain of 30% or more"
    assert not any("a gain of 30% needs" in line for line in lines)


def test_cases_that_are_just_enough_for_the_gain_asked_for_are_not_asked_for_again() -> None:
    # The gain shown stops a hair over 15%, and the cases a gain of 15% needs are the 51 the artifact has.
    assert exact_detectable_difference(51, 1, 0.0) == pytest.approx(0.1504, abs=1e-4)
    assert exact_cases_for(0.15, 1, 0.0) == 51

    lines = power_lines(cases(a=51), runs=1, baseline=0.0, gain=0.15)

    assert lines[0] == "  a.md  51 case(s) x 1 run(s): shows a gain of 15% or more"
    assert not any(line.startswith("    a gain of") for line in lines)


def test_a_gain_the_cases_show_exactly_asks_for_no_more_cases() -> None:
    # The cases needed are estimated apart and would say 45 for the gain that 43 cases show.
    shown = exact_detectable_difference(43, 1, 0.1)
    assert shown is not None
    needed = exact_cases_for(shown, 1, 0.1)
    assert needed is not None and needed > 43

    lines = power_lines(cases(a=43), runs=1, baseline=0.1, gain=shown)

    assert lines[0] == "  a.md  43 case(s) x 1 run(s): shows a gain of 27% or more"
    assert not any(line.startswith("    a gain of") for line in lines)


@pytest.mark.parametrize("gain", ["0.1", repr(1 - 0.9 + 1e-9)])
def test_a_gain_that_fills_the_room_over_the_baseline_is_accepted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], gain: str
) -> None:
    suite = suite_at(tmp_path / "suite", a="dev")

    # 1 - 0.9 is a hair under 0.1 in binary, so the room has a tolerance, and its end is still accepted.
    code = main(["power", str(suite), "--baseline", "0.9", "--gain", gain])

    assert (code, capsys.readouterr().err) == (0, "")


def test_the_gain_the_exact_test_shows_reaches_the_power_asked_for() -> None:
    smallest = exact_detectable_difference(20, 1, 0.0)

    assert smallest is not None
    assert exact_test_power(20, 1, 0.0, smallest) >= 0.8 > exact_test_power(20, 1, 0.0, smallest - 0.03)
    assert exact_detectable_difference(20, 1, 0.0, power=0.5) < smallest
    assert exact_detectable_difference(5, 1, 0.0) is None


def test_the_cases_the_exact_test_needs_are_the_fewest_that_reach_the_power() -> None:
    needed = exact_cases_for(0.3, 2, 0.5)

    assert needed is not None
    assert exact_test_power(needed, 2, 0.5, 0.3) >= 0.8 > exact_test_power(needed - 1, 2, 0.5, 0.3)
    assert exact_cases_for(1.0, 1, 0.0) == 6
    assert exact_cases_for(0.05, 1, 0.5) is None
    assert power_lines(cases(a=6), runs=1, baseline=0.5, gain=0.05)[1] == "    a gain of 5% needs more than 200 cases"


@pytest.mark.parametrize(
    "call",
    [
        lambda: exact_detectable_difference(0, 1),
        lambda: exact_detectable_difference(6, 0),
        lambda: exact_detectable_difference(6, 1, 1.0),
        lambda: exact_cases_for(0.0, 1),
        lambda: exact_cases_for(0.6, 1, 0.5),
        lambda: exact_cases_for(0.3, 0),
    ],
)
def test_the_exact_estimates_refuse_what_cannot_be_computed(call: Callable[[], object]) -> None:
    with pytest.raises(ValueError, match="needs at least one"):
        call()


def test_with_three_runs_five_cases_are_judged_as_before() -> None:
    lines = power_lines(cases(a=5), runs=3, baseline=0.0)

    assert lines == [
        f"  a.md  5 case(s) x 3 run(s): shows a gain of {detectable_difference(5, 3, 0.0):.0%} or more",
        ASSUMED.format(baseline="0%"),
    ]


def test_a_gain_asked_for_is_answered_only_where_the_cases_fall_short() -> None:
    lines = power_lines(cases(a=40, b=1, c=3), runs=3, baseline=0.5, gain=0.3)

    assert lines == [
        "  a.md  40 case(s) x 3 run(s): shows a gain of 23% or more",
        "  b.md  1 case(s) x 3 run(s): too few to show any gain",
        "    a gain of 30% needs about 20 cases",
        "  c.md  3 case(s) x 3 run(s): too few to show any gain",
        "    a gain of 30% needs about 20 cases",
        ASSUMED.format(baseline="50%"),
    ]


@pytest.mark.parametrize(("gain", "runs", "baseline"), [(0.3, 3, 0.5), (0.1, 3, 0.5), (0.5, 1, 0.0), (0.2, 5, 0.7)])
def test_the_cases_for_a_gain_are_the_fewest_that_can_show_it(gain: float, runs: int, baseline: float) -> None:
    needed = cases_for(gain, runs, baseline)

    enough = detectable_difference(needed, runs, baseline)
    one_less = detectable_difference(needed - 1, runs, baseline) if needed > 1 else None
    assert enough is not None and enough <= gain
    assert one_less is None or one_less > gain


def test_the_cases_for_a_gain_assume_a_baseline_of_a_half() -> None:
    assert cases_for(0.3, 3) == cases_for(0.3, 3, 0.5) == 20


def test_the_cases_for_a_gain_are_one_at_least_and_fewer_with_less_power() -> None:
    assert cases_for(1.0, 50, 0.0) == 1
    assert (cases_for(0.3, 3, 0.5), cases_for(0.3, 3, 0.5, power=0.5)) == (20, 12)


@pytest.mark.parametrize(
    ("gain", "runs", "baseline", "power"),
    [
        (0.0, 3, 0.5, 0.8),
        (0.6, 3, 0.5, 0.8),
        (0.2, 0, 0.5, 0.8),
        (0.2, 3, 1.0, 0.8),
        (0.2, 3, -0.1, 0.8),
        (0.2, 3, 0.5, 1.0),
        (0.2, 3, 0.5, 0.0),
    ],
)
def test_the_cases_for_a_gain_refuse_what_cannot_be_computed(
    gain: float, runs: int, baseline: float, power: float
) -> None:
    with pytest.raises(ValueError, match=r"^needs at least one run, a baseline in \[0, 1\), a gain it leaves room"):
        cases_for(gain, runs, baseline, power)


CASE = """\
prompt: Create the branch for {name}.
artifact: {artifact}
split: {split}
checks:
  - command: git switch
"""


def suite_at(root: Path, **splits: str) -> Path:
    for name, split in splits.items():
        (root / "cases" / name).mkdir(parents=True)
        (root / "cases" / name / "outcome.yaml").write_text(CASE.format(artifact="CLAUDE.md", split=split, name=name))
    return root


def test_power_reads_the_suite_and_runs_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    suite = suite_at(tmp_path / "suite", a="dev", b="dev", c="test")

    code = main(["power", str(suite), "-n", "4", "--baseline", "0.2", "--gain", "0.25", "--split", "dev"])

    out, err = capsys.readouterr()
    assert (code, err) == (0, "")
    assert out.splitlines() == [
        "  CLAUDE.md  2 case(s) x 4 run(s): shows a gain of 67% or more",
        f"    a gain of 25% needs about {cases_for(0.25, 4, 0.2)} cases",
        ASSUMED.format(baseline="20%"),
    ]


def test_power_defaults_to_three_runs_and_a_baseline_of_half(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = suite_at(tmp_path / "suite", a="dev", b="dev", c="dev")

    assert main(["power", str(suite)]) == 0

    assert capsys.readouterr().out.splitlines() == power_lines(cases(CLAUDE=3), runs=3, baseline=0.5)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["-n", "0"], "error: -n must be at least 1\n"),
        (["--baseline", "1"], "error: --baseline must be from 0 to under 1\n"),
        (["--baseline", "-0.1"], "error: --baseline must be from 0 to under 1\n"),
        (["--gain", "0"], "error: --gain must be above 0 and leave room over the baseline of 0.5\n"),
        (["--gain", "0.6"], "error: --gain must be above 0 and leave room over the baseline of 0.5\n"),
        (["--split", "test"], "error: no cases in split 'test'\n"),
    ],
)
def test_power_refuses_a_request_it_cannot_answer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str], message: str
) -> None:
    suite = suite_at(tmp_path / "suite", a="dev")

    assert main(["power", str(suite), *extra]) == 2

    assert capsys.readouterr().err == message


def test_power_accepts_the_limits_of_its_options(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    suite = suite_at(tmp_path / "suite", a="dev")

    assert main(["power", str(suite), "-n", "1", "--baseline", "0", "--gain", "1"]) == 0
    assert main(["power", str(suite), "--gain", "0.5"]) == 0


def test_power_names_the_problems_of_a_suite_it_cannot_read(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["power", str(tmp_path / "missing")]) == 1

    out, err = capsys.readouterr()
    assert "problem(s)" in err and out


@pytest.mark.parametrize(("share", "percent"), [(0.3008, 31), (0.07, 7), (0.3, 30), (1.0, 100), (0.0549, 6)])
def test_a_share_is_rounded_up_to_whole_percent(share: float, percent: int) -> None:
    assert percent_up(share) == percent
