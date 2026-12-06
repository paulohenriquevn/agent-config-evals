"""`power`: what the cases of a suite could show, before any run is paid for."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_config_evals.cli import main, power_lines
from agent_config_evals.spec import Check, OutcomeCase
from agent_config_evals.stats import cases_for, detectable_difference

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
        "  a.md  10 case(s) x 3 run(s): shows a gain of 41% or more",
        "  b.md  1 case(s) x 3 run(s): too few to show any gain",
        "  c.md  3 case(s) x 3 run(s): shows a gain of 60% or more",
        ASSUMED.format(baseline="40%"),
    ]


FEW_RUNS = (
    "with fewer than 3 runs per case the verdict is from an exact test, which needs 6 cases or more; "
    "the gains above were worked out for the interval and are a rough guide"
)


@pytest.mark.parametrize("runs", [1, 2])
def test_with_one_or_two_runs_fewer_than_six_cases_show_nothing(runs: int) -> None:
    lines = power_lines(cases(a=5, b=6), runs=runs, baseline=0.0, gain=0.9)

    assert lines[0] == f"  a.md  5 case(s) x {runs} run(s): too few to show any gain"
    assert lines[1] == "    a gain of 90% needs about 6 cases"
    assert lines[2].startswith(f"  b.md  6 case(s) x {runs} run(s): shows a gain of ")
    assert lines[3:] == [FEW_RUNS, ASSUMED.format(baseline="0%")]


def test_with_three_runs_five_cases_are_judged_as_before() -> None:
    lines = power_lines(cases(a=5), runs=3, baseline=0.0)

    assert lines == [
        f"  a.md  5 case(s) x 3 run(s): shows a gain of {detectable_difference(5, 3, 0.0):.0%} or more",
        ASSUMED.format(baseline="0%"),
    ]


def test_a_gain_asked_for_is_answered_only_where_the_cases_fall_short() -> None:
    lines = power_lines(cases(a=40, b=1, c=3), runs=3, baseline=0.5, gain=0.3)

    assert lines == [
        "  a.md  40 case(s) x 3 run(s): shows a gain of 22% or more",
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
