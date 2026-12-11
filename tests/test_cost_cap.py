"""`--max-cost-usd`: a run stops starting agent runs at the cap and reports the cases that had every run."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from agent_config_evals.agent_config import AgentConfig
from agent_config_evals.cli import cut_line, main
from agent_config_evals.evals import (
    CostCapError,
    Cut,
    run_compare,
    run_obey,
    run_route,
    run_triggers,
    run_units,
)
from agent_config_evals.spec import Check, OutcomeCase, RouteCase, Skill, TriggerCase
from agent_config_evals.stream import RunRecord

from .conftest import FakeRunner
from .test_cli_end_to_end import FAKE, report
from .test_cli_end_to_end import work as skill_work
from .test_obey import BRANCH_CASE, RULE, bash, branch_case, obey, stored, work, write
from .test_route import route
from .test_route import work as route_work

__all__ = ["route_work", "skill_work", "work"]  # fixtures of the two commands, used here by name


def costing(cost: float) -> Any:
    return lambda: cost


def units(*costs: list[float]) -> list[tuple[str, list[Any]]]:
    return [(f"unit-{index}", [costing(cost) for cost in unit]) for index, unit in enumerate(costs)]


def test_without_a_cap_every_unit_runs() -> None:
    assert run_units(units([1.0, 2.0], [3.0]), 1, None, float) == ([[1.0, 2.0], [3.0]], None)


def test_a_cap_that_is_never_reached_changes_nothing() -> None:
    assert run_units(units([1.0, 2.0], [3.0]), 1, 6.01, float) == ([[1.0, 2.0], [3.0]], None)


def test_a_unit_the_cap_stops_halfway_is_left_out_whole() -> None:
    # 1 + 2 is under the cap of 4, so the first run of the second unit starts. After it, 6 is over.
    done, cut = run_units(units([1.0, 2.0], [3.0, 4.0], [5.0]), 1, 4.0, float)

    assert done == [[1.0, 2.0], None, None]
    assert cut == Cut(4.0, ["unit-1", "unit-2"], discarded_runs=1, discarded_cost_usd=3.0)
    assert cut.to_dict() == {
        "max_cost_usd": 4.0,
        "not_run": ["unit-1", "unit-2"],
        "discarded_runs": 1,
        "discarded_cost_usd": 3.0,
    }


def test_a_cap_reached_exactly_stops_the_next_run() -> None:
    done, cut = run_units(units([1.0, 2.0], [3.0]), 1, 3.0, float)

    assert (done, cut) == ([[1.0, 2.0], None], Cut(3.0, ["unit-1"]))


def test_a_cap_that_leaves_no_unit_whole_is_an_error() -> None:
    with pytest.raises(CostCapError) as stopped:
        run_units(units([1.0, 2.0], [3.0]), 1, 0.5, float)

    assert str(stopped.value) == "the cost cap of $0.5 was reached before any case or prompt had all its runs"


def test_runs_that_cost_nothing_never_reach_a_cap() -> None:
    assert run_units(units([0.0, 0.0], [0.0]), 1, 0.01, float) == ([[0.0, 0.0], [0.0]], None)


# --- the four commands ------------------------------------------------------------------------------


def paid(text: str = "GOOD") -> RunRecord:
    return RunRecord(final_text=text, cost_usd=0.01)


def outcome(name: str) -> OutcomeCase:
    return OutcomeCase(name, f"prompt of {name}", [Check("contains", "GOOD")])


def test_compare_reports_the_cases_that_had_every_run(skill: Skill) -> None:
    runner = FakeRunner(lambda prompt, installed: paid("GOOD" if installed else "bad"))
    cases = [outcome("one"), outcome("two"), outcome("three")]

    # A case is 2 runs in each arm, $0.04. The cap lets the first run of `two` start.
    report = run_compare(skill, cases, runner, None, n=2, max_cost_usd=0.045)

    data = report.to_dict()
    assert [r.case for r in report.with_skill.results] == ["one", "one"]
    assert report.without_skill is not None
    assert [r.case for r in report.without_skill.results] == ["one", "one"]
    assert list(data["cases"]) == ["one"]
    assert data["stopped_at_cost_cap"] == {
        "max_cost_usd": 0.045,
        "not_run": ["two", "three"],
        "discarded_runs": 1,
        "discarded_cost_usd": 0.01,
    }
    # What the run cost includes the run that is not in the results.
    assert data["cost_usd"] == pytest.approx(0.05)
    assert len(runner.calls) == 5


def test_compare_without_a_cap_says_it_was_not_stopped(skill: Skill) -> None:
    report = run_compare(skill, [outcome("one")], FakeRunner(lambda prompt, installed: paid()), None, n=1)

    assert (report.cut, report.to_dict()["stopped_at_cost_cap"]) == (None, None)


class PaidConfigRunner:
    """Obeys only with the artifact, at one cent a run."""

    def __init__(self) -> None:
        self.calls = 0

    def run_config(self, prompt: str, config: AgentConfig, without: str | None = None, *args: Any) -> RunRecord:
        self.calls += 1
        record = bash("git switch -c feature-login" if without is None else "git checkout -b feature-login")
        record.cost_usd = 0.01
        return record


def test_obey_leaves_out_an_artifact_the_cap_gave_no_whole_case(tmp_path: Path) -> None:
    from agent_config_evals.agent_config import load_agent_config

    rules = [f".claude/rules/{name}.md" for name in ("a", "b", "c")]
    config = load_agent_config(write(tmp_path / "cfg", {"CLAUDE.md": RULE, **dict.fromkeys(rules, "Use tabs.\n")}))
    cases = [branch_case(f"{rule}-{index}", rule) for rule in rules for index in range(2)]
    runner = PaidConfigRunner()

    # A case is 3 runs in each arm, $0.06. Three cases finish, and the fourth has one run when the cap is met.
    report = run_obey(config, cases, runner, None, n=3, max_cost_usd=0.185)

    data = report.to_dict()
    assert [(a["artifact"], a["cases"]) for a in data["artifacts"]] == [
        (rules[0], [f"{rules[0]}-0", f"{rules[0]}-1"]),
        (rules[1], [f"{rules[1]}-0"]),
    ]
    assert data["stopped_at_cost_cap"] == {
        "max_cost_usd": 0.185,
        "not_run": [f"{rules[1]}-1", f"{rules[2]}-0", f"{rules[2]}-1"],
        "discarded_runs": 1,
        "discarded_cost_usd": pytest.approx(0.01),
    }
    assert (runner.calls, data["cost_usd"]) == (19, pytest.approx(0.19))
    # The adjustment is over the two artifacts that have a result.
    assert [a.family for a in report.artifacts] == [2, 2]


def test_triggers_and_route_report_the_prompts_that_had_every_run(skill: Skill, tmp_path: Path) -> None:
    from agent_config_evals.agent_config import load_agent_config

    prompts = ["first", "second", "third"]
    fired = RunRecord(skills_invoked=["demo"], skill_fired=True, cost_usd=0.01)

    triggered = run_triggers(
        skill, [TriggerCase(prompt, True) for prompt in prompts], lambda prompt, installed: fired, 2, max_cost_usd=0.025
    )

    assert [r.prompt for r in triggered.results] == ["first"]
    assert len(triggered.records) == 2
    assert triggered.to_dict()["stopped_at_cost_cap"] == {
        "max_cost_usd": 0.025,
        "not_run": ["second", "third"],
        "discarded_runs": 1,
        "discarded_cost_usd": 0.01,
    }
    assert triggered.cost_usd == pytest.approx(0.03)

    class Router:
        def run_config(self, *args: Any) -> RunRecord:
            return RunRecord(cost_usd=0.01)

    config = load_agent_config(write(tmp_path / "cfg", {"CLAUDE.md": RULE}))
    routed = run_route(
        config, [RouteCase(prompt, "loads", "CLAUDE.md", True) for prompt in prompts], Router(), 2, max_cost_usd=0.035
    )

    assert [r.case.prompt for r in routed.results] == ["first", "second"]
    assert len(routed.records) == 4
    assert routed.to_dict()["stopped_at_cost_cap"] == {
        "max_cost_usd": 0.035,
        "not_run": ["third"],
        "discarded_runs": 0,
        "discarded_cost_usd": 0.0,
    }
    assert routed.cost_usd == pytest.approx(0.04)


@pytest.fixture
def first_unit_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cap leaves out the first case or prompt and the later ones finish.

    With several workers the runs in flight finish, so a later unit can be whole when an earlier one is not.
    """

    def stopped(units: Any, workers: int, max_cost_usd: float | None, cost: Any, *kept: Any) -> Any:
        done, _ = run_units(units, workers, None, cost, *kept)
        return [None, *done[1:]], Cut(max_cost_usd or 0.0, [units[0][0]])

    monkeypatch.setattr("agent_config_evals.evals.run_units", stopped)


@pytest.mark.usefixtures("first_unit_stopped")
def test_prompts_that_finished_after_one_the_cap_stopped_stay_in_the_report(skill: Skill, tmp_path: Path) -> None:
    from agent_config_evals.agent_config import load_agent_config

    prompts = ["first", "second", "third"]
    fired = RunRecord(skills_invoked=["demo"], skill_fired=True, cost_usd=0.01)

    triggered = run_triggers(
        skill, [TriggerCase(prompt, True) for prompt in prompts], lambda prompt, installed: fired, 1, max_cost_usd=1.0
    )

    assert [r.prompt for r in triggered.results] == ["second", "third"]

    class Router:
        def run_config(self, *args: Any) -> RunRecord:
            return RunRecord(cost_usd=0.01)

    config = load_agent_config(write(tmp_path / "cfg", {"CLAUDE.md": RULE}))
    routed = run_route(
        config, [RouteCase(prompt, "loads", "CLAUDE.md", True) for prompt in prompts], Router(), 1, max_cost_usd=1.0
    )

    assert [r.case.prompt for r in routed.results] == ["second", "third"]


@pytest.mark.usefixtures("first_unit_stopped")
def test_an_artifact_that_finished_after_one_the_cap_left_without_a_case_stays_in_the_report(tmp_path: Path) -> None:
    from agent_config_evals.agent_config import load_agent_config

    rules = [f".claude/rules/{name}.md" for name in ("a", "b")]
    config = load_agent_config(write(tmp_path / "cfg", {"CLAUDE.md": RULE, **dict.fromkeys(rules, "Use tabs.\n")}))

    report = run_obey(
        config, [branch_case(rule, rule) for rule in rules], PaidConfigRunner(), None, n=1, max_cost_usd=1.0
    )

    assert [artifact.skill for artifact in report.artifacts] == [rules[1]]
    assert report.cut is not None and report.cut.not_run == [rules[0]]


# --- the command line -------------------------------------------------------------------------------


def test_the_line_about_a_stopped_run_names_what_was_left_out() -> None:
    assert cut_line(Cut(0.5, ["a", "b"]), "case") == "stopped at the cost cap of $0.5: 2 case(s) left out: a, b"
    assert cut_line(Cut(2.0, [f"p{i}" for i in range(7)], 3, 0.25), "prompt") == (
        "stopped at the cost cap of $2.0: 7 prompt(s) left out: p0, p1, p2, p3, p4 and 2 more; "
        "3 run(s) of them finished and are not in the results ($0.2500)"
    )
    assert (
        cut_line(Cut(1.0, ["x" * 50]), "prompt") == f"stopped at the cost cap of $1.0: 1 prompt(s) left out: {'x' * 40}"
    )


def test_five_names_are_all_of_them() -> None:
    assert (
        cut_line(Cut(1.0, list("abcde")), "case")
        == "stopped at the cost cap of $1.0: 5 case(s) left out: a, b, c, d, e"
    )


def test_a_sixth_name_is_counted_and_not_listed() -> None:
    assert (
        cut_line(Cut(1.0, list("abcdef")), "case")
        == "stopped at the cost cap of $1.0: 6 case(s) left out: a, b, c, d, e and 1 more"
    )


def skill_command(work: Path, command: str, *extra: str) -> list[str]:
    return [command, str(work / "demo"), "-n", "1", "--claude-bin", FAKE, "--out", str(work / "runs"), *extra]


def test_triggers_stopped_by_the_cap_does_not_exit_0(skill_work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # A cap under one cent lets a single run start: one prompt of one run.
    code = main(skill_command(skill_work, "triggers", "--max-cost-usd", "0.005"))

    _, data = report(skill_work / "runs", "triggers")
    assert code == 3
    assert re.match(r"stopped at the cost cap of \$0\.005: \d+ prompt\(s\) left out: ", capsys.readouterr().err)
    assert (len(data["prompts"]), data["meta"]["max_cost_usd"]) == (1, 0.005)
    assert data["stopped_at_cost_cap"]["not_run"]


def test_compare_stopped_by_the_cap_does_not_exit_0(skill_work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    case = skill_work / "demo" / "evals" / "cases"
    write(case / "second", {"outcome.yaml": (case / "example" / "outcome.yaml").read_text()})
    main(skill_command(skill_work, "compare"))
    _, whole = report(skill_work / "runs", "compare")
    capsys.readouterr()
    # A tenth of a cent over what the runs of one of the two cases cost: the second starts and does not finish.
    cap = str(round((whole["with_skill"]["cost_usd"] + whole["without_skill"]["cost_usd"]) / 2 + 0.001, 4))

    main(skill_command(skill_work, "compare", "--out", str(skill_work / "capped"), "--max-cost-usd", cap))

    _, data = report(skill_work / "capped", "compare")
    assert f"stopped at the cost cap of ${cap}: 1 case(s) left out: second; 1 run(s)" in capsys.readouterr().err
    assert (list(data["cases"]), data["meta"]["max_cost_usd"]) == (["example"], float(cap))


def test_a_compare_cut_short_never_exits_0(skill: Skill, capsys: pytest.CaptureFixture[str]) -> None:
    from agent_config_evals.cli import _cut_exit

    assert _cut_exit(None, "case", 0) == 0
    assert [_cut_exit(Cut(1.0, ["a"]), "case", code) for code in (0, 3, 4, 5)] == [3, 3, 4, 5]
    assert capsys.readouterr().err.count("stopped at the cost cap of $1.0: 1 case(s) left out: a\n") == 4


def test_obey_stopped_by_the_cap_writes_the_cases_it_has_and_does_not_exit_0(
    work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write(work / "suite", {"cases/second/outcome.yaml": BRANCH_CASE})

    # The fake CLI charges a cent a run: the first case is $0.06 with 3 runs in each arm.
    code = main(obey(work, "-n", "3", "--allow-tools", "Bash", "--max-cost-usd", "0.065"))

    out, err = capsys.readouterr()
    path, data = stored(work)
    assert out.splitlines() == [
        "  CLAUDE.md  obeyed 100% (3/3)  without it 0% (0/3)  difference +100% [+100%, +100%]  verdict: helps",
        "verdict: helps  cost $0.0700",
        f"report: {path}",
    ]
    # The verdict over the one case is `helps`, and the run still did not measure what was asked.
    assert (code, err) == (
        3,
        (
            "stopped at the cost cap of $0.065: 1 case(s) left out: second; "
            "1 run(s) of them finished and are not in the results ($0.0100)\n"
        ),
    )
    assert data["meta"]["max_cost_usd"] == 0.065
    assert data["stopped_at_cost_cap"]["not_run"] == ["second"]
    assert data["artifacts"][0]["cases"] == ["branch"]


def test_a_cap_under_the_cost_of_one_case_ends_with_no_report(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(obey(work, "-n", "3", "--allow-tools", "Bash", "--max-cost-usd", "0.02"))

    assert (code, capsys.readouterr().err) == (
        5,
        "error: the cost cap of $0.02 was reached before any case or prompt had all its runs; raise --max-cost-usd\n",
    )
    # The run directory exists from the start and keeps the runs that were paid for, with no report (#108).
    (run_dir,) = (work / "runs").iterdir()
    assert sorted(path.name for path in run_dir.iterdir()) == ["meta.json", "runs.jsonl"]
    assert len((run_dir / "runs.jsonl").read_text().splitlines()) == 2


def test_a_run_under_its_cap_is_the_run_without_one(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(obey(work, "-n", "3", "--allow-tools", "Bash", "--max-cost-usd", "5"))

    _, data = stored(work)
    assert (code, capsys.readouterr().err) == (0, "")
    assert (data["stopped_at_cost_cap"], data["meta"]["max_cost_usd"]) == (None, 5.0)


@pytest.mark.parametrize("cap", ["0", "-1"])
def test_a_cap_of_nothing_is_a_usage_error(work: Path, capsys: pytest.CaptureFixture[str], cap: str) -> None:
    code = main(obey(work, "--max-cost-usd", cap))

    assert (code, capsys.readouterr().err) == (2, "error: --max-cost-usd must be above 0\n")
    assert not (work / "log.jsonl").exists()


def test_route_stopped_by_the_cap_does_not_exit_0(route_work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Four prompts of 2 runs at a cent each: the cap leaves the last two out.
    code = main(route(route_work, "-n", "2", "--max-cost-usd", "0.035"))

    err = capsys.readouterr().err
    (path,) = (route_work / "runs").glob("*-route/route.json")
    data = json.loads(path.read_text())
    assert code == 3
    assert err.startswith("stopped at the cost cap of $0.035: 2 prompt(s) left out: ")
    assert (len(data["prompts"]), data["meta"]["max_cost_usd"]) == (2, 0.035)
    assert len(data["stopped_at_cost_cap"]["not_run"]) == 2
