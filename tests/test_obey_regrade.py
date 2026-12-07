"""`regrade` on an obey report: the stored answers graded again by the suite as it is now."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from agent_config_evals.agent_config import load_agent_config
from agent_config_evals.cli import main
from agent_config_evals.evals import RegradeError, run_obey, run_regrade_obey
from agent_config_evals.receipt import diff_reports, dir_hash
from agent_config_evals.spec import Check, OutcomeCase

from .test_obey import FAKE, RULE, ReversedCases, branch_case, mostly_obeyed, obey, stored, work, write

__all__ = ["work"]  # the fixture of the obey command, used here by name

RULES = [f".claude/rules/{name}.md" for name in ("a", "b", "c")]


@pytest.fixture
def three(tmp_path: Path) -> tuple[list[OutcomeCase], dict[str, Any]]:
    """Three rules of 8 cases each, obeyed only with the rule except in the last case, and the stored report."""
    config = load_agent_config(write(tmp_path / "three", {"CLAUDE.md": RULE, **dict.fromkeys(RULES, "Use tabs.\n")}))
    cases = [case for rule in RULES for case in mostly_obeyed(rule)]
    report = run_obey(config, cases, ReversedCases(), None, n=3, seed=7)
    return cases, json.loads(json.dumps(report.to_dict()))


def test_the_same_suite_gives_the_same_report(three: tuple[list[OutcomeCase], dict[str, Any]]) -> None:
    cases, source = three

    again = run_regrade_obey(source, cases, None).to_dict()

    assert again == source
    # The adjustment for the three artifacts is part of what is the same.
    assert [a["difference"]["p_value_holm"] for a in again["artifacts"]] == [
        pytest.approx(3 * a["difference"]["p_value"]) for a in again["artifacts"]
    ]
    assert again["verdict"] == "no clear difference"


def test_a_check_written_later_grades_the_stored_runs(three: tuple[list[OutcomeCase], dict[str, Any]]) -> None:
    cases, source = three
    stricter = [
        replace(case, checks=[*case.checks, Check("not_command", "git switch")]) if case.artifact == RULES[0] else case
        for case in cases
    ]

    again = run_regrade_obey(source, stricter, None).to_dict()

    first, second, _ = again["artifacts"]
    # With the first rule the agent ran `git switch` in 7 of its 8 cases, which the new check refuses.
    assert (source["artifacts"][0]["obedience"], first["obedience"]) == (7 / 8, 0.0)
    assert second == source["artifacts"][1] | {"difference": second["difference"]}
    assert again["cost_usd"] == 0.0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda cases: cases[1:], "cases in the report but not in the suite: .claude/rules/a.md-0"),
        (
            lambda cases: [replace(cases[0], prompt="another prompt"), *cases[1:]],
            (
                "the agent saw a different prompt or files for: .claude/rules/a.md-0 (prompt); "
                "run obey again for these cases"
            ),
        ),
        (
            lambda cases: [replace(cases[0], artifact=RULES[1]), *cases[1:]],
            (
                ".claude/rules/a.md: cases that are about another artifact in the suite: "
                ".claude/rules/a.md-0 (now about .claude/rules/b.md)"
            ),
        ),
    ],
)
def test_a_suite_the_answers_were_not_written_for_is_refused(
    three: tuple[list[OutcomeCase], dict[str, Any]], change: Any, message: str
) -> None:
    cases, source = three

    with pytest.raises(RegradeError) as refused:
        run_regrade_obey(source, change(cases), None)

    assert str(refused.value) == message


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda source: source.update(artifacts=[]), "the report has no artifacts"),
        (
            lambda source: source["artifacts"][1].update(without_artifact=None),
            ".claude/rules/b.md: the report lacks one of its two arms",
        ),
        (
            lambda source: source["artifacts"][0]["without_artifact"].pop("runs"),
            ".claude/rules/a.md: the report has an arm with no runs",
        ),
        (
            # A truncated file: both arms are there and neither has a run to grade.
            lambda source: [source["artifacts"][0][arm].pop("runs") for arm in ("with_artifact", "without_artifact")],
            ".claude/rules/a.md: the report has an arm with no runs",
        ),
        (
            lambda source: source["artifacts"][0]["without_artifact"]["runs"].pop(),
            (
                "the arms have a different number of runs for: .claude/rules/a.md-reversed (3 against 2); "
                "the report is incomplete"
            ),
        ),
    ],
)
def test_a_report_that_is_not_whole_is_refused(
    three: tuple[list[OutcomeCase], dict[str, Any]], damage: Any, message: str
) -> None:
    cases, source = three
    damage(source)

    with pytest.raises(RegradeError) as refused:
        run_regrade_obey(source, cases, None)

    assert str(refused.value) == message


def test_a_case_added_to_the_suite_after_the_run_is_left_out(three: tuple[list[OutcomeCase], dict[str, Any]]) -> None:
    cases, source = three

    again = run_regrade_obey(source, [*cases, branch_case("later", RULES[0])], None).to_dict()

    assert again == source


def test_a_report_that_names_no_seed_or_run_count_is_regraded_with_zero_for_both(
    three: tuple[list[OutcomeCase], dict[str, Any]],
) -> None:
    cases, source = three
    del source["seed"], source["n"]

    again = run_regrade_obey(source, cases, None).to_dict()

    assert (again["seed"], again["n"]) == (0, 0)


def test_the_judges_given_grade_the_rubrics_and_the_preferences_of_the_suite(
    three: tuple[list[OutcomeCase], dict[str, Any]],
) -> None:
    cases, source = three
    judged = [
        replace(case, checks=[Check("rubric", "Says it is done.")], preference="Prefer the short one.")
        for case in cases
    ]
    graded: list[str] = []

    def judge(rubric: str, answer: str, reference: str | None = None) -> tuple[bool, str, float]:
        graded.append(answer)
        return answer == "done", "ok", 0.01

    def pair_judge(criterion: str, a: str, b: str, reference: str | None = None) -> tuple[str, str, float]:
        return "tie", "the same answer", 0.01

    again = run_regrade_obey(source, judged, judge, pair_judge)

    # 3 rules of 8 cases, 3 runs in each arm: 144 answers, and 72 pairs judged in both orders.
    assert graded == ["done"] * 144
    assert [artifact.with_skill.operational_pass_rate for artifact in again.artifacts] == [1.0, 1.0, 1.0]
    assert [[pair.ties for pair in artifact.pairwise] for artifact in again.artifacts] == [[3] * 8] * 3
    assert again.cost_usd == pytest.approx(144 * 0.01 + 144 * 0.01)


# --- the command -----------------------------------------------------------------------------------


def regrade(work: Path, report: Path, *extra: str) -> list[str]:
    return ["regrade", str(report), str(work / "suite"), "--out", str(work / "runs"), "--claude-bin", FAKE, *extra]


def test_regrade_end_to_end(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(obey(work, "-n", "3", "--allow-tools", "Bash", "--model", "haiku")) == 0
    source_path, source = stored(work)
    calls = (work / "log.jsonl").read_text().count("\n")
    capsys.readouterr()
    # The suite now refuses what the agent did with the file installed.
    case = work / "suite" / "cases" / "branch" / "outcome.yaml"
    case.write_text(case.read_text() + '  - not_contains: "feature-login"\n')

    code = main(regrade(work, source_path, "--model", "sonnet"))

    out, err = capsys.readouterr()
    (path,) = (work / "runs").glob("*-regrade/obey.json")
    data = json.loads(path.read_text())
    assert (code, err) == (3, "")
    assert out.splitlines() == [
        "  CLAUDE.md  obeyed 0% (0/3)  without it 0% (0/3)  difference +0% [+0%, +0%]  verdict: no clear difference",
        "verdict: no clear difference  cost $0.0000",
        f"answers reused from {source_path}; the cost above is the judges only",
        f"report: {path}",
    ]
    # No agent ran: the fake CLI was not called again.
    assert (work / "log.jsonl").read_text().count("\n") == calls
    meta = data["meta"]
    assert (meta["command"], meta["judge_model"], meta["n"], meta["config_sha256"]) == (
        "obey",
        "sonnet",
        3,
        source["meta"]["config_sha256"],
    )
    assert meta["suite_sha256"] == dir_hash(work / "suite") != source["meta"]["suite_sha256"]
    assert meta["regrade_of"] == {
        "report": str(source_path.resolve()),
        "report_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "agent_cost_usd": pytest.approx(0.06),
    }
    # `diff` reads the two, and a regraded report can be regraded again with the agent cost kept.
    lines = diff_reports(source, data)
    assert [line.split(":")[0] for line in lines[:2]] == ["setup  judge_model", "setup  suite_sha256"]
    assert lines[2:5] == [
        "verdict        helps -> no clear difference",
        "CLAUDE.md",
        "  obeyed         100% -> 0%  (-100%)",
    ]
    assert main(regrade(work, path)) == 3
    (_, second) = sorted((work / "runs").glob("*-regrade/obey.json"))
    assert json.loads(second.read_text())["meta"]["regrade_of"]["agent_cost_usd"] == pytest.approx(0.06)


def test_regrade_names_what_keeps_an_obey_report_from_being_graded(
    work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(obey(work, "-n", "3", "--allow-tools", "Bash")) == 0
    source_path, _ = stored(work)
    capsys.readouterr()
    case = work / "suite" / "cases" / "branch" / "outcome.yaml"
    case.write_text(case.read_text().replace("feature-login and move", "feature-signup and move"))

    code = main(regrade(work, source_path))

    assert (code, capsys.readouterr().err) == (
        2,
        (
            f"error: cannot regrade {source_path}: the agent saw a different prompt or files for: branch (prompt); "
            "run obey again for these cases\n"
        ),
    )
    assert not list((work / "runs").glob("*-regrade"))


def test_regrade_of_an_obey_report_checks_the_suite_first(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(obey(work, "-n", "3", "--allow-tools", "Bash")) == 0
    source_path, _ = stored(work)
    capsys.readouterr()
    case = work / "suite" / "cases" / "branch" / "outcome.yaml"
    case.write_text("prompt: p\nartifact: CLAUDE.md\nchecks:\n  - no_such_check: x\n")

    code = main(regrade(work, source_path))

    out, err = capsys.readouterr()
    assert (code, err) == (1, "1 problem(s)\n")
    assert out.startswith(f"{case}: ")


def test_regrade_of_an_obey_report_asks_the_judges_the_suite_has_now(
    work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(obey(work, "-n", "3", "--allow-tools", "Bash")) == 0
    source_path, _ = stored(work)
    log = work / "log.jsonl"
    agent_calls = log.read_text().count("\n")
    capsys.readouterr()
    case = work / "suite" / "cases" / "branch" / "outcome.yaml"
    case.write_text(case.read_text() + '  - rubric: "Names the branch."\npreference: "Which answer is clearer?"\n')

    main(regrade(work, source_path))

    prompts = [json.loads(line)["argv"] for line in log.read_text().splitlines()[agent_calls:]]
    prompts = [argv[argv.index("-p") + 1] for argv in prompts]
    # One rubric call per stored run of the two arms, and each of the 3 pairs of runs read in both orders.
    assert [sum(tag in prompt for prompt in prompts) for tag in ("<rubric>", "<criterion>")] == [6, 6]
    assert "verdict: no clear difference  cost $0.1200\n" in capsys.readouterr().out
