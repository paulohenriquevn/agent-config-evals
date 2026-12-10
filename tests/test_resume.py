"""A measuring command keeps each run as it ends, can be resumed, and stops cleanly on SIGTERM or SIGINT (#108)."""

from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from agent_config_evals.agent_config import load_agent_config
from agent_config_evals.cli import EXIT_STOPPED, EXIT_USAGE, main
from agent_config_evals.evals import StoppedError, run_compare, run_obey, run_triggers
from agent_config_evals.progress import Progress, ResumeError
from agent_config_evals.scaffold import new_skill
from agent_config_evals.spec import Check, OutcomeCase, Skill, TriggerCase
from agent_config_evals.stream import RunRecord

from .conftest import FakeRunner
from .test_cli_end_to_end import FAKE, calls, report
from .test_cli_end_to_end import work as skill_work
from .test_obey import RULE, bash, branch_case, obey, write
from .test_obey import work as obey_work

__all__ = ["obey_work", "skill_work"]  # fixtures of the two commands, used here by name


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def outcome(name: str, preference: str | None = None) -> OutcomeCase:
    return OutcomeCase(name, f"prompt of {name}", [Check("contains", "GOOD")], preference=preference)


def good_with_skill(prompt: str, skill: Skill | None) -> RunRecord:
    return RunRecord(final_text="GOOD" if skill else "bad", cost_usd=0.01, model="fake-model")


# --- the runs file -----------------------------------------------------------------------------------


def test_each_run_is_written_before_the_next_one_starts(skill: Skill, tmp_path: Path) -> None:
    log = tmp_path / "runs.jsonl"
    seen: list[int] = []

    def answer(prompt: str, installed: Skill | None) -> RunRecord:
        seen.append(len(log.read_text().splitlines()) if log.exists() else 0)
        return good_with_skill(prompt, installed)

    run_compare(skill, [outcome("one")], FakeRunner(answer), None, n=2, progress=Progress(log))

    assert seen == [0, 1, 2, 3]
    entries = lines(log)
    assert [(e["type"], e["case"], e["arm"], e["repetition"]) for e in entries] == [
        ("run", "one", "with_skill", 0),
        ("run", "one", "with_skill", 1),
        ("run", "one", "without_skill", 0),
        ("run", "one", "without_skill", 1),
    ]
    first = entries[0]["result"]
    assert (first["run"]["final_text"], first["run"]["cost_usd"], first["run"]["model"]) == ("GOOD", 0.01, "fake-model")
    assert first["checks"] == [{"type": "contains", "passed": True, "detail": "", "cost_usd": 0.0}]


def test_a_resumed_compare_runs_only_what_is_missing_and_reports_as_one_run(skill: Skill, tmp_path: Path) -> None:
    cases = [outcome("one"), outcome("two"), outcome("three")]
    whole = run_compare(skill, cases, FakeRunner(good_with_skill), None, n=2, progress=Progress(tmp_path / "a.jsonl"))
    kept = (tmp_path / "a.jsonl").read_text().splitlines()[:5]
    (tmp_path / "b.jsonl").write_text("\n".join(kept) + "\n")
    runner = FakeRunner(good_with_skill)

    resumed = run_compare(skill, cases, runner, None, n=2, progress=Progress(tmp_path / "b.jsonl"))

    assert len(runner.calls) == 12 - 5
    assert resumed.to_dict() == whole.to_dict()
    assert len(lines(tmp_path / "b.jsonl")) == 12


def test_a_recorded_error_counts_against_its_arm_and_is_not_run_again(skill: Skill, tmp_path: Path) -> None:
    log = tmp_path / "runs.jsonl"
    flaky = FakeRunner(lambda prompt, installed: RunRecord(is_error=True, error="timeout", cost_usd=0.02))
    run_compare(skill, [outcome("one")], flaky, None, n=1, progress=Progress(log))
    first, _ = log.read_text().splitlines()
    log.write_text(first + "\n")
    runner = FakeRunner(good_with_skill)

    report = run_compare(skill, [outcome("one")], runner, None, n=1, progress=Progress(log))

    assert runner.calls == [("prompt of one", None)]
    assert (report.with_skill.errors, report.with_skill.results[0].run.error) == (1, "timeout")
    assert report.cost_usd == pytest.approx(0.03)


def test_a_line_cut_off_by_a_kill_is_dropped_before_new_lines_are_added(skill: Skill, tmp_path: Path) -> None:
    log = tmp_path / "runs.jsonl"
    run_compare(skill, [outcome("one")], FakeRunner(good_with_skill), None, n=1, progress=Progress(log))
    first = log.read_text().splitlines()[0]
    log.write_text(first + "\n" + first[:30])

    report = run_compare(skill, [outcome("one")], FakeRunner(good_with_skill), None, n=1, progress=Progress(log))

    assert [e["arm"] for e in lines(log)] == ["with_skill", "without_skill"]
    assert report.verdict == "no clear difference"


def test_parallel_runs_write_whole_lines(skill: Skill, tmp_path: Path) -> None:
    log = tmp_path / "runs.jsonl"
    rng = random.Random(7)
    long_answer = "GOOD " + "x" * 20_000  # a line far larger than one write of the buffer

    def answer(prompt: str, installed: Skill | None) -> RunRecord:
        time.sleep(rng.random() / 200)
        return RunRecord(final_text=long_answer if installed else "bad", cost_usd=0.01)

    cases = [outcome(f"case-{index}") for index in range(5)]
    run_compare(skill, cases, FakeRunner(answer), None, n=4, workers=8, progress=Progress(log))

    entries = lines(log)
    assert len(entries) == 5 * 2 * 4
    assert len({(e["case"], e["arm"], e["repetition"]) for e in entries}) == 40


def test_a_resume_refuses_a_runs_file_written_for_other_cases(skill: Skill, tmp_path: Path) -> None:
    log = tmp_path / "runs.jsonl"
    run_compare(skill, [outcome("one")], FakeRunner(good_with_skill), None, n=1, progress=Progress(log))

    with pytest.raises(ResumeError, match=r"runs\.jsonl has runs of case 'one' where the suite now has 'other'"):
        run_compare(skill, [outcome("other")], FakeRunner(good_with_skill), None, n=1, progress=Progress(log))


# --- judging -----------------------------------------------------------------------------------------


class CountingPairJudge:
    def __init__(self) -> None:
        self.calls = 0
        self.lock = threading.Lock()

    def __call__(self, criterion: str, a: str, b: str, reference: str | None = None) -> tuple[str, str, float]:
        with self.lock:
            self.calls += 1
        return ("A" if "GOOD" in a else "B"), "prefers GOOD", 0.001


def test_pairwise_judgments_are_kept_per_case_and_not_asked_again(skill: Skill, tmp_path: Path) -> None:
    log = tmp_path / "runs.jsonl"
    cases = [outcome("one", "Prefer GOOD."), outcome("two", "Prefer GOOD.")]
    first_judge = CountingPairJudge()
    whole = run_compare(
        skill, cases, FakeRunner(good_with_skill), None, n=2, pair_judge=first_judge, progress=Progress(log)
    )
    judged = [e for e in lines(log) if e["type"] == "pairwise"]
    assert [(e["case"], e["result"]["wins"]) for e in judged] == [("one", 2), ("two", 2)]
    # The second case was judged when the run stopped: only its judgment is asked again.
    log.write_text("\n".join(log.read_text().splitlines()[:-1]) + "\n")
    again = CountingPairJudge()
    runner = FakeRunner(good_with_skill)

    resumed = run_compare(skill, cases, runner, None, n=2, pair_judge=again, progress=Progress(log))

    assert (len(runner.calls), first_judge.calls, again.calls) == (0, 8, 4)
    assert resumed.to_dict() == whole.to_dict()


def test_a_rubric_verdict_is_kept_with_its_run(skill: Skill, tmp_path: Path) -> None:
    log = tmp_path / "runs.jsonl"
    case = OutcomeCase("one", "prompt", [Check("rubric", "Says GOOD.")])
    judge_calls: list[str] = []

    def judge(rubric: str, answer: str, reference: str | None = None) -> tuple[bool, str, float]:
        judge_calls.append(answer)
        return "GOOD" in answer, "looked for GOOD", 0.002

    whole = run_compare(skill, [case], FakeRunner(good_with_skill), judge, n=1, progress=Progress(log))
    resumed = run_compare(skill, [case], FakeRunner(good_with_skill), judge, n=1, progress=Progress(log))

    assert len(judge_calls) == 2
    assert resumed.to_dict() == whole.to_dict()
    assert lines(log)[0]["result"]["checks"] == [
        {"type": "rubric", "passed": True, "detail": "looked for GOOD", "cost_usd": 0.002}
    ]


# --- a stop ------------------------------------------------------------------------------------------


def test_a_stop_reports_the_whole_cases_and_keeps_the_rest_for_a_resume(skill: Skill, tmp_path: Path) -> None:
    log = tmp_path / "runs.jsonl"
    progress = Progress(log)

    def answer(prompt: str, installed: Skill | None) -> RunRecord:
        if prompt == "prompt of two" and installed is None:
            progress.stop("SIGTERM")  # arrives while this run is in flight; its process would be ended
            return RunRecord(is_error=True, error="exit code -15")
        return good_with_skill(prompt, installed)

    cases = [outcome("one"), outcome("two"), outcome("three")]
    report = run_compare(skill, cases, FakeRunner(answer), None, n=1, progress=progress)

    data = report.to_dict()
    assert list(data["cases"]) == ["one"]
    assert data["stopped_at_cost_cap"] is None
    assert data["stopped_by_signal"] == {
        "signal": "SIGTERM",
        "max_cost_usd": None,
        "not_run": ["two", "three"],
        "not_judged": [],
        "discarded_runs": 1,
        "discarded_cost_usd": 0.01,
    }
    # The run in flight when the stop came is not kept: it would have counted as an error of its arm.
    assert [(e["case"], e["arm"]) for e in lines(log)] == [
        ("one", "with_skill"),
        ("one", "without_skill"),
        ("two", "with_skill"),
    ]


def test_a_stop_before_any_case_is_whole_is_an_error(skill: Skill, tmp_path: Path) -> None:
    progress = Progress(tmp_path / "runs.jsonl")

    def answer(prompt: str, installed: Skill | None) -> RunRecord:
        progress.stop("SIGINT")
        return good_with_skill(prompt, installed)

    with pytest.raises(StoppedError, match=r"^stopped by SIGINT before any case or prompt had all its runs$"):
        run_compare(skill, [outcome("one")], FakeRunner(answer), None, n=1, progress=progress)


def test_a_stop_while_judging_leaves_the_case_unjudged(skill: Skill, tmp_path: Path) -> None:
    progress = Progress(tmp_path / "runs.jsonl")

    def judge(criterion: str, a: str, b: str, reference: str | None = None) -> tuple[str, str, float]:
        progress.stop("SIGTERM")
        return "A", "", 0.0

    cases = [outcome("one", "Prefer GOOD."), outcome("two", "Prefer GOOD.")]
    report = run_compare(skill, cases, FakeRunner(good_with_skill), None, n=1, pair_judge=judge, progress=progress)

    data = report.to_dict()
    assert (data["pairwise"], list(data["cases"])) == ([], ["one", "two"])
    assert data["stopped_by_signal"]["not_judged"] == ["one", "two"]
    assert data["stopped_by_signal"]["not_run"] == []


def test_triggers_resume_from_their_runs_file(skill: Skill, tmp_path: Path) -> None:
    log = tmp_path / "runs.jsonl"
    prompts = [TriggerCase("show me", True), TriggerCase("show me", True), TriggerCase("poem", False)]

    def fired(prompt: str, installed: Skill | None) -> RunRecord:
        return RunRecord(skills_invoked=["demo"] if prompt == "show me" else [], cost_usd=0.01)

    whole = run_triggers(skill, prompts, FakeRunner(fired), n=2, progress=Progress(log))
    assert [(e["prompt"], e["repetition"]) for e in lines(log)][:3] == [("show me", 0), ("show me", 1), ("show me", 0)]
    log.write_text("\n".join(log.read_text().splitlines()[:3]) + "\n")
    runner = FakeRunner(fired)

    resumed = run_triggers(skill, prompts, runner, n=2, progress=Progress(log))

    assert len(runner.calls) == 3
    assert resumed.to_dict() == whole.to_dict()


def test_obey_resumes_from_its_runs_file(tmp_path: Path) -> None:
    config = load_agent_config(write(tmp_path / "cfg", {"CLAUDE.md": RULE}))
    log = tmp_path / "runs.jsonl"

    class Runner:
        calls = 0

        def run_config(self, prompt: str, cfg: Any, without: str | None = None, *args: Any) -> RunRecord:
            Runner.calls += 1
            return bash("git switch -c x" if without is None else "git checkout -b x")

    cases = [branch_case("a"), branch_case("b")]
    whole = run_obey(config, cases, Runner(), None, n=2, progress=Progress(log))
    assert [(e["case"], e["arm"]) for e in lines(log)][1:3] == [("a", "with_artifact"), ("a", "without_artifact")]
    log.write_text("\n".join(log.read_text().splitlines()[:6]) + "\n")
    Runner.calls = 0

    resumed = run_obey(config, cases, Runner(), None, n=2, progress=Progress(log))

    assert Runner.calls == 2
    assert resumed.to_dict() == whole.to_dict()


# --- the command line --------------------------------------------------------------------------------


def compare_args(work: Path, *extra: str) -> list[str]:
    return ["compare", str(work / "demo"), "-n", "2", "--claude-bin", FAKE, "--out", str(work / "runs"), *extra]


def add_case(work: Path, name: str, prompt: str) -> None:
    case = work / "demo" / "evals" / "cases" / name
    case.mkdir(parents=True)
    (case / "outcome.yaml").write_text(f'prompt: "{prompt}"\nchecks:\n  - contains: "ZEBRA"\n')


def only_run_dir(out: Path) -> Path:
    (run_dir,) = out.iterdir()
    return run_dir


def test_compare_writes_its_meta_and_runs_into_the_run_directory(
    skill_work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(compare_args(skill_work, "--model", "haiku"))

    run_dir = only_run_dir(skill_work / "runs")
    _, data = report(skill_work / "runs", "compare")
    meta = json.loads((run_dir / "meta.json").read_text())
    assert code == 3  # one case: no clear difference
    assert (meta["command"], meta["model"], meta["n"]) == ("compare", "haiku", 2)
    assert (meta["skill_sha256"], meta["evals_sha256"]) == (data["meta"]["skill_sha256"], data["meta"]["evals_sha256"])
    assert len([e for e in lines(run_dir / "runs.jsonl") if e["type"] == "run"]) == 4
    assert data["meta"]["resumed_runs"] == 0


def test_compare_resume_runs_the_rest_into_the_same_directory(
    skill_work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    add_case(skill_work, "second", "Give me the demo code again.")
    main(compare_args(skill_work))
    run_dir = only_run_dir(skill_work / "runs")
    whole = json.loads((run_dir / "compare.json").read_text())
    runs = (run_dir / "runs.jsonl").read_text().splitlines()
    (run_dir / "runs.jsonl").write_text("\n".join(runs[:5]) + "\n")
    (run_dir / "compare.json").unlink()
    before = len(calls(skill_work))

    code = main(compare_args(skill_work, "--resume", str(run_dir)))

    resumed = json.loads((run_dir / "compare.json").read_text())
    agent_calls = [c for c in calls(skill_work)[before:] if "<" not in c["argv"][1]]
    assert code == 3  # two cases: no clear difference
    assert len(agent_calls) == 8 - 5
    assert list((skill_work / "runs").iterdir()) == [run_dir]
    for arm in ("with_skill", "without_skill"):
        assert resumed[arm]["cases"] == whole[arm]["cases"]
        assert resumed[arm]["runs"] == whole[arm]["runs"]
    assert (resumed["verdict"], resumed["meta"]["resumed_runs"]) == (whole["verdict"], 5)


@pytest.mark.parametrize(
    ("change", "extra", "message"),
    [
        ("skill", (), "the skill changed since the run started (skill_sha256)"),
        ("evals", (), "the evals changed since the run started (evals_sha256)"),
        ("none", ("--model", "opus"), "--model was None and is now 'opus'"),
        ("none", ("-n", "3"), "-n was 2 and is now 3"),
    ],
)
def test_compare_resume_refuses_a_run_that_measured_something_else(
    skill_work: Path, capsys: pytest.CaptureFixture[str], change: str, extra: tuple[str, ...], message: str
) -> None:
    main(compare_args(skill_work))
    run_dir = only_run_dir(skill_work / "runs")
    if change == "skill":
        (skill_work / "demo" / "SKILL.md").write_text((skill_work / "demo" / "SKILL.md").read_text() + "\nMore.\n")
    if change == "evals":
        add_case(skill_work, "second", "Another demo.")
    capsys.readouterr()
    before = len(calls(skill_work))

    code = main(compare_args(skill_work, *extra, "--resume", str(run_dir)))

    assert code == EXIT_USAGE
    assert capsys.readouterr().err == f"error: cannot resume {run_dir}: {message}\n"
    assert len(calls(skill_work)) == before


def test_resume_refuses_the_run_directory_of_another_command(
    skill_work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["triggers", str(skill_work / "demo"), "-n", "2", "--claude-bin", FAKE, "--out", str(skill_work / "runs")])
    run_dir = only_run_dir(skill_work / "runs")
    capsys.readouterr()

    code = main(compare_args(skill_work, "--resume", str(run_dir)))

    assert (code, capsys.readouterr().err) == (
        EXIT_USAGE,
        f"error: cannot resume {run_dir}: it is a run of triggers, not compare\n",
    )


def test_resume_refuses_a_directory_without_a_run(skill_work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(compare_args(skill_work, "--resume", str(skill_work)))

    assert (code, capsys.readouterr().err) == (
        EXIT_USAGE,
        f"error: cannot resume {skill_work}: no meta.json there; it is not a run directory\n",
    )


def test_triggers_resume_from_the_command_line(skill_work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["triggers", str(skill_work / "demo"), "-n", "2", "--claude-bin", FAKE, "--out", str(skill_work / "runs")]
    main(argv)
    run_dir = only_run_dir(skill_work / "runs")
    _, whole = report(skill_work / "runs", "triggers")
    (run_dir / "runs.jsonl").write_text((run_dir / "runs.jsonl").read_text().splitlines()[0] + "\n")
    before = len(calls(skill_work))

    code = main([*argv, "--resume", str(run_dir)])

    _, resumed = report(skill_work / "runs", "triggers")
    assert (code, len(calls(skill_work)) - before) == (0, 3)
    assert resumed["prompts"] == whole["prompts"]


def test_obey_resume_from_the_command_line(obey_work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(obey(obey_work, "-n", "2", "--allow-tools", "Bash"))
    run_dir = only_run_dir(obey_work / "runs")
    whole = json.loads((run_dir / "obey.json").read_text())
    (run_dir / "runs.jsonl").write_text("\n".join((run_dir / "runs.jsonl").read_text().splitlines()[:2]) + "\n")
    before = len(calls(obey_work))

    code = main(obey(obey_work, "-n", "2", "--allow-tools", "Bash", "--resume", str(run_dir)))

    resumed = json.loads((run_dir / "obey.json").read_text())
    assert (code, len(calls(obey_work)) - before) == (3, 2)  # one case: no clear difference
    assert resumed["artifacts"] == whole["artifacts"]


def test_obey_resume_refuses_other_allowed_tools(obey_work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(obey(obey_work, "-n", "1", "--allow-tools", "Bash"))
    run_dir = only_run_dir(obey_work / "runs")
    capsys.readouterr()

    code = main(obey(obey_work, "-n", "1", "--resume", str(run_dir)))

    assert (code, capsys.readouterr().err) == (
        EXIT_USAGE,
        f"error: cannot resume {run_dir}: --allow-tools was ['Bash'] and is now []\n",
    )


def test_sigint_writes_the_whole_cases_and_exits_with_the_stop_code(
    skill_work: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    add_case(skill_work, "second", "stop-here with the demo")
    monkeypatch.setenv("FAKE_CLAUDE_STOP_SIGNAL", "SIGINT")
    handler = signal.getsignal(signal.SIGINT)
    started = time.monotonic()

    code = main(compare_args(skill_work, "-n", "1"))

    run_dir = only_run_dir(skill_work / "runs")
    data = json.loads((run_dir / "compare.json").read_text())
    err = capsys.readouterr().err
    assert code == EXIT_STOPPED
    # The fake run sleeps for a minute after the signal; it was ended, not waited for.
    assert time.monotonic() - started < 30
    assert list(data["cases"]) == ["example"]
    assert data["stopped_by_signal"]["signal"] == "SIGINT"
    assert data["stopped_by_signal"]["not_run"] == ["second"]
    assert err.endswith(
        "stopped by SIGINT: 1 case(s) left out: second; 1 case(s) have no pairwise judgment; "
        f"resume with --resume {run_dir}\n"
    )
    assert [e["case"] for e in lines(run_dir / "runs.jsonl") if e["type"] == "run"] == ["example", "example"]
    assert signal.getsignal(signal.SIGINT) is handler


def test_a_stop_before_any_whole_case_writes_no_report(
    skill_work: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    case = skill_work / "demo" / "evals" / "cases" / "example" / "outcome.yaml"
    case.write_text(case.read_text().replace("Give me the demo code.", "stop-here with the demo"))
    monkeypatch.setenv("FAKE_CLAUDE_STOP_SIGNAL", "SIGTERM")

    code = main(compare_args(skill_work, "-n", "1"))

    run_dir = only_run_dir(skill_work / "runs")
    assert code == EXIT_STOPPED
    assert capsys.readouterr().err == (
        "error: stopped by SIGTERM before any case or prompt had all its runs; "
        f"the finished runs are in {run_dir / 'runs.jsonl'}, resume with --resume {run_dir}\n"
    )
    assert not (run_dir / "compare.json").exists()


def test_sigterm_on_the_process_leaves_a_partial_report_and_a_resume_finishes_it(tmp_path: Path) -> None:
    """Through a real process: the case in the issue, a compare stopped from outside halfway."""
    work = tmp_path / "work"
    skill_dir = new_skill(work, "demo", "Use when the user asks for a demo.")
    (skill_dir / "evals" / "cases" / "example" / "outcome.yaml").write_text(
        'prompt: "Give me the demo code."\nchecks:\n  - contains: "ZEBRA"\n'
    )
    add_case(work, "second", "stop-here with the demo")
    argv = ["compare", str(skill_dir), "-n", "1", "--claude-bin", FAKE, "--out", str(work / "runs")]
    env = {**os.environ, "FAKE_CLAUDE_STOP_SIGNAL": "SIGTERM", "PYTHONPATH": str(Path(__file__).parents[1] / "src")}

    stopped = subprocess.run(
        [sys.executable, "-m", "agent_config_evals.cli", *argv],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    run_dir = only_run_dir(work / "runs")
    data = json.loads((run_dir / "compare.json").read_text())
    assert stopped.returncode == EXIT_STOPPED, stopped.stderr
    assert (list(data["cases"]), data["stopped_by_signal"]["signal"]) == (["example"], "SIGTERM")
    del env["FAKE_CLAUDE_STOP_SIGNAL"]

    finished = subprocess.run(
        [sys.executable, "-m", "agent_config_evals.cli", *argv, "--resume", str(run_dir)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    data = json.loads((run_dir / "compare.json").read_text())
    assert finished.returncode != EXIT_STOPPED, finished.stderr
    assert (list(data["cases"]), data["stopped_by_signal"], data["meta"]["resumed_runs"]) == (
        ["example", "second"],
        None,
        2,
    )
