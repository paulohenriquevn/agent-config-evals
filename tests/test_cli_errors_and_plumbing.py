"""Each command's error paths, what it passes on to the code that runs, and the details it prints."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from agent_config_evals import cli
from agent_config_evals.cli import _record_test_exposure, _test_set_hash, _write_report, load_labels
from agent_config_evals.evals import LabeledAnswer
from agent_config_evals.scaffold import new_skill
from agent_config_evals.spec import SpecError, load_skill

from .test_cli_end_to_end import CASE, FAKE, TRIGGERS, calls, report, run


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(tmp_path / "log.jsonl"))
    skill = new_skill(tmp_path, "demo", "Use when the user asks for a demo.")
    (skill / "evals" / "triggers.yaml").write_text(TRIGGERS)
    (skill / "evals" / "cases" / "example" / "outcome.yaml").write_text(CASE)
    new_skill(tmp_path, "helper", "Use when formatting tables.")
    return tmp_path


def fake(work: Path, *argv: str) -> list[str]:
    return [*argv, "--claude-bin", FAKE, "--out", str(work / "runs")]


# --- error paths ---------------------------------------------------------------------------------


def missing_skill_error(work: Path) -> str:
    with pytest.raises(SpecError) as exc:
        load_skill(work / "nowhere")
    return f"error: {exc.value}\n"


@pytest.mark.parametrize("command", ["triggers", "compare", "optimize"])
def test_a_missing_skill_is_invalid(work: Path, command: str, capsys: pytest.CaptureFixture[str]) -> None:
    argv = fake(work, command, str(work / "nowhere"), "--max-cost-usd", "1")
    if command != "optimize":
        argv.remove("--max-cost-usd")
        argv.remove("1")
    assert run(capsys, *argv) == (1, "", missing_skill_error(work))


def test_usage_errors(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    empty = work / "empty"
    empty.mkdir()
    assert run(capsys, "lint", str(empty)) == (2, "", "error: no SKILL.md found under the given directories\n")
    (work / "demo" / "evals" / "triggers.yaml").write_text(TRIGGERS.split('- prompt: "run the demo')[0])
    assert run(capsys, *fake(work, "triggers", str(work / "demo"), "--split", "test")) == (
        2,
        "",
        "error: no trigger prompts in split 'test'\n",
    )
    assert run(capsys, *fake(work, "compare", str(work / "demo"), "--split", "test")) == (
        2,
        "",
        "error: no cases in split 'test'\n",
    )
    assert run(capsys, *fake(work, "compare", str(work / "demo"), "--baseline", str(work / "helper"))) == (
        2,
        "",
        "error: --baseline is skill 'helper', expected 'demo'\n",
    )
    assert calls(work) == []


def test_validate_counts_problems_on_stderr(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (work / "demo" / "evals" / "triggers.yaml").write_text("[]\n")
    code, stdout, stderr = run(capsys, "validate", str(work / "demo"))
    assert code == 1
    assert stdout and stderr == f"{len(stdout.splitlines())} problem(s)\n"


def test_an_invalid_eval_file_is_reported_by_main(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (work / "demo" / "evals" / "triggers.yaml").write_text("not: a list\n")
    code, stdout, stderr = run(capsys, *fake(work, "triggers", str(work / "demo")))
    assert (code, stdout) == (1, "")
    assert stderr.startswith("error: ") and "triggers.yaml" in stderr


def test_regrade_errors(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = work / "missing.json"
    code, stdout, stderr = run(capsys, *fake(work, "regrade", str(missing), str(work / "demo")))
    assert (code, stdout) == (2, "")
    assert stderr.startswith(f"error: cannot read report {missing}: ")
    run(capsys, *fake(work, "compare", str(work / "demo"), "-n", "1"))
    source, _ = report(work / "runs", "compare")
    assert run(capsys, *fake(work, "regrade", str(source), str(work / "nowhere"))) == (1, "", missing_skill_error(work))


def test_calibrate_rejects_bad_labels(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    labels = work / "labels.yaml"
    labels.write_text("[]\n")
    assert run(capsys, *fake(work, "calibrate", str(labels))) == (
        1,
        "",
        f"error: {labels}: must be a non-empty list of {{rubric, answer, human}}\n",
    )


def test_compare_exit_codes_on_stderr(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    case = work / "demo" / "evals" / "cases" / "example" / "outcome.yaml"
    case.write_text('prompt: "Give me the demo code."\nchecks:\n  - not_contains: "ZEBRA"\n')
    code, _, stderr = run(capsys, *fake(work, "compare", str(work / "demo"), "-n", "3"))
    assert (code, stderr) == (4, "exit 4: verdict hurts\n")
    case.write_text('prompt: "crash the demo"\nchecks:\n  - contains: "ZEBRA"\n')
    code, stdout, stderr = run(capsys, *fake(work, "compare", str(work / "demo"), "-n", "1"))
    assert (code, stderr) == (5, "error: every run of an arm errored; see the report for the errors\n")
    assert "errors 1" in stdout.splitlines()[0]


def test_optimize_when_every_dev_run_errors(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (work / "demo" / "evals" / "triggers.yaml").write_text(
        TRIGGERS.replace('"show me the demo"', '"crash the demo"').replace('"write a poem"', '"crash a poem"')
    )
    code, _, stderr = run(capsys, *fake(work, "optimize", str(work / "demo"), "-n", "1", "--max-cost-usd", "1"))
    assert (code, stderr) == (5, "error: every dev run errored; see the report for the errors\n")


# --- labels --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{}\n", "must be a non-empty list of {rubric, answer, human}"),
        ("[]\n", "must be a non-empty list of {rubric, answer, human}"),
        ("- just text\n", "[0] must be a mapping"),
        ("- {rubric: r, answer: a, human: maybe}\n", "[0].human must be pass or fail"),
        ("- {answer: a, human: pass}\n", "[0].rubric must be a non-empty string"),
        ("- {rubric: r, answer: '  ', human: pass}\n", "[0].answer must be a non-empty string"),
        ("- {rubric: r, answer: 3, human: pass}\n", "[0].answer must be a non-empty string"),
        ("- {rubric: r, answer: a, human: pass, reference: '  '}\n", "[0].reference must be a non-empty string"),
        ("- {rubric: r, answer: a, human: pass, reference: 4}\n", "[0].reference must be a non-empty string"),
    ],
)
def test_label_errors(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "labels.yaml"
    path.write_text(text)
    with pytest.raises(SpecError) as exc:
        load_labels(path)
    assert str(exc.value) == f"{path}: {message}"


def test_label_file_errors_name_the_file(tmp_path: Path) -> None:
    with pytest.raises(SpecError) as exc:
        load_labels(tmp_path / "missing.yaml")
    assert str(exc.value).startswith(f"{tmp_path / 'missing.yaml'}: ")
    bad = tmp_path / "bad.yaml"
    bad.write_text("- [unclosed\n")
    with pytest.raises(SpecError) as exc:
        load_labels(bad)
    assert str(exc.value).startswith(f"{bad}: ")


def test_labels_keep_every_field(tmp_path: Path) -> None:
    path = tmp_path / "labels.yaml"
    path.write_text(
        "- {rubric: r1, answer: a1, human: pass, note: why, reference: facts}\n"
        "- {rubric: r2, answer: a2, human: fail}\n"
    )
    assert load_labels(path) == [
        LabeledAnswer("r1", "a1", True, "why", "facts"),
        LabeledAnswer("r2", "a2", False, "", None),
    ]


# --- reports and exposure ------------------------------------------------------------------------


def test_reports_are_indented_utf8_and_never_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    zones: list[object] = []

    class FixedClock:
        @staticmethod
        def now(tz: object = None) -> datetime:
            zones.append(tz)
            return datetime(2026, 1, 2, 3, 4, 5, 6, tzinfo=UTC)

    monkeypatch.setattr(cli, "datetime", FixedClock)
    data = {"skill": "revisão", "n": 1}
    path = _write_report(tmp_path, "compare", data, report_name="other")
    assert path == tmp_path / "20260102T030405000006Z-compare" / "other.json"
    assert path.read_text(encoding="utf-8") == json.dumps(data, indent=2, ensure_ascii=False)
    assert zones == [UTC]
    with pytest.raises(FileExistsError):
        _write_report(tmp_path, "compare", data)


def test_test_set_hash() -> None:
    prompts = [("b", None), ("a", "f1")]
    expected = hashlib.sha256(b'[["a","f1"],["b",null]]').hexdigest()
    assert _test_set_hash(prompts) == expected
    assert _test_set_hash([]) is None


def test_exposure_skips_unreadable_reports_and_other_skills(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for name, content in [
        ("1-triggers/triggers.json", "{not json"),
        ("2-optimize/optimize.json", json.dumps({"skill": "demo", "meta": {"test_set_sha256": "h"}})),
        ("3-optimize/optimize.json", json.dumps({"skill": "other", "meta": {"test_set_sha256": "h"}})),
        ("4-optimize/optimize.json", json.dumps({"skill": "demo", "meta": {"test_set_sha256": "x"}})),
    ]:
        (tmp_path / name).parent.mkdir()
        (tmp_path / name).write_text(content)
    meta: dict[str, Any] = {}
    _record_test_exposure(meta, tmp_path, ("triggers", "optimize"), "demo", "h")
    assert meta == {"test_set_sha256": "h", "test_exposures_before": 1}
    assert capsys.readouterr().err.startswith(f"warning: 1 earlier report(s) in {tmp_path}")


# --- what each command passes on -----------------------------------------------------------------


def spy(monkeypatch: pytest.MonkeyPatch, name: str) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []
    real = getattr(cli, name)

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        seen.append({"args": args, **kwargs})
        return real(*args, **kwargs)

    monkeypatch.setattr(cli, name, wrapper)
    return seen


def test_commands_pass_jobs_seed_and_patience(
    work: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = {name: spy(monkeypatch, name) for name in ("run_triggers", "run_compare", "run_optimize", "run_calibration")}
    demo = str(work / "demo")
    run(capsys, *fake(work, "triggers", demo, "-n", "1", "-j", "2"))
    run(capsys, *fake(work, "compare", demo, "-n", "1", "-j", "3", "--seed", "5"))
    run(
        capsys,
        *fake(work, "optimize", demo, "-n", "1", "-j", "2", "--max-cost-usd", "1", "--patience", "4", "--seed", "6"),
    )
    labels = work / "labels.yaml"
    labels.write_text("- {rubric: r, answer: a, human: pass}\n")
    run(capsys, *fake(work, "calibrate", str(labels), "-j", "2"))
    assert seen["run_triggers"][0]["workers"] == 2
    assert {k: seen["run_compare"][0][k] for k in ("workers", "seed", "baseline")} == {
        "workers": 3,
        "seed": 5,
        "baseline": True,
    }
    assert {k: seen["run_optimize"][0][k] for k in ("workers", "seed", "patience", "n")} == {
        "workers": 2,
        "seed": 6,
        "patience": 4,
        "n": 1,
    }
    assert seen["run_calibration"][0]["workers"] == 2


@pytest.mark.parametrize("command", ["compare", "optimize"])
def test_neighbours_reach_the_agent_and_the_report(
    work: Path, command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = fake(work, command, str(work / "demo"), "-n", "1", "--neighbour", str(work / "helper"))
    run(capsys, *argv, *(["--max-cost-usd", "1"] if command == "optimize" else []))
    _, data = report(work / "runs", command)
    meta = data["meta"]
    assert (meta["command"], meta["neighbours"], meta["n"], meta["claude_cli"]) == (
        command,
        ["helper"],
        1,
        "9.9.9 (Fake Claude)",
    )
    agent_calls = [c for c in calls(work) if "demo" in c["skills"] or c["argv"][1] in ("write a poem",)]
    assert agent_calls and all("helper" in c["skills"] for c in agent_calls)


# --- printed details -----------------------------------------------------------------------------


def test_triggers_print_errors_and_routing(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    long_prompt = "show me the demo " + "x" * 80
    (work / "demo" / "evals" / "triggers.yaml").write_text(
        f'- prompt: "{long_prompt}"\n  should_trigger: true\n'
        '- prompt: "crash please"\n  should_trigger: true\n'
        '- prompt: "format this table"\n  should_trigger: false\n  owner: helper\n'
    )
    argv = fake(work, "triggers", str(work / "demo"), "-n", "2", "--neighbour", str(work / "helper"))
    _, stdout, _ = run(capsys, *argv)
    assert stdout.splitlines()[:4] == [
        f"  [fire] 2/2 fired  {long_prompt[:70]}",
        "  [fire] 0/0 fired, 2 error(s) (error_during_execution 2)  crash please",
        "  [skip] 0/2 fired, helper won 2/2  format this table",
        # Errored runs are reported apart and left out of precision and recall.
        "precision 100%  recall 100%  routing 2/2  errors 2  cost $0.0400",
    ]


def test_triggers_report_keeps_why_each_run_errored(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (work / "demo" / "evals" / "triggers.yaml").write_text(
        '- prompt: "show me the demo"\n  should_trigger: true\n'
        '- prompt: "crash please"\n  should_trigger: true\n'
        '- prompt: "write a poem"\n  should_trigger: false\n'
    )
    out = work / "runs"
    run(capsys, *fake(work, "triggers", str(work / "demo"), "-n", "2", "--out", str(out)))
    (path,) = out.glob("*-triggers/triggers.json")
    prompts = {p["prompt"]: p for p in json.loads(path.read_text())["prompts"]}
    assert prompts["crash please"]["error_reasons"] == {"error_during_execution": 2}
    assert prompts["show me the demo"]["error_reasons"] == {}


def test_compare_prints_pass_hat_k_across_cases(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    second = work / "demo" / "evals" / "cases" / "plain"
    second.mkdir()
    (second / "outcome.yaml").write_text('prompt: "write a poem"\nchecks:\n  - contains: "ZEBRA"\n')
    _, stdout, _ = run(capsys, *fake(work, "compare", str(work / "demo"), "-n", "2"))
    assert "  pass^2 50%  " in stdout.splitlines()[0]


def test_optimize_prints_rejected_candidates(
    work: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_PROPOSAL", "")
    (work / "demo" / "evals" / "triggers.yaml").write_text(
        '- prompt: "what is the zebra code?"\n  should_trigger: true\n' + TRIGGERS
    )
    argv = fake(work, "optimize", str(work / "demo"), "-n", "1", "--max-cost-usd", "1", "--iterations", "1")
    _, stdout, _ = run(capsys, *argv)
    assert stdout.splitlines()[2] == "  [1] rejected: empty description  ''"


def test_calibrate_prints_kappa_na_when_everyone_agrees(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    labels = work / "labels.yaml"
    labels.write_text("- {rubric: r, answer: ZEBRA, human: pass}\n- {rubric: r, answer: ZEBRA!, human: pass}\n")
    _, stdout, _ = run(capsys, *fake(work, "calibrate", str(labels)))
    assert stdout.splitlines()[0] == "agreement 100%  kappa n/a  errors 0  cost $0.0200"


# --- regrade -------------------------------------------------------------------------------------


def test_regrade_counts_free_runs_and_test_exposure(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    case = work / "demo" / "evals" / "cases" / "example" / "outcome.yaml"
    case.write_text(CASE + "split: test\n")
    run(capsys, *fake(work, "compare", str(work / "demo"), "-n", "1", "--split", "test"))
    source, data = report(work / "runs", "compare")
    for arm in ("with_skill", "without_skill"):
        for r in data[arm]["runs"]:
            r["cost_usd"] = 0.0
    source.write_text(json.dumps(data))
    code, _, stderr = run(capsys, *fake(work, "regrade", str(source), str(work / "demo")))
    path, regraded = report(work / "runs", "regrade", "compare")
    assert regraded["meta"]["regrade_of"]["agent_cost_usd"] == 0.0
    assert regraded["meta"]["test_set_sha256"] == data["meta"]["test_set_sha256"] is not None
    assert regraded["meta"]["test_exposures_before"] == 1
    assert "warning: 1 earlier report(s)" in stderr
    assert path != source and code in (0, 3, 5)


# --- the last gaps -------------------------------------------------------------------------------


def test_help_describes_the_tool_and_every_regrade_argument() -> None:
    from .test_cli_parser import subparsers

    assert "rules and subagents of a Claude Code setup take effect and help" in " ".join(
        cli.build_parser().format_help().split()
    )
    regrade = {a.dest: a.help for a in subparsers()["regrade"]._actions}
    assert regrade["report"] and regrade["skill"]


def test_config_carries_every_claude_option() -> None:
    args = cli.build_parser().parse_args(
        ["triggers", "s", "--timeout", "7", "--model", "m", "--max-budget-usd", "0.5", "--claude-bin", "c"]
    )
    assert cli._config(args) == cli.RunConfig(claude_bin="c", model="m", timeout_s=7.0, max_budget_usd=0.5)


@pytest.mark.parametrize("flag", ["--baseline", "--neighbour"])
def test_a_directory_without_skill_md_is_an_error_not_a_crash(
    work: Path, flag: str, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = work / "empty"
    empty.mkdir()
    assert run(capsys, *fake(work, "compare", str(work / "demo"), flag, str(empty))) == (
        1,
        "",
        f"error: {empty / 'SKILL.md'}: cannot be read: No such file or directory\n",
    )


def test_validate_and_lint_print_each_issue(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from agent_config_evals.spec import validate

    (work / "demo" / "evals" / "triggers.yaml").write_text("[]\n")
    _, stdout, _ = run(capsys, "validate", str(work / "demo"))
    assert stdout.splitlines() == [str(i) for i in validate(work / "demo")]
    broken = work / "broken"
    broken.mkdir()
    (broken / "SKILL.md").write_text("no frontmatter\n")
    code, stdout, _ = run(capsys, "lint", str(broken), str(work / "helper"), str(work / "demo"), "--overlap", "0")
    lines = stdout.splitlines()
    assert code == 1
    assert lines[0].startswith("error   frontmatter ")
    assert lines[1].startswith("warning trigger-overlap      helper ~ demo: similarity ")
    assert lines[2] == "2 skills, descriptions 61 / 15000 chars; 1 error(s), 1 warning(s)"


def test_compare_prints_denied_tools_and_pairwise_errors(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (work / "demo" / "evals" / "cases" / "example" / "outcome.yaml").write_text(
        'prompt: "denied demo"\nchecks:\n  - contains: "ZEBRA"\npreference: "unreadable criterion"\n'
    )
    _, stdout, _ = run(capsys, *fake(work, "compare", str(work / "demo"), "-n", "1"))
    lines = stdout.splitlines()
    assert lines[1] == "    warning: 1 run(s) had a tool call denied; pass --allow-tools if the skill needs that tool"
    assert "  preference example: with skill won 0, lost 0, tied 0, 1 error(s)  win rate n/a" in lines


def test_regrade_passes_jobs(work: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *fake(work, "compare", str(work / "demo"), "-n", "1"))
    source, _ = report(work / "runs", "compare")
    seen = spy(monkeypatch, "run_regrade")
    run(capsys, *fake(work, "regrade", str(source), str(work / "demo"), "-j", "3"))
    assert seen[0]["workers"] == 3


OPTIMIZE_HELPS = """\
- prompt: "show me the demo"
  should_trigger: true
- prompt: "what is the zebra code?"
  should_trigger: true
- prompt: "write a poem"
  should_trigger: false
- prompt: "the zebra code for the team"
  should_trigger: true
  split: test
- prompt: "zebra code again"
  should_trigger: true
  split: test
- prompt: "one more zebra code"
  should_trigger: true
  split: test
- prompt: "format this table"
  should_trigger: false
  split: test
"""


def test_optimize_that_helps_exits_0_and_counts_test_looks(
    work: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    long_proposal = "Use when the user asks for a demo or mentions zebra codes, " + "in any wording " * 8
    monkeypatch.setenv("FAKE_CLAUDE_PROPOSAL", long_proposal)
    (work / "demo" / "evals" / "triggers.yaml").write_text(OPTIMIZE_HELPS)
    argv = fake(work, "optimize", str(work / "demo"), "-n", "3", "--max-cost-usd", "1", "--iterations", "1")
    code, stdout, stderr = run(capsys, *argv, "--seed", "6")
    _, data = report(work / "runs", "optimize")
    lines = stdout.splitlines()
    assert (code, stderr, data["test"]["verdict"]) == (0, "", "helps")
    assert lines[2] == f" *[1] dev 9/9  {long_proposal[:90]!r}"
    assert lines[-3] == f"cost ${data['spent_usd']:.4f}"
    assert (data["meta"]["seed"], data["meta"]["test_exposures_before"]) == (6, 0)
    _, _, stderr = run(capsys, *argv)
    assert stderr.startswith(f"warning: 1 earlier report(s) in {work / 'runs'}")


def test_regrade_of_a_report_without_the_second_arm(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *fake(work, "compare", str(work / "demo"), "-n", "2", "--no-baseline"))
    source, _ = report(work / "runs", "compare")
    code, stdout, stderr = run(capsys, *fake(work, "regrade", str(source), str(work / "demo")))
    _, data = report(work / "runs", "regrade", "compare")
    assert (code, stderr) == (0, "")
    assert stdout.splitlines()[0].startswith("  with_skill     pass 100% (2/2)")
    assert data["meta"]["regrade_of"]["agent_cost_usd"] == pytest.approx(0.02)


def test_split_dev_can_be_named(work: Path) -> None:
    assert cli.build_parser().parse_args(["triggers", "s", "--split", "dev"]).split == "dev"


def test_diff_prints_one_line_per_change(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from agent_config_evals.receipt import diff_reports

    old = {"meta": {"command": "triggers", "models": ["a"]}, "precision": 1.0, "recall": 1.0}
    new = {"meta": {"command": "triggers", "models": ["b"]}, "precision": 0.5, "recall": 1.0}
    (tmp_path / "old.json").write_text(json.dumps(old))
    (tmp_path / "new.json").write_text(json.dumps(new))
    code, stdout, _ = run(capsys, "diff", str(tmp_path / "old.json"), str(tmp_path / "new.json"))
    assert (code, stdout) == (0, "\n".join(diff_reports(old, new)) + "\n")
    assert len(stdout.splitlines()) == 3


def test_regrade_writes_its_own_version_time_and_empty_errors(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from agent_config_evals import __version__

    run(capsys, *fake(work, "compare", str(work / "demo"), "-n", "1"))
    source, data = report(work / "runs", "compare")
    data["meta"]["agent_config_evals_version"] = "0.0.1"
    data["meta"]["created_at"] = "2000-01-01T00:00:00+00:00"
    for arm in ("with_skill", "without_skill"):
        for r in data[arm]["runs"]:
            r.pop("error", None)
    source.write_text(json.dumps(data))
    run(capsys, *fake(work, "regrade", str(source), str(work / "demo")))
    _, regraded = report(work / "runs", "regrade", "compare")
    assert regraded["meta"]["agent_config_evals_version"] == __version__
    assert regraded["meta"]["created_at"] != "2000-01-01T00:00:00+00:00"
    assert {r["error"] for arm in ("with_skill", "without_skill") for r in regraded[arm]["runs"]} == {""}


def test_optimize_whose_winner_is_worse_on_test_exits_4(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # The proposed description mentions zebra, so it fires on test prompts about zebras that should not fire.
    (work / "demo" / "evals" / "triggers.yaml").write_text(
        OPTIMIZE_HELPS.replace(
            '"the zebra code for the team"\n  should_trigger: true',
            '"the zebra code for the team"\n  should_trigger: false',
        )
        .replace('"zebra code again"\n  should_trigger: true', '"zebra code again"\n  should_trigger: false')
        .replace('"one more zebra code"\n  should_trigger: true', '"one more zebra code"\n  should_trigger: false')
        .replace(
            '"format this table"\n  should_trigger: false\n  split: test',
            '"show the demo"\n  should_trigger: true\n  split: test',
        )
    )
    argv = fake(work, "optimize", str(work / "demo"), "-n", "3", "--max-cost-usd", "1", "--iterations", "1")
    code, _, stderr = run(capsys, *argv)
    _, data = report(work / "runs", "optimize")
    assert (code, stderr, data["test"]["verdict"]) == (4, "exit 4: hurts\n", "hurts")
