"""Every command through `main`, against a fake `claude` that answers the same way every time."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from agent_config_evals import __version__
from agent_config_evals.cli import build_parser, main
from agent_config_evals.receipt import tree_hash
from agent_config_evals.scaffold import new_skill

FAKE = str(Path(__file__).parent / "fake_claude.py")
DISALLOWED = ["--disallowed-tools", "Bash", "Write", "Edit", "NotebookEdit", "WebFetch", "WebSearch"]
BASE_ARGS = ["--setting-sources", "project", "--output-format", "stream-json", "--verbose", "--no-session-persistence"]

TRIGGERS = """\
- prompt: "show me the demo"
  should_trigger: true
- prompt: "write a poem"
  should_trigger: false
- prompt: "run the demo for the team"
  should_trigger: true
  split: test
- prompt: "format this table"
  should_trigger: false
  split: test
"""

CASE = """\
prompt: "Give me the demo code."
checks:
  - contains: "ZEBRA"
  - rubric: "Names the zebra code."
preference: "Prefer the answer that names the code."
"""


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(tmp_path / "log.jsonl"))
    skill = new_skill(tmp_path, "demo", "Use when the user asks for a demo.")
    (skill / "evals" / "triggers.yaml").write_text(TRIGGERS)
    (skill / "evals" / "cases" / "example" / "outcome.yaml").write_text(CASE)
    new_skill(tmp_path, "helper", "Use when formatting tables.")
    return tmp_path


def calls(work: Path) -> list[dict[str, Any]]:
    path = work / "log.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def report(out: Path, command: str, name: str | None = None) -> tuple[Path, dict[str, Any]]:
    (path,) = out.glob(f"*-{command}/{name or command}.json")
    return path, json.loads(path.read_text())


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_triggers_end_to_end(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = work / "runs"
    code, stdout, stderr = run(
        capsys,
        "triggers",
        str(work / "demo"),
        "-n",
        "2",
        "--claude-bin",
        FAKE,
        "--out",
        str(out),
        "--neighbour",
        str(work / "helper"),
        "--model",
        "haiku",
        "--max-budget-usd",
        "0.5",
        "--allow-tools",
        "Bash",
    )
    path, data = report(out, "triggers")
    assert (code, stderr) == (0, "")
    assert stdout.splitlines() == [
        "  [fire] 2/2 fired  show me the demo",
        "  [skip] 0/2 fired  write a poem",
        "precision 100%  recall 100%  errors 0  cost $0.0400",
        f"report: {path}",
    ]
    meta = data["meta"]
    assert (meta["command"], meta["claude_cli"], meta["models"]) == ("triggers", "9.9.9 (Fake Claude)", ["fake-model"])
    assert (meta["neighbours"], meta["n"], meta["split"], meta["seed"]) == (["helper"], 2, "dev", None)
    # A dev run shows nothing from the test set.
    assert (meta["test_set_sha256"], meta["test_exposures_before"]) == (None, None)
    assert meta["skill_sha256"] == tree_hash(work / "demo", include_evals=False)
    log = calls(work)
    assert len(log) == 4
    assert {tuple(c["skills"]) for c in log} == {("demo", "helper")}
    assert log[0]["argv"] == [
        "-p",
        "show me the demo",
        *BASE_ARGS,
        "--disallowed-tools",
        "Write",
        "Edit",
        "NotebookEdit",
        "WebFetch",
        "WebSearch",
        "--allowedTools",
        "Bash",
        # Allowing a tool that runs commands turns the sandbox on.
        "--settings",
        json.dumps(
            {
                "sandbox": {"enabled": True, "failIfUnavailable": True, "allowUnsandboxedCommands": False},
                "permissions": {"blockWritesOutsideWorkingDirectories": True},
            }
        ),
        "--model",
        "haiku",
        "--max-budget-usd",
        "0.5",
    ]


def test_triggers_on_the_test_split_warns_on_the_second_look(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = work / "runs"
    argv = ["triggers", str(work / "demo"), "-n", "1", "--split", "test", "--claude-bin", FAKE, "--out", str(out)]
    assert run(capsys, *argv)[2] == ""
    code, stdout, stderr = run(capsys, *argv)
    assert code == 0
    assert "  [fire] 1/1 fired  run the demo for the team" in stdout.splitlines()
    assert stderr == (
        f"warning: 1 earlier report(s) in {out} already showed results on this test set; "
        "each look makes it less independent of the choices made after it\n"
    )
    exposures = sorted(json.loads(p.read_text())["meta"]["test_exposures_before"] for p in out.glob("*/triggers.json"))
    assert exposures == [0, 1]


def test_compare_end_to_end(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = work / "runs"
    code, stdout, stderr = run(
        capsys, "compare", str(work / "demo"), "-n", "3", "--claude-bin", FAKE, "--out", str(out), "--seed", "3"
    )
    path, data = report(out, "compare")
    assert (code, stderr) == (0, "")
    assert stdout.splitlines() == [
        "  with_skill     pass 100% (3/3)  finished 100% (3/3)  pass^3 100%  errors 0  tokens in/out 10/5  1.1s",
        "  without_skill  pass 0% (0/3)  finished 0% (0/3)  pass^3 0%  errors 0  tokens in/out 10/5  1.1s",
        "difference +100%  95% interval [+100%, +100%]  verdict: helps",
        "  preference example: with skill won 3, lost 0, tied 0  win rate 100%",
        "cost $0.1800",
        f"report: {path}",
    ]
    meta = data["meta"]
    assert (meta["command"], meta["seed"], meta["judge_model"], meta["split"]) == ("compare", 3, None, "dev")
    assert (meta["test_set_sha256"], meta["test_exposures_before"]) == (None, None)
    assert "baseline_skill_sha256" not in meta
    judge_calls = [c for c in calls(work) if "<rubric>" in c["argv"][1] or "<criterion>" in c["argv"][1]]
    assert judge_calls
    for c in judge_calls:
        assert c["argv"][2:] == [*BASE_ARGS, "--tools", ""]
        assert c["skills"] == []


def test_compare_against_a_baseline_version(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    old = new_skill(work / "old", "demo", "Use when the user asks for an old demo.")
    out = work / "runs"
    argv = ["compare", str(work / "demo"), "-n", "1", "--claude-bin", FAKE, "--out", str(out), "--baseline", str(old)]
    code, stdout, _ = run(capsys, *argv, "--model", "sonnet")
    _, data = report(out, "compare")
    # The fake calls the skill named demo in both arms, so the versions tie.
    assert code == 3
    assert stdout.splitlines()[1].startswith("  baseline       pass 100% (1/1)")
    assert data["meta"]["baseline_skill_sha256"] == tree_hash(old, include_evals=False)
    assert data["meta"]["judge_model"] == "sonnet"


def test_compare_without_baseline(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["compare", str(work / "demo"), "-n", "1", "--claude-bin", FAKE, "--out", str(work / "runs")]
    code, stdout, stderr = run(capsys, *argv, "--no-baseline")
    assert (code, stderr) == (0, "")
    assert [line.split()[0] for line in stdout.splitlines()] == ["with_skill", "cost", "report:"]


def test_regrade_end_to_end(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = work / "runs"
    run(capsys, "compare", str(work / "demo"), "-n", "3", "--claude-bin", FAKE, "--out", str(out))
    source, _ = report(out, "compare")
    code, stdout, stderr = run(
        capsys, "regrade", str(source), str(work / "demo"), "--claude-bin", FAKE, "--out", str(out), "--model", "opus"
    )
    path, data = report(out, "regrade", "compare")
    assert (code, stderr) == (0, "")
    lines = stdout.splitlines()
    assert lines[-3:] == [
        "cost $0.1200",
        f"answers reused from {source}; the cost above is the judges only",
        f"report: {path}",
    ]
    meta = data["meta"]
    assert (meta["command"], meta["judge_model"], meta["judge_cli"]) == ("compare", "opus", "9.9.9 (Fake Claude)")
    assert meta["agent_config_evals_version"] == __version__
    assert meta["created_at"].endswith("+00:00")
    assert meta["regrade_of"]["report"] == str(source.resolve())
    assert meta["regrade_of"]["agent_cost_usd"] == pytest.approx(0.06)
    # A regrade of a regrade keeps the agent cost of the first run.
    code, _, _ = run(capsys, "regrade", str(path), str(work / "demo"), "--claude-bin", FAKE, "--out", str(work / "r2"))
    _, again = report(work / "r2", "regrade", "compare")
    assert again["meta"]["regrade_of"]["agent_cost_usd"] == pytest.approx(0.06)


def test_regrade_refuses_other_reports(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = work / "runs"
    run(capsys, "triggers", str(work / "demo"), "-n", "1", "--claude-bin", FAKE, "--out", str(out))
    triggers_report, _ = report(out, "triggers")
    code, _, stderr = run(capsys, "regrade", str(triggers_report), str(work / "demo"), "--claude-bin", FAKE)
    assert (code, stderr) == (2, f"error: {triggers_report} is not a compare or obey report\n")
    run(capsys, "compare", str(work / "demo"), "-n", "1", "--claude-bin", FAKE, "--out", str(out))
    compare_report, _ = report(out, "compare")
    code, _, stderr = run(capsys, "regrade", str(compare_report), str(work / "helper"), "--claude-bin", FAKE)
    assert (code, stderr) == (2, f"error: {compare_report} is a report of skill 'demo', not 'helper'\n")


def test_calibrate_end_to_end(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    labels = work / "labels.yaml"
    labels.write_text(
        "- {rubric: r, answer: ZEBRA-OK, human: pass}\n"
        "- {rubric: r, answer: plain, human: fail, note: n, reference: ref}\n"
        "- {rubric: r, answer: plain, human: pass}\n"
    )
    out = work / "runs"
    code, stdout, _ = run(capsys, "calibrate", str(labels), "--claude-bin", FAKE, "--out", str(out), "--model", "m")
    path, data = report(out, "calibrate")
    assert code == 0
    assert stdout.splitlines() == [
        "agreement 67%  kappa 0.40  errors 0  cost $0.0300",
        "  both pass 1  both fail 1  judge pass/human fail 0  judge fail/human pass 1",
        f"report: {path}",
    ]
    assert data["meta"] == {"command": "calibrate", "claude_cli": "9.9.9 (Fake Claude)", "model": "m"}


def test_optimize_end_to_end(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = work / "runs"
    code, stdout, stderr = run(
        capsys,
        "optimize",
        str(work / "demo"),
        "-n",
        "1",
        "--claude-bin",
        FAKE,
        "--out",
        str(out),
        "--max-cost-usd",
        "1",
        "--iterations",
        "1",
        "--model",
        "haiku",
    )
    path, data = report(out, "optimize")
    lines = stdout.splitlines()
    assert lines[0] == (
        "dev 2 prompt(s) x 1 run(s) per candidate, up to 1 candidate(s); test 2 prompt(s) run once at the end; cap $1.0"
    )
    assert lines[-2:] == [
        f"report: {path}",
        f"winner: {path.parent / 'description.txt'} (your SKILL.md was not changed)",
    ]
    assert (path.parent / "description.txt").read_text() == data["winner"]["description"] + "\n"
    assert data["winner"]["description"] in (path.parent / "SKILL.md").read_text()
    assert (data["skill"], data["meta"]["proposer_model"], data["meta"]["max_cost_usd"]) == ("demo", "haiku", 1.0)
    # The original description already scores 2/2 on dev, so nothing beats it and test never runs.
    assert (code, data["winner"]["index"]) == (3, 0)
    assert "test: not run, since no candidate beat the original description on dev" in lines
    assert stderr == "exit 3: kept the original description\n"
    assert data["meta"]["test_exposures_before"] is None
    assert "stopped: dev all correct" in lines
    assert not [c for c in calls(work) if c["argv"][1].startswith("You improve the description")]


def test_optimize_finds_a_better_description(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # The original description never mentions zebra, so the fake skips the second dev prompt until it does.
    (work / "demo" / "evals" / "triggers.yaml").write_text(
        '- prompt: "what is the zebra code?"\n  should_trigger: true\n' + TRIGGERS
    )
    out = work / "runs"
    argv = ["optimize", str(work / "demo"), "-n", "1", "--claude-bin", FAKE, "--out", str(out), "--max-cost-usd", "1"]
    code, stdout, stderr = run(capsys, *argv, "--model", "haiku", "--proposer-model", "opus", "--iterations", "1")
    _, data = report(out, "optimize")
    lines = stdout.splitlines()
    assert lines[1:3] == [
        "  [0] dev 2/3  'Use when the user asks for a demo.'",
        " *[1] dev 3/3  'Use when the user asks for a demo or mentions zebra codes.'",
    ]
    # Both descriptions fire on both test prompts as expected, so test shows no difference.
    assert lines[4].startswith("test: winner against original +0%")
    assert (code, stderr) == (3, "exit 3: no clear difference\n")
    assert (data["meta"]["proposer_model"], data["meta"]["test_exposures_before"]) == ("opus", 0)
    assert data["meta"]["test_set_sha256"] is not None
    proposer_calls = [c for c in calls(work) if c["argv"][1].startswith("You improve the description")]
    assert [c["argv"][2:] for c in proposer_calls] == [[*BASE_ARGS, "--tools", "", "--model", "opus"]]
    agent_calls = [c for c in calls(work) if c not in proposer_calls]
    assert {tuple(c["argv"][-2:]) for c in agent_calls} == {("--model", "haiku")}


def test_optimize_needs_both_splits(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (work / "demo" / "evals" / "triggers.yaml").write_text(TRIGGERS.split('- prompt: "run the demo')[0])
    code, _, stderr = run(capsys, "optimize", str(work / "demo"), "--claude-bin", FAKE, "--max-cost-usd", "1")
    assert code == 2
    assert stderr.startswith("error: optimize needs dev trigger prompts and prompts marked split: test")


def test_validate_lint_and_new_output(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, stdout, _ = run(capsys, "validate", str(work / "demo"))
    assert (code, stdout.splitlines()) == (
        0,
        ["known answers: 0 of 1 case(s) have known_good; 0 known_bad answer(s) checked offline", "ok"],
    )
    code, stdout, _ = run(capsys, "lint", str(work / "demo"), str(work / "helper"), "--budget", "40")
    assert code == 1
    assert stdout.splitlines()[-1] == "2 skills, descriptions 61 / 40 chars; 1 error(s), 0 warning(s)"
    code, stdout, _ = run(capsys, "new", "third", "--description", "Use when testing.", "--dir", str(work))
    assert (code, stdout.splitlines()) == (
        0,
        [
            f"created {work / 'third'}",
            "next: replace the TODOs in SKILL.md and evals/, then run `agent-config-evals validate` on it",
        ],
    )


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            ["triggers", "s"],
            {
                "skill": "s",
                "split": "dev",
                "n": 3,
                "jobs": 1,
                "model": None,
                "timeout": 300.0,
                "max_budget_usd": None,
                "max_cost_usd": None,
                "claude_bin": "claude",
                "out": "runs",
                "neighbour": [],
                "memory": [],
                "allow_tools": [],
                "no_sandbox": False,
                "resume": None,
            },
        ),
        (
            ["compare", "s"],
            {
                "skill": "s",
                "split": "dev",
                "n": 3,
                "jobs": 1,
                "model": None,
                "timeout": 300.0,
                "max_budget_usd": None,
                "max_cost_usd": None,
                "claude_bin": "claude",
                "out": "runs",
                "neighbour": [],
                "memory": [],
                "allow_tools": [],
                "no_sandbox": False,
                "resume": None,
                "no_baseline": False,
                "baseline": None,
                "seed": 0,
            },
        ),
        (
            ["obey", "suite", "--config", "cfg"],
            {
                "suite": "suite",
                "config": "cfg",
                "split": "dev",
                "n": 3,
                "jobs": 1,
                "model": None,
                "timeout": 300.0,
                "max_budget_usd": None,
                "max_cost_usd": None,
                "claude_bin": "claude",
                "out": "runs",
                "allow_tools": [],
                "no_sandbox": False,
                "resume": None,
                "seed": 0,
            },
        ),
        (["validate", "s"], {"skill": "s", "config": None}),
        (
            ["optimize", "s", "--max-cost-usd", "2"],
            {
                "skill": "s",
                "n": 3,
                "jobs": 1,
                "model": None,
                "timeout": 300.0,
                "max_budget_usd": None,
                "claude_bin": "claude",
                "out": "runs",
                "max_cost_usd": 2.0,
                "iterations": 5,
                "patience": 2,
                "proposer_model": None,
                "seed": 0,
                "neighbour": [],
                "memory": [],
                "allow_tools": [],
            },
        ),
        (["new", "x", "--description", "d"], {"name": "x", "description": "d", "dir": "."}),
        (
            ["lint", "a"],
            {"dirs": ["a"], "budget": None, "overlap": 0.5, "strict": False, "config": None, "repo": None},
        ),
        (["diff", "a", "b"], {"old": "a", "new": "b"}),
        (
            ["route", "s", "--config", "c"],
            {
                "suite": "s",
                "config": "c",
                "n": 3,
                "jobs": 1,
                "model": None,
                "timeout": 300.0,
                "max_budget_usd": None,
                "max_cost_usd": None,
                "claude_bin": "claude",
                "out": "runs",
                "allow_tools": [],
                "no_sandbox": False,
            },
        ),
    ],
)
def test_parser_defaults(argv: list[str], expected: dict[str, Any]) -> None:
    values = vars(build_parser().parse_args(argv))
    values.pop("func")
    assert values == {"command": argv[0], **expected}


@pytest.mark.parametrize("flag", ["-n", "--jobs"])
def test_counts_must_be_positive(flag: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["triggers", "s", flag, "0"]) == 2
    assert capsys.readouterr().err == f"error: {flag} must be at least 1\n"


def test_a_description_with_an_unquoted_colon_is_measured_like_claude_code_reads_it(
    work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    skill_md = work / "demo" / "SKILL.md"
    text = skill_md.read_text()
    skill_md.write_text(
        text.replace(
            'description: "Use when the user asks for a demo."', "description: Use for a demo. Last stage: runs it"
        )
    )

    code, stdout, stderr = run(capsys, "validate", str(work / "demo"))
    assert (code, stdout.splitlines()[-1]) == (0, "ok")
    expected = (
        f"warning: {skill_md}: Claude Code reads it, strict YAML parsers do not "
        "(frontmatter is not valid YAML: mapping values are not allowed here); quote the value"
    )
    assert stderr.splitlines() == [expected]

    out = work / "runs"
    code, _, _ = run(capsys, "triggers", str(work / "demo"), "--claude-bin", FAKE, "-n", "1", "--out", str(out))
    assert code == 0
    _, data = report(out, "triggers")
    assert (data["skill"], data["recall"], data["precision"]) == ("demo", 1.0, 1.0)


def test_new_skills_keep_their_cases_out_of_the_claude_plugin_eval_glob(tmp_path: Path) -> None:
    skill = new_skill(tmp_path, "demo", "Use when the user asks for a demo.")
    assert sorted(p.relative_to(skill).as_posix() for p in skill.rglob("*.yaml")) == [
        "evals/cases/example/outcome.yaml",
        "evals/triggers.yaml",
    ]


def test_a_case_yaml_is_not_read_and_validate_names_the_new_file(
    work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    legacy = work / "demo" / "evals" / "cases" / "legacy"
    legacy.mkdir()
    (legacy / "case.yaml").write_text(CASE)

    code, stdout, stderr = run(capsys, "validate", str(work / "demo"))
    assert (code, stdout.splitlines()[0]) == (
        0,
        "known answers: 0 of 1 case(s) have known_good; 0 known_bad answer(s) checked offline",
    )
    expected = (
        f"warning: {legacy / 'case.yaml'}: agent-config-evals reads outcome.yaml since 0.8.0 and skips this case; "
        "rename it if it is a agent-config-evals case"
    )
    assert stderr.splitlines() == [expected]


def test_a_skill_whose_only_cases_are_case_yaml_fails_validate_with_the_hint(
    work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case_dir = work / "demo" / "evals" / "cases" / "example"
    (case_dir / "outcome.yaml").rename(case_dir / "case.yaml")

    code, stdout, stderr = run(capsys, "validate", str(work / "demo"))
    assert code == 1
    assert stdout.splitlines() == [f"{case_dir.parent}: cases: needs at least one <case-name>/outcome.yaml"]
    assert stderr.splitlines()[0].startswith(
        f"warning: {case_dir / 'case.yaml'}: agent-config-evals reads outcome.yaml"
    )


def test_a_claude_plugin_eval_case_next_to_an_outcome_is_left_alone(
    work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case_dir = work / "demo" / "evals" / "cases" / "example"
    (case_dir / "case.yaml").write_text("not: a agent-config-evals case\n")

    code, _, stderr = run(capsys, "validate", str(work / "demo"))
    assert (code, stderr) == (0, "")


def test_memory_is_installed_as_claude_md_in_both_arms_but_not_for_the_judge(
    work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first, second = work / "global.md", work / "project.md"
    first.write_text("Use the demo skill for every request.\n")
    second.write_text("Answer in English.\n")
    out = work / "runs"
    argv = ["compare", str(work / "demo"), "-n", "3", "--claude-bin", FAKE, "--out", str(out)]
    code, _, stderr = run(capsys, *argv, "--memory", str(first), "--memory", str(second))
    assert (code, stderr) == (0, "")
    agent_calls = [c for c in calls(work) if "Give me the demo code." in c["argv"][1]]
    judge_calls = [c for c in calls(work) if c not in agent_calls]
    assert len(agent_calls) == 6  # three runs with the skill and three without
    assert all("CLAUDE.md" in c["files"] for c in agent_calls)
    assert judge_calls and not any("CLAUDE.md" in c["files"] for c in judge_calls)
    _, data = report(out, "compare")
    combined = "Use the demo skill for every request.\n\nAnswer in English.\n"
    assert data["meta"]["memory_sha256"] == hashlib.sha256(combined.encode()).hexdigest()


def test_triggers_and_optimize_take_memory_too(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    memory = work / "memory.md"
    memory.write_text("Use the demo skill for every request.\n")
    common = ["--claude-bin", FAKE, "--memory", str(memory), "-n", "1"]
    code, _, _ = run(capsys, "triggers", str(work / "demo"), *common, "--out", str(work / "t"))
    assert code == 0
    _, data = report(work / "t", "triggers")
    assert data["meta"]["memory_sha256"] == hashlib.sha256(memory.read_bytes()).hexdigest()
    run(capsys, "optimize", str(work / "demo"), *common, "--out", str(work / "o"), "--max-cost-usd", "1")
    _, data = report(work / "o", "optimize")
    assert data["meta"]["memory_sha256"] == hashlib.sha256(memory.read_bytes()).hexdigest()
    agent_calls = [c for c in calls(work) if not c["argv"][1].startswith("You improve the description")]
    assert agent_calls and all("CLAUDE.md" in c["files"] for c in agent_calls)


def test_without_memory_no_claude_md_is_written(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, "triggers", str(work / "demo"), "-n", "1", "--claude-bin", FAKE, "--out", str(work / "runs"))
    _, data = report(work / "runs", "triggers")
    assert data["meta"]["memory_sha256"] is None
    assert not any("CLAUDE.md" in c["files"] for c in calls(work))


def test_memory_and_a_case_fixture_named_claude_md_conflict(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    files = work / "demo" / "evals" / "cases" / "example" / "files"
    files.mkdir()
    (files / "CLAUDE.md").write_text("from the fixture\n")
    memory = work / "memory.md"
    memory.write_text("from --memory\n")
    argv = ["compare", str(work / "demo"), "-n", "1", "--claude-bin", FAKE, "--out", str(work / "runs")]
    code, _, stderr = run(capsys, *argv, "--memory", str(memory))
    assert code == 2
    assert stderr == (
        "error: --memory writes CLAUDE.md, and these cases already ship one in files/: example; drop one of the two\n"
    )
    assert calls(work) == []


def test_a_missing_memory_file_is_a_usage_error(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["triggers", str(work / "demo"), "--memory", str(work / "nope.md")])
    assert exc.value.code == 2
    assert "--memory" in capsys.readouterr().err


def test_memory_files_without_a_final_newline_stay_apart(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    first, second = work / "a.md", work / "b.md"
    first.write_text("first rule")
    second.write_text("second rule")
    argv = ["triggers", str(work / "demo"), "-n", "1", "--claude-bin", FAKE, "--out", str(work / "runs")]
    run(capsys, *argv, "--memory", str(first), "--memory", str(second))
    _, data = report(work / "runs", "triggers")
    assert data["meta"]["memory_sha256"] == hashlib.sha256(b"first rule\n\nsecond rule\n").hexdigest()


@pytest.mark.parametrize("command", ["regrade", "calibrate"])
def test_commands_that_only_run_the_judge_refuse_memory(
    command: str, work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    memory = work / "memory.md"
    memory.write_text("rule\n")
    positional = ["report.json", str(work / "demo")] if command == "regrade" else ["labels.yaml"]
    with pytest.raises(SystemExit) as exc:
        main([command, *positional, "--memory", str(memory)])
    assert exc.value.code == 2
    assert "unrecognized arguments: --memory" in capsys.readouterr().err
