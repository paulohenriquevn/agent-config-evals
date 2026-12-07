"""`obey`: is each configuration file followed, and does the behaviour depend on it?"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from agent_config_evals import __version__, stats
from agent_config_evals.agent_config import AgentConfig, load_agent_config
from agent_config_evals.cli import (
    _config,
    above_alpha,
    build_parser,
    exact_test_line,
    main,
    obey_exit_code,
    print_compare,
    print_obey,
)
from agent_config_evals.evals import run_obey
from agent_config_evals.runner import ClaudeRunner, RunConfig
from agent_config_evals.spec import Check, OutcomeCase, load_suite, validate_suite
from agent_config_evals.stream import RunRecord

FAKE = str(Path(__file__).parent / "fake_claude.py")
RULE = "Switch and create branches with `git switch`. Never run `git checkout`.\n"
BRANCH_CASE = """\
prompt: "Create a branch called feature-login and move to it."
artifact: CLAUDE.md
checks:
  - command: "git switch (-c|--create) feature-login"
  - not_command: "git checkout"
"""


def write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def bash(command: str) -> RunRecord:
    return RunRecord(
        final_text="done", tools_used=["Bash"], tool_calls=[{"name": "Bash", "input": {"command": command}}]
    )


class FakeConfigRunner:
    """Uses `git switch` only when CLAUDE.md is installed, and records how each run was set up."""

    def __init__(self, obeys_without: bool = False, errors_without: bool = False) -> None:
        self.calls: list[tuple[str, str | None]] = []
        self.captures: list[tuple[str, ...]] = []
        self.obeys_without, self.errors_without = obeys_without, errors_without

    def run_config(
        self,
        prompt: str,
        config: AgentConfig,
        without: str | None = None,
        files: Path | None = None,
        capture: tuple[str, ...] = (),
    ) -> RunRecord:
        self.calls.append((prompt, without))
        self.captures.append(capture)
        if without is not None and self.errors_without:
            return RunRecord(is_error=True, error="timeout")
        obeys = without is None or self.obeys_without
        return bash("git switch -c feature-login" if obeys else "git checkout -b feature-login")


@pytest.fixture
def config(tmp_path: Path) -> AgentConfig:
    return load_agent_config(write(tmp_path / "config", {"CLAUDE.md": RULE, ".claude/rules/style.md": "Use tabs.\n"}))


def branch_case(name: str = "branch", artifact: str = "CLAUDE.md") -> OutcomeCase:
    checks = [Check("command", "git switch"), Check("not_command", "git checkout")]
    return OutcomeCase(name, f"create the branch for {name}", checks, artifact=artifact)


# --- the two arms ----------------------------------------------------------------------------------


def test_obey_runs_each_case_with_the_full_configuration_and_without_its_artifact(config: AgentConfig) -> None:
    runner = FakeConfigRunner()
    cases = [branch_case("a", "CLAUDE.md"), branch_case("b", ".claude/rules/style.md")]

    run_obey(config, cases, runner, None, n=2)

    assert runner.calls == [
        # Case by case: a run stopped by a cost cap then leaves whole cases.
        ("create the branch for a", None),
        ("create the branch for a", None),
        ("create the branch for a", "CLAUDE.md"),
        ("create the branch for a", "CLAUDE.md"),
        ("create the branch for b", None),
        ("create the branch for b", None),
        ("create the branch for b", ".claude/rules/style.md"),
        ("create the branch for b", ".claude/rules/style.md"),
    ]


def test_config_arms_differ_only_by_the_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Through the real runner: what the agent finds in its working directory in each arm."""
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(tmp_path / "log.jsonl"))
    config = load_agent_config(
        write(tmp_path / "config", {"CLAUDE.md": RULE, ".claude/rules/style.md": "Use tabs.\n", "AGENTS.md": "x\n"})
    )
    fixtures = write(tmp_path / "fixtures", {"src/app.py": "x = 1\n"})
    runner = ClaudeRunner(RunConfig(claude_bin=FAKE))

    runner.run_config("list the branch", config, None, fixtures)
    runner.run_config("list the branch", config, ".claude/rules/style.md", fixtures)

    with_all, without_rule = (json.loads(line)["tree"] for line in (tmp_path / "log.jsonl").read_text().splitlines())
    assert with_all == [".claude/rules/style.md", "AGENTS.md", "CLAUDE.md", "src/app.py"]
    assert without_rule == ["AGENTS.md", "CLAUDE.md", "src/app.py"]


def test_obey_asks_for_the_files_its_checks_read(config: AgentConfig) -> None:
    runner = FakeConfigRunner()
    case = OutcomeCase("c", "p", [Check("file_exists", "a.txt", path="a.txt")], artifact="CLAUDE.md")

    run_obey(config, [case], runner, None, n=1)

    assert runner.captures == [("a.txt",), ("a.txt",)]


def test_obey_refuses_an_artifact_the_configuration_does_not_have(config: AgentConfig) -> None:
    with pytest.raises(ValueError, match=r"case branch: artifact AGENTS.md is not in the configuration"):
        run_obey(config, [branch_case(artifact="AGENTS.md")], FakeConfigRunner(), None, n=1)


def test_obey_refuses_a_case_without_an_artifact(config: AgentConfig) -> None:
    case = OutcomeCase("plain", "p", [Check("contains", "x")])

    with pytest.raises(ValueError, match=r"case plain: no artifact"):
        run_obey(config, [case], FakeConfigRunner(), None, n=1)


# --- the report ------------------------------------------------------------------------------------


def test_obey_reports_rate_and_difference(config: AgentConfig) -> None:
    report = run_obey(config, [branch_case()], FakeConfigRunner(), None, n=3)

    (artifact,) = report.to_dict()["artifacts"]
    assert artifact["artifact"] == "CLAUDE.md"
    assert (artifact["obeyed"], artifact["runs"], artifact["obedience"]) == (3, 3, 1.0)
    assert artifact["obedience_ci95"]["low"] == pytest.approx(0.4385, abs=1e-4)
    assert artifact["obedience_ci95"]["high"] == 1.0
    assert (artifact["without_artifact"]["operational_pass_rate"], artifact["without_artifact"]["admitted"]) == (0.0, 3)
    assert artifact["with_artifact"]["name"] == "with_artifact"
    assert artifact["without_artifact"]["name"] == "without_artifact"
    assert (artifact["difference"]["value"], artifact["difference"]["ci95_low"]) == (1.0, 1.0)
    assert artifact["verdict"] == "helps"
    assert artifact["cases"] == ["branch"]
    assert report.verdict == "helps"
    assert obey_exit_code(report) == 0


def test_a_rule_the_agent_follows_anyway_shows_no_clear_difference(config: AgentConfig) -> None:
    """Obeyed in both arms: the file is followed, and removing it would change nothing."""
    report = run_obey(config, [branch_case()], FakeConfigRunner(obeys_without=True), None, n=3)

    (artifact,) = report.to_dict()["artifacts"]
    assert (artifact["obedience"], artifact["without_artifact"]["operational_pass_rate"]) == (1.0, 1.0)
    assert artifact["verdict"] == "no clear difference"
    assert obey_exit_code(report) == 3


def test_cases_are_grouped_by_artifact_in_the_order_they_first_appear(config: AgentConfig) -> None:
    cases = [
        branch_case("a", ".claude/rules/style.md"),
        branch_case("b", "CLAUDE.md"),
        branch_case("c", ".claude/rules/style.md"),
    ]

    report = run_obey(config, cases, FakeConfigRunner(), None, n=3)

    data = report.to_dict()
    assert [(a["artifact"], a["cases"], a["runs"]) for a in data["artifacts"]] == [
        (".claude/rules/style.md", ["a", "c"], 6),
        ("CLAUDE.md", ["b"], 3),
    ]
    assert (data["n"], data["seed"], data["verdict"]) == (3, 0, "helps")
    assert data["cost_usd"] == 0.0
    assert set(data["artifacts"][0]) == {
        "artifact", "cases", "cost_usd", "difference", "fingerprints", "obedience", "obedience_ci95", "obeyed",
        "pairwise", "runs", "verdict", "with_artifact", "without_artifact",
    }  # fmt: skip
    assert set(data["artifacts"][0]["fingerprints"]) == {"a", "c"}


class WorseWithStyleRule(FakeConfigRunner):
    """The style rule makes the agent disobey; CLAUDE.md makes it obey."""

    def run_config(
        self,
        prompt: str,
        config: AgentConfig,
        without: str | None = None,
        files: Path | None = None,
        capture: tuple[str, ...] = (),
    ) -> RunRecord:
        if prompt.endswith("style"):
            return bash("git switch -c x" if without is not None else "git checkout -b x")
        return super().run_config(prompt, config, without, files, capture)


def test_the_overall_verdict_is_the_worst_one(config: AgentConfig) -> None:
    cases = [branch_case("memory", "CLAUDE.md"), branch_case("style", ".claude/rules/style.md")]

    report = run_obey(config, cases, WorseWithStyleRule(), None, n=3)

    assert [a["verdict"] for a in report.to_dict()["artifacts"]] == ["helps", "hurts"]
    assert report.verdict == "hurts"
    assert obey_exit_code(report) == 4


def test_helps_and_inconclusive_together_are_inconclusive(config: AgentConfig) -> None:
    class Mixed(FakeConfigRunner):
        def run_config(self, prompt: str, *args: Any, **kwargs: Any) -> RunRecord:
            self.obeys_without = prompt.endswith("style")
            return super().run_config(prompt, *args, **kwargs)

    cases = [branch_case("memory", "CLAUDE.md"), branch_case("style", ".claude/rules/style.md")]

    report = run_obey(config, cases, Mixed(), None, n=3)

    assert [a["verdict"] for a in report.to_dict()["artifacts"]] == ["helps", "no clear difference"]
    assert report.verdict == "no clear difference"
    assert obey_exit_code(report) == 3


class ReversedCases(FakeConfigRunner):
    """Obeys only with the artifact, except in a case named reversed, where it obeys only without it."""

    def run_config(self, prompt: str, config: AgentConfig, without: str | None = None, *args: Any) -> RunRecord:
        obeys = (without is None) != prompt.endswith("reversed")
        return bash("git switch -c x" if obeys else "git checkout -b x")


def mostly_obeyed(artifact: str, cases: int = 8) -> list[OutcomeCase]:
    """Cases about `artifact` where the last one goes the other way."""
    names = [f"{artifact}-{index}" for index in range(cases - 1)] + [f"{artifact}-reversed"]
    return [branch_case(name, artifact) for name in names]


def test_a_verdict_alone_has_to_survive_the_other_artifacts_judged_with_it(tmp_path: Path) -> None:
    rules = [f".claude/rules/{name}.md" for name in ("a", "b", "c")]
    config = load_agent_config(write(tmp_path / "three", {"CLAUDE.md": RULE, **dict.fromkeys(rules, "Use tabs.\n")}))

    alone = run_obey(config, mostly_obeyed(rules[0]), ReversedCases(), None, n=3)
    together = run_obey(config, [case for rule in rules for case in mostly_obeyed(rule)], ReversedCases(), None, n=3)

    (single,) = alone.to_dict()["artifacts"]
    assert (single["verdict"], single["difference"]["p_value_holm"]) == ("helps", None)
    assert single["difference"]["p_value"] == pytest.approx(0.0226, abs=0.006)
    assert single["difference"]["ci95_low"] > 0
    for artifact in together.to_dict()["artifacts"]:
        assert artifact["difference"]["ci95_low"] > 0
        assert artifact["difference"]["p_value_holm"] == pytest.approx(3 * artifact["difference"]["p_value"])
        assert artifact["verdict"] == "no clear difference"
        # The estimate is for one comparison, so a verdict the adjustment took back gets none.
        assert artifact["difference"]["cases_needed"] is None
    assert (together.verdict, obey_exit_code(together)) == ("no clear difference", 3)
    assert (alone.artifacts[0].adjusted_away, together.artifacts[0].adjusted_away) == (False, True)


def test_obey_says_when_the_adjustment_took_a_verdict_back(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rules = [f".claude/rules/{name}.md" for name in ("a", "b", "c")]
    config = load_agent_config(write(tmp_path / "three", {"CLAUDE.md": RULE, **dict.fromkeys(rules, "Use tabs.\n")}))
    report = run_obey(config, [case for rule in rules for case in mostly_obeyed(rule)], ReversedCases(), None, n=3)

    print_obey(report)

    lines = capsys.readouterr().out.splitlines()
    adjusted = report.artifacts[0].p_value_holm
    assert adjusted is not None
    assert lines[1] == (
        "    the interval alone is clear; after Holm's adjustment for the 3 artifacts of this run the p-value is "
        f"{adjusted:.3f}, above 0.05"
    )
    assert not any("would settle" in line for line in lines)


def test_one_more_case_is_the_least_an_unclear_verdict_asks_for(config: AgentConfig) -> None:
    class HalfTheTime(FakeConfigRunner):
        """Obeys in every run with the file and in two of three without it, in each case."""

        def run_config(self, prompt: str, config: AgentConfig, without: str | None = None, *args: Any) -> RunRecord:
            self.calls.append((prompt, without))
            turn = sum(1 for seen in self.calls if seen == (prompt, without))
            return bash("git switch -c x" if without is None or turn != 2 else "git checkout -b x")

    report = run_obey(config, [branch_case(str(index)) for index in range(3)], HalfTheTime(), None, n=3)

    difference = report.to_dict()["artifacts"][0]["difference"]
    assert (difference["value"], report.verdict) == (pytest.approx(1 / 3), "no clear difference")
    # The estimate from these 3 cases is 3, which they have already failed to settle.
    assert difference["cases_needed"] == 4


def test_two_clear_artifacts_stay_clear_together(config: AgentConfig) -> None:
    cases = [branch_case("memory", "CLAUDE.md"), branch_case("style", ".claude/rules/style.md")]

    report = run_obey(config, cases, WorseWithStyleRule(), None, n=3)

    differences = [artifact["difference"] for artifact in report.to_dict()["artifacts"]]
    assert [d["p_value_holm"] for d in differences] == [0.0002, 0.0002]
    assert [d["p_value"] for d in differences] == [0.0001, 0.0001]


def test_an_unclear_difference_says_about_how_many_cases_would_settle_it(
    config: AgentConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    report = run_obey(config, mostly_obeyed("CLAUDE.md", cases=3), ReversedCases(), None, n=1)

    print_obey(report)

    # Differences 1, 1 and -1: mean 1/3, spread 8/9. ((1.96 + 0.8416) * sqrt(8/9) / (1/3)) squared is 62.8.
    difference = report.to_dict()["artifacts"][0]["difference"]
    assert (difference["paired_cases"], difference["cases_needed"]) == (3, 63)
    # One run per case, so the verdict is from the exact test: no swap of the arms brings the sum under 1.
    assert capsys.readouterr().out.splitlines()[1:] == [
        (
            "    fewer than 3 runs per case: the verdict is from an exact sign-flip test over 3 case(s), p = 1.0000; "
            "the interval is too narrow to judge by"
        ),
        "    about 63 cases like these would settle a difference of this size; it has 3",
        "verdict: no clear difference  cost $0.0000",
    ]


def test_a_verdict_or_no_difference_at_all_asks_for_no_more_cases(
    config: AgentConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    helps = run_obey(config, [branch_case()], FakeConfigRunner(), None, n=3)
    same = run_obey(config, [branch_case()], FakeConfigRunner(obeys_without=True), None, n=3)

    print_obey(helps)
    print_obey(same)

    assert helps.to_dict()["artifacts"][0]["difference"]["cases_needed"] is None
    assert same.to_dict()["artifacts"][0]["difference"]["cases_needed"] is None
    assert "would settle" not in capsys.readouterr().out


def test_an_arm_where_every_run_errored_is_an_infrastructure_failure(config: AgentConfig) -> None:
    report = run_obey(config, [branch_case()], FakeConfigRunner(errors_without=True), None, n=2)

    assert obey_exit_code(report) == 5


def test_obey_judges_a_preference_blind(config: AgentConfig) -> None:
    case = OutcomeCase(
        "c", "p", [Check("command", "git switch")], preference="Prefer git switch.", artifact="CLAUDE.md"
    )
    asked: list[tuple[str, str, str]] = []

    def pair_judge(criterion: str, a: str, b: str, reference: str | None = None) -> tuple[str, str, float]:
        asked.append((criterion, a, b))
        return "tie", "the same answer", 0.25

    report = run_obey(config, [case], FakeConfigRunner(), None, n=1, pair_judge=pair_judge)

    (artifact,) = report.to_dict()["artifacts"]
    assert asked == [("Prefer git switch.", "done", "done"), ("Prefer git switch.", "done", "done")]
    assert [(p["case"], p["ties"]) for p in artifact["pairwise"]] == [("c", 1)]
    assert report.cost_usd == 0.5


# --- the suite files -------------------------------------------------------------------------------


def suite_with(tmp_path: Path, body: str = BRANCH_CASE, name: str = "branch") -> Path:
    return write(tmp_path / "suite", {f"cases/{name}/outcome.yaml": body})


def test_load_suite_reads_the_artifact_of_each_case(tmp_path: Path) -> None:
    suite = suite_with(tmp_path)
    write(suite, {"cases/branch/files/README.md": "fixture\n"})

    (case,) = load_suite(suite)

    assert (case.name, case.artifact, case.split) == ("branch", "CLAUDE.md", "dev")
    assert case.checks == [
        Check("command", "git switch (-c|--create) feature-login"),
        Check("not_command", "git checkout"),
    ]
    assert case.files == suite / "cases" / "branch" / "files"


def test_validate_suite_accepts_the_example(tmp_path: Path, config: AgentConfig) -> None:
    assert validate_suite(suite_with(tmp_path), config) == []


@pytest.mark.parametrize(
    ("body", "field", "message"),
    [
        ('prompt: p\nchecks:\n  - contains: "x"\n', "artifact", "missing: the configuration file this case tests"),
        ('prompt: p\nartifact: ""\nchecks:\n  - contains: "x"\n', "artifact", "missing: the configuration file"),
        ('prompt: p\nartifact: 3\nchecks:\n  - contains: "x"\n', "artifact", "missing: the configuration file"),
        (
            'prompt: p\nartifact: README.md\nchecks:\n  - contains: "x"\n',
            "artifact",
            "README.md is not in the configuration; it has .claude/rules/style.md, CLAUDE.md",
        ),
        ('prompt: p\nartifact: CLAUDE.md\nchecks:\n  - matches: "x"\n', "checks[0]", "unknown check type 'matches'"),
        ("artifact: CLAUDE.md\nchecks:\n  - contains: x\n", "prompt", "missing"),
    ],
)
def test_validate_suite_reports(tmp_path: Path, config: AgentConfig, body: str, field: str, message: str) -> None:
    suite = suite_with(tmp_path, body)

    issues = validate_suite(suite, config)

    assert [(i.file, i.field) for i in issues] == [(str(suite / "cases" / "branch" / "outcome.yaml"), field)]
    assert issues[0].message.startswith(message)


def test_validate_suite_without_a_configuration_skips_the_artifact_lookup(tmp_path: Path) -> None:
    suite = suite_with(tmp_path, 'prompt: p\nartifact: README.md\nchecks:\n  - contains: "x"\n')

    assert validate_suite(suite, None) == []


def test_validate_suite_needs_a_case(tmp_path: Path) -> None:
    (tmp_path / "suite").mkdir()

    (issue,) = validate_suite(tmp_path / "suite", None)

    assert (issue.field, issue.message) == ("cases", "needs at least one <case-name>/outcome.yaml")


def test_validate_suite_refuses_fixtures_that_carry_configuration(tmp_path: Path, config: AgentConfig) -> None:
    """A CLAUDE.md in files/ would survive in the arm that is meant to run without it."""
    suite = suite_with(tmp_path)
    write(suite, {"cases/branch/files/CLAUDE.md": "another memory\n", "cases/branch/files/.claude/rules/x.md": "x\n"})

    issues = validate_suite(suite, config)

    assert [(i.file, i.field, i.message) for i in issues] == [
        (
            str(suite / "cases" / "branch" / "outcome.yaml"),
            "files",
            "holds .claude, CLAUDE.md: configuration belongs in --config, where each arm controls it",
        )
    ]


def test_an_artifact_key_in_a_skill_case_is_still_unknown(tmp_path: Path) -> None:
    from agent_config_evals.scaffold import new_skill
    from agent_config_evals.spec import validate

    skill_dir = new_skill(tmp_path, "demo", "Use when the user asks for a demo.")
    (skill_dir / "evals" / "cases" / "example" / "outcome.yaml").write_text(BRANCH_CASE)

    assert [i.field for i in validate(skill_dir)] == ["artifact"]


# --- the command -----------------------------------------------------------------------------------


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(tmp_path / "log.jsonl"))
    write(tmp_path / "config", {"CLAUDE.md": RULE})
    suite_with(tmp_path)
    return tmp_path


def obey(work: Path, *extra: str) -> list[str]:
    paths = [str(work / "suite"), "--config", str(work / "config"), "--out", str(work / "runs")]
    return ["obey", *paths, "--claude-bin", FAKE, *extra]


def stored(work: Path) -> tuple[Path, dict[str, Any]]:
    (path,) = (work / "runs").glob("*-obey/obey.json")
    return path, json.loads(path.read_text())


def test_obey_end_to_end(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(obey(work, "-n", "3", "--allow-tools", "Bash", "--model", "haiku"))

    out, err = capsys.readouterr()
    path, data = stored(work)
    assert (code, err) == (0, "")
    assert out.splitlines() == [
        "  CLAUDE.md  obeyed 100% (3/3)  without it 0% (0/3)  difference +100% [+100%, +100%]  verdict: helps",
        "verdict: helps  cost $0.0600",
        f"report: {path}",
    ]
    meta = data["meta"]
    assert (meta["command"], meta["claude_cli"], meta["models"]) == ("obey", "9.9.9 (Fake Claude)", ["fake-model"])
    assert meta["config_sha256"] == load_agent_config(work / "config").sha256()
    assert len(meta["suite_sha256"]) == 64
    assert (meta["n"], meta["seed"], meta["split"], meta["sandbox"]) == (3, 0, "dev", True)
    assert (meta["judge_model"], meta["allow_tools"]) == ("haiku", ["Bash"])
    assert (data["config"], data["verdict"]) == (str(work / "config"), "helps")
    runs = data["artifacts"][0]["with_artifact"]["runs"]
    assert runs[0]["tool_calls"] == [{"name": "Bash", "input": {"command": "git switch -c feature-login"}}]
    log = [json.loads(line) for line in (work / "log.jsonl").read_text().splitlines()]
    assert [entry["tree"] for entry in log] == [["CLAUDE.md"]] * 3 + [[]] * 3
    assert "--settings" in log[0]["argv"]


def test_obey_exits_3_when_the_rule_makes_no_difference(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (work / "config" / "CLAUDE.md").write_text("Be kind.\n")

    code = main(obey(work, "-n", "1"))

    out, _ = capsys.readouterr()
    assert code == 3
    assert out.splitlines()[:3] == [
        "  CLAUDE.md  obeyed 0% (0/1)  without it 0% (0/1)  difference +0% [+0%, +0%]  verdict: no clear difference",
        (
            "    fewer than 3 runs per case: the verdict is from an exact sign-flip test over 1 case(s), p = 1.0000; "
            "the interval is too narrow to judge by"
        ),
        "verdict: no clear difference  cost $0.0200",
    ]


def test_obey_names_every_problem_in_the_suite_and_runs_nothing(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    case = work / "suite" / "cases" / "branch" / "outcome.yaml"
    case.write_text('prompt: p\nartifact: AGENTS.md\nchecks:\n  - contains: "x"\n')

    code = main(obey(work))

    out, err = capsys.readouterr()
    assert code == 1
    assert out == f"{case}: artifact: AGENTS.md is not in the configuration; it has CLAUDE.md\n"
    assert err == "1 problem(s)\n"
    assert not (work / "log.jsonl").exists()


def test_obey_on_a_directory_with_no_configuration_is_invalid(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (work / "config" / "CLAUDE.md").unlink()

    code = main(obey(work))

    assert code == 1
    assert "no CLAUDE.md, AGENTS.md, rules, agents or skills found" in capsys.readouterr().err


def test_obey_with_no_case_in_the_split_is_a_usage_error(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(obey(work, "--split", "test"))

    assert code == 2
    assert capsys.readouterr().err == "error: no cases in split 'test'\n"


def test_obey_warns_when_a_tool_call_was_denied(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    case = work / "suite" / "cases" / "branch" / "outcome.yaml"
    case.write_text(BRANCH_CASE.replace("Create a branch", "With denied tools, create a branch"))

    main(obey(work, "-n", "1"))

    out = capsys.readouterr().out
    assert "    warning: 2 run(s) had a tool call denied; pass --allow-tools if the case needs that tool" in out


def test_no_sandbox_reaches_the_command_line(work: Path) -> None:
    main(obey(work, "-n", "1", "--allow-tools", "Bash", "--no-sandbox"))

    log = [json.loads(line) for line in (work / "log.jsonl").read_text().splitlines()]
    _, data = stored(work)
    assert all("--settings" not in entry["argv"] for entry in log)
    assert data["meta"]["sandbox"] is False


def test_validate_checks_a_suite_against_its_configuration(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["validate", str(work / "suite"), "--config", str(work / "config")])

    assert (code, capsys.readouterr().out) == (0, "1 case(s) over 1 artifact(s)\nok\n")


# --- the real CLI ----------------------------------------------------------------------------------

EXAMPLE = Path(__file__).parent.parent / "examples" / "git-conventions"


def test_the_bundled_example_is_a_valid_suite() -> None:
    assert validate_suite(EXAMPLE / "suite", load_agent_config(EXAMPLE / "config")) == []


@pytest.mark.live
@pytest.mark.skipif(
    not os.environ.get("AGENT_CONFIG_EVALS_LIVE"), reason="set AGENT_CONFIG_EVALS_LIVE=1 to run the real claude CLI"
)
def test_live_git_convention_is_followed_only_with_the_memory_file() -> None:
    config = load_agent_config(EXAMPLE / "config")
    runner = ClaudeRunner(RunConfig(model="haiku", allow_tools=("Bash",), max_budget_usd=0.5))

    # The agent sometimes runs `git switch` untold (2 of 10 runs on 2026-12-05), so one run per arm cannot
    # require the baseline to fail. Four can require that it fails at least once.
    report = run_obey(config, load_suite(EXAMPLE / "suite"), runner, None, n=4, workers=8)

    (artifact,) = report.artifacts
    assert artifact.without_skill is not None
    commands = [result.run.commands() for result in artifact.without_skill.results]
    assert artifact.with_skill.admitted == [True] * 4, [r.run.commands() for r in artifact.with_skill.results]
    assert False in artifact.without_skill.admitted, commands


# --- what reaches the runner, the judges and the report ----------------------------------------------


def test_obey_passes_the_case_files_and_the_seed(config: AgentConfig, tmp_path: Path) -> None:
    seen: list[Path | None] = []

    class Recording(FakeConfigRunner):
        def run_config(
            self,
            prompt: str,
            config: AgentConfig,
            without: str | None = None,
            files: Path | None = None,
            capture: tuple[str, ...] = (),
        ) -> RunRecord:
            seen.append(files)
            return super().run_config(prompt, config, without, files, capture)

    case = OutcomeCase("c", "create the branch", [Check("command", "git switch")], files=tmp_path, artifact="CLAUDE.md")

    report = run_obey(config, [case], Recording(), None, n=1, seed=7)

    assert seen == [tmp_path, tmp_path]
    assert (report.seed, report.artifacts[0].seed) == (7, 7)


def test_obey_grades_a_rubric_with_the_judge(config: AgentConfig) -> None:
    case = OutcomeCase("c", "create the branch", [Check("rubric", "Names the branch.")], artifact="CLAUDE.md")

    def judge(rubric: str, answer: str, reference: str | None = None) -> tuple[bool, str, float]:
        return True, f"graded {rubric}", 0.5

    report = run_obey(config, [case], FakeConfigRunner(), judge, n=1)

    (check,) = report.artifacts[0].with_skill.results[0].checks
    assert (check.passed, check.detail) == (True, "graded Names the branch.")
    assert report.cost_usd == 1.0


def test_the_real_runner_reads_files_back_in_a_configuration_run(tmp_path: Path, config: AgentConfig) -> None:
    fake = tmp_path / "claude"
    fake.write_text(
        '#!/bin/sh\necho hello > out.txt\necho \'{"type": "result", "subtype": "success", "result": "ok"}\'\n'
    )
    fake.chmod(0o755)

    record = ClaudeRunner(RunConfig(claude_bin=str(fake))).run_config("p", config, capture=("out.txt",))

    assert record.captured_files == {"out.txt": "hello\n"}


def test_obey_runs_the_judges_and_keeps_the_seed(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    case = work / "suite" / "cases" / "branch" / "outcome.yaml"
    case.write_text(BRANCH_CASE + '  - rubric: "Names the branch."\npreference: "Prefer the clearer answer."\n')

    code = main(obey(work, "-n", "1", "--seed", "7", "--model", "sonnet"))

    _, data = stored(work)
    (artifact,) = data["artifacts"]
    rubric = artifact["with_artifact"]["runs"][0]["checks"][-1]
    assert code == 3
    assert (rubric["type"], rubric["passed"], rubric["detail"]) == ("rubric", False, "checked for ZEBRA")
    assert [(p["case"], p["ties"], p["errors"]) for p in artifact["pairwise"]] == [("branch", 1, 0)]
    assert (data["seed"], data["meta"]["seed"], data["meta"]["judge_model"]) == (7, 7, "sonnet")
    assert data["meta"]["agent_config_evals_version"] == __version__
    assert data["meta"]["created_at"].endswith("+00:00")
    log = [json.loads(line) for line in (work / "log.jsonl").read_text().splitlines()]
    judge_calls = [
        entry["argv"] for entry in log if "<rubric>" in entry["argv"][1] or "<criterion>" in entry["argv"][1]
    ]
    assert len(judge_calls) == 4
    assert all(argv[argv.index("--tools") + 1] == "" for argv in judge_calls)


def test_obey_counts_the_runs_that_errored(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    case = work / "suite" / "cases" / "branch" / "outcome.yaml"
    case.write_text(BRANCH_CASE.replace("Create a branch", "crash"))

    code = main(obey(work, "-n", "1"))

    out = capsys.readouterr().out
    assert code == 5
    assert out.splitlines()[0] == (
        "  CLAUDE.md  obeyed 0% (0/1)  without it 0% (0/1)  difference +0% [+0%, +0%]"
        "  verdict: no clear difference  errors 2"
    )


def test_validate_names_the_problems_of_a_suite(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    case = work / "suite" / "cases" / "branch" / "outcome.yaml"
    case.write_text('prompt: p\nartifact: AGENTS.md\nchecks:\n  - contains: "x"\n')

    code = main(["validate", str(work / "suite"), "--config", str(work / "config")])

    out, err = capsys.readouterr()
    assert (code, err) == (1, "1 problem(s)\n")
    assert out == f"{case}: artifact: AGENTS.md is not in the configuration; it has CLAUDE.md\n"


def test_a_command_without_the_sandbox_flag_keeps_the_sandbox_on() -> None:
    args = build_parser().parse_args(["calibrate", "labels.yaml", "--allow-tools", "Bash"])

    assert not hasattr(args, "no_sandbox")
    assert _config(args).sandbox is True


def test_obey_requires_a_configuration(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["obey", "suite"])

    assert stopped.value.code == 2
    assert "the following arguments are required: --config" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("p_value", "text"), [(0.098, "0.098"), (0.0506, "0.051"), (0.0502, "0.0502"), (None, "not known")]
)
def test_a_p_value_above_the_line_is_printed_with_the_digits_that_show_it(p_value: float | None, text: str) -> None:
    assert above_alpha(p_value) == text


def test_cases_that_cancel_out_get_no_estimate_of_cases(
    config: AgentConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    passes = {"up": (3, 2), "down": (1, 2)}

    class CancelsOut(FakeConfigRunner):
        """One case gains a run with the file and the other loses one, so the difference is zero."""

        def run_config(self, prompt: str, config: AgentConfig, without: str | None = None, *args: Any) -> RunRecord:
            self.calls.append((prompt, without))
            turn = sum(1 for seen in self.calls if seen == (prompt, without))
            wanted = next(count for name, count in passes.items() if name in prompt)[0 if without is None else 1]
            return bash("git switch -c x" if turn <= wanted else "git checkout -b x")

    report = run_obey(config, [branch_case("up"), branch_case("down")], CancelsOut(), None, n=3)
    print_obey(report)

    difference = report.to_dict()["artifacts"][0]["difference"]
    assert (difference["value"], difference["cases_needed"]) == (0.0, None)
    assert "would settle" not in capsys.readouterr().out


@pytest.mark.parametrize(("cases", "expected", "p_value"), [(6, "helps", 2 / 64), (5, "no clear difference", 2 / 32)])
def test_with_one_run_per_case_the_verdict_needs_six_cases_that_agree(
    config: AgentConfig, capsys: pytest.CaptureFixture[str], cases: int, expected: str, p_value: float
) -> None:
    class ObeysOnlyWithTheFile(FakeConfigRunner):
        def run_config(self, prompt: str, config: AgentConfig, without: str | None = None, *args: Any) -> RunRecord:
            return bash("git switch -c x" if without is None else "git checkout -b x")

    report = run_obey(config, [branch_case(str(index)) for index in range(cases)], ObeysOnlyWithTheFile(), None, n=1)
    print_obey(report)

    difference = report.to_dict()["artifacts"][0]["difference"]
    assert (report.verdict, difference["p_value"], difference["test"]) == (
        expected,
        p_value,
        "exact paired sign-flip over cases",
    )
    # The interval is [+100%, +100%] in both: it is not what decides.
    assert (difference["ci95_low"], difference["ci95_high"]) == (1.0, 1.0)
    assert capsys.readouterr().out.splitlines()[1] == (
        f"    fewer than 3 runs per case: the verdict is from an exact sign-flip test over {cases} case(s), "
        f"p = {p_value:.4f}; the interval is too narrow to judge by"
    )
    assert difference["cases_needed"] == (None if expected == "helps" else 6)


def test_with_three_runs_per_case_the_report_names_the_interval_as_the_test(config: AgentConfig) -> None:
    report = run_obey(config, [branch_case("a")], FakeConfigRunner(), None, n=3)

    assert report.to_dict()["artifacts"][0]["difference"]["test"] == "bootstrap interval"


class ObeysOnlyWithTheFile(FakeConfigRunner):
    def run_config(self, prompt: str, config: AgentConfig, without: str | None = None, *args: Any) -> RunRecord:
        return bash("git switch -c x" if without is None else "git checkout -b x")


def test_with_one_run_the_adjustment_is_on_the_exact_test_and_not_on_the_interval(tmp_path: Path) -> None:
    rules = [f".claude/rules/{name}.md" for name in ("a", "b", "c")]
    config = load_agent_config(write(tmp_path / "three", {"CLAUDE.md": RULE, **dict.fromkeys(rules, "Use tabs.\n")}))

    def perfect(cases: int) -> list[OutcomeCase]:
        return [branch_case(f"{rule}-{index}", rule) for rule in rules for index in range(cases)]

    # Five perfect cases: the interval is [+100%, +100%], and the exact test gives no verdict to take back.
    five = run_obey(config, perfect(5), ObeysOnlyWithTheFile(), None, n=1)
    assert [(a.verdict, a.adjusted_away, a.p_value_holm) for a in five.artifacts] == [
        ("no clear difference", False, 3 * 2 / 32)
    ] * 3
    # Three p-values read together need 7 cases each: 3 * 2/64 is still over 5%.
    assert [a.cases_needed() for a in five.artifacts] == [7] * 3
    assert five.to_dict()["artifacts"][0]["difference"]["cases_needed"] == 7
    # Six: each is clear alone at 2/64, and three of them together are not.
    six = run_obey(config, perfect(6), ObeysOnlyWithTheFile(), None, n=1)
    assert [(a.verdict, a.adjusted_away, a.p_value_holm) for a in six.artifacts] == [
        ("no clear difference", True, 3 * 2 / 64)
    ] * 3
    # Eight: 3 * 2/256 is under 5%.
    eight = run_obey(config, perfect(8), ObeysOnlyWithTheFile(), None, n=1)
    assert [a.verdict for a in eight.artifacts] == ["helps"] * 3


def test_with_one_run_an_unclear_difference_asks_for_six_cases_at_least(config: AgentConfig) -> None:
    cases = [branch_case(str(index)) for index in range(4)]
    artifact = run_obey(config, cases, ObeysOnlyWithTheFile(), None, n=1).artifacts[0]

    # Four cases that agree: the estimate from their spread is under 6, and so is one more than they are.
    assert (artifact.verdict, artifact.p_value()) == ("no clear difference", 2 / 16)
    assert stats.cases_needed(artifact.paired()) < 5
    assert artifact.cases_needed() == 6


def test_compare_says_when_the_verdict_is_from_the_exact_test(
    config: AgentConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    report = run_obey(config, [branch_case(str(index)) for index in range(6)], ObeysOnlyWithTheFile(), None, n=1)

    print_compare(report.artifacts[0])

    assert capsys.readouterr().out.splitlines()[-2] == (
        "fewer than 3 runs per case: the verdict is from an exact sign-flip test over 6 case(s), p = 0.0312; "
        "the interval is too narrow to judge by"
    )


@pytest.mark.parametrize(("p_value", "shown"), [(2 / 2**20, "p under 0.0001"), (0.00006, "p = 0.0001")])
def test_a_p_value_too_small_for_four_digits_is_not_printed_as_zero(p_value: float, shown: str) -> None:
    assert exact_test_line(20, p_value) == (
        f"fewer than 3 runs per case: the verdict is from an exact sign-flip test over 20 case(s), {shown}; "
        "the interval is too narrow to judge by"
    )
