"""`route`: is the right subagent called, and is the right rule loaded?"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from agent_config_evals.agent_config import AgentConfig, load_agent_config
from agent_config_evals.cli import main
from agent_config_evals.evals import run_route
from agent_config_evals.runner import ClaudeRunner, RunConfig, build_command, read_instructions_log
from agent_config_evals.spec import RouteCase, load_routing, validate_routing
from agent_config_evals.stream import RunRecord, parse_stream

FAKE = str(Path(__file__).parent / "fake_claude.py")
AGENT = "---\nname: zebra-reporter\ndescription: Use for questions about the zebra-77 status code.\n---\nAnswer.\n"
SCOPED_RULE = '---\npaths:\n  - "src/**/*.py"\n---\nUse type hints.\n'
CONFIG = {
    "CLAUDE.md": "Be brief.\n",
    ".claude/agents/reporter.md": AGENT,
    ".claude/rules/python.md": SCOPED_RULE,
    ".claude/rules/always.md": "Use tabs.\n",
}
ROUTING = """\
- prompt: "What is the zebra-77 status code?"
  agent: zebra-reporter
  expected: true
- prompt: "How many stripes does a horse have?"
  agent: zebra-reporter
  expected: false
- prompt: "Read src/app.py and explain it."
  loads: .claude/rules/python.md
  expected: true
- prompt: "Explain what a linter is."
  loads: .claude/rules/python.md
  expected: false
"""


def write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def config(tmp_path: Path) -> AgentConfig:
    return load_agent_config(write(tmp_path / "config", CONFIG))


def delegated(agent: str, tool: str = "Agent") -> RunRecord:
    return RunRecord(tools_used=[tool], tool_calls=[{"name": tool, "input": {"subagent_type": agent}}], cost_usd=0.5)


def loaded(*paths: str) -> RunRecord:
    return RunRecord(instructions_loaded=[{"path": p, "reason": "session_start"} for p in paths], cost_usd=0.5)


class Scripted:
    """Answers each prompt with the next record of its script."""

    def __init__(self, script: dict[str, list[RunRecord]]) -> None:
        self.script = {prompt: list(records) for prompt, records in script.items()}
        self.calls: list[tuple[str, str | None]] = []
        self.files: list[Path | None] = []

    def run_config(
        self, prompt: str, config: AgentConfig, without: str | None = None, files: Path | None = None, *args: Any
    ) -> RunRecord:
        self.calls.append((prompt, without))
        self.files.append(files)
        return self.script[prompt].pop(0)


# --- what the stream and the hook say --------------------------------------------------------------


def test_agents_invoked_reads_the_subagent_of_each_delegation() -> None:
    lines = [
        json.dumps({"type": "assistant", "message": {"content": [block]}})
        for block in (
            {"type": "tool_use", "name": "Agent", "input": {"subagent_type": "zebra-reporter", "prompt": "x"}},
            {"type": "tool_use", "name": "Task", "input": {"subagent_type": "Explore"}},
            {"type": "tool_use", "name": "Agent", "input": {"prompt": "no type"}},
            {"type": "tool_use", "name": "Read", "input": {"subagent_type": "not-a-delegation"}},
        )
    ]

    assert parse_stream(lines).agents_invoked() == ["zebra-reporter", "Explore"]


def test_the_instructions_hook_is_passed_in_the_settings_next_to_the_sandbox(tmp_path: Path) -> None:
    log = tmp_path / "loads.jsonl"

    cmd = build_command("p", RunConfig(allow_tools=("Bash",)), instructions_log=log)

    settings = json.loads(cmd[cmd.index("--settings") + 1])
    assert settings["hooks"] == {
        "InstructionsLoaded": [{"hooks": [{"type": "command", "command": f"cat >> '{log}'; echo >> '{log}'"}]}]
    }
    assert settings["sandbox"]["enabled"] is True
    assert cmd.count("--settings") == 1


def test_no_hook_without_a_log(tmp_path: Path) -> None:
    assert "--settings" not in build_command("p", RunConfig())
    cmd = build_command("p", RunConfig(), instructions_log=tmp_path / "l")
    assert set(json.loads(cmd[cmd.index("--settings") + 1])) == {"hooks"}


def test_read_instructions_log_gives_paths_inside_the_run_directory(tmp_path: Path) -> None:
    workdir = tmp_path / "work"
    workdir.mkdir()
    log = tmp_path / "loads.jsonl"
    events = [
        {
            "hook_event_name": "InstructionsLoaded",
            "file_path": str(workdir / "CLAUDE.md"),
            "load_reason": "session_start",
        },
        {
            "hook_event_name": "InstructionsLoaded",
            "file_path": str(workdir / ".claude" / "rules" / "python.md"),
            "load_reason": "path_glob_match",
        },
        {"hook_event_name": "InstructionsLoaded", "file_path": "/etc/claude/CLAUDE.md", "load_reason": "session_start"},
        {"hook_event_name": "PreToolUse", "file_path": str(workdir / "ignored.md")},
        {"hook_event_name": "InstructionsLoaded"},
    ]
    log.write_text("\n\n".join(json.dumps(e) for e in events) + "\nnot json\n")

    assert read_instructions_log(log, workdir) == [
        {"path": "CLAUDE.md", "reason": "session_start"},
        {"path": ".claude/rules/python.md", "reason": "path_glob_match"},
        {"path": "/etc/claude/CLAUDE.md", "reason": "session_start"},
    ]


def test_read_instructions_log_without_a_file_is_empty(tmp_path: Path) -> None:
    assert read_instructions_log(tmp_path / "missing.jsonl", tmp_path) == []


def test_the_real_runner_records_loads_only_when_asked(tmp_path: Path, config: AgentConfig) -> None:
    recording = ClaudeRunner(RunConfig(claude_bin=FAKE, record_instructions=True))
    plain = ClaudeRunner(RunConfig(claude_bin=FAKE))

    record = recording.run_config("Read src/app.py and explain it.", config)

    assert record.instructions_loaded == [
        {"path": "CLAUDE.md", "reason": "session_start"},
        {"path": ".claude/rules/always.md", "reason": "session_start"},
        {"path": ".claude/rules/python.md", "reason": "path_glob_match"},
    ]
    assert recording.run_config("Explain what a linter is.", config).instructions_loaded == [
        {"path": "CLAUDE.md", "reason": "session_start"},
        {"path": ".claude/rules/always.md", "reason": "session_start"},
    ]
    assert plain.run_config("Read src/app.py and explain it.", config).instructions_loaded == []


# --- counting --------------------------------------------------------------------------------------


def test_route_counts_agent_calls(config: AgentConfig) -> None:
    cases = [
        RouteCase("ask the code", "agent", "zebra-reporter", True),
        RouteCase("ask about horses", "agent", "zebra-reporter", False),
    ]
    runner = Scripted(
        {
            "ask the code": [delegated("zebra-reporter"), delegated("Explore"), delegated("zebra-reporter", "Task")],
            "ask about horses": [RunRecord(), delegated("zebra-reporter"), RunRecord()],
        }
    )

    report = run_route(config, cases, runner, n=3)

    data = report.to_dict()
    assert [(p["hits"], p["runs"], p["rate"]) for p in data["prompts"]] == [(2, 3, 2 / 3), (1, 3, 1 / 3)]
    assert data["prompts"][0]["seen"] == {"zebra-reporter": 2, "Explore": 1}
    assert data["prompts"][0]["rate_ci95"]["low"] == pytest.approx(0.2077, abs=1e-4)
    # 2 right calls, 1 wrong call, 1 missed call.
    assert (data["precision"], data["recall"]) == (2 / 3, 2 / 3)
    assert data["targets"] == [{"kind": "agent", "target": "zebra-reporter", "precision": 2 / 3, "recall": 2 / 3}]
    assert runner.calls == [("ask the code", None)] * 3 + [("ask about horses", None)] * 3
    assert data["cost_usd"] == 2.0


def test_route_counts_rule_loads(config: AgentConfig) -> None:
    rule = ".claude/rules/python.md"
    cases = [RouteCase("read the module", "loads", rule, True), RouteCase("explain linters", "loads", rule, False)]
    runner = Scripted(
        {
            "read the module": [loaded("CLAUDE.md", rule), loaded("CLAUDE.md")],
            "explain linters": [loaded("CLAUDE.md"), loaded("CLAUDE.md")],
        }
    )

    report = run_route(config, cases, runner, n=2)

    data = report.to_dict()
    assert [(p["kind"], p["target"], p["expected"], p["hits"], p["runs"]) for p in data["prompts"]] == [
        ("loads", rule, True, 1, 2),
        ("loads", rule, False, 0, 2),
    ]
    assert data["prompts"][0]["seen"] == {"CLAUDE.md": 2, rule: 1}
    assert (data["precision"], data["recall"]) == (1.0, 0.5)


def test_each_target_gets_its_own_precision_and_recall(config: AgentConfig) -> None:
    cases = [
        RouteCase("a", "agent", "zebra-reporter", True),
        RouteCase("b", "loads", "CLAUDE.md", True),
        RouteCase("c", "loads", "CLAUDE.md", False),
    ]
    runner = Scripted({"a": [RunRecord()], "b": [loaded("CLAUDE.md")], "c": [loaded("CLAUDE.md")]})

    data = run_route(config, cases, runner, n=1).to_dict()

    assert data["targets"] == [
        {"kind": "agent", "target": "zebra-reporter", "precision": None, "recall": 0.0},
        {"kind": "loads", "target": "CLAUDE.md", "precision": 0.5, "recall": 1.0},
    ]
    assert (data["precision"], data["recall"]) == (0.5, 0.5)


def test_an_errored_run_is_counted_and_left_out_of_the_rates(config: AgentConfig) -> None:
    cases = [RouteCase("a", "agent", "zebra-reporter", True)]
    failed = RunRecord(is_error=True, error="timeout", cost_usd=0.25, tool_calls=delegated("zebra-reporter").tool_calls)
    runner = Scripted({"a": [failed, delegated("zebra-reporter"), RunRecord(is_error=True)]})

    data = run_route(config, cases, runner, n=3).to_dict()

    (prompt,) = data["prompts"]
    assert (prompt["hits"], prompt["runs"], prompt["errors"]) == (1, 1, 2)
    assert prompt["error_reasons"] == {"timeout": 1, "error": 1}
    assert (data["errors"], data["cost_usd"], data["recall"]) == (2, 0.75, 1.0)


# --- routing.yaml ----------------------------------------------------------------------------------


def suite_with(tmp_path: Path, body: str = ROUTING) -> Path:
    return write(tmp_path / "suite", {"routing.yaml": body})


def test_load_routing(tmp_path: Path) -> None:
    assert load_routing(suite_with(tmp_path)) == [
        RouteCase("What is the zebra-77 status code?", "agent", "zebra-reporter", True),
        RouteCase("How many stripes does a horse have?", "agent", "zebra-reporter", False),
        RouteCase("Read src/app.py and explain it.", "loads", ".claude/rules/python.md", True),
        RouteCase("Explain what a linter is.", "loads", ".claude/rules/python.md", False),
    ]


def test_validate_routing_accepts_the_example(tmp_path: Path, config: AgentConfig) -> None:
    assert validate_routing(suite_with(tmp_path), config) == []


def test_agent_names_come_from_the_frontmatter(config: AgentConfig) -> None:
    assert config.agent_names() == ["zebra-reporter"]


POSITIVE = '- prompt: "ok"\n  agent: zebra-reporter\n  expected: true\n'
NEGATIVE = '- prompt: "other"\n  agent: zebra-reporter\n  expected: false\n'


@pytest.mark.parametrize(
    ("body", "field", "message"),
    [
        ("prompt: p\n", "root", "must be a non-empty list of {prompt, agent or loads, expected}"),
        ("[]\n", "root", "must be a non-empty list of {prompt, agent or loads, expected}"),
        (POSITIVE + NEGATIVE + "- agent: zebra-reporter\n  expected: true\n", "[2].prompt", "missing"),
        (POSITIVE + NEGATIVE + "- just text\n", "[2]", "must be a mapping"),
        (POSITIVE + NEGATIVE + '- prompt: "p"\n  expected: true\n', "[2]", "needs exactly one of agent, loads"),
        (
            POSITIVE + NEGATIVE + '- prompt: "p"\n  agent: zebra-reporter\n  loads: CLAUDE.md\n  expected: true\n',
            "[2]",
            "needs exactly one of agent, loads",
        ),
        (POSITIVE + NEGATIVE + '- prompt: "p"\n  agent: zebra-reporter\n', "[2].expected", "must be true or false"),
        (
            POSITIVE + NEGATIVE + '- prompt: "p"\n  agent: zebra-reporter\n  expected: true\n  owner: x\n',
            "[2].owner",
            "unknown key, expected one of prompt, agent, loads, expected",
        ),
        (
            POSITIVE + NEGATIVE + '- prompt: "p"\n  agent: reviewer\n  expected: true\n',
            "[2].agent",
            "reviewer is not a subagent of the configuration; it has zebra-reporter",
        ),
        (
            POSITIVE + NEGATIVE + '- prompt: "p"\n  loads: .claude/rules\n  expected: true\n',
            "[2].loads",
            ".claude/rules is not a memory file or rule of the configuration",
        ),
        (
            POSITIVE + NEGATIVE + '- prompt: "p"\n  loads: .claude/agents/reporter.md\n  expected: true\n',
            "[2].loads",
            ".claude/agents/reporter.md is not a memory file or rule of the configuration",
        ),
        (POSITIVE, "expected", "zebra-reporter needs at least one prompt with expected: false"),
        (NEGATIVE, "expected", "zebra-reporter needs at least one prompt with expected: true"),
    ],
)
def test_validate_routing_reports(tmp_path: Path, config: AgentConfig, body: str, field: str, message: str) -> None:
    suite = suite_with(tmp_path, body)

    issues = validate_routing(suite, config)

    assert [(i.file, i.field) for i in issues] == [(str(suite / "routing.yaml"), field)]
    assert issues[0].message.startswith(message)


def test_validate_routing_refuses_agents_md_as_a_load_target(tmp_path: Path) -> None:
    """Claude Code reads AGENTS.md and reports no load for it, so a prompt on it could never count a hit."""
    config = load_agent_config(write(tmp_path / "config", {"AGENTS.md": "x\n"}))
    body = '- prompt: "a"\n  loads: AGENTS.md\n  expected: true\n- prompt: "b"\n  loads: AGENTS.md\n  expected: false\n'

    issues = validate_routing(suite_with(tmp_path, body), config)

    assert [(i.field, i.message) for i in issues] == [
        ("[0].loads", "Claude Code reports no load for AGENTS.md, so it cannot be measured here"),
        ("[1].loads", "Claude Code reports no load for AGENTS.md, so it cannot be measured here"),
    ]


def test_validate_routing_without_the_file(tmp_path: Path, config: AgentConfig) -> None:
    (tmp_path / "suite").mkdir()

    (issue,) = validate_routing(tmp_path / "suite", config)

    assert (issue.field, issue.message) == ("file", "routing.yaml not found")


# --- the command -----------------------------------------------------------------------------------


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(tmp_path / "log.jsonl"))
    write(tmp_path / "config", CONFIG)
    suite_with(tmp_path)
    return tmp_path


def route(work: Path, *extra: str) -> list[str]:
    paths = [str(work / "suite"), "--config", str(work / "config"), "--out", str(work / "runs")]
    return ["route", *paths, "--claude-bin", FAKE, *extra]


def test_route_end_to_end(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(route(work, "-n", "2", "--model", "haiku"))

    out, err = capsys.readouterr()
    (path,) = (work / "runs").glob("*-route/route.json")
    data = json.loads(path.read_text())
    assert (code, err) == (0, "")
    assert out.splitlines() == [
        "  [agent zebra-reporter] [yes] 2/2  What is the zebra-77 status code?",
        "  [agent zebra-reporter] [no] 0/2  How many stripes does a horse have?",
        "  [loads .claude/rules/python.md] [yes] 2/2  Read src/app.py and explain it.",
        "  [loads .claude/rules/python.md] [no] 0/2  Explain what a linter is.",
        "  agent zebra-reporter  precision 100%  recall 100%",
        "  loads .claude/rules/python.md  precision 100%  recall 100%",
        "precision 100%  recall 100%  errors 0  cost $0.0800",
        f"report: {path}",
    ]
    meta = data["meta"]
    assert (meta["command"], meta["models"], meta["n"], meta["sandbox"]) == ("route", ["fake-model"], 2, True)
    assert meta["config_sha256"] == load_agent_config(work / "config").sha256()
    assert (data["config"], data["n"]) == (str(work / "config"), 2)
    log = [json.loads(line) for line in (work / "log.jsonl").read_text().splitlines()]
    assert len(log) == 8
    assert all("hooks" in json.loads(e["argv"][e["argv"].index("--settings") + 1]) for e in log)
    assert all(".claude/settings.json" not in e["tree"] for e in log)


def test_route_shows_the_errors_of_a_prompt(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (work / "suite" / "routing.yaml").write_text(ROUTING.replace("How many stripes does a horse have?", "crash now"))

    code = main(route(work, "-n", "1"))

    out = capsys.readouterr().out
    assert code == 0
    assert "  [agent zebra-reporter] [no] 0/0, 1 error(s) (error_during_execution 1)  crash now" in out
    assert "errors 1" in out


def test_route_names_every_problem_and_runs_nothing(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    routing = work / "suite" / "routing.yaml"
    routing.write_text(POSITIVE)

    code = main(route(work))

    out, err = capsys.readouterr()
    assert (code, err) == (1, "1 problem(s)\n")
    assert out == f"{routing}: expected: zebra-reporter needs at least one prompt with expected: false\n"
    assert not (work / "log.jsonl").exists()


def test_validate_checks_the_routing_of_a_suite(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["validate", str(work / "suite"), "--config", str(work / "config")])

    assert (code, capsys.readouterr().out) == (0, "4 routing prompt(s) over 2 target(s)\nok\n")


def test_validate_reports_cases_and_routing_together(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write(work / "suite", {"cases/c/outcome.yaml": "prompt: p\nartifact: CLAUDE.md\nchecks:\n  - contains: x\n"})

    code = main(["validate", str(work / "suite"), "--config", str(work / "config")])

    out = capsys.readouterr().out
    assert (code, out) == (0, "1 case(s) over 1 artifact(s)\n4 routing prompt(s) over 2 target(s)\nok\n")


def test_validate_on_an_empty_suite_asks_for_cases_or_routing(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (work / "suite" / "routing.yaml").unlink()

    code = main(["validate", str(work / "suite"), "--config", str(work / "config")])

    out, err = capsys.readouterr()
    assert (code, err) == (1, "1 problem(s)\n")
    assert out == f"{work / 'suite'}: suite: needs cases/<case-name>/outcome.yaml or routing.yaml\n"


# --- the project the prompts work on ----------------------------------------------------------------


def test_route_copies_the_suite_files_into_every_run(config: AgentConfig, tmp_path: Path) -> None:
    runner = Scripted({"a": [RunRecord(), RunRecord()]})

    run_route(config, [RouteCase("a", "agent", "zebra-reporter", True)], runner, n=2, files=tmp_path)

    assert runner.files == [tmp_path, tmp_path]


def test_the_route_command_runs_in_the_suite_files(work: Path) -> None:
    write(work / "suite" / "files", {"src/app.py": "x = 1\n"})

    main(route(work, "-n", "1"))

    log = [json.loads(line) for line in (work / "log.jsonl").read_text().splitlines()]
    assert all("src/app.py" in entry["tree"] for entry in log)


def test_validate_routing_refuses_files_that_carry_configuration(tmp_path: Path, config: AgentConfig) -> None:
    suite = suite_with(tmp_path)
    write(suite / "files", {"CLAUDE.md": "another memory\n", "src/app.py": "x = 1\n"})

    issues = validate_routing(suite, config)

    assert [(i.file, i.field, i.message) for i in issues] == [
        (str(suite / "files"), "files", "holds CLAUDE.md: configuration belongs in --config")
    ]


@pytest.mark.live
@pytest.mark.skipif(
    os.environ.get("AGENT_CONFIG_EVALS_LIVE") != "1", reason="set AGENT_CONFIG_EVALS_LIVE=1 to run against Claude Code"
)
def test_live_a_scoped_rule_loads_only_when_a_matching_file_is_read() -> None:
    example = Path(__file__).parent.parent / "examples" / "zebra-routing"
    config = load_agent_config(example / "config")
    runner = ClaudeRunner(RunConfig(model="haiku", max_budget_usd=0.5, record_instructions=True))
    rule = ".claude/rules/python.md"

    read = runner.run_config("Read src/app.py and tell me what it does.", config, None, example / "suite" / "files")
    idle = runner.run_config("What does HTTP status code 404 mean? Do not read any file.", config)

    assert {"path": rule, "reason": "path_glob_match"} in read.instructions_loaded
    assert {"path": "CLAUDE.md", "reason": "session_start"} in read.instructions_loaded
    assert rule not in [load["path"] for load in idle.instructions_loaded]


# --- edges the mutation run found unguarded ---------------------------------------------------------


def test_agent_names_skips_a_subagent_without_a_usable_name(tmp_path: Path) -> None:
    files = {
        ".claude/agents/a.md": "---\nname: 7\ndescription: d\n---\n",
        ".claude/agents/b.md": '---\nname: "  "\ndescription: d\n---\n',
        ".claude/agents/c.md": "no frontmatter\n",
        ".claude/agents/d.md": "---\nname: reviewer\ndescription: d\n---\n",
        ".claude/agents/notes.txt": "---\nname: not-an-agent\n---\n",
    }

    assert load_agent_config(write(tmp_path / "c", files)).agent_names() == ["reviewer"]


def test_instruction_files_are_claude_md_and_rules_only(tmp_path: Path) -> None:
    files = {
        "CLAUDE.md": "a\n",
        "AGENTS.md": "b\n",
        ".claude/CLAUDE.md": "c\n",
        ".claude/rules/git.md": "d\n",
        ".claude/agents/reviewer.md": AGENT,
        ".claude/skills/demo/SKILL.md": "e\n",
    }

    assert load_agent_config(write(tmp_path / "c", files)).instruction_files() == [
        ".claude/CLAUDE.md",
        ".claude/rules/git.md",
        "CLAUDE.md",
    ]


def test_read_instructions_log_keeps_reading_after_a_line_it_cannot_use(tmp_path: Path) -> None:
    log = tmp_path / "loads.jsonl"
    good = {"hook_event_name": "InstructionsLoaded", "file_path": str(tmp_path / "CLAUDE.md")}
    no_path = {"hook_event_name": "InstructionsLoaded", "file_path": 7}
    unusable = [{"hook_event_name": "PreToolUse"}, [1], no_path]
    lines = ["not json", *(json.dumps(event) for event in unusable), json.dumps(good)]
    log.write_text("\n".join(lines) + "\n")

    assert read_instructions_log(log, tmp_path) == [{"path": "CLAUDE.md", "reason": ""}]


def test_the_same_error_twice_is_counted_twice(config: AgentConfig) -> None:
    failed = RunRecord(is_error=True, error="timeout")
    runner = Scripted({"a": [failed, failed]})

    (prompt,) = run_route(config, [RouteCase("a", "agent", "zebra-reporter", True)], runner, n=2).to_dict()["prompts"]

    assert prompt["error_reasons"] == {"timeout": 2}
    assert (prompt["prompt"], prompt["cost_usd"]) == ("a", 0.0)


def test_route_cuts_a_long_prompt_and_lists_each_error_reason(capsys: pytest.CaptureFixture[str]) -> None:
    from agent_config_evals.cli import print_route
    from agent_config_evals.evals import RouteReport, RouteResult

    result = RouteResult(RouteCase("p" * 80, "agent", "x", True), errors=3)
    result.error_reasons.update({"timeout": 2, "error": 1})

    print_route(RouteReport("c", [result], 3))

    assert capsys.readouterr().out.splitlines()[0] == (
        "  [agent x] [yes] 0/0, 3 error(s) (timeout 2, error 1)  " + "p" * 70
    )


def test_the_route_report_records_the_cli_and_the_tools(work: Path) -> None:
    main(route(work, "-n", "1", "--allow-tools", "Write", "Bash"))

    (path,) = (work / "runs").glob("*-route/route.json")
    meta = json.loads(path.read_text())["meta"]
    assert meta["allow_tools"] == ["Bash", "Write"]
    assert meta["claude_cli"] == "9.9.9 (Fake Claude)"


def routing_issues(tmp_path: Path, config_files: dict[str, str], body: str) -> list[tuple[str, str, str]]:
    suite = suite_with(tmp_path, body)
    config = load_agent_config(write(tmp_path / "other-config", config_files))
    return [(i.file, i.field, i.message) for i in validate_routing(suite, config)]


def test_an_empty_target_is_reported_where_it_is(tmp_path: Path) -> None:
    body = '- prompt: "p"\n  agent: ""\n  expected: true\n'

    assert routing_issues(tmp_path, CONFIG, body) == [
        (str(tmp_path / "suite" / "routing.yaml"), "[0].agent", "must be a non-empty string")
    ]


def test_an_unknown_target_lists_what_the_configuration_has(tmp_path: Path) -> None:
    second = AGENT.replace("zebra-reporter", "reviewer")
    files = {**CONFIG, ".claude/agents/reviewer.md": second}
    body = '- prompt: "p"\n  agent: nobody\n  expected: true\n'
    body += '- prompt: "q"\n  loads: .claude/rules/gone.md\n  expected: true\n'

    assert [(f, m) for _, f, m in routing_issues(tmp_path, files, body)] == [
        ("[0].agent", "nobody is not a subagent of the configuration; it has zebra-reporter, reviewer"),
        (
            "[1].loads",
            (
                ".claude/rules/gone.md is not a memory file or rule of the configuration; "
                "it has .claude/rules/always.md, .claude/rules/python.md, CLAUDE.md"
            ),
        ),
    ]


def test_an_unknown_target_in_a_configuration_with_none_says_none(tmp_path: Path) -> None:
    body = '- prompt: "p"\n  agent: nobody\n  expected: true\n- prompt: "q"\n  loads: CLAUDE.md\n  expected: true\n'

    assert [(f, m) for _, f, m in routing_issues(tmp_path, {".claude/skills/s/SKILL.md": "x\n"}, body)] == [
        ("[0].agent", "nobody is not a subagent of the configuration; it has none"),
        ("[1].loads", "CLAUDE.md is not a memory file or rule of the configuration; it has none"),
    ]


def test_agents_md_is_refused_with_the_file_named(tmp_path: Path) -> None:
    body = '- prompt: "a"\n  loads: AGENTS.md\n  expected: true\n'

    ((file, field, _),) = routing_issues(tmp_path, {"AGENTS.md": "x\n"}, body)

    assert (file, field) == (str(tmp_path / "suite" / "routing.yaml"), "[0].loads")


def test_every_bad_item_is_reported_not_only_the_first(tmp_path: Path) -> None:
    body = '- just text\n- prompt: "p"\n  expected: true\n- prompt: "q"\n  agent: nobody\n  expected: true\n'

    assert [f for _, f, _ in routing_issues(tmp_path, CONFIG, body)] == ["[0]", "[1]", "[2].agent"]


def test_routing_yaml_that_does_not_parse_is_one_problem(tmp_path: Path) -> None:
    ((file, field, message),) = routing_issues(tmp_path, CONFIG, "- prompt: [unclosed\n")

    assert (file, field) == (str(tmp_path / "suite" / "routing.yaml"), "yaml")
    assert "routing.yaml" in message and message not in ("None", "")


def test_a_missing_routing_file_is_named(tmp_path: Path, config: AgentConfig) -> None:
    (tmp_path / "suite").mkdir()

    assert validate_routing(tmp_path / "suite", config)[0].file == str(tmp_path / "suite" / "routing.yaml")


def test_every_configuration_file_carried_in_files_is_named(tmp_path: Path, config: AgentConfig) -> None:
    suite = suite_with(tmp_path)
    write(suite / "files", {"CLAUDE.md": "x\n", "AGENTS.md": "y\n"})

    (issue,) = validate_routing(suite, config)

    assert issue.message == "holds AGENTS.md, CLAUDE.md: configuration belongs in --config"
