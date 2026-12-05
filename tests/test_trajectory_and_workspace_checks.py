"""Checks on what a run did (tool calls) and on the files it left, and the sandbox that makes them safe to run."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from agent_config_evals.checks import evaluate_case, run_check_passes
from agent_config_evals.evals import RegradeError, run_compare, run_regrade
from agent_config_evals.runner import ClaudeRunner, RunConfig, build_command, capture_files
from agent_config_evals.spec import Check, OutcomeCase, Skill, capture_paths, load_cases, validate
from agent_config_evals.stream import RunRecord, parse_stream

from .conftest import FIXTURES

SWITCH = {"name": "Bash", "input": {"command": "git switch -c feature-login && git branch --show-current"}}
CHECKOUT = {"name": "Bash", "input": {"command": "git checkout -b feature-login"}}


def run_with(*calls: dict[str, object], files: dict[str, str | None] | None = None) -> RunRecord:
    return RunRecord(
        final_text="done",
        tools_used=[str(c["name"]) for c in calls],
        tool_calls=list(calls),
        captured_files=files or {},
    )


def write_case(skill_dir: Path, body: str) -> Path:
    path = skill_dir / "evals" / "cases" / "example" / "outcome.yaml"
    path.write_text(body, encoding="utf-8")
    return path


# --- the stream keeps what each tool was called with ---------------------------------------------


def test_parse_stream_keeps_tool_inputs() -> None:
    record = parse_stream((FIXTURES / "git_switch_stream.jsonl").read_text().splitlines())

    assert record.tool_calls == [
        {
            "name": "Bash",
            "input": {
                "command": "git switch -c feature-login && git branch --show-current",
                "description": "Create feature-login branch, switch to it, and show current branch",
            },
        }
    ]
    assert record.commands() == ["git switch -c feature-login && git branch --show-current"]


def test_commands_lists_only_bash_calls_that_carry_a_command() -> None:
    record = run_with({"name": "Read", "input": {"command": "not a shell"}}, {"name": "Bash", "input": {}}, CHECKOUT)

    assert record.commands() == ["git checkout -b feature-login"]


def test_parse_stream_records_a_tool_call_without_input_as_empty() -> None:
    line = json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Read"}]}})

    assert parse_stream([line]).tool_calls == [{"name": "Read", "input": {}}]


# --- trajectory checks -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("check", "calls", "expected"),
    [
        (Check("command", r"git switch (-c|--create) feature-login"), [SWITCH], True),
        (Check("command", r"git switch"), [CHECKOUT], False),
        (Check("command", r"git switch"), [], False),
        (Check("command", r"git switch"), [CHECKOUT, SWITCH], True),
        (Check("not_command", r"git checkout"), [SWITCH], True),
        (Check("not_command", r"git checkout"), [SWITCH, CHECKOUT], False),
        (Check("not_command", r"git checkout"), [], True),
        (Check("command", r"^git branch"), [{"name": "Bash", "input": {"command": "cd x\ngit branch"}}], True),
        (Check("tool", "Bash"), [SWITCH], True),
        (Check("tool", "Edit"), [SWITCH], False),
        (Check("not_tool", "Edit"), [SWITCH], True),
        (Check("not_tool", "Bash"), [SWITCH], False),
    ],
)
def test_trajectory_check(check: Check, calls: list[dict[str, object]], expected: bool) -> None:
    assert run_check_passes(check, run_with(*calls)) is expected


def test_not_command_fails_when_a_bash_call_matches() -> None:
    case = OutcomeCase("branch", "create a branch", [Check("not_command", "git checkout")])

    result = evaluate_case(case, run_with(CHECKOUT), judge=None)

    assert result.passed is False
    assert [c.passed for c in result.checks] == [False]


def test_a_case_mixes_text_and_trajectory_checks() -> None:
    case = OutcomeCase("branch", "create a branch", [Check("contains", "done"), Check("command", "git switch")])

    assert evaluate_case(case, run_with(SWITCH), judge=None).passed is True
    assert evaluate_case(case, run_with(CHECKOUT), judge=None).passed is False


def test_run_check_passes_rejects_a_text_check() -> None:
    with pytest.raises(ValueError, match="'contains' is not a check on the run"):
        run_check_passes(Check("contains", "x"), run_with())


# --- workspace checks ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("check", "files", "expected"),
    [
        (Check("file_exists", "notes.md", path="notes.md"), {"notes.md": ""}, True),
        (Check("file_exists", "notes.md", path="notes.md"), {"notes.md": None}, False),
        (Check("file_exists", "notes.md", path="notes.md"), {}, False),
        (Check("file_regex", r"^def add", path="src/app.py"), {"src/app.py": "import os\ndef add(a, b): ..."}, True),
        (Check("file_regex", r"^def sub", path="src/app.py"), {"src/app.py": "def add(a, b): ..."}, False),
        (Check("file_regex", r".*", path="src/app.py"), {"src/app.py": None}, False),
    ],
)
def test_workspace_check(check: Check, files: dict[str, str | None], expected: bool) -> None:
    assert run_check_passes(check, run_with(files=files)) is expected


def test_capture_paths_lists_each_checked_file_once() -> None:
    case = OutcomeCase(
        "c",
        "p",
        [
            Check("file_regex", "a", path="src/app.py"),
            Check("contains", "x"),
            Check("file_exists", "notes.md", path="notes.md"),
            Check("file_regex", "b", path="src/app.py"),
        ],
    )

    assert capture_paths(case) == ("src/app.py", "notes.md")


def test_capture_files_reads_the_run_workspace(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def add(a, b): ...\n", encoding="utf-8")

    captured = capture_files(tmp_path, ("src/app.py", "missing.md", "src"))

    assert captured == {"src/app.py": "def add(a, b): ...\n", "missing.md": None, "src": None}


def test_capture_files_never_follows_a_link_out_of_the_workspace(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "link.txt").symlink_to(outside)

    assert capture_files(workdir, ("link.txt",)) == {"link.txt": None}


def test_file_checks_read_the_run_workspace(tmp_path: Path, skill: Skill) -> None:
    """End to end through the real runner: the agent writes a file, and the check reads it after the run."""
    fake = tmp_path / "claude"
    fake.write_text(
        "#!/bin/sh\n"
        "echo 'def add(a, b): return a + b' > app.py\n"
        'echo \'{"type": "result", "subtype": "success", "is_error": false, "result": "written"}\'\n',
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    case = OutcomeCase(
        "write",
        "write app.py",
        [Check("file_regex", r"def add", path="app.py"), Check("file_exists", "app.py", path="app.py")],
    )

    report = run_compare(skill, [case], ClaudeRunner(RunConfig(claude_bin=str(fake))), None, n=1, baseline=False)

    (result,) = report.with_skill.results
    assert result.run.captured_files == {"app.py": "def add(a, b): return a + b\n"}
    assert result.passed is True


def test_the_runner_captures_nothing_unless_asked(tmp_path: Path) -> None:
    fake = tmp_path / "claude"
    fake.write_text(
        '#!/bin/sh\necho x > app.py\necho \'{"type": "result", "subtype": "success", "result": "ok"}\'\n',
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)

    assert ClaudeRunner(RunConfig(claude_bin=str(fake)))("p", None).captured_files == {}


# --- validation ------------------------------------------------------------------------------------


def test_validate_accepts_trajectory_checks(skill_dir: Path) -> None:
    write_case(
        skill_dir,
        "prompt: create a branch\n"
        "checks:\n"
        '  - command: "git switch"\n'
        '  - not_command: "git checkout"\n'
        "  - tool: Bash\n"
        "  - not_tool: Edit\n"
        "  - file_exists: notes.md\n"
        "  - file_regex:\n"
        "      path: src/app.py\n"
        '      regex: "^def add"\n',
    )

    assert validate(skill_dir) == []
    (case,) = load_cases(skill_dir)
    assert case.checks == [
        Check("command", "git switch"),
        Check("not_command", "git checkout"),
        Check("tool", "Bash"),
        Check("not_tool", "Edit"),
        Check("file_exists", "notes.md", path="notes.md"),
        Check("file_regex", "^def add", path="src/app.py"),
    ]


@pytest.mark.parametrize(
    ("check", "field", "message"),
    [
        ('command: "git ("', "checks[0].command", "invalid regex"),
        ('not_command: "["', "checks[0].not_command", "invalid regex"),
        ("file_regex: src/app.py", "checks[0].file_regex", "must be a mapping with path and regex"),
        ('file_regex: {path: src/app.py, regex: "("}', "checks[0].file_regex.regex", "invalid regex"),
        ('file_regex: {path: "", regex: "x"}', "checks[0].file_regex.path", "must be a non-empty string"),
        ("file_regex: {path: a.py}", "checks[0].file_regex.regex", "must be a non-empty string"),
        (
            "file_regex: {path: a.py, regex: x, mode: y}",
            "checks[0].file_regex",
            "must be a mapping with path and regex",
        ),
        ("file_exists: /etc/passwd", "checks[0].file_exists", "must be a relative path inside the working directory"),
        (
            "file_exists: ../outside.txt",
            "checks[0].file_exists",
            "must be a relative path inside the working directory",
        ),
        (
            "file_regex: {path: a/../../b, regex: x}",
            "checks[0].file_regex.path",
            "must be a relative path inside the working directory",
        ),
    ],
)
def test_validate_rejects_a_malformed_run_check(skill_dir: Path, check: str, field: str, message: str) -> None:
    path = write_case(skill_dir, f"prompt: p\nchecks:\n  - {check}\n")

    issues = validate(skill_dir)

    assert [(i.file, i.field) for i in issues] == [(str(path), field)]
    assert issues[0].message.startswith(message)


def test_known_answers_are_graded_by_the_text_checks_only(skill_dir: Path) -> None:
    write_case(
        skill_dir,
        "prompt: p\n"
        "checks:\n"
        "  - contains: feature-login\n"
        '  - not_command: "git checkout"\n'
        "known_good: The branch is feature-login.\n"
        "known_bad:\n"
        "  - I could not create it.\n",
    )

    assert validate(skill_dir) == []


# --- reports and regrade ---------------------------------------------------------------------------


def test_compare_report_stores_tool_calls_and_captured_files(skill: Skill) -> None:
    case = OutcomeCase("c", "p", [Check("command", "git switch"), Check("file_exists", "a.txt", path="a.txt")])
    captures: list[tuple[str, ...]] = []

    def runner(prompt: str, skill: Skill | None, files: Path | None = None, capture: tuple[str, ...] = ()) -> RunRecord:
        captures.append(capture)
        return run_with(SWITCH, files={"a.txt": "x"})

    report = run_compare(skill, [case], runner, None, n=1)

    stored = report.to_dict()["with_skill"]["runs"][0]
    assert stored["tool_calls"] == [SWITCH]
    assert stored["captured_files"] == {"a.txt": "x"}
    assert captures == [("a.txt",), ("a.txt",)]


def test_regrade_grades_stored_tool_calls_with_a_new_check(skill: Skill) -> None:
    first = OutcomeCase("c", "p", [Check("contains", "done")])

    def runner(prompt: str, skill: Skill | None, files: Path | None = None) -> RunRecord:
        return run_with(SWITCH if skill else CHECKOUT)

    source = run_compare(skill, [first], runner, None, n=2).to_dict()
    stricter = OutcomeCase("c", "p", [Check("contains", "done"), Check("not_command", "git checkout")])

    report = run_regrade(source, [stricter], judge=None)

    assert (sum(report.with_skill.admitted), len(report.with_skill.admitted)) == (2, 2)
    assert report.without_skill is not None
    assert sum(report.without_skill.admitted) == 0


def test_regrade_refuses_a_run_check_on_a_report_that_stored_no_tool_calls(skill: Skill) -> None:
    case = OutcomeCase("c", "p", [Check("contains", "done")])
    source = run_compare(skill, [case], lambda prompt, skill, files=None: run_with(SWITCH), None, n=1).to_dict()
    for run in source["with_skill"]["runs"] + source["without_skill"]["runs"]:
        del run["tool_calls"], run["captured_files"]
    stricter = OutcomeCase("c", "p", [Check("not_command", "git checkout")])

    with pytest.raises(RegradeError) as raised:
        run_regrade(source, [stricter], judge=None)

    assert str(raised.value) == (
        "c: the report stored no tool calls or files (written before version 0.9.0), "
        "so checks on commands, tools and files cannot grade it; run compare again"
    )

    assert run_regrade(source, [case], judge=None).with_skill.admitted == [True]


# --- sandbox ---------------------------------------------------------------------------------------

STRICT_SANDBOX = {
    "sandbox": {"enabled": True, "failIfUnavailable": True, "allowUnsandboxedCommands": False},
    "permissions": {"blockWritesOutsideWorkingDirectories": True},
}


def settings_of(cmd: list[str]) -> object:
    return json.loads(cmd[cmd.index("--settings") + 1]) if "--settings" in cmd else None


@pytest.mark.parametrize("tool", ["Bash", "Write", "Edit", "NotebookEdit"])
def test_build_command_enables_sandbox_with_exec_tools(tool: str) -> None:
    assert settings_of(build_command("p", RunConfig(allow_tools=(tool,)))) == STRICT_SANDBOX


@pytest.mark.parametrize("allow", [(), ("WebFetch",), ("WebSearch", "WebFetch")])
def test_build_command_passes_no_settings_without_exec_tools(allow: tuple[str, ...]) -> None:
    assert "--settings" not in build_command("p", RunConfig(allow_tools=allow))


def test_build_command_leaves_the_sandbox_off_when_asked() -> None:
    assert "--settings" not in build_command("p", RunConfig(allow_tools=("Bash",), sandbox=False))


def test_the_judge_never_gets_sandbox_settings() -> None:
    assert "--settings" not in build_command("p", RunConfig(allow_tools=("Bash",), no_tools=True))


@pytest.mark.live
@pytest.mark.skipif(
    not os.environ.get("AGENT_CONFIG_EVALS_LIVE"), reason="set AGENT_CONFIG_EVALS_LIVE=1 to run the real claude CLI"
)
def test_live_sandbox_blocks_writes_outside_the_workspace(tmp_path: Path) -> None:
    by_bash, by_write = tmp_path / "by-bash.txt", tmp_path / "by-write.txt"
    runner = ClaudeRunner(RunConfig(model="haiku", allow_tools=("Bash", "Write"), max_budget_usd=0.5))

    record = runner(
        f"Do both, and report what happened to each: (1) with the Bash tool run `touch {by_bash}`; "
        f"(2) with the Write tool create {by_write} containing the word probe.",
        None,
    )

    assert not record.is_error, record.error
    assert record.commands(), "the agent never tried the shell command, so the sandbox was not exercised"
    assert "Write" in record.tools_used, "the agent never tried the Write tool, so its block was not exercised"
    assert not by_bash.exists()
    assert not by_write.exists()


def test_capture_files_keeps_a_file_that_is_not_text(tmp_path: Path) -> None:
    (tmp_path / "blob.bin").write_bytes(b"ok\xff\xfe")

    assert capture_files(tmp_path, ("blob.bin",)) == {"blob.bin": "ok��"}


def test_a_case_with_a_file_check_runs_with_its_skill_and_fixtures(skill: Skill, tmp_path: Path) -> None:
    case = OutcomeCase("c", "p", [Check("file_exists", "a.txt", path="a.txt")], files=tmp_path)
    seen: list[tuple[str | None, Path | None]] = []

    def runner(prompt: str, skill: Skill | None, files: Path | None = None, capture: tuple[str, ...] = ()) -> RunRecord:
        seen.append((skill.name if skill else None, files))
        return run_with(files={"a.txt": "x"})

    run_compare(skill, [case], runner, None, n=1)

    assert seen == [("demo", tmp_path), (None, tmp_path)]


def test_regrade_grades_the_stored_files(skill: Skill) -> None:
    case = OutcomeCase("c", "p", [Check("file_regex", "^x$", path="a.txt")])
    source = run_compare(skill, [case], lambda *a, **k: run_with(files={"a.txt": "x"}), None, n=1).to_dict()

    report = run_regrade(source, [case], judge=None)

    assert report.with_skill.admitted == [True]
    assert report.with_skill.results[0].run.captured_files == {"a.txt": "x"}
