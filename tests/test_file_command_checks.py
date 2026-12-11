"""`file_command`: a grader command the case author wrote, run on a file the agent left, before the run's
working directory is deleted."""

from __future__ import annotations

import json
import shlex
import stat
import sys
from pathlib import Path

import pytest

from agent_config_evals import runner as runner_module
from agent_config_evals.agent_config import AgentConfig, load_agent_config
from agent_config_evals.checks import evaluate_case
from agent_config_evals.evals import RegradeError, run_compare, run_obey, run_regrade
from agent_config_evals.runner import ClaudeRunner, RunConfig, grader_argv, run_file_commands
from agent_config_evals.spec import (
    Check,
    FileCommand,
    OutcomeCase,
    Skill,
    capture_paths,
    file_commands,
    load_cases,
    validate,
)
from agent_config_evals.stream import RunRecord

PYTHON = shlex.quote(sys.executable)


def write_grader(directory: Path, body: str, name: str = "grade.py") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text("import sys\nfrom pathlib import Path\n" + body, encoding="utf-8")
    return path


def grader(path: str, run: str, skill_dir: Path | None = None) -> FileCommand:
    return FileCommand(path=path, run=run, skill_dir=skill_dir)


def write_case(skill_dir: Path, body: str) -> Path:
    path = skill_dir / "evals" / "cases" / "example" / "outcome.yaml"
    path.write_text(body, encoding="utf-8")
    return path


# --- running the grader ----------------------------------------------------------------------------


def test_a_grader_that_exits_zero_passes(tmp_path: Path) -> None:
    script = write_grader(tmp_path / "skill", "print('looks fine')\n")
    workdir = tmp_path / "work"
    (workdir / "out").mkdir(parents=True)
    (workdir / "out" / "demo.mp4").write_bytes(b"\x00\x01")

    (result,) = run_file_commands(workdir, (grader("out/demo.mp4", f"{PYTHON} {script} {{path}}"),))

    assert result["passed"] is True
    assert result["path"] == "out/demo.mp4"
    assert "looks fine" in result["detail"]


def test_a_grader_that_exits_non_zero_fails_with_the_end_of_its_output(tmp_path: Path) -> None:
    script = write_grader(
        tmp_path / "skill", "print('x' * 2000)\nprint('too short: 2 frames', file=sys.stderr)\nsys.exit(3)\n"
    )
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "demo.mp4").write_bytes(b"\x00")

    (result,) = run_file_commands(tmp_path / "work", (grader("demo.mp4", f"{PYTHON} {script} {{path}}"),))

    assert result["passed"] is False
    assert result["detail"].startswith("exit code 3: ")
    assert result["detail"].endswith("too short: 2 frames")
    assert len(result["detail"]) <= len("exit code 3: ") + runner_module.GRADER_DETAIL_CHARS


@pytest.mark.parametrize("kind", ["missing", "directory", "link out"])
def test_a_missing_deliverable_fails_without_running_the_grader(tmp_path: Path, kind: str) -> None:
    marker = tmp_path / "grader-ran"
    script = write_grader(tmp_path / "skill", f"Path({str(marker)!r}).touch()\n")
    workdir = tmp_path / "work"
    workdir.mkdir()
    if kind == "directory":
        (workdir / "demo.mp4").mkdir()
    elif kind == "link out":
        outside = tmp_path / "outside.mp4"
        outside.write_bytes(b"\x00")
        (workdir / "demo.mp4").symlink_to(outside)

    (result,) = run_file_commands(workdir, (grader("demo.mp4", f"{PYTHON} {script} {{path}}"),))

    assert result["passed"] is False
    assert result["detail"] == "demo.mp4 is not a file inside the working directory; the grader did not run"
    assert not marker.exists()


def test_placeholders_are_substituted_and_quoted(tmp_path: Path) -> None:
    skill_dir = tmp_path / "my skill"
    log = tmp_path / "argv.json"
    script = write_grader(skill_dir, f"Path({str(log)!r}).write_text(__import__('json').dumps(sys.argv[1:]))\n")
    workdir = tmp_path / "work dir"
    (workdir / "out").mkdir(parents=True)
    (workdir / "out" / "my demo.mp4").write_bytes(b"\x00")
    run = PYTHON + " {skill_dir}/grade.py {path} --root {workdir} --channel feed"

    (result,) = run_file_commands(workdir, (grader("out/my demo.mp4", run, skill_dir),))

    assert result["passed"] is True, result["detail"]
    assert json.loads(log.read_text()) == [
        str(workdir.resolve() / "out" / "my demo.mp4"),
        "--root",
        str(workdir.resolve()),
        "--channel",
        "feed",
    ]
    assert script.parent == skill_dir


def test_grader_argv_runs_no_shell() -> None:
    argv = grader_argv("check {path}", Path("/w/a; rm -rf ~"), Path("/w"), None)

    assert argv == ["check", "/w/a; rm -rf ~"]


def test_grader_argv_keeps_doubled_braces_literal() -> None:
    assert grader_argv("jq {{.a}} {path}", Path("/w/x.json"), Path("/w"), None) == ["jq", "{.a}", "/w/x.json"]


def test_a_grader_runs_in_the_working_directory(tmp_path: Path) -> None:
    script = write_grader(tmp_path / "skill", "sys.exit(0 if Path('demo.mp4').is_file() else 1)\n")
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "demo.mp4").write_bytes(b"\x00")

    (result,) = run_file_commands(tmp_path / "work", (grader("demo.mp4", f"{PYTHON} {script}"),))

    assert result["passed"] is True


def test_a_grader_that_times_out_fails(tmp_path: Path) -> None:
    script = write_grader(tmp_path / "skill", "import time\ntime.sleep(30)\n")
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "demo.mp4").write_bytes(b"\x00")

    (result,) = run_file_commands(
        tmp_path / "work", (grader("demo.mp4", f"{PYTHON} {script} {{path}}"),), timeout_s=0.5
    )

    assert result["passed"] is False
    assert result["detail"] == "the grader timed out after 0.5 s"


def test_the_default_grader_timeout_is_the_module_constant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner_module, "GRADER_TIMEOUT_S", 0.5)
    script = write_grader(tmp_path / "skill", "import time\ntime.sleep(30)\n")
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "demo.mp4").write_bytes(b"\x00")

    (result,) = run_file_commands(tmp_path / "work", (grader("demo.mp4", f"{PYTHON} {script}"),))

    assert result["detail"] == "the grader timed out after 0.5 s"
    assert runner_module.GRADER_TIMEOUT_S == 0.5


def test_the_grader_timeout_constant_is_ten_minutes() -> None:
    assert runner_module.GRADER_TIMEOUT_S == 600


def test_a_grader_that_cannot_start_leaves_the_check_undecided(tmp_path: Path) -> None:
    (tmp_path / "demo.mp4").write_bytes(b"\x00")

    (result,) = run_file_commands(tmp_path, (grader("demo.mp4", "no-such-grader-binary {path}"),))

    assert result["passed"] is None
    assert result["detail"].startswith("the grader could not start: ")


# --- grading the case ------------------------------------------------------------------------------


def test_evaluate_case_reads_the_grader_result_and_its_detail() -> None:
    check = Check("file_command", "grade {path}", path="out/demo.mp4")
    run = RunRecord(
        final_text="done",
        file_command_results=[
            {"path": "out/demo.mp4", "run": "grade {path}", "passed": False, "detail": "exit code 1: 2 frames"}
        ],
    )

    result = evaluate_case(OutcomeCase("c", "p", [check]), run, judge=None)

    assert result.passed is False
    assert [(c.passed, c.detail) for c in result.checks] == [(False, "exit code 1: 2 frames")]


def test_a_check_with_no_grader_result_is_undecided() -> None:
    check = Check("file_command", "grade {path}", path="out/demo.mp4")

    result = evaluate_case(OutcomeCase("c", "p", [check]), RunRecord(final_text="done"), judge=None)

    assert result.is_error is True
    assert [(c.passed, c.detail) for c in result.checks] == [(None, "no grader result was recorded for this check")]


def test_capture_paths_leaves_out_the_files_a_grader_reads() -> None:
    case = OutcomeCase(
        "c",
        "p",
        [Check("file_command", "grade {path}", path="demo.mp4"), Check("file_exists", "notes.md", path="notes.md")],
    )

    assert capture_paths(case) == ("notes.md",)


def test_file_commands_lists_each_grader_once_with_the_skill_directory(tmp_path: Path) -> None:
    case = OutcomeCase(
        "c",
        "p",
        [
            Check("file_command", "a {path}", path="x.mp4"),
            Check("contains", "x"),
            Check("file_command", "a {path}", path="x.mp4"),
            Check("file_command", "b {path}", path="x.mp4"),
        ],
    )

    assert file_commands(case, tmp_path / "skill" / "..") == (
        FileCommand("x.mp4", "a {path}", tmp_path.resolve()),
        FileCommand("x.mp4", "b {path}", tmp_path.resolve()),
    )


# --- end to end through the real runner ------------------------------------------------------------


def fake_agent(tmp_path: Path, writes: str = 'mkdir -p out && printf frames > "out/my demo.mp4"\n') -> Path:
    fake = tmp_path / "claude"
    fake.write_text(
        "#!/bin/sh\n"
        + writes
        + 'echo \'{"type": "result", "subtype": "success", "is_error": false, "result": "ok"}\'\n',
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    return fake


def test_the_grader_sees_the_agent_file_before_the_workdir_is_deleted(tmp_path: Path, skill: Skill) -> None:
    log = tmp_path / "graded.jsonl"
    write_grader(
        skill.path / "scripts",
        "import json\n"
        "target, workdir, skill_dir = sys.argv[1:]\n"
        f"with open({str(log)!r}, 'a') as f:\n"
        "    f.write(json.dumps({'content': Path(target).read_text(), 'workdir': workdir, 'skill_dir': skill_dir}))\n"
        "    f.write('\\n')\n"
        "sys.exit(0 if Path(target).read_text() == 'frames' else 1)\n",
    )
    case = OutcomeCase(
        "render",
        "render the demo",
        [
            Check(
                "file_command", PYTHON + " {skill_dir}/scripts/grade.py {path} {workdir} {skill_dir}", "out/my demo.mp4"
            )
        ],
    )
    runner = ClaudeRunner(RunConfig(claude_bin=str(fake_agent(tmp_path))))

    report = run_compare(skill, [case], runner, None, n=1)

    assert report.without_skill is not None
    results = [*report.with_skill.results, *report.without_skill.results]
    assert [r.passed for r in results] == [True, True]
    graded = [json.loads(line) for line in log.read_text().splitlines()]
    assert [g["content"] for g in graded] == ["frames", "frames"]
    # The source directory of the skill under test, in both arms: never the copy installed in the run.
    assert [g["skill_dir"] for g in graded] == [str(skill.path.resolve())] * 2
    assert all(not Path(g["workdir"]).exists() for g in graded)
    stored = report.to_dict()["with_skill"]["runs"][0]
    assert stored["file_command_results"][0]["passed"] is True
    assert stored["checks"] == [{"type": "file_command", "passed": True, "detail": ""}]
    assert stored["captured_files"] == {}


def test_skill_dir_is_the_skill_under_test_in_the_baseline_arm_too(tmp_path: Path, skill: Skill) -> None:
    seen: list[tuple[str | None, tuple[FileCommand, ...]]] = []

    def runner(
        prompt: str,
        skill: Skill | None,
        files: Path | None = None,
        capture: tuple[str, ...] = (),
        graders: tuple[FileCommand, ...] = (),
    ) -> RunRecord:
        seen.append((skill.path.name if skill else None, graders))
        return RunRecord(final_text="ok")

    baseline = Skill(skill.name, skill.description, tmp_path / "old" / "demo")
    case = OutcomeCase("c", "p", [Check("file_command", "grade {skill_dir} {path}", path="a.mp4")])

    run_compare(skill, [case], runner, None, n=1, baseline_skill=baseline)

    expected = (FileCommand("a.mp4", "grade {skill_dir} {path}", skill.path.resolve()),)
    assert seen == [("demo", expected), ("demo", expected)]


def test_a_missing_deliverable_fails_the_case_end_to_end(tmp_path: Path, skill: Skill) -> None:
    case = OutcomeCase("render", "render", [Check("file_command", PYTHON + " -c pass {path}", path="out/demo.mp4")])
    runner = ClaudeRunner(RunConfig(claude_bin=str(fake_agent(tmp_path, writes=""))))

    report = run_compare(skill, [case], runner, None, n=1, baseline=False)

    (result,) = report.with_skill.results
    assert result.is_error is False
    assert result.passed is False
    assert result.checks[0].detail == "out/demo.mp4 is not a file inside the working directory; the grader did not run"


def test_no_grader_runs_after_a_run_that_errored(tmp_path: Path, skill: Skill) -> None:
    marker = tmp_path / "grader-ran"
    fake = tmp_path / "claude"
    fake.write_text(
        "#!/bin/sh\ntouch demo.mp4\n"
        'echo \'{"type": "result", "subtype": "error_during_execution", "is_error": true}\'\n',
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    run = f"{PYTHON} -c " + shlex.quote(f"open({str(marker)!r}, 'w')") + " {path}"
    case = OutcomeCase("c", "p", [Check("file_command", run, path="demo.mp4")])

    report = run_compare(skill, [case], ClaudeRunner(RunConfig(claude_bin=str(fake))), None, n=1, baseline=False)

    (result,) = report.with_skill.results
    assert result.run.is_error is True
    assert result.passed is False
    assert report.with_skill.admitted == [False]
    assert result.run.file_command_results == []
    assert not marker.exists()


# --- obey ------------------------------------------------------------------------------------------


def test_obey_gives_the_suite_directory_as_skill_dir(tmp_path: Path) -> None:
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "CLAUDE.md").write_text("Render demos.\n", encoding="utf-8")
    config = load_agent_config(tmp_path / "config")
    suite = tmp_path / "suite"
    seen: list[tuple[FileCommand, ...]] = []

    class Runner:
        def run_config(
            self,
            prompt: str,
            config: AgentConfig,
            without: str | None = None,
            files: Path | None = None,
            capture: tuple[str, ...] = (),
            graders: tuple[FileCommand, ...] = (),
        ) -> RunRecord:
            seen.append(graders)
            return RunRecord(final_text="ok")

    case = OutcomeCase("c", "p", [Check("file_command", "g {skill_dir} {path}", path="a.mp4")], artifact="CLAUDE.md")

    run_obey(config, [case], Runner(), None, n=1, suite_dir=suite)

    assert seen == [(FileCommand("a.mp4", "g {skill_dir} {path}", suite.resolve()),)] * 2


def test_obey_without_a_suite_directory_refuses_a_grader_that_needs_one(tmp_path: Path) -> None:
    (tmp_path / "CLAUDE.md").write_text("x\n", encoding="utf-8")
    case = OutcomeCase("c", "p", [Check("file_command", "g {skill_dir} {path}", path="a")], artifact="CLAUDE.md")

    with pytest.raises(ValueError, match=r"case c: a file_command check uses \{skill_dir\}"):
        run_obey(load_agent_config(tmp_path), [case], object(), None, n=1)  # type: ignore[arg-type]


# --- regrade ---------------------------------------------------------------------------------------


def graded_run(passed: bool) -> RunRecord:
    return RunRecord(
        final_text="ok",
        file_command_results=[{"path": "a.mp4", "run": "g {path}", "passed": passed, "detail": "why"}],
    )


def test_regrade_uses_the_stored_grader_result(skill: Skill) -> None:
    case = OutcomeCase("c", "p", [Check("file_command", "g {path}", path="a.mp4")])
    source = run_compare(skill, [case], lambda *a, **k: graded_run(bool(a[1])), None, n=1).to_dict()

    report = run_regrade(source, [case], judge=None)

    assert report.with_skill.admitted == [True]
    assert report.without_skill is not None
    assert report.without_skill.admitted == [False]
    assert report.without_skill.results[0].checks[0].detail == "why"


def test_regrade_refuses_a_grader_the_report_never_ran(skill: Skill) -> None:
    case = OutcomeCase("c", "p", [Check("file_command", "g {path}", path="a.mp4")])
    source = run_compare(skill, [case], lambda *a, **k: graded_run(True), None, n=1).to_dict()
    changed = OutcomeCase("c", "p", [Check("file_command", "g --strict {path}", path="a.mp4")])

    with pytest.raises(RegradeError) as raised:
        run_regrade(source, [changed], judge=None)

    assert str(raised.value) == (
        "c: the report stored no result for the file_command 'g --strict {path}' on a.mp4; a grader runs only "
        "while the run's working directory exists, so run compare again"
    )


# --- validation ------------------------------------------------------------------------------------


def test_validate_accepts_a_file_command(skill_dir: Path) -> None:
    write_case(
        skill_dir,
        "prompt: render the demo\n"
        "checks:\n"
        "  - file_command:\n"
        "      path: out/demo.mp4\n"
        '      run: "python3 {skill_dir}/scripts/validate_demo.py {path} --root {workdir} --channel feed"\n'
        "known_good: done\n"
        "known_bad:\n"
        "  - not done\n"
        "  - also not done\n",
    )

    assert validate(skill_dir) == []
    (case,) = load_cases(skill_dir)
    assert case.checks == [
        Check(
            "file_command",
            "python3 {skill_dir}/scripts/validate_demo.py {path} --root {workdir} --channel feed",
            path="out/demo.mp4",
        )
    ]


@pytest.mark.parametrize(
    ("check", "field", "message"),
    [
        ("file_command: out/demo.mp4", "checks[0].file_command", "must be a mapping with path and run"),
        ("file_command: {path: a.mp4}", "checks[0].file_command.run", "must be a non-empty string"),
        ("file_command: {run: 'g {path}'}", "checks[0].file_command.path", "must be a non-empty string"),
        (
            "file_command: {path: a.mp4, run: 'g {path}', timeout: 5}",
            "checks[0].file_command",
            "must be a mapping with path and run",
        ),
        (
            "file_command: {path: /tmp/a.mp4, run: 'g {path}'}",
            "checks[0].file_command.path",
            "must be a relative path inside the working directory",
        ),
        (
            "file_command: {path: out/../../a.mp4, run: 'g {path}'}",
            "checks[0].file_command.path",
            "must be a relative path inside the working directory",
        ),
        (
            "file_command: {path: a.mp4, run: 'g {file}'}",
            "checks[0].file_command.run",
            "unknown placeholder {file}; use {path}, {workdir} or {skill_dir}",
        ),
        (
            "file_command: {path: a.mp4, run: 'g {path!r}'}",
            "checks[0].file_command.run",
            "unknown placeholder {path!r}; use {path}, {workdir} or {skill_dir}",
        ),
        (
            "file_command: {path: a.mp4, run: 'g {path'}",
            "checks[0].file_command.run",
            "cannot be read as a command",
        ),
        (
            'file_command: {path: a.mp4, run: "g \'{path}"}',
            "checks[0].file_command.run",
            "cannot be read as a command",
        ),
    ],
)
def test_validate_rejects_a_malformed_file_command(skill_dir: Path, check: str, field: str, message: str) -> None:
    path = write_case(skill_dir, f"prompt: p\nchecks:\n  - {check}\n")

    issues = validate(skill_dir)

    assert [(i.file, i.field) for i in issues] == [(str(path), field)]
    assert issues[0].message.startswith(message)
