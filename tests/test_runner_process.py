"""How the runner starts the CLI, reads its exit code and copies case files, and how it reads the CLI version."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from agent_config_evals import runner as runner_module
from agent_config_evals.runner import ClaudeRunner, RunConfig, build_command, cli_version
from agent_config_evals.spec import Skill

from .test_runner import _fake_claude

RESULT_LINE = '{"type":"result","subtype":"success","is_error":false,"result":"done"}'


def test_judge_command_has_no_tools() -> None:
    assert build_command("grade", RunConfig(no_tools=True)) == [
        "claude",
        "-p",
        "grade",
        "--setting-sources",
        "project",
        "--output-format",
        "stream-json",
        "--verbose",
        "--no-session-persistence",
        "--tools",
        "",
    ]


def test_case_files_reach_the_working_directory(skill: Skill, tmp_path: Path) -> None:
    files = tmp_path / "fixture"
    files.mkdir()
    (files / "input.txt").write_text("from the case")
    body = 'printf \'{"type":"result","subtype":"success","is_error":false,"result":"%s"}\\n\' "$(cat input.txt)"\n'
    record = ClaudeRunner(RunConfig(claude_bin=_fake_claude(tmp_path, body)))("hi", skill, files)
    assert (record.is_error, record.final_text) == (False, "from the case")


@pytest.mark.parametrize(
    ("body", "is_error", "error"),
    [
        (f"echo '{RESULT_LINE}'\n", False, ""),
        (f"echo '{RESULT_LINE}'\necho boom >&2\nexit 1\n", True, "exit code 1: boom"),
        (
            "echo '" + '{"type":"result","subtype":"error_max_turns","is_error":true}' + "'\nexit 1\n",
            True,
            "error_max_turns",
        ),
        (f"echo '{RESULT_LINE}'\nprintf '%0400d' 0 >&2\nexit 2\n", True, "exit code 2: " + "0" * 300),
    ],
)
def test_exit_code_and_stream_decide_the_error(
    skill: Skill, tmp_path: Path, body: str, is_error: bool, error: str
) -> None:
    record = ClaudeRunner(RunConfig(claude_bin=_fake_claude(tmp_path, body)))("hi", skill)
    assert (record.is_error, record.error) == (is_error, error)


class RunSpy:
    def __init__(self, stdout: str, returncode: int = 0) -> None:
        self.stdout, self.returncode = stdout, returncode
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, self.returncode, self.stdout, "")


def test_the_cli_runs_headless_in_the_workspace(skill: Skill, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = RunSpy(RESULT_LINE + "\n")
    monkeypatch.setattr(runner_module.subprocess, "run", spy)
    ClaudeRunner(RunConfig(timeout_s=12.5))("hi", skill)
    ((cmd, kwargs),) = spy.calls
    assert cmd == build_command("hi", RunConfig())
    cwd = kwargs.pop("cwd")
    assert isinstance(cwd, Path)
    assert kwargs == {
        "stdin": subprocess.DEVNULL,
        "capture_output": True,
        "text": True,
        "timeout": 12.5,
        "check": False,
    }


def test_cli_version_call(monkeypatch: pytest.MonkeyPatch) -> None:
    spy = RunSpy(" 2.1.325 (Claude Code)\n")
    monkeypatch.setattr(runner_module.subprocess, "run", spy)
    assert cli_version("my-claude") == "2.1.325 (Claude Code)"
    cli_version()
    assert spy.calls == [
        (["my-claude", "--version"], {"capture_output": True, "text": True, "timeout": 30, "check": False}),
        (["claude", "--version"], {"capture_output": True, "text": True, "timeout": 30, "check": False}),
    ]


def test_cli_version_unknown(tmp_path: Path) -> None:
    assert cli_version(_fake_claude(tmp_path, "exit 2\n")) == "unknown (exit code 2)"
    assert cli_version(str(tmp_path / "missing")) == "unknown (FileNotFoundError)"
