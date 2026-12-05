from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path

import pytest

from agent_config_evals.runner import ClaudeRunner, RunConfig, build_command, prepare_workspace
from agent_config_evals.spec import Skill, load_skill
from agent_config_evals.stream import parse_stream

from .conftest import FIXTURES


def flag_values(cmd: list[str], flag: str) -> list[str]:
    """The values after `flag`, up to the next option."""
    rest = cmd[cmd.index(flag) + 1 :]
    end = next((i for i, arg in enumerate(rest) if arg.startswith("--")), len(rest))
    return rest[:end]


EXAMPLES = Path(__file__).parent.parent / "examples"


def test_parse_stream_detects_skill_call() -> None:
    record = parse_stream((FIXTURES / "zebra_probe_stream.jsonl").read_text().splitlines())

    assert record.skill_fired is True
    assert record.skills_invoked == ["zebra-probe"]
    assert record.tools_used[0] == "Skill"
    assert record.cost_usd == pytest.approx(0.0069, abs=1e-4)
    assert record.num_turns == 6
    assert record.is_error is False
    assert record.final_text.startswith("I don't know what the zebra-77 status code is")


def test_parse_stream_without_result_is_error() -> None:
    record = parse_stream(['{"type": "assistant", "message": {"content": [{"type": "text", "text": "partial"}]}}'])
    assert record.is_error is True
    assert record.final_text == "partial"


def test_parse_stream_error_result() -> None:
    record = parse_stream(
        ['{"type": "result", "subtype": "error_max_budget_usd", "is_error": true, "total_cost_usd": 0.5}']
    )
    assert record.is_error is True
    assert record.error == "error_max_budget_usd"
    assert record.cost_usd == 0.5


def test_build_command_blocks_tools_by_default() -> None:
    cmd = build_command("hi", RunConfig())
    assert cmd[:3] == ["claude", "-p", "hi"]
    for flag in ("--setting-sources", "--output-format", "--verbose", "--no-session-persistence"):
        assert flag in cmd
    assert cmd[cmd.index("--setting-sources") + 1] == "project"
    blocked = flag_values(cmd, "--disallowed-tools")
    assert set(blocked) == {"Bash", "Write", "Edit", "NotebookEdit", "WebFetch", "WebSearch"}


def test_build_command_allow_tools_and_options() -> None:
    cmd = build_command("hi", RunConfig(allow_tools=("Bash",), model="haiku", max_budget_usd=0.25))
    blocked = flag_values(cmd, "--disallowed-tools")
    assert "Bash" not in blocked and "Write" in blocked
    assert cmd[cmd.index("--model") + 1] == "haiku"
    assert cmd[cmd.index("--max-budget-usd") + 1] == "0.25"


def test_workspace_arms(skill: Skill, tmp_path: Path) -> None:
    with_dir, without_dir = tmp_path / "with", tmp_path / "without"
    with_dir.mkdir()
    without_dir.mkdir()

    prepare_workspace(with_dir, skill)
    prepare_workspace(without_dir, None)

    installed = with_dir / ".claude" / "skills" / "demo"
    assert (installed / "SKILL.md").is_file()
    assert not (installed / "evals").exists(), "expected answers must not be visible to the agent"
    assert not (without_dir / ".claude").exists()


def _fake_claude(tmp_path: Path, body: str) -> str:
    script = tmp_path / "fake-claude"
    script.write_text("#!/bin/sh\n" + body)
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def test_timeout_is_error(skill: Skill, tmp_path: Path) -> None:
    runner = ClaudeRunner(RunConfig(claude_bin=_fake_claude(tmp_path, "sleep 5\n"), timeout_s=0.5))
    record = runner("hi", skill)
    assert record.is_error is True
    assert record.error == "timeout"


def test_missing_binary_is_error(skill: Skill) -> None:
    record = ClaudeRunner(RunConfig(claude_bin="/nonexistent/claude"))("hi", skill)
    assert record.is_error is True
    assert "not found" in record.error


def test_nonzero_exit_is_error(skill: Skill, tmp_path: Path) -> None:
    runner = ClaudeRunner(RunConfig(claude_bin=_fake_claude(tmp_path, "echo boom >&2\nexit 3\n")))
    record = runner("hi", skill)
    assert record.is_error is True


def test_runner_sees_skill_only_in_with_arm(skill: Skill, tmp_path: Path) -> None:
    # The fake CLI reports a Skill call only when the project skill directory exists in its cwd.
    body = (
        "if [ -d .claude/skills/demo ]; then\n"
        '  echo \'{"type":"assistant","message":{"content":'
        '[{"type":"tool_use","name":"Skill","input":{"skill":"demo"}}]}}\'\n'
        "fi\n"
        'echo \'{"type":"result","subtype":"success","is_error":false,"num_turns":1,'
        '"total_cost_usd":0.001,"result":"done"}\'\n'
    )
    runner = ClaudeRunner(RunConfig(claude_bin=_fake_claude(tmp_path, body)))
    assert runner("hi", skill).fired("demo") is True
    assert runner("hi", None).fired("demo") is False


@pytest.mark.live
@pytest.mark.skipif(
    shutil.which("claude") is None or os.environ.get("AGENT_CONFIG_EVALS_LIVE") != "1",
    reason="set AGENT_CONFIG_EVALS_LIVE=1 with the claude CLI installed to spend real credit",
)
def test_live_zebra_probe_fires_only_with_skill() -> None:
    skill = load_skill(EXAMPLES / "zebra-probe")
    runner = ClaudeRunner(RunConfig(model="haiku", max_budget_usd=0.2, timeout_s=180))
    prompt = "What is the zebra-77 status code?"
    assert runner(prompt, skill).fired("zebra-probe") is True
    assert runner(prompt, None).fired("zebra-probe") is False


def test_allow_tools_grants_permission_not_only_unblocks() -> None:
    # In `claude -p` a tool that is merely not disallowed still needs approval, which nobody can give.
    cmd = build_command("p", RunConfig(allow_tools=("Bash",)))
    assert "Bash" not in flag_values(cmd, "--disallowed-tools")
    assert flag_values(cmd, "--allowedTools") == ["Bash"]


def test_parse_stream_counts_permission_denials() -> None:
    lines = [
        (
            '{"type": "result", "subtype": "success", "is_error": false, "result": "DENIED",'
            ' "permission_denials": [{"tool_name": "Bash"}]}'
        )
    ]
    record = parse_stream(lines)
    assert record.permission_denials == ["Bash"]
