"""Run a prompt through headless Claude Code, with or without the skill under test.

Isolation comes from two things: each run gets a fresh temporary directory, and
`--setting-sources project` keeps the user's own skills (~/.claude/skills) out of
the session. The "with" arm copies the skill into <tmp>/.claude/skills/<name>/;
the "without" arm has no .claude directory at all.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .spec import Skill
from .stream import RunRecord, parse_stream

# Tools that touch the machine outside the temporary directory, or the network.
DEFAULT_BLOCKED_TOOLS = ("Bash", "Write", "Edit", "NotebookEdit", "WebFetch", "WebSearch")


class Runner(Protocol):
    def __call__(self, prompt: str, skill: Skill | None) -> RunRecord: ...


@dataclass
class RunConfig:
    claude_bin: str = "claude"
    model: str | None = None
    timeout_s: float = 300.0
    max_budget_usd: float | None = None
    allow_tools: tuple[str, ...] = ()
    extra_args: tuple[str, ...] = field(default_factory=tuple)

    def blocked_tools(self) -> list[str]:
        return [tool for tool in DEFAULT_BLOCKED_TOOLS if tool not in self.allow_tools]


def build_command(prompt: str, config: RunConfig) -> list[str]:
    cmd = [
        config.claude_bin,
        "-p",
        prompt,
        "--setting-sources",
        "project",
        "--output-format",
        "stream-json",
        "--verbose",
        "--no-session-persistence",
    ]
    blocked = config.blocked_tools()
    if blocked:
        cmd += ["--disallowed-tools", *blocked]
    if config.model:
        cmd += ["--model", config.model]
    if config.max_budget_usd is not None:
        cmd += ["--max-budget-usd", str(config.max_budget_usd)]
    cmd += list(config.extra_args)
    return cmd


def prepare_workspace(workdir: Path, skill: Skill | None) -> None:
    """Install the skill as a project skill in workdir, or leave workdir without one."""
    if skill is None:
        return
    target = workdir / ".claude" / "skills" / skill.name
    # The evals directory holds the expected answers; the agent must not be able to read them.
    shutil.copytree(skill.path, target, ignore=shutil.ignore_patterns("evals"))


class ClaudeRunner:
    """Runs one prompt per call in a throwaway directory."""

    def __init__(self, config: RunConfig | None = None) -> None:
        self.config = config or RunConfig()

    def __call__(self, prompt: str, skill: Skill | None) -> RunRecord:
        with tempfile.TemporaryDirectory(prefix="skill-evals-") as tmp:
            workdir = Path(tmp)
            prepare_workspace(workdir, skill)
            cmd = build_command(prompt, self.config)
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=workdir,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=self.config.timeout_s,
                )
            except subprocess.TimeoutExpired:
                return RunRecord(is_error=True, error="timeout")
            except FileNotFoundError:
                return RunRecord(is_error=True, error=f"claude binary not found: {self.config.claude_bin}")
            record = parse_stream(proc.stdout.splitlines())
            if proc.returncode != 0 and not record.is_error:
                record.is_error = True
                record.error = f"exit code {proc.returncode}: {proc.stderr.strip()[:300]}"
            return record
