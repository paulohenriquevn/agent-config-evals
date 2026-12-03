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
    def __call__(self, prompt: str, skill: Skill | None, files: Path | None = None) -> RunRecord: ...


@dataclass
class RunConfig:
    claude_bin: str = "claude"
    model: str | None = None
    timeout_s: float = 300.0
    max_budget_usd: float | None = None
    allow_tools: tuple[str, ...] = ()
    # Other skills installed next to the one under test, in both arms, so they compete for prompts.
    neighbours: tuple[Skill, ...] = ()
    # Written as CLAUDE.md in the working directory of every agent run, in both arms.
    memory: str | None = None
    # The judge needs no tools: with read access it inspects its own workspace instead of grading.
    no_tools: bool = False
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
    if config.no_tools:
        cmd += ["--tools", ""]
    else:
        if blocked:
            cmd += ["--disallowed-tools", *blocked]
        if config.allow_tools:
            # Not being disallowed is not enough: in print mode a tool that needs approval is denied.
            cmd += ["--allowedTools", *config.allow_tools]
    if config.model:
        cmd += ["--model", config.model]
    if config.max_budget_usd is not None:
        cmd += ["--max-budget-usd", str(config.max_budget_usd)]
    cmd += list(config.extra_args)
    return cmd


def _install(workdir: Path, skill: Skill) -> None:
    target = workdir / ".claude" / "skills" / skill.name
    # The evals directory holds the expected answers; the agent must not be able to read them.
    shutil.copytree(skill.path, target, ignore=shutil.ignore_patterns("evals"))


def prepare_workspace(
    workdir: Path,
    skill: Skill | None,
    neighbours: tuple[Skill, ...] = (),
    files: Path | None = None,
    memory: str | None = None,
) -> None:
    """Install the skill and its neighbours as project skills in workdir.

    Without a skill, only the neighbours are installed: the baseline is the same environment
    minus the skill under test.
    """
    if files is not None:
        # Fixtures first, so a fixture can never replace the installed skills.
        shutil.copytree(files, workdir, dirs_exist_ok=True)
    if memory is not None:
        # --setting-sources project loads a CLAUDE.md from the working directory.
        (workdir / "CLAUDE.md").write_text(memory, encoding="utf-8")
    for neighbour in neighbours:
        if skill is None or neighbour.name != skill.name:
            _install(workdir, neighbour)
    if skill is not None:
        _install(workdir, skill)


class ClaudeRunner:
    """Runs one prompt per call in a throwaway directory."""

    def __init__(self, config: RunConfig | None = None) -> None:
        self.config = config or RunConfig()

    def __call__(self, prompt: str, skill: Skill | None, files: Path | None = None) -> RunRecord:
        with tempfile.TemporaryDirectory(prefix="skill-evals-") as tmp:  # pragma: no mutate (name only)
            workdir = Path(tmp)
            prepare_workspace(workdir, skill, self.config.neighbours, files, self.config.memory)
            cmd = build_command(prompt, self.config)
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=workdir,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=self.config.timeout_s,
                    check=False,  # a failed run is read from its stream and exit code below, not raised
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


def cli_version(claude_bin: str = "claude") -> str:
    """`claude --version`, or a note saying why it is unknown. Recorded in every report."""
    try:
        proc = subprocess.run([claude_bin, "--version"], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"unknown ({exc.__class__.__name__})"
    return proc.stdout.strip() or f"unknown (exit code {proc.returncode})"
