"""Run a prompt through headless Claude Code, with or without what is under test.

Isolation comes from two things: each run gets a fresh temporary directory, and
`--setting-sources project` keeps the user's own configuration (~/.claude) out of
the session. For a skill, the "with" arm copies it into <tmp>/.claude/skills/<name>/
and the "without" arm has no .claude directory at all. For an agent configuration,
one arm installs all of it and the other leaves one artifact out.
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .agent_config import AgentConfig
from .spec import FileCommand, Skill
from .stream import RunRecord, parse_stream

# Tools that touch the machine outside the temporary directory, or the network.
DEFAULT_BLOCKED_TOOLS = ("Bash", "Write", "Edit", "NotebookEdit", "WebFetch", "WebSearch")
# Tools that run commands or write files. Allowing one turns the sandbox on.
EXEC_TOOLS = ("Bash", "Write", "Edit", "NotebookEdit")
# A captured file larger than this is cut; a check never needs more, and the report stores what was captured.
CAPTURE_MAX_CHARS = 200_000
# A file_command grader that runs longer than this fails its check.
GRADER_TIMEOUT_S = 600.0
# How much of the end of a grader's output a report keeps, so it shows why the check failed.
GRADER_DETAIL_CHARS = 500


class Runner(Protocol):
    """Runs one prompt. `capture` names files to read back from the working directory after the run, and
    `graders` the file_command checks to run on files there before it is deleted.

    Callers pass `capture` and `graders` only when a check needs them, so a runner that never writes files can
    leave them out.
    """

    def __call__(
        self,
        prompt: str,
        skill: Skill | None,
        files: Path | None = None,
        capture: tuple[str, ...] = (),
        graders: tuple[FileCommand, ...] = (),
    ) -> RunRecord: ...


class ConfigRunner(Protocol):
    """Runs one prompt with an agent configuration installed, whole or without one artifact."""

    def run_config(
        self,
        prompt: str,
        config: AgentConfig,
        without: str | None = None,
        files: Path | None = None,
        capture: tuple[str, ...] = (),
        graders: tuple[FileCommand, ...] = (),
    ) -> RunRecord: ...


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
    # Confine a run that may execute commands or write files. Turning it off lets the agent reach the network
    # and write anywhere the user can.
    sandbox: bool = True
    # Record which memory files and rules enter the context, through an InstructionsLoaded hook.
    record_instructions: bool = False
    extra_args: tuple[str, ...] = field(default_factory=tuple)

    def blocked_tools(self) -> list[str]:
        return [tool for tool in DEFAULT_BLOCKED_TOOLS if tool not in self.allow_tools]

    def sandbox_settings(self) -> dict[str, Any] | None:
        """Settings that confine the run to its working directory, or None when nothing needs confining.

        Bash runs in the OS sandbox: no writes outside the working directory and no network. The run refuses
        to start where the sandbox is unavailable, and the agent cannot retry a command outside it. The file
        tools are not covered by that sandbox, so they get their own block on writes outside the directory.
        """
        if self.no_tools or not self.sandbox or not any(tool in EXEC_TOOLS for tool in self.allow_tools):
            return None
        return {
            "sandbox": {"enabled": True, "failIfUnavailable": True, "allowUnsandboxedCommands": False},
            "permissions": {"blockWritesOutsideWorkingDirectories": True},
        }


def build_command(prompt: str, config: RunConfig, instructions_log: Path | None = None) -> list[str]:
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
    settings = config.sandbox_settings() or {}
    if instructions_log is not None:
        settings = {**settings, "hooks": instructions_hook(instructions_log)}
    if settings:
        cmd += ["--settings", json.dumps(settings)]
    if config.model:
        cmd += ["--model", config.model]
    if config.max_budget_usd is not None:
        cmd += ["--max-budget-usd", str(config.max_budget_usd)]
    cmd += list(config.extra_args)
    return cmd


def instructions_hook(log: Path) -> dict[str, Any]:
    """A hook that appends one JSON line to `log` for every memory file or rule Claude Code loads.

    It travels in --settings, so nothing is written to the run's directory and the agent never sees it.
    """
    command = f"cat >> '{log}'; echo >> '{log}'"
    return {"InstructionsLoaded": [{"hooks": [{"type": "command", "command": command}]}]}


def read_instructions_log(log: Path, workdir: Path) -> list[dict[str, str]]:
    """What the hook recorded, with each path relative to the run's directory when it is inside it."""
    if not log.is_file():
        return []
    root = workdir.resolve()
    loaded = []
    for line in log.read_text(encoding="utf-8").splitlines():  # pragma: no mutate (same on a UTF-8 host)
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue  # the blank line between two events, or a hook that printed something else
        if not isinstance(event, dict) or event.get("hook_event_name") != "InstructionsLoaded":
            continue
        file_path = event.get("file_path")
        if not isinstance(file_path, str):
            continue
        path = Path(file_path)
        seen_at = path.relative_to(root).as_posix() if path.is_relative_to(root) else file_path
        loaded.append({"path": seen_at, "reason": str(event.get("load_reason") or "")})
    return loaded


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
        (workdir / "CLAUDE.md").write_text(memory, encoding="utf-8")  # pragma: no mutate (same on a UTF-8 host)
    for neighbour in neighbours:
        if skill is None or neighbour.name != skill.name:
            _install(workdir, neighbour)
    if skill is not None:
        _install(workdir, skill)


def capture_files(workdir: Path, paths: tuple[str, ...]) -> dict[str, str | None]:
    """The text of each file under `workdir`, or None for one that is missing, a directory or a link out of it."""
    root = workdir.resolve()
    captured: dict[str, str | None] = {}
    for rel in paths:
        target = (root / rel).resolve()
        if target.is_file() and target.is_relative_to(root):
            # A file that is not text is still captured, so a check on it fails instead of the run crashing.
            text = target.read_text(
                encoding="utf-8",  # pragma: no mutate (same on a UTF-8 host)
                errors="replace",
            )
            captured[rel] = text[:CAPTURE_MAX_CHARS]
        else:
            captured[rel] = None
    return captured


# The agent runs and graders in flight, so a stopped command can end them instead of waiting for them.
_running: set[subprocess.Popen[Any]] = set()
# Reentrant: the signal handler that calls stop_running() can interrupt the thread holding it.
_running_lock = threading.RLock()
_stopping = threading.Event()


def run_tracked(
    cmd: list[str], *, timeout: float | None, capture_output: bool, **kwargs: Any
) -> subprocess.CompletedProcess[Any]:
    """`subprocess.run` with `check=False`, for a process that stop_running() can end while it runs.

    Returns a CompletedProcess and raises TimeoutExpired after killing the process, as subprocess.run does.
    """
    kwargs.pop("check", None)  # the exit code is always read by the caller
    if capture_output:
        kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    with subprocess.Popen(cmd, **kwargs) as proc:
        with _running_lock:
            _running.add(proc)
            if _stopping.is_set():
                proc.terminate()  # started just as the command was stopped
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise
        finally:
            with _running_lock:
                _running.discard(proc)
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def stop_running() -> None:
    """End every agent run and grader in flight with SIGTERM, and any that starts until allow_runs()."""
    with _running_lock:
        _stopping.set()
        for proc in list(_running):
            proc.terminate()


def allow_runs() -> None:
    _stopping.clear()


def grader_argv(run: str, target: Path, workdir: Path, skill_dir: Path | None) -> list[str]:
    """The argument list of a file_command: each placeholder replaced by a shell-quoted path, then split.

    The command runs with no shell, so the quoting only keeps a path with spaces as one argument.
    """
    values = {"path": target, "workdir": workdir, "skill_dir": skill_dir}
    quoted = {name: shlex.quote(str(value)) for name, value in values.items() if value is not None}
    return shlex.split(run.format(**quoted))


def _output_tail(proc_stdout: str | bytes | None, proc_stderr: str | bytes | None) -> str:
    parts = [
        part.decode("utf-8", errors="replace") if isinstance(part, bytes) else part
        for part in (proc_stdout, proc_stderr)
        if part
    ]
    return "".join(parts).strip()[-GRADER_DETAIL_CHARS:]


def _run_file_command(workdir: Path, grader: FileCommand, timeout_s: float) -> dict[str, Any]:
    root = workdir.resolve()
    target = (root / grader.path).resolve()
    result: dict[str, Any] = {"path": grader.path, "run": grader.run}
    if not (target.is_file() and target.is_relative_to(root)):
        # A missing deliverable is a failed check, never a skipped one.
        detail = f"{grader.path} is not a file inside the working directory; the grader did not run"
        return {**result, "passed": False, "detail": detail}
    try:
        proc = run_tracked(
            grader_argv(grader.run, target, root, grader.skill_dir),
            cwd=root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_s,
            check=False,  # the exit code is the verdict, read below
        )
    except subprocess.TimeoutExpired:
        return {**result, "passed": False, "detail": f"the grader timed out after {timeout_s:g} s"}
    except KeyError as exc:
        # Only a caller that gives no skill_dir gets here; validation already refused any other name.
        return {**result, "passed": None, "detail": f"the grader could not start: {{{exc.args[0]}}} has no value"}
    except (OSError, ValueError) as exc:
        # The case author's grader is missing or cannot be read as a command: no verdict on the agent's file.
        return {**result, "passed": None, "detail": f"the grader could not start: {exc}"}
    tail = _output_tail(proc.stdout, proc.stderr)
    if proc.returncode != 0:
        return {**result, "passed": False, "detail": f"exit code {proc.returncode}: {tail}"}
    return {**result, "passed": True, "detail": tail}


def run_file_commands(
    workdir: Path, graders: tuple[FileCommand, ...], timeout_s: float | None = None
) -> list[dict[str, Any]]:
    """Run each grader on its file in `workdir`, as {"path", "run", "passed", "detail"}.

    A grader passes on exit code 0. It comes from the case author and runs on the host, outside the Claude Code
    sandbox, on a file the agent made. `passed` is None when the grader could not start at all.
    """
    limit = GRADER_TIMEOUT_S if timeout_s is None else timeout_s
    return [_run_file_command(workdir, grader, limit) for grader in graders]


class ClaudeRunner:
    """Runs one prompt per call in a throwaway directory."""

    def __init__(self, config: RunConfig | None = None) -> None:
        self.config = config or RunConfig()

    def __call__(
        self,
        prompt: str,
        skill: Skill | None,
        files: Path | None = None,
        capture: tuple[str, ...] = (),
        graders: tuple[FileCommand, ...] = (),
    ) -> RunRecord:
        def prepare(workdir: Path) -> None:
            prepare_workspace(workdir, skill, self.config.neighbours, files, self.config.memory)

        return self._run(prompt, prepare, capture, graders)

    def run_config(
        self,
        prompt: str,
        config: AgentConfig,
        without: str | None = None,
        files: Path | None = None,
        capture: tuple[str, ...] = (),
        graders: tuple[FileCommand, ...] = (),
    ) -> RunRecord:
        """Run with the configuration installed, leaving out the artifact `without` names."""

        def prepare(workdir: Path) -> None:
            if files is not None:
                # Fixtures first, so a fixture can never replace the configuration.
                shutil.copytree(files, workdir, dirs_exist_ok=True)
            config.install(workdir, without)

        return self._run(prompt, prepare, capture, graders)

    def _run(
        self,
        prompt: str,
        prepare: Callable[[Path], None],
        capture: tuple[str, ...],
        graders: tuple[FileCommand, ...] = (),
    ) -> RunRecord:
        with (
            tempfile.TemporaryDirectory(prefix="agent-config-evals-") as tmp,  # pragma: no mutate (name only)
            tempfile.TemporaryDirectory(
                prefix="agent-config-evals-hooks-",  # pragma: no mutate (name only)
            ) as hooks_tmp,
        ):
            workdir = Path(tmp).resolve()
            prepare(workdir)
            # Outside the run's directory, so the agent cannot read or change what the hook records.
            name = "instructions.jsonl"  # pragma: no mutate (name only)
            log = Path(hooks_tmp) / name if self.config.record_instructions else None
            cmd = build_command(prompt, self.config, log)
            try:
                proc = run_tracked(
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
            if capture:
                record.captured_files = capture_files(workdir, capture)
            if graders and not record.is_error:
                # Here, inside the `with`: the working directory and the agent's files are gone once it ends.
                # An errored run is graded as a failure without its checks, so its graders would decide nothing.
                record.file_command_results = run_file_commands(workdir, graders)
            if log is not None:
                record.instructions_loaded = read_instructions_log(log, workdir)
            return record


def cli_version(claude_bin: str = "claude") -> str:
    """`claude --version`, or a note saying why it is unknown. Recorded in every report."""
    try:
        proc = subprocess.run([claude_bin, "--version"], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"unknown ({exc.__class__.__name__})"
    return proc.stdout.strip() or f"unknown (exit code {proc.returncode})"
