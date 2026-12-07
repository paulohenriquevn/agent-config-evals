"""The agent configuration under test: memory files, rules, subagents and skills.

Two directory shapes are read, and both are installed the same way, as project configuration in the
run's working directory:

    a project root                      a directory shaped like ~/.claude
      CLAUDE.md, AGENTS.md                CLAUDE.md, AGENTS.md
      .claude/CLAUDE.md                   rules/**
      .claude/rules/**                    agents/**
      .claude/agents/**                   skills/**
      .claude/skills/**

A project root is also searched for `<subdir>/.claude/skills/`, which Claude Code loads the first time the
agent reads or edits a file under `<subdir>`. Those skills keep their path, such as
`apps/web/.claude/skills/deploy`. Hidden directories and `node_modules` are not searched.

Nothing else is copied. Settings, hooks, credentials and session transcripts stay where they are, so
pointing this at a real ~/.claude never puts a secret in front of the agent or runs a hook of yours.

An artifact is named by the path the agent sees it at, such as `CLAUDE.md` or `.claude/rules/git.md`.
A directory names everything under it, so `.claude/skills/pr-audit` is one skill.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .spec import SpecError, read_frontmatter_lenient

MEMORY_FILES = ("CLAUDE.md", "AGENTS.md")
CONFIG_DIRS = ("rules", "agents", "skills")


# Directories of a project that hold other people's configuration, or copies of this one.
NOT_SEARCHED = ("node_modules",)


def skill_of(seen_at: str) -> tuple[str, str] | None:
    """(the directory holding its `.claude/`, the skill's directory) for a path inside a skill. `""` is the root."""
    parts = PurePosixPath(seen_at).parts
    for index in range(len(parts) - 2):
        if parts[index : index + 2] == (".claude", "skills"):
            return "/".join(parts[:index]), parts[index + 2]
    return None


@dataclass(frozen=True)
class ConfigSkill:
    """A skill of the configuration, by its SKILL.md."""

    source: Path
    seen_at: str
    scope: str  # the subdirectory whose `.claude/` holds it; empty for the skills every session starts with
    directory: str
    name: str  # the `name` of its frontmatter, or the directory when it has none

    @property
    def label(self) -> str:
        """The name Claude Code gives it: the directory, after `<subdir>:` for a nested skill."""
        return f"{self.scope}:{self.directory}" if self.scope else self.directory


@dataclass(frozen=True)
class AgentConfig:
    root: Path
    # (file on disk, path the agent sees it at), sorted by the second.
    files: tuple[tuple[Path, str], ...]

    def artifacts(self) -> list[str]:
        return [seen_at for _, seen_at in self.files]

    def _covered(self, artifact: str) -> list[str]:
        """The files an artifact names: itself, or everything under it when it is a directory."""
        wanted = PurePosixPath(artifact)
        return [seen_at for seen_at in self.artifacts() if PurePosixPath(seen_at).is_relative_to(wanted)]

    def has(self, artifact: str) -> bool:
        return bool(self._covered(artifact))

    def install(self, workdir: Path, without: str | None = None) -> None:
        """Copy the configuration into `workdir`, leaving out the artifact `without` names."""
        dropped: set[str] = set()
        if without is not None:
            dropped = set(self._covered(without))
            if not dropped:
                raise ValueError(f"{without} is not in the configuration at {self.root}")
        for source, seen_at in self.files:
            if seen_at in dropped:
                continue
            target = workdir / seen_at
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

    def agents(self) -> list[tuple[str, str]]:
        """The subagents the configuration defines: the name in the frontmatter and the file that holds it."""
        found = []
        for source, seen_at in self.files:
            if seen_at.startswith(".claude/agents/") and seen_at.endswith(".md"):
                try:
                    name = read_frontmatter_lenient(source)[0].get("name")
                except SpecError:
                    continue  # no frontmatter, so the file defines no subagent a prompt could be routed to
                if isinstance(name, str) and name.strip():
                    found.append((name, seen_at))
        return found

    def skills(self) -> list[ConfigSkill]:
        """The skills of the configuration: every `.claude/skills/<directory>/SKILL.md`, at the root or nested."""
        found = []
        for source, seen_at in self.files:
            placed = skill_of(seen_at)
            if placed is None or seen_at != f"{skill_dir(*placed)}/SKILL.md":
                continue
            try:
                name = read_frontmatter_lenient(source)[0].get("name")
            except SpecError:
                # No frontmatter: Claude Code falls back to the directory, and `lint` reports it.
                name = None  # pragma: no mutate (anything that is no name falls back the same way)
            named = name.strip() if isinstance(name, str) and name.strip() else placed[1]
            found.append(ConfigSkill(source, seen_at, placed[0], placed[1], named))
        return found

    def agent_names(self) -> list[str]:
        """The subagents the configuration defines, by the name in their frontmatter."""
        return [name for name, _ in self.agents()]

    def instruction_files(self) -> list[str]:
        """The files Claude Code reports a load for: CLAUDE.md and rules. It reads AGENTS.md without reporting it."""
        return [
            seen_at
            for seen_at in self.artifacts()
            if seen_at in ("CLAUDE.md", ".claude/CLAUDE.md") or seen_at.startswith(".claude/rules/")
        ]

    def sha256(self) -> str:
        """Identity of what the agent sees: every installed path and its content."""
        digest = hashlib.sha256()
        for source, seen_at in self.files:
            digest.update(seen_at.encode() + b"\0" + source.read_bytes() + b"\0")
        return digest.hexdigest()


def skill_dir(scope: str, directory: str) -> str:
    """The path a skill is seen at."""
    return f"{scope}/.claude/skills/{directory}" if scope else f".claude/skills/{directory}"


def _nested_skill_dirs(root: Path) -> list[Path]:
    """Every `<subdir>/.claude/skills` below `root`, leaving out the one of `root` itself."""
    found = []
    for parent, names, _ in os.walk(root):
        names[:] = sorted(name for name in names if not name.startswith(".") and name not in NOT_SEARCHED)
        here = Path(parent)
        # The root's own skills are read with the rest of its `.claude/`; here they would only be read twice.
        if here != root and (here / ".claude" / "skills").is_dir():  # pragma: no mutate
            found.append(here / ".claude" / "skills")
    return found


def _files_under(directory: Path) -> list[Path]:
    """Every file under `directory`, following links: skills are often linked in from another repository."""
    found: list[Path] = []
    for parent, _, names in os.walk(directory, followlinks=True):
        found.extend(Path(parent) / name for name in names)
    return found


def load_agent_config(root: Path) -> AgentConfig:
    if not root.is_dir():
        raise SpecError(f"{root}: not a directory")
    dot_claude = root / ".claude"
    is_project = dot_claude.is_dir()
    base = dot_claude if is_project else root
    files: dict[str, Path] = {}
    for name in MEMORY_FILES:
        if (root / name).is_file():
            files[name] = root / name
    if is_project and (dot_claude / "CLAUDE.md").is_file():
        files[".claude/CLAUDE.md"] = dot_claude / "CLAUDE.md"
    for name in CONFIG_DIRS:
        for path in _files_under(base / name):
            rel = path.relative_to(base)
            # A skill's evals hold the expected answers; the agent must not be able to read them.
            if name == "skills" and rel.parts[2:3] == ("evals",):
                continue
            files[(PurePosixPath(".claude") / rel.as_posix()).as_posix()] = path
    for skills in _nested_skill_dirs(root) if is_project else []:
        for path in _files_under(skills):
            if path.relative_to(skills).parts[1:2] != ("evals",):
                files[path.relative_to(root).as_posix()] = path
    if not files:
        raise SpecError(f"{root}: no CLAUDE.md, AGENTS.md, rules, agents or skills found")
    return AgentConfig(root, tuple((files[seen_at], seen_at) for seen_at in sorted(files)))
