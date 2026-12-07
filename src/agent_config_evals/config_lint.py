"""Offline checks on an agent configuration. No model calls.

Two things go wrong in a configuration without any error on screen: text that loads in every session
grows until it crowds out the task, and a file sits in the directory without ever taking effect.

What "takes effect" means here was observed on 2026-12-05 with Claude Code 2.1.325, not read from its
documentation: an AGENTS.md next to a CLAUDE.md was not read; a rule whose frontmatter is not valid YAML
loaded in every session when it had no `paths` key, and never loaded when it had one.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from .agent_config import AgentConfig
from .lint import DEFAULT_OVERLAP, DESCRIPTION_MAX_CHARS, LintIssue, shared_terms, similarity
from .spec import SpecError, read_frontmatter_lenient

RULES, AGENTS, SKILLS = ".claude/rules/", ".claude/agents/", ".claude/skills/"
CLAUDE_MEMORY = ("CLAUDE.md", ".claude/CLAUDE.md")


def _frontmatter(source: Path) -> tuple[dict[str, Any], str | None, str | None]:
    """(frontmatter as Claude Code reads it, why strict YAML rejects it, why there is none)."""
    try:
        data, yaml_error = read_frontmatter_lenient(source)
    except SpecError as exc:
        return {}, None, str(exc).removeprefix(f"{source}: ")
    return data, yaml_error, None


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def rule_paths(source: Path) -> list[str]:
    """The globs a rule is scoped to. Empty for a rule that loads in every session."""
    paths = _frontmatter(source)[0].get("paths")
    if isinstance(paths, str):
        paths = paths.split(",")
    if not isinstance(paths, list):
        return []
    return [glob for glob in (str(p).strip().strip("\"'") for p in paths) if glob]


def always_loaded(config: AgentConfig) -> list[tuple[str, str, int]]:
    """(file, kind, chars) for everything that enters the context of every session.

    Memory files and rules without `paths` load whole. A skill or a subagent loads its description only.
    """
    has_claude_md = "CLAUDE.md" in config.artifacts()
    # A nested skill enters the context only after the agent touches a file of its subdirectory.
    starting_skills = {skill.seen_at for skill in config.skills() if not skill.scope}
    loaded = []
    for source, seen_at in config.files:
        if seen_at in CLAUDE_MEMORY or (seen_at == "AGENTS.md" and not has_claude_md):
            loaded.append((seen_at, "memory", len(_read(source))))
        elif seen_at.startswith(RULES) and seen_at.endswith(".md"):
            if not rule_paths(source):
                loaded.append((seen_at, "rule", len(_read(source))))
        elif _is_agent(seen_at) or seen_at in starting_skills:
            description = _text(_frontmatter(source)[0].get("description"))
            if description:
                loaded.append((seen_at, "description", len(description)))
    return loaded


def _read(source: Path) -> str:
    return source.read_text(encoding="utf-8", errors="replace")  # pragma: no mutate (same on a UTF-8 host)


def _is_agent(seen_at: str) -> bool:
    return seen_at.startswith(AGENTS) and seen_at.endswith(".md")


def glob_matches(pattern: str, path: str) -> bool:
    """Whether a rule's glob matches a path relative to the repository root.

    `**` crosses directories, `*` and `?` stay inside one, and `{a,b}` is either. This follows the
    globs in the Claude Code documentation; its own matcher was not compared case by case.
    """
    regex = ""
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            regex += "(?:.*/)?"
            i += 3
        elif pattern.startswith("**", i):
            regex += ".*"
            i += 2
        elif pattern[i] == "*":
            regex += "[^/]*"
            i += 1
        elif pattern[i] == "?":
            regex += "[^/]"
            i += 1
        elif pattern[i] == "{" and "}" in pattern[i:]:
            end = pattern.index("}", i)
            regex += "(?:" + "|".join(re.escape(option) for option in pattern[i + 1 : end].split(",")) + ")"
            i = end + 1
        else:
            regex += re.escape(pattern[i])
            i += 1
    return re.fullmatch(regex, path) is not None


def _repo_files(repo: Path) -> list[str]:
    files: list[str] = []
    for parent, dirs, names in os.walk(repo):
        dirs[:] = [d for d in dirs if d != ".git"]
        files.extend((Path(parent) / name).relative_to(repo).as_posix() for name in names)
    return files


def _rule_issues(config: AgentConfig, repo: Path | None) -> list[LintIssue]:
    issues = []
    repo_files = _repo_files(repo) if repo is not None else []
    for source, seen_at in config.files:
        if not (seen_at.startswith(RULES) and seen_at.endswith(".md")):
            continue
        data, yaml_error, _ = _frontmatter(source)
        if yaml_error is not None:
            if "paths" in data:
                issues.append(
                    LintIssue(
                        "error",
                        "rule-frontmatter",
                        f"{seen_at}: {yaml_error}; Claude Code did not load a rule like this at all",
                        (seen_at,),
                    )
                )
            else:
                issues.append(
                    LintIssue(
                        "warning",
                        "rule-frontmatter",
                        f"{seen_at}: {yaml_error}; Claude Code loads it in every session and ignores the frontmatter",
                        (seen_at,),
                    )
                )
            continue
        globs = rule_paths(source)
        if repo is not None and globs and not any(glob_matches(g, f) for g in globs for f in repo_files):
            issues.append(
                LintIssue(
                    "warning",
                    "rule-paths-unmatched",
                    f"{seen_at}: paths {', '.join(globs)} match no file under {repo}",
                    (seen_at,),
                )
            )
    return issues


def _agent_issues(config: AgentConfig, overlap: float) -> list[LintIssue]:
    issues = []
    agents: list[tuple[str, str, str]] = []
    defined_in: dict[str, str] = {}
    for source, seen_at in config.files:
        if not _is_agent(seen_at):
            continue
        data, _, missing_frontmatter = _frontmatter(source)
        if missing_frontmatter is not None:
            issues.append(LintIssue("error", "agent-frontmatter", f"{seen_at}: {missing_frontmatter}", (seen_at,)))
            continue
        name, description = _text(data.get("name")), _text(data.get("description"))
        missing = [key for key, value in (("name", name), ("description", description)) if not value]
        if missing:
            issues.append(
                LintIssue("error", "agent-frontmatter", f"{seen_at}: missing {', '.join(missing)}", (seen_at,))
            )
            continue
        if name in defined_in:
            issues.append(
                LintIssue(
                    "error",
                    "duplicate-agent",
                    f"{name}: defined in {defined_in[name]} and {seen_at}",
                    (defined_in[name], seen_at),
                )
            )
            continue
        defined_in[name] = seen_at
        agents.append((name, description, seen_at))
    for i, (name, description, seen_at) in enumerate(agents):
        for other, other_description, other_seen_at in agents[i + 1 :]:
            score = similarity(description, other_description)
            if score >= overlap:
                shared = ", ".join(shared_terms(description, other_description))
                issues.append(
                    LintIssue(
                        "warning",
                        "agent-overlap",
                        f"{name} ~ {other}: similarity {score:.2f}; shared: {shared}",
                        (seen_at, other_seen_at),
                    )
                )
    return issues


def _skill_issues(config: AgentConfig, overlap: float) -> list[LintIssue]:
    """What `lint <skill dirs>` says about a set of skills, for the skills of a configuration."""
    issues = []
    skills: list[tuple[str, str, str]] = []
    defined_in: dict[tuple[str, str], str] = {}
    for skill in config.skills():
        source, seen_at = skill.source, skill.seen_at
        data, yaml_error, missing_frontmatter = _frontmatter(source)
        if missing_frontmatter is not None:
            issues.append(LintIssue("error", "skill-frontmatter", f"{seen_at}: {missing_frontmatter}", (seen_at,)))
            continue
        name, description = _text(data.get("name")), _text(data.get("description"))
        missing = [key for key, value in (("name", name), ("description", description)) if not value]
        if missing:
            issues.append(
                LintIssue("error", "skill-frontmatter", f"{seen_at}: missing {', '.join(missing)}", (seen_at,))
            )
            continue
        directory = skill.directory
        if name != directory:
            # Claude Code takes both names. Our reports name a skill by one and the configuration by the other.
            issues.append(
                LintIssue(
                    "warning",
                    "skill-name",
                    f"{seen_at}: name {name} is not the name of its directory {directory}; "
                    "Claude Code accepts both, and a report can show the skill under either",
                    (seen_at,),
                )
            )
        if yaml_error is not None:
            issues.append(
                LintIssue(
                    "warning",
                    "skill-frontmatter-yaml",
                    f"{seen_at}: Claude Code reads it, strict YAML parsers do not ({yaml_error}); quote the value",
                    (seen_at,),
                )
            )
        if len(description) > DESCRIPTION_MAX_CHARS:
            issues.append(
                LintIssue(
                    "error",
                    "skill-description-length",
                    f"{name}: {len(description)} chars, limit {DESCRIPTION_MAX_CHARS}",
                    (seen_at,),
                )
            )
        # A nested skill named like another one stays available under `<subdir>:<name>`, so only the same
        # name twice in one `.claude/skills/` is a collision.
        declared = (skill.scope, name)
        if declared in defined_in:
            issues.append(
                LintIssue(
                    "error",
                    "duplicate-skill",
                    f"{name}: defined in {defined_in[declared]} and {seen_at}",
                    (defined_in[declared], seen_at),
                )
            )
            continue
        defined_in[declared] = seen_at
        skills.append((f"{skill.scope}:{name}" if skill.scope else name, description, seen_at))
    for i, (name, description, seen_at) in enumerate(skills):
        for other, other_description, other_seen_at in skills[i + 1 :]:
            score = similarity(description, other_description)
            if score >= overlap:
                shared = ", ".join(shared_terms(description, other_description))
                issues.append(
                    LintIssue(
                        "warning",
                        "skill-overlap",
                        f"{name} ~ {other}: similarity {score:.2f}; shared: {shared}",
                        (seen_at, other_seen_at),
                    )
                )
    return issues


def lint_config(
    config: AgentConfig, budget: int | None = None, overlap: float = DEFAULT_OVERLAP, repo: Path | None = None
) -> list[LintIssue]:
    """Every problem found, in a fixed order: budget, memory files, rules, subagents, skills."""
    issues = []
    total = sum(chars for _, _, chars in always_loaded(config))
    if budget is not None and total > budget:
        issues.append(
            LintIssue(
                "error", "always-loaded-budget", f"{total} chars load in every session, over the budget of {budget}"
            )
        )
    if {"AGENTS.md", "CLAUDE.md"} <= set(config.artifacts()):
        issues.append(
            LintIssue(
                "error",
                "agents-md-ignored",
                "AGENTS.md: Claude Code does not read it while CLAUDE.md exists; merge it into CLAUDE.md",
                ("AGENTS.md",),
            )
        )
    return issues + _rule_issues(config, repo) + _agent_issues(config, overlap) + _skill_issues(config, overlap)


def nested_skill_lines(config: AgentConfig) -> list[str]:
    """One line per subdirectory that brings skills of its own, since they are not there when a session starts."""
    by_scope: dict[str, list[str]] = {}
    for skill in config.skills():
        if skill.scope:
            by_scope.setdefault(skill.scope, []).append(skill.directory)
    return [
        f"nested skills of {scope}, loaded once the agent reads or edits a file there: {', '.join(sorted(names))}"
        for scope, names in sorted(by_scope.items())
    ]


def config_summary(config: AgentConfig, budget: int | None) -> str:
    loaded = always_loaded(config)
    by_kind = {kind: sum(chars for _, k, chars in loaded if k == kind) for kind in ("memory", "rule", "description")}
    total = sum(by_kind.values())
    shown = f"{total} / {budget}" if budget is not None else str(total)
    return (
        f"always loaded: {shown} chars (memory {by_kind['memory']}, rules {by_kind['rule']}, "
        f"descriptions {by_kind['description']})"
    )
