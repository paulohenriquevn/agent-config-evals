"""Skill and eval file formats: loading and validation.

A skill directory looks like this:

    my-skill/
      SKILL.md                     # frontmatter with name and description
      evals/
        triggers.yaml              # prompts that should and should not fire the skill
        cases/<case-name>/case.yaml  # a prompt plus checks on the final answer
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SKILL_NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
SKILL_NAME_MAX_LENGTH = 64
CHECK_TYPES = ("contains", "not_contains", "regex", "not_regex", "rubric")


class SpecError(Exception):
    """A skill or eval file that cannot be loaded."""


@dataclass(frozen=True)
class ValidationIssue:
    file: str
    field: str
    message: str

    def __str__(self) -> str:
        return f"{self.file}: {self.field}: {self.message}"


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    path: Path


@dataclass(frozen=True)
class TriggerCase:
    prompt: str
    should_trigger: bool
    owner: str | None = None  # another skill that should win this prompt instead


@dataclass(frozen=True)
class Check:
    type: str
    value: str


@dataclass(frozen=True)
class OutcomeCase:
    name: str
    prompt: str
    checks: list[Check] = field(default_factory=list)
    preference: str | None = None  # criterion for the blind pairwise judge
    reference: str | None = None  # facts the judges need to grade, which the skill knows and they do not
    files: Path | None = None  # copied into the run's working directory before the prompt


def is_valid_skill_name(name: str) -> bool:
    return len(name) <= SKILL_NAME_MAX_LENGTH and bool(SKILL_NAME_PATTERN.match(name))


def _frontmatter_block(skill_md: Path) -> str:
    text = skill_md.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise SpecError(f"{skill_md}: missing frontmatter (the file must start with '---')")
    try:
        end = next(i for i, line in enumerate(lines[1:], 1) if line.strip() == "---")
    except StopIteration as exc:
        raise SpecError(f"{skill_md}: frontmatter is not closed with '---'") from exc
    return "\n".join(lines[1:end])


def _lenient_frontmatter(block: str) -> dict[str, Any]:
    """Top-level `key: value` lines, value taken verbatim after the first ': '.

    Claude Code loads skills whose description holds an unquoted ': ', which strict YAML rejects.
    """
    data: dict[str, Any] = {}
    for line in block.splitlines():
        match = re.match(r"^([A-Za-z_][\w-]*):\s?(.*)$", line)
        if match:
            data[match.group(1)] = match.group(2).strip().strip("'\"")
    return data


def read_frontmatter_lenient(skill_md: Path) -> tuple[dict[str, Any], str | None]:
    """The frontmatter as Claude Code reads it, and the strict YAML error if there is one."""
    block = _frontmatter_block(skill_md)
    try:
        data = yaml.safe_load(block) or {}
        if isinstance(data, dict):
            return data, None
        error = "frontmatter must be a mapping"
    except yaml.YAMLError as exc:
        error = f"frontmatter is not valid YAML: {str(exc).splitlines()[0]}"
    return _lenient_frontmatter(block), error


def read_frontmatter(skill_md: Path) -> dict[str, Any]:
    block = _frontmatter_block(skill_md)
    try:
        data = yaml.safe_load(block) or {}
    except yaml.YAMLError as exc:
        raise SpecError(f"{skill_md}: frontmatter is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise SpecError(f"{skill_md}: frontmatter must be a mapping")
    return data


def _load_yaml(path: Path) -> Any:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SpecError(f"{path}: not valid YAML: {exc}") from exc


def validate(skill_dir: Path) -> list[ValidationIssue]:
    """Return every problem found in a skill directory. An empty list means it is valid."""
    issues: list[ValidationIssue] = []
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file():
        return [ValidationIssue(str(skill_md), "file", "SKILL.md not found")]

    try:
        meta = read_frontmatter(skill_md)
    except SpecError as exc:
        return [ValidationIssue(str(skill_md), "frontmatter", str(exc))]

    name = meta.get("name")
    if not name:
        issues.append(ValidationIssue(str(skill_md), "name", "missing"))
    elif not is_valid_skill_name(str(name)):
        issues.append(ValidationIssue(str(skill_md), "name", f"'{name}' must be kebab-case, at most {SKILL_NAME_MAX_LENGTH} characters"))
    elif name != skill_dir.name:
        issues.append(ValidationIssue(str(skill_md), "name", f"'{name}' must match the directory name '{skill_dir.name}'"))
    if not meta.get("description"):
        issues.append(ValidationIssue(str(skill_md), "description", "missing"))

    issues.extend(_validate_triggers(skill_dir / "evals" / "triggers.yaml"))
    issues.extend(_validate_cases(skill_dir / "evals" / "cases"))
    return issues


def _validate_triggers(path: Path) -> list[ValidationIssue]:
    if not path.is_file():
        return [ValidationIssue(str(path), "file", "triggers.yaml not found")]
    try:
        data = _load_yaml(path)
    except SpecError as exc:
        return [ValidationIssue(str(path), "yaml", str(exc))]
    if not isinstance(data, list) or not data:
        return [ValidationIssue(str(path), "root", "must be a non-empty list of {prompt, should_trigger}")]

    issues = []
    for i, item in enumerate(data):
        if not isinstance(item, dict) or not str(item.get("prompt", "")).strip():
            issues.append(ValidationIssue(str(path), f"[{i}].prompt", "missing"))
        elif not isinstance(item.get("should_trigger"), bool):
            issues.append(ValidationIssue(str(path), f"[{i}].should_trigger", "must be true or false"))
        elif "owner" in item:
            owner = item["owner"]
            if item["should_trigger"]:
                issues.append(ValidationIssue(str(path), f"[{i}].owner", "only makes sense with should_trigger: false"))
            elif not isinstance(owner, str) or not is_valid_skill_name(owner):
                issues.append(ValidationIssue(str(path), f"[{i}].owner", "must be the kebab-case name of another skill"))
    flags = {item.get("should_trigger") for item in data if isinstance(item, dict)}
    if True not in flags:
        issues.append(ValidationIssue(str(path), "should_trigger", "needs at least one case with should_trigger: true"))
    if False not in flags:
        issues.append(ValidationIssue(str(path), "should_trigger", "needs at least one case with should_trigger: false"))
    return issues


def _validate_cases(cases_dir: Path) -> list[ValidationIssue]:
    files = sorted(cases_dir.glob("*/case.yaml")) if cases_dir.is_dir() else []
    if not files:
        return [ValidationIssue(str(cases_dir), "cases", "needs at least one <case-name>/case.yaml")]
    issues = []
    for path in files:
        try:
            data = _load_yaml(path)
        except SpecError as exc:
            issues.append(ValidationIssue(str(path), "yaml", str(exc)))
            continue
        if not isinstance(data, dict):
            issues.append(ValidationIssue(str(path), "root", "must be a mapping with prompt and checks"))
            continue
        if not str(data.get("prompt", "")).strip():
            issues.append(ValidationIssue(str(path), "prompt", "missing"))
        for key in ("preference", "reference"):
            if key in data and (not isinstance(data[key], str) or not data[key].strip()):
                issues.append(ValidationIssue(str(path), key, "must be a non-empty string"))
        checks = data.get("checks")
        if not isinstance(checks, list) or not checks:
            issues.append(ValidationIssue(str(path), "checks", "needs at least one check"))
            continue
        for i, check in enumerate(checks):
            issues.extend(_validate_check(path, i, check))
    return issues


def _validate_check(path: Path, index: int, check: Any) -> list[ValidationIssue]:
    where = f"checks[{index}]"
    if not isinstance(check, dict) or len(check) != 1:
        return [ValidationIssue(str(path), where, f"must be a single-key mapping, one of {', '.join(CHECK_TYPES)}")]
    (kind, value), = check.items()
    if kind not in CHECK_TYPES:
        return [ValidationIssue(str(path), where, f"unknown check type '{kind}', expected one of {', '.join(CHECK_TYPES)}")]
    if not isinstance(value, str) or not value.strip():
        return [ValidationIssue(str(path), f"{where}.{kind}", "must be a non-empty string")]
    if kind in ("regex", "not_regex"):
        try:
            re.compile(value)
        except re.error as exc:
            return [ValidationIssue(str(path), f"{where}.{kind}", f"invalid regex: {exc}")]
    return []


def read_skill_definition(skill_dir: Path) -> Skill:
    """Name and description from SKILL.md alone, for skills that have no evals (neighbours, lint)."""
    meta, _ = read_frontmatter_lenient(skill_dir / "SKILL.md")
    name, description = meta.get("name"), meta.get("description")
    if not isinstance(name, str) or not name.strip():
        raise SpecError(f"{skill_dir / 'SKILL.md'}: frontmatter has no name")
    if not isinstance(description, str) or not description.strip():
        raise SpecError(f"{skill_dir / 'SKILL.md'}: frontmatter has no description")
    return Skill(name=name, description=description, path=skill_dir)


def load_skill(skill_dir: Path) -> Skill:
    issues = validate(skill_dir)
    if issues:
        raise SpecError("invalid skill:\n" + "\n".join(f"  {issue}" for issue in issues))
    meta = read_frontmatter(skill_dir / "SKILL.md")
    return Skill(name=str(meta["name"]), description=str(meta["description"]), path=skill_dir)


def load_triggers(skill_dir: Path) -> list[TriggerCase]:
    data = _load_yaml(skill_dir / "evals" / "triggers.yaml")
    return [
        TriggerCase(prompt=str(item["prompt"]), should_trigger=bool(item["should_trigger"]), owner=item.get("owner"))
        for item in data
    ]


def load_cases(skill_dir: Path) -> list[OutcomeCase]:
    cases = []
    for path in sorted((skill_dir / "evals" / "cases").glob("*/case.yaml")):
        data = _load_yaml(path)
        checks = [Check(type=k, value=v) for item in data["checks"] for k, v in item.items()]
        cases.append(
            OutcomeCase(
                name=path.parent.name,
                prompt=str(data["prompt"]),
                checks=checks,
                preference=data.get("preference"),
                reference=data.get("reference"),
                files=path.parent / "files" if (path.parent / "files").is_dir() else None,
            )
        )
    return cases
