"""Skill and eval file formats: loading and validation.

A skill directory looks like this:

    my-skill/
      SKILL.md                     # frontmatter with name and description
      evals/
        triggers.yaml              # prompts that should and should not fire the skill
        cases/<case-name>/outcome.yaml  # a prompt plus checks on the final answer
"""

from __future__ import annotations

import re
import shlex
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml

SKILL_NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
SKILL_NAME_MAX_LENGTH = 64
# Checks on the final answer that need no model.
DETERMINISTIC_CHECK_TYPES = ("contains", "not_contains", "regex", "not_regex")
# Checks on what the run did: its Bash commands and the tools it called.
TRAJECTORY_CHECK_TYPES = ("command", "not_command", "tool", "not_tool")
# Checks on the files the run left in its working directory.
WORKSPACE_CHECK_TYPES = ("file_exists", "file_regex", "file_command")
RUN_CHECK_TYPES = TRAJECTORY_CHECK_TYPES + WORKSPACE_CHECK_TYPES
CHECK_TYPES = (*DETERMINISTIC_CHECK_TYPES, "rubric", *RUN_CHECK_TYPES)
# Check types whose value is a regular expression.
REGEX_CHECK_TYPES = ("regex", "not_regex", "command", "not_command", "file_regex")
CASE_KEYS = ("prompt", "checks", "preference", "reference", "known_good", "known_bad", "split")
# A case of a configuration suite also names the file it tests.
SUITE_CASE_KEYS = (*CASE_KEYS, "artifact")
# In a case's files/, these would survive in the arm that runs without the artifact.
CONFIG_FIXTURE_NAMES = (".claude", "AGENTS.md", "CLAUDE.md")
# dev is what you iterate on; test is held back to check that a change generalizes.
SPLITS = ("dev", "test")
DEFAULT_SPLIT = "dev"
# What the `run` of a file_command may name: the file, the run's working directory, and the directory the cases
# were loaded from (the skill under test, or the suite of `obey`).
FILE_COMMAND_PLACEHOLDERS = ("path", "workdir", "skill_dir")


def normalized_prompt(prompt: str) -> str:
    """The form used to find the same prompt in two splits: case and spacing do not make it new."""
    return " ".join(prompt.lower().split())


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
    split: str = DEFAULT_SPLIT


@dataclass(frozen=True)
class Check:
    type: str
    value: str
    path: str | None = None  # the file a workspace check reads, relative to the run's working directory
    # For file_command, `value` is the grader command, with the placeholders of FILE_COMMAND_PLACEHOLDERS.

    @property
    def is_deterministic(self) -> bool:
        """True for a check the final answer alone decides, which is what known answers can be graded with."""
        return self.type in DETERMINISTIC_CHECK_TYPES

    @property
    def is_on_run(self) -> bool:
        return self.type in RUN_CHECK_TYPES


def deterministic_check_passes(check: Check, text: str) -> bool:
    """Grade a check that needs no model. A rubric check raises, since only a judge can grade it."""
    if check.type == "contains":
        return check.value in text
    if check.type == "not_contains":
        return check.value not in text
    if check.type == "regex":
        return re.search(check.value, text, re.MULTILINE) is not None
    if check.type == "not_regex":
        return re.search(check.value, text, re.MULTILINE) is None
    raise ValueError(f"check type {check.type!r} needs a judge")


@dataclass(frozen=True)
class OutcomeCase:
    name: str
    prompt: str
    checks: list[Check] = field(default_factory=list)
    preference: str | None = None  # criterion for the blind pairwise judge
    reference: str | None = None  # facts the judges need to grade, which the skill knows and they do not
    files: Path | None = None  # copied into the run's working directory before the prompt
    known_good: str | None = None  # a correct answer: every deterministic check must pass it
    known_bad: tuple[str, ...] = ()  # wrong answers: each must fail a check
    split: str = DEFAULT_SPLIT
    artifact: str | None = None  # in a configuration suite: the file under test, as the agent sees its path


@dataclass(frozen=True)
class FileCommand:
    """A grader the runner starts on a file the agent left, while the run's working directory still exists.

    `skill_dir` is the directory on the host the cases came from, the same in both arms; None where there is none.
    """

    path: str
    run: str
    skill_dir: Path | None = None


def is_valid_skill_name(name: str) -> bool:
    return len(name) <= SKILL_NAME_MAX_LENGTH and bool(SKILL_NAME_PATTERN.match(name))


def _frontmatter_block(skill_md: Path) -> str:
    try:
        text = skill_md.read_text(encoding="utf-8")  # pragma: no mutate (same on a UTF-8 host; CI runs on one)
    except OSError as exc:
        raise SpecError(f"{skill_md}: cannot be read: {exc.strerror}") from exc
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


def strict_yaml_warning(skill_md: Path) -> str | None:
    """Why a strict YAML parser rejects a frontmatter that Claude Code reads, or None when it does not."""
    _, strict_error = read_frontmatter_lenient(skill_md)
    if strict_error is None:
        return None
    return f"{skill_md}: Claude Code reads it, strict YAML parsers do not ({strict_error}); quote the value"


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
        return yaml.safe_load(path.read_text(encoding="utf-8"))  # pragma: no mutate (same on a UTF-8 host)
    except yaml.YAMLError as exc:
        raise SpecError(f"{path}: not valid YAML: {exc}") from exc


def validate(skill_dir: Path) -> list[ValidationIssue]:
    """Return every problem found in a skill directory. An empty list means it is valid."""
    issues: list[ValidationIssue] = []
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file():
        return [ValidationIssue(str(skill_md), "file", "SKILL.md not found")]

    # Lenient, as Claude Code reads it: an unquoted ': ' in the description is a lint warning, not a reason
    # to refuse a skill that loads.
    try:
        meta, strict_error = read_frontmatter_lenient(skill_md)
    except SpecError as exc:
        return [ValidationIssue(str(skill_md), "frontmatter", str(exc))]
    if strict_error and not meta:
        return [ValidationIssue(str(skill_md), "frontmatter", f"{skill_md}: {strict_error}")]

    name = meta.get("name")
    if not name:
        issues.append(ValidationIssue(str(skill_md), "name", "missing"))
    elif not is_valid_skill_name(str(name)):
        issues.append(
            ValidationIssue(
                str(skill_md), "name", f"'{name}' must be kebab-case, at most {SKILL_NAME_MAX_LENGTH} characters"
            )
        )
    elif name != skill_dir.name:
        issues.append(
            ValidationIssue(str(skill_md), "name", f"'{name}' must match the directory name '{skill_dir.name}'")
        )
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
        if isinstance(item, dict) and item.get("split", DEFAULT_SPLIT) not in SPLITS:
            issues.append(ValidationIssue(str(path), f"[{i}].split", f"must be one of {', '.join(SPLITS)}"))
        if not isinstance(item, dict) or not str(item.get("prompt", "")).strip():
            issues.append(ValidationIssue(str(path), f"[{i}].prompt", "missing"))
        elif not isinstance(item.get("should_trigger"), bool):
            issues.append(ValidationIssue(str(path), f"[{i}].should_trigger", "must be true or false"))
        elif "owner" in item:
            owner = item["owner"]
            if item["should_trigger"]:
                issues.append(ValidationIssue(str(path), f"[{i}].owner", "only makes sense with should_trigger: false"))
            elif not isinstance(owner, str) or not is_valid_skill_name(owner):
                issues.append(
                    ValidationIssue(str(path), f"[{i}].owner", "must be the kebab-case name of another skill")
                )
    items = [item for item in data if isinstance(item, dict) and item.get("split", DEFAULT_SPLIT) in SPLITS]
    present = sorted({item.get("split", DEFAULT_SPLIT) for item in items}) or [DEFAULT_SPLIT]
    for split in present:
        flags = {item.get("should_trigger") for item in items if item.get("split", DEFAULT_SPLIT) == split}
        where = "" if present == [DEFAULT_SPLIT] else f"split '{split}' "
        for wanted in (True, False):
            if wanted not in flags:
                issues.append(
                    ValidationIssue(
                        str(path),
                        "should_trigger",
                        f"{where}needs at least one case with should_trigger: {str(wanted).lower()}",
                    )
                )
    issues.extend(
        _cross_split_duplicates(str(path), [(str(i.get("prompt", "")), i.get("split", DEFAULT_SPLIT)) for i in items])
    )
    return issues


def _cross_split_duplicates(file: str, prompts: list[tuple[str, str]]) -> list[ValidationIssue]:
    """A prompt in both splits leaks the test set into development."""
    splits_by_prompt: dict[str, set[str]] = {}
    for prompt, split in prompts:
        if prompt.strip():
            splits_by_prompt.setdefault(normalized_prompt(prompt), set()).add(split)
    return [
        ValidationIssue(file, "prompt", f"{prompt!r} is in both dev and test")
        for prompt, splits in splits_by_prompt.items()
        if len(splits) > 1
    ]


CASE_FILE = "outcome.yaml"
# The name agent-config-evals read before 0.8.0. `claude plugin eval` loads every evals/**/case.yaml as its own case,
# so a case.yaml here may belong to that suite and is never read.
LEGACY_CASE_FILE = "case.yaml"


def case_files(cases_dir: Path) -> list[Path]:
    """The outcome.yaml of each case directory."""
    return sorted(p / CASE_FILE for p in cases_dir.glob("*") if (p / CASE_FILE).is_file())


def legacy_case_files(skill_dir: Path) -> list[Path]:
    """case.yaml files in case directories that have no outcome.yaml: probably cases written before 0.8.0."""
    return sorted(
        p / LEGACY_CASE_FILE
        for p in (skill_dir / "evals" / "cases").glob("*")
        if (p / LEGACY_CASE_FILE).is_file() and not (p / CASE_FILE).is_file()
    )


class ConfigArtifacts(Protocol):
    """What a suite needs from the configuration it tests: whether an artifact is in it, and the ones that are."""

    def has(self, artifact: str) -> bool: ...
    def artifacts(self) -> list[str]: ...


def validate_suite(suite_dir: Path, config: ConfigArtifacts | None) -> list[ValidationIssue]:
    """Every problem in a configuration suite. With `config`, each artifact must be in that configuration."""
    return _validate_cases(suite_dir / "cases", in_suite=True, config=config)


def _validate_artifact(path: Path, data: dict[str, Any], config: ConfigArtifacts | None) -> list[ValidationIssue]:
    artifact = data.get("artifact")
    issues = []
    if not isinstance(artifact, str) or not artifact.strip():
        issues.append(ValidationIssue(str(path), "artifact", "missing: the configuration file this case tests"))
    elif config is not None and not config.has(artifact):
        issues.append(
            ValidationIssue(
                str(path),
                "artifact",
                f"{artifact} is not in the configuration; it has {', '.join(config.artifacts())}",
            )
        )
    carried = [name for name in CONFIG_FIXTURE_NAMES if (path.parent / "files" / name).exists()]
    if carried:
        issues.append(
            ValidationIssue(
                str(path),
                "files",
                f"holds {', '.join(carried)}: configuration belongs in --config, where each arm controls it",
            )
        )
    return issues


def _validate_cases(
    cases_dir: Path, in_suite: bool = False, config: ConfigArtifacts | None = None
) -> list[ValidationIssue]:
    files = case_files(cases_dir)
    if not files:
        return [ValidationIssue(str(cases_dir), "cases", f"needs at least one <case-name>/{CASE_FILE}")]
    issues: list[ValidationIssue] = []
    prompts: list[tuple[str, str]] = []
    for path in files:
        try:
            data = _load_yaml(path)
        except SpecError as exc:
            issues.append(ValidationIssue(str(path), "yaml", str(exc)))
            continue
        if not isinstance(data, dict):
            issues.append(ValidationIssue(str(path), "root", "must be a mapping with prompt and checks"))
            continue
        keys = SUITE_CASE_KEYS if in_suite else CASE_KEYS
        for key in data:
            if key not in keys:
                issues.append(ValidationIssue(str(path), str(key), f"unknown key, expected one of {', '.join(keys)}"))
        if in_suite:
            issues.extend(_validate_artifact(path, data, config))
        if not str(data.get("prompt", "")).strip():
            issues.append(ValidationIssue(str(path), "prompt", "missing"))
        if data.get("split", DEFAULT_SPLIT) not in SPLITS:
            issues.append(ValidationIssue(str(path), "split", f"must be one of {', '.join(SPLITS)}"))
        else:
            prompts.append((str(data.get("prompt", "")), data.get("split", DEFAULT_SPLIT)))
        for key in ("preference", "reference", "known_good"):
            if key in data and not _non_empty_string(data[key]):
                issues.append(ValidationIssue(str(path), key, "must be a non-empty string"))
        known_bad = data.get("known_bad", [])
        if not isinstance(known_bad, list) or (not known_bad and "known_bad" in data):
            issues.append(ValidationIssue(str(path), "known_bad", "must be a non-empty list of answers"))
            known_bad = []
        for i, answer in enumerate(known_bad):
            if not _non_empty_string(answer):
                issues.append(ValidationIssue(str(path), f"known_bad[{i}]", "must be a non-empty string"))
        checks = data.get("checks")
        if not isinstance(checks, list) or not checks:
            issues.append(ValidationIssue(str(path), "checks", "needs at least one check"))
            continue
        check_issues = [issue for i, check in enumerate(checks) for issue in _validate_check(path, i, check)]
        issues.extend(check_issues)
        if not check_issues and not any(
            issue.field.startswith("known_") for issue in issues if issue.file == str(path)
        ):
            issues.extend(_validate_known_answers(path, _parse_checks(checks), data.get("known_good"), known_bad))
    issues.extend(_cross_split_duplicates(str(cases_dir), prompts))
    return issues


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _parse_check(kind: str, value: Any) -> Check:
    if kind == "file_regex":
        return Check(kind, value["regex"], path=value["path"])
    if kind == "file_command":
        return Check(kind, value["run"], path=value["path"])
    return Check(kind, value, path=value if kind == "file_exists" else None)


def _parse_checks(items: list[dict[str, Any]]) -> list[Check]:
    return [_parse_check(k, v) for item in items for k, v in item.items()]


def capture_paths(case: OutcomeCase) -> tuple[str, ...]:
    """The files the case's checks read as text, each once, in the order of the checks.

    A file_command file is left out: a grader reads it in place, and it may well not be text.
    """
    return tuple(
        dict.fromkeys(check.path for check in case.checks if check.path is not None and check.type != "file_command")
    )


def file_commands(case: OutcomeCase, skill_dir: Path | None) -> tuple[FileCommand, ...]:
    """The graders the case's file_command checks start, each once, in the order of the checks.

    `skill_dir` is made absolute: the grader runs in the run's working directory, where a relative one points nowhere.
    """
    absolute = skill_dir.resolve() if skill_dir is not None else None
    return tuple(
        dict.fromkeys(
            FileCommand(check.path, check.value, absolute)
            for check in case.checks
            if check.type == "file_command" and check.path is not None
        )
    )


def uses_skill_dir(run: str) -> bool:
    """Whether a valid file_command names {skill_dir}."""
    return any(field == "skill_dir" for _, field, _, _ in string.Formatter().parse(run))


def _is_inside_workdir(path: str) -> bool:
    parts = Path(path).parts
    return not Path(path).is_absolute() and ".." not in parts


def _validate_known_answers(
    path: Path, checks: list[Check], known_good: str | None, known_bad: list[str]
) -> list[ValidationIssue]:
    """Grade the known answers with the deterministic checks, the part that needs no model."""
    offline = [(i, c) for i, c in enumerate(checks) if c.is_deterministic]
    has_rubric = len(offline) < len(checks)
    issues = []
    if known_good is not None:
        for i, check in offline:
            if not deterministic_check_passes(check, known_good):
                issues.append(
                    ValidationIssue(str(path), "known_good", f"fails checks[{i}] ({check.type}: {check.value!r})")
                )
    for j, answer in enumerate(known_bad):
        if all(deterministic_check_passes(c, answer) for _, c in offline) and not has_rubric:
            issues.append(
                ValidationIssue(str(path), f"known_bad[{j}]", "passes every check, so the case cannot fail this answer")
            )
    return issues


@dataclass(frozen=True)
class KnownAnswerCoverage:
    cases: int
    with_known_good: int
    known_bad_rejected_offline: int
    known_bad_left_to_rubric: int


def known_answer_coverage(cases: list[OutcomeCase]) -> KnownAnswerCoverage:
    """How much of the suite has known answers, and how many wrong ones only a rubric can reject."""
    rejected = left = 0
    for case in cases:
        offline = [c for c in case.checks if c.is_deterministic]
        for answer in case.known_bad:
            if all(deterministic_check_passes(c, answer) for c in offline):
                left += 1
            else:
                rejected += 1
    return KnownAnswerCoverage(
        cases=len(cases),
        with_known_good=sum(case.known_good is not None for case in cases),
        known_bad_rejected_offline=rejected,
        known_bad_left_to_rubric=left,
    )


def _validate_check(path: Path, index: int, check: Any) -> list[ValidationIssue]:
    where = f"checks[{index}]"
    if not isinstance(check, dict) or len(check) != 1:
        return [ValidationIssue(str(path), where, f"must be a single-key mapping, one of {', '.join(CHECK_TYPES)}")]
    ((kind, value),) = check.items()
    if kind not in CHECK_TYPES:
        return [
            ValidationIssue(str(path), where, f"unknown check type '{kind}', expected one of {', '.join(CHECK_TYPES)}")
        ]
    if kind == "file_regex":
        if not isinstance(value, dict) or not set(value) <= {"path", "regex"}:
            return [ValidationIssue(str(path), f"{where}.{kind}", "must be a mapping with path and regex")]
        return [
            issue
            for key, as_kind in (("path", "file_exists"), ("regex", "regex"))
            for issue in _validate_check_value(path, f"{where}.{kind}.{key}", as_kind, value.get(key))
        ]
    if kind == "file_command":
        if not isinstance(value, dict) or not set(value) <= {"path", "run"}:
            return [ValidationIssue(str(path), f"{where}.{kind}", "must be a mapping with path and run")]
        return [
            issue
            for key, as_kind in (("path", "file_exists"), ("run", "file_command"))
            for issue in _validate_check_value(path, f"{where}.{kind}.{key}", as_kind, value.get(key))
        ]
    return _validate_check_value(path, f"{where}.{kind}", kind, value)


def file_command_problem(run: str) -> str | None:
    """Why a file_command's `run` cannot be started, or None when it can."""
    allowed = ", ".join(f"{{{name}}}" for name in FILE_COMMAND_PLACEHOLDERS[:-1])
    allowed += f" or {{{FILE_COMMAND_PLACEHOLDERS[-1]}}}"
    try:
        fields = list(string.Formatter().parse(run))
    except ValueError as exc:
        return f"cannot be read as a command: {exc}; write a literal brace as {{{{ or }}}}"
    for _, field_name, spec, conversion in fields:
        if field_name is None:
            continue
        if field_name not in FILE_COMMAND_PLACEHOLDERS or spec or conversion:
            written = field_name + (f"!{conversion}" if conversion else "") + (f":{spec}" if spec else "")
            return f"unknown placeholder {{{written}}}; use {allowed}"
    try:
        argv = shlex.split(run)
    except ValueError as exc:
        return f"cannot be read as a command: {exc}"
    return None if argv else "cannot be read as a command: it is empty"


def _validate_check_value(path: Path, where: str, kind: str, value: Any) -> list[ValidationIssue]:
    if not isinstance(value, str) or not value.strip():
        return [ValidationIssue(str(path), where, "must be a non-empty string")]
    if kind in REGEX_CHECK_TYPES:
        try:
            re.compile(value)
        except re.error as exc:
            return [ValidationIssue(str(path), where, f"invalid regex: {exc}")]
    if kind == "file_exists" and not _is_inside_workdir(value):
        return [ValidationIssue(str(path), where, "must be a relative path inside the working directory")]
    if kind == "file_command":
        problem = file_command_problem(value)
        if problem:
            return [ValidationIssue(str(path), where, problem)]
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
    meta, _ = read_frontmatter_lenient(skill_dir / "SKILL.md")
    return Skill(name=str(meta["name"]), description=str(meta["description"]), path=skill_dir)


def load_triggers(skill_dir: Path) -> list[TriggerCase]:
    data = _load_yaml(skill_dir / "evals" / "triggers.yaml")
    return [
        TriggerCase(
            prompt=str(item["prompt"]),
            should_trigger=bool(item["should_trigger"]),
            owner=item.get("owner"),
            split=item.get("split", DEFAULT_SPLIT),
        )
        for item in data
    ]


def load_cases(skill_dir: Path) -> list[OutcomeCase]:
    return _load_cases_in(skill_dir / "evals" / "cases")


def load_suite(suite_dir: Path) -> list[OutcomeCase]:
    """The cases of a configuration suite, which live in <suite>/cases/<name>/outcome.yaml."""
    return _load_cases_in(suite_dir / "cases")


def _load_cases_in(cases_dir: Path) -> list[OutcomeCase]:
    cases = []
    for path in case_files(cases_dir):
        data = _load_yaml(path)
        checks = _parse_checks(data["checks"])
        cases.append(
            OutcomeCase(
                name=path.parent.name,
                prompt=str(data["prompt"]),
                checks=checks,
                preference=data.get("preference"),
                reference=data.get("reference"),
                files=path.parent / "files" if (path.parent / "files").is_dir() else None,
                known_good=data.get("known_good"),
                known_bad=tuple(data.get("known_bad", [])),
                split=data.get("split", DEFAULT_SPLIT),
                artifact=data.get("artifact"),
            )
        )
    return cases


# --- routing ---------------------------------------------------------------------------------------

ROUTING_FILE = "routing.yaml"
ROUTE_KINDS = ("agent", "loads")
ROUTE_KEYS = ("prompt", *ROUTE_KINDS, "expected")


@dataclass(frozen=True)
class RouteCase:
    prompt: str
    kind: str  # "agent": a subagent is called; "loads": a memory file or rule enters the context
    target: str
    expected: bool


class RoutingTargets(Protocol):
    """What routing needs from the configuration: its subagents, its files, and the ones whose load is reported."""

    def agent_names(self) -> list[str]: ...
    def artifacts(self) -> list[str]: ...
    def instruction_files(self) -> list[str]: ...


def routing_files(suite_dir: Path) -> Path | None:
    """The project every routing prompt runs in, <suite>/files, when the suite has one."""
    files = suite_dir / "files"
    return files if files.is_dir() else None


def has_routing(suite_dir: Path) -> bool:
    return (suite_dir / ROUTING_FILE).is_file()


def load_routing(suite_dir: Path) -> list[RouteCase]:
    cases = []
    for item in _load_yaml(suite_dir / ROUTING_FILE):
        kind = next(k for k in ROUTE_KINDS if k in item)
        cases.append(RouteCase(str(item["prompt"]), kind, str(item[kind]), bool(item["expected"])))
    return cases


def _validate_route_target(
    file: str, where: str, kind: str, target: Any, config: RoutingTargets
) -> list[ValidationIssue]:
    if not _non_empty_string(target):
        return [ValidationIssue(file, f"{where}.{kind}", "must be a non-empty string")]
    if kind == "agent":
        names = config.agent_names()
        if target not in names:
            known = ", ".join(names) or "none"
            return [
                ValidationIssue(
                    file, f"{where}.agent", f"{target} is not a subagent of the configuration; it has {known}"
                )
            ]
        return []
    if target == "AGENTS.md" and target in config.artifacts():
        return [
            ValidationIssue(
                file, f"{where}.loads", "Claude Code reports no load for AGENTS.md, so it cannot be measured here"
            )
        ]
    files = config.instruction_files()
    if target not in files:
        known = ", ".join(files) or "none"
        return [
            ValidationIssue(
                file,
                f"{where}.loads",
                f"{target} is not a memory file or rule of the configuration; it has {known}",
            )
        ]
    return []


def validate_routing(suite_dir: Path, config: RoutingTargets) -> list[ValidationIssue]:
    """Every problem in a suite's routing.yaml, checked against the configuration it routes in."""
    path = suite_dir / ROUTING_FILE
    file = str(path)
    if not path.is_file():
        return [ValidationIssue(file, "file", f"{ROUTING_FILE} not found")]
    try:
        data = _load_yaml(path)
    except SpecError as exc:
        return [ValidationIssue(file, "yaml", str(exc))]
    if not isinstance(data, list) or not data:
        return [ValidationIssue(file, "root", "must be a non-empty list of {prompt, agent or loads, expected}")]
    issues: list[ValidationIssue] = []
    carried = [name for name in CONFIG_FIXTURE_NAMES if (suite_dir / "files" / name).exists()]
    if carried:
        issues.append(
            ValidationIssue(
                str(suite_dir / "files"), "files", f"holds {', '.join(carried)}: configuration belongs in --config"
            )
        )
    expected_by_target: dict[tuple[str, str], set[bool]] = {}
    for i, item in enumerate(data):
        where = f"[{i}]"
        if not isinstance(item, dict):
            issues.append(ValidationIssue(file, where, "must be a mapping"))
            continue
        found = len(issues)
        for key in item:
            if key not in ROUTE_KEYS:
                issues.append(
                    ValidationIssue(file, f"{where}.{key}", f"unknown key, expected one of {', '.join(ROUTE_KEYS)}")
                )
        if not _non_empty_string(item.get("prompt")):
            issues.append(ValidationIssue(file, f"{where}.prompt", "missing"))
        kinds = [k for k in ROUTE_KINDS if k in item]
        if len(kinds) != 1:
            issues.append(ValidationIssue(file, where, f"needs exactly one of {', '.join(ROUTE_KINDS)}"))
            continue
        (kind,) = kinds
        issues.extend(_validate_route_target(file, where, kind, item[kind], config))
        if not isinstance(item.get("expected"), bool):
            issues.append(ValidationIssue(file, f"{where}.expected", "must be true or false"))
        if len(issues) == found:
            expected_by_target.setdefault((kind, item[kind]), set()).add(item["expected"])
    if not issues:
        # Without a prompt that should not hit, precision has nothing to count; without one that should, recall.
        for (_, target), seen in expected_by_target.items():
            for wanted in (True, False):
                if wanted not in seen:
                    issues.append(
                        ValidationIssue(
                            file, "expected", f"{target} needs at least one prompt with expected: {str(wanted).lower()}"
                        )
                    )
    return issues
