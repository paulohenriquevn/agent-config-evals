"""Draft a suite for an agent configuration, so that measuring it does not start from an empty directory.

For each memory file, rule, subagent and skill the proposer reads the file and writes cases for `obey`, and for
a subagent also prompts for `route`. Nothing a model wrote is trusted: every case goes through the validation a
hand-written case goes through, with a known good answer that must pass its checks and a known bad one that must
fail them, and only what passes is written. A case that is rejected is reported with the reason.

A drafted case says what the model read in the file. It is a draft to read before its result is believed.
"""

from __future__ import annotations

import re
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .agent_config import AgentConfig
from .checks import JudgeError, parse_json_object
from .optimize import ProposerError
from .scorecard import item_key
from .spec import (
    CASE_FILE,
    ROUTING_FILE,
    case_files,
    normalized_prompt,
    validate_routing,
    validate_suite,
)

Proposer = Callable[[str], tuple[str, float]]

DEFAULT_CASES = 3
# A file longer than this is cut before the proposer reads it, and the draft says so.
MAX_ITEM_CHARS = 30_000
# A rubric needs a judge, a file_regex a fixture and a file_command a grader script, so none of them can be
# checked before a case is written.
DRAFT_CHECK_TYPES = (
    "contains",
    "not_contains",
    "regex",
    "not_regex",
    "command",
    "not_command",
    "tool",
    "not_tool",
    "file_exists",
)
KINDS = ("memory", "rule", "agent", "skill")

PROMPT = """You write evals for one file of a coding agent's configuration.

The file is `{artifact}`, a {kind}. An eval case is a task given to the agent twice: once with this file
installed and once without it. A check then tells the two runs apart. Write {cases} cases.

Rules for a case:
- The prompt is a task a developer would really give. It never quotes the file, never names it, and never
  repeats the instruction under test: the file has to be what changes the behaviour.
- Pick instructions of the file that an agent would plausibly not follow without it, and that show in the
  answer or in the commands the agent runs.
- `checks` is a list of single-key mappings. The keys allowed are: {check_types}.
  `contains` and `regex` read the final answer; `command` and `not_command` are regular expressions over every
  Bash command of the run; `tool` and `not_tool` name a tool the agent called; `file_exists` is a relative path
  the run must leave behind.
- `known_good` is a final answer that follows the file, and it must pass every check on the answer.
  `known_bad` is a list with one final answer that does not follow it, and it must fail one.
- `name` is a short lowercase slug with hyphens.
{routing}
Reply with JSON only:
{{"cases": [{{"name": "...", "prompt": "...", "checks": [{{"contains": "..."}}], "known_good": "...",
"known_bad": ["..."]}}]{routing_shape}}}

<file>
{text}
</file>"""

ROUTING_RULE = """
This file defines the subagent `{name}`. Also write `routing`: two prompts that should make the main agent
delegate to it, with "expected": true, and two prompts on a nearby subject that should not, with
"expected": false.
"""
ROUTING_SHAPE = ', "routing": [{{"prompt": "...", "expected": true}}]'


class DraftError(Exception):
    """The draft cannot start: the suite or the named artifact is not usable."""


@dataclass(frozen=True)
class Target:
    """One item to draft for: the artifact a case names, its kind, and the file the proposer reads."""

    artifact: str
    kind: str
    name: str
    source: Path


@dataclass
class ItemDraft:
    artifact: str
    kind: str
    written: list[str] = field(default_factory=list)  # the case files written, relative to the suite
    routing: int = 0  # prompts added to routing.yaml
    rejected: list[str] = field(default_factory=list)
    skipped: str | None = None  # why nothing was asked of the proposer
    error: str | None = None  # why the proposer gave nothing usable
    truncated: bool = False
    cost_usd: float = 0.0

    @property
    def drafted(self) -> bool:
        return bool(self.written or self.routing)


def targets(config: AgentConfig) -> list[Target]:
    """Every item of the configuration a case can name, in the order of the scorecard."""
    agents = {seen_at: name for name, seen_at in config.agents()}
    found = []
    for source, seen_at in config.files:
        kind, name = item_key(seen_at, agents)
        if kind == "skill":
            if seen_at != f".claude/skills/{name}/SKILL.md":
                continue
            found.append(Target(f".claude/skills/{name}", kind, name, source))
        elif kind in KINDS:
            found.append(Target(seen_at, kind, name, source))
    return sorted(found, key=lambda target: (KINDS.index(target.kind), target.artifact))


def routed(suite: Path) -> set[str]:
    """The subagents routing.yaml already has a prompt for."""
    return {str(e["agent"]) for e in _load_routing(suite) if isinstance(e, dict) and "agent" in e}


def covered(suite: Path) -> set[str]:
    """The artifacts the suite already has a case for."""
    found = set()
    for path in case_files(suite / "cases"):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))  # pragma: no mutate (UTF-8 hosts)
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(data, dict) and isinstance(data.get("artifact"), str):
            found.add(data["artifact"])
    return found


def _existing_prompts(suite: Path) -> set[str]:
    prompts = set()
    for path in case_files(suite / "cases"):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))  # pragma: no mutate (UTF-8 hosts)
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(data, dict):
            prompts.add(normalized_prompt(str(data.get("prompt", ""))))
    return prompts


def build_prompt(target: Target, text: str, cases: int) -> str:
    routing = ROUTING_RULE.format(name=target.name) if target.kind == "agent" else ""
    return PROMPT.format(
        artifact=target.artifact,
        kind={"memory": "memory file", "rule": "rule", "agent": "subagent definition", "skill": "skill"}[target.kind],
        cases=cases,
        check_types=", ".join(DRAFT_CHECK_TYPES),
        routing=routing,
        routing_shape=ROUTING_SHAPE.format() if target.kind == "agent" else "",
        text=text,
    )


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48].strip("-")


def _case_dir(suite: Path, target: Target, name: str) -> Path:
    """A directory for the case that no other case has: `<item>-<name>`, then `-2`, `-3` and so on."""
    base = slug(f"{target.name.removesuffix('.md').split('/')[-1]}-{name}") or "case"
    candidate, number = suite / "cases" / base, 1
    while candidate.exists():
        number += 1
        candidate = suite / "cases" / f"{base}-{number}"
    return candidate


def _case_problems(case: dict[str, Any], config: AgentConfig) -> list[str]:
    """What the validation of a hand-written case says about this one, plus what only a draft must respect."""
    problems = []
    checks = case.get("checks")
    for check in checks if isinstance(checks, list) else []:
        kind = next(iter(check), None) if isinstance(check, dict) else None
        if isinstance(kind, str) and kind not in DRAFT_CHECK_TYPES:
            problems.append(f"check type {kind!r} is not one a draft may use")
    if not case.get("known_good"):
        problems.append("known_good is missing")
    if not case.get("known_bad"):
        problems.append("known_bad is missing")
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "cases" / "candidate" / CASE_FILE
        path.parent.mkdir(parents=True)
        # Written only to be validated, and validation reads the values: not their order, not how they are escaped.
        candidate = yaml.safe_dump(
            case,
            sort_keys=False,  # pragma: no mutate (validation does not read the order of the keys)
            allow_unicode=True,  # pragma: no mutate (an escaped character loads back the same)
        )
        path.write_text(candidate, encoding="utf-8")  # pragma: no mutate (same on a UTF-8 host)
        issues = validate_suite(
            Path(scratch),
            config,  # pragma: no mutate (only asked whether it has the artifact, and it has every target)
        )
        problems += [f"{issue.field}: {issue.message}" for issue in issues]
    return problems


def _draft_cases(
    suite: Path, target: Target, proposed: Any, config: AgentConfig, prompts: set[str], draft: ItemDraft
) -> None:
    for index, entry in enumerate(proposed if isinstance(proposed, list) else []):
        label = f"case {index + 1}"
        if not isinstance(entry, dict):
            draft.rejected.append(f"{label}: not a mapping")
            continue
        name = str(entry.get("name") or f"case-{index + 1}")
        case = {
            "prompt": entry.get("prompt"),
            "artifact": target.artifact,
            "checks": entry.get("checks"),
            "known_good": entry.get("known_good"),
            "known_bad": entry.get("known_bad"),
        }
        problems = _case_problems(
            case,
            config,  # pragma: no mutate (only asked whether it has the artifact, and it has every target)
        )
        key = normalized_prompt(str(case["prompt"] or ""))
        if not problems and key in prompts:
            problems.append("prompt: the suite already has a case with this prompt")
        if problems:
            draft.rejected.append(f"{label} ({name}): {'; '.join(problems)}")
            continue
        prompts.add(key)
        directory = _case_dir(suite, target, name)
        directory.mkdir(parents=True)
        written = yaml.safe_dump(
            case,
            sort_keys=False,  # pragma: no mutate (None keeps the order too, and a test holds the order)
            allow_unicode=True,
            width=100,
        )
        (directory / CASE_FILE).write_text(written, encoding="utf-8")  # pragma: no mutate (same on a UTF-8 host)
        draft.written.append((directory / CASE_FILE).relative_to(suite).as_posix())


def _load_routing(suite: Path) -> list[Any]:
    path = suite / ROUTING_FILE
    if not path.is_file():
        return []
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))  # pragma: no mutate (UTF-8 hosts)
    except yaml.YAMLError:
        data = None  # pragma: no mutate (anything that is no list is refused below)
    if not isinstance(data, list):
        # Adding prompts would replace whatever the file holds, and a draft never replaces a file.
        raise DraftError(f"{path} is not a list of prompts; fix it or remove it")
    return data


def _draft_routing(suite: Path, target: Target, proposed: Any, config: AgentConfig, draft: ItemDraft) -> None:
    """Add the prompts for this subagent to routing.yaml, when they are usable and cover both answers."""
    existing = _load_routing(suite)
    known = {normalized_prompt(str(e.get("prompt", ""))) for e in existing if isinstance(e, dict)}
    entries = []
    for index, entry in enumerate(proposed if isinstance(proposed, list) else []):
        usable = isinstance(entry, dict) and isinstance(entry.get("prompt"), str) and entry["prompt"].strip()
        if not usable or not isinstance(entry.get("expected"), bool):
            draft.rejected.append(f"routing prompt {index + 1}: needs a prompt and expected true or false")
            continue
        if normalized_prompt(entry["prompt"]) in known:
            draft.rejected.append(f"routing prompt {index + 1}: routing.yaml already has this prompt")
            continue
        known.add(normalized_prompt(entry["prompt"]))
        entries.append({"prompt": entry["prompt"].strip(), "agent": target.name, "expected": entry["expected"]})
    if not entries:
        return
    if {entry["expected"] for entry in entries} != {True, False}:
        draft.rejected.append("routing: needs a prompt expected to reach the subagent and one expected not to")
        return
    merged = existing + entries
    with tempfile.TemporaryDirectory() as scratch:
        candidate = yaml.safe_dump(
            merged,
            sort_keys=False,  # pragma: no mutate (None keeps the order too, and a test holds the order)
        )
        (Path(scratch) / ROUTING_FILE).write_text(candidate, encoding="utf-8")  # pragma: no mutate (ASCII only)
        issues = validate_routing(Path(scratch), config)
    if issues:
        draft.rejected.append(f"routing: {'; '.join(f'{issue.field}: {issue.message}' for issue in issues)}")
        return
    suite.mkdir(parents=True, exist_ok=True)
    written = yaml.safe_dump(
        merged,
        sort_keys=False,  # pragma: no mutate (None keeps the order too, and a test holds the order)
        allow_unicode=True,
        width=100,
    )
    (suite / ROUTING_FILE).write_text(written, encoding="utf-8")  # pragma: no mutate (same on a UTF-8 host)
    draft.routing = len(entries)


def _select(found: Sequence[Target], artifacts: Sequence[str]) -> list[Target]:
    if not artifacts:
        return list(found)
    known = {target.artifact: target for target in found}
    unknown = [artifact for artifact in artifacts if artifact not in known]
    if unknown:
        listed = ", ".join(known) or "none"
        raise DraftError(f"{', '.join(unknown)} is not an item of the configuration; it has {listed}")
    return [known[artifact] for artifact in dict.fromkeys(artifacts)]


def run_draft(
    config: AgentConfig,
    suite: Path,
    proposer: Proposer,
    artifacts: Sequence[str] = (),
    cases: int = DEFAULT_CASES,
) -> list[ItemDraft]:
    """Draft cases for each item of `config` the suite has none for, or for the `artifacts` named.

    An item named in `artifacts` is drafted again even when the suite covers it. Existing files are never
    replaced: a new case gets a directory of its own, and routing prompts are added to the ones already there.
    """
    if suite.exists() and not suite.is_dir():
        raise DraftError(f"{suite} is not a directory")
    selected = _select(targets(config), artifacts)
    already = covered(suite)
    agents_routed = routed(suite)
    prompts = _existing_prompts(suite)
    drafts = []
    for target in selected:
        draft = ItemDraft(target.artifact, target.kind)
        drafts.append(draft)
        if not artifacts and (target.artifact in already or (target.kind == "agent" and target.name in agents_routed)):
            draft.skipped = "the suite already has a case for it"
            continue
        text = target.source.read_text(encoding="utf-8", errors="replace")  # pragma: no mutate (UTF-8 hosts)
        if not text.strip():
            draft.skipped = "the file is empty"
            continue
        draft.truncated = len(text) > MAX_ITEM_CHARS
        try:
            reply, draft.cost_usd = proposer(build_prompt(target, text[:MAX_ITEM_CHARS], cases))
            data = parse_json_object(reply)
        except ProposerError as exc:
            draft.error = str(exc)
            continue
        except JudgeError as exc:
            draft.error = f"the reply is not a JSON object: {exc}"
            continue
        _draft_cases(
            suite,
            target,
            data.get("cases"),
            config,  # pragma: no mutate (only asked whether it has the artifact, and it has every target)
            prompts,
            draft,
        )
        if target.kind == "agent":
            _draft_routing(suite, target, data.get("routing"), config, draft)
        if not draft.drafted and not draft.rejected:
            draft.error = "the reply has no case"
    return drafts


def draft_lines(drafts: Sequence[ItemDraft]) -> list[str]:
    lines = []
    for draft in drafts:
        if draft.skipped:
            lines.append(f"skipped  {draft.artifact}: {draft.skipped}")
            continue
        if draft.error:
            lines.append(f"FAILED   {draft.artifact}: {draft.error}")
            continue
        parts = [f"{len(draft.written)} case(s)"]
        if draft.routing:
            parts.append(f"{draft.routing} routing prompt(s)")
        if draft.rejected:
            parts.append(f"{len(draft.rejected)} rejected")
        note = f" (read only its first {MAX_ITEM_CHARS} chars)" if draft.truncated else ""
        lines.append(f"{'drafted' if draft.drafted else 'FAILED '}  {draft.artifact}: {', '.join(parts)}{note}")
        lines += [f"    wrote {path}" for path in draft.written]
        lines += [f"    rejected {reason}" for reason in draft.rejected]
    written = sum(len(draft.written) for draft in drafts)
    routing = sum(draft.routing for draft in drafts)
    cost = sum(draft.cost_usd for draft in drafts)
    lines.append(f"{written} case(s) and {routing} routing prompt(s) written, proposer cost ${cost:.4f}")
    return lines


def failed(drafts: Sequence[ItemDraft]) -> bool:
    """True when an item that was asked for got nothing, so a pipeline can tell a full draft from a partial one."""
    return any(not draft.skipped and not draft.drafted for draft in drafts)
