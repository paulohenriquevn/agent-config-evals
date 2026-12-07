"""One line per item of an agent configuration: what was measured about it, and a score from 0 to 100.

An item is a memory file, a rule, a subagent or a skill. Each stored report says something about some items:

    followed   how often the checks pass with the item installed          obey, compare
    effect     how much of that is lost when the item is removed          obey, compare
    reached    whether the prompts written for it reach it, and only them  route, triggers
    lint       whether the offline check of the configuration is clean     lint --config

Every dimension goes from 0 to 100 and the score is their plain mean. The equal weights are a convention and
not a measurement, so the dimensions are always shown next to the score. An item with none of the first three
has no score: it was not measured, which is not the same as scoring zero.

Next to the score each item carries what it costs, the characters it puts in the context of every session,
and one action that `advise` derives from the facts above: remove, improve, retest, measure or keep.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from .agent_config import AgentConfig, skill_of
from .config_lint import always_loaded
from .lint import LintIssue
from .stats import ALPHA

if TYPE_CHECKING:
    from .report import Suite

DIMENSIONS = ("followed", "effect", "reached", "lint")
MEASURED = ("followed", "effect", "reached")
KINDS = ("memory", "rule", "agent", "skill", "other")
MEMORY_FILES = ("CLAUDE.md", "AGENTS.md", ".claude/CLAUDE.md")
LINT_CLEAN, LINT_WARNING, LINT_ERROR = 100.0, 50.0, 0.0
# What an exact test without a p-value counts as: not clear. Any value over ALPHA says the same.
NO_P_VALUE = 1.0
# In the order a reader should act on them.
ACTIONS = ("remove", "improve", "retest", "measure", "keep")


@dataclass(frozen=True)
class Item:
    kind: str
    name: str
    dimensions: dict[str, float] = field(default_factory=dict)
    issues: tuple[str, ...] = ()  # the lint findings about it, as `severity code`
    verdict: str | None = None  # what the last `obey` or `compare` concluded about it
    missed: int = 0  # prompts of the last `route` or `triggers` about it that failed their check
    context_chars: int | None = None  # what it loads in every session. None without a configuration.
    unclear: str = ""  # with a verdict of no clear difference: what the runs showed and what would settle it

    @property
    def measured(self) -> bool:
        return any(dimension in self.dimensions for dimension in MEASURED)

    @property
    def score(self) -> float | None:
        """The mean of the dimensions the item has. None when no run measured it."""
        if not self.measured:
            return None
        return sum(self.dimensions.values()) / len(self.dimensions)


def item_key(artifact: str, agents: dict[str, str]) -> tuple[str, str]:
    """The item a path names. `agents` maps a subagent file to the name in its frontmatter."""
    path = PurePosixPath(artifact)
    if artifact in MEMORY_FILES:
        return "memory", artifact
    parts = path.parts
    placed = skill_of(artifact)
    if placed is not None:
        return "skill", f"{placed[0]}:{placed[1]}" if placed[0] else placed[1]
    if parts[:2] == (".claude", "agents") and path.suffix == ".md":
        return "agent", agents.get(artifact, path.stem)
    if parts[:2] == (".claude", "rules") and path.suffix == ".md":
        return "rule", artifact
    return "other", artifact


def f1(precision: float | None, recall: float | None) -> float | None:
    """None when no prompt was expected to reach the item. A target never reached has no precision and scores 0."""
    if recall is None:
        return None
    if not precision or not recall:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _outcome(with_arm: Any, difference: Any) -> dict[str, float]:
    """`followed` is the pass rate with the item; `effect` is the share of it that the item is responsible for."""
    found = {}
    rate = (with_arm or {}).get("operational_pass_rate")
    if rate is not None:
        found["followed"] = 100 * rate
    if difference:
        found["effect"] = 100 * min(1.0, max(0.0, difference["value"]))
    return found


def _reached(precision: float | None, recall: float | None) -> dict[str, float]:
    value = f1(precision, recall)
    return {} if value is None else {"reached": 100 * value}


def _missed(checks: Iterable[Any]) -> int:
    return sum(check.status == "failed" for check in checks)


def _measurements(
    suite: Suite, agents: dict[str, str]
) -> Iterable[tuple[tuple[str, str], dict[str, float], dict[str, Any]]]:
    """(item, dimensions, facts) for everything `suite` says. The facts are the verdict or the prompts missed."""
    data = suite.data
    if suite.command == "obey":
        for artifact in data["artifacts"]:
            key = item_key(artifact["artifact"], agents)
            yield key, _outcome(artifact["with_artifact"], artifact.get("difference")), _verdict(artifact)
    elif suite.command == "compare":
        yield ("skill", data["skill"]), _outcome(data["with_skill"], data.get("difference")), _verdict(data)
    elif suite.command == "triggers":
        reached = _reached(data.get("precision"), data.get("recall"))
        yield ("skill", data["skill"]), reached, {"missed": _missed(suite.checks)}
    else:
        for target in data.get("targets") or []:
            about = (target["kind"], target["target"])
            key = (
                ("agent", target["target"])
                if target["kind"] == "agent"
                else item_key(
                    target["target"],
                    agents,  # pragma: no mutate (read only for a file under agents/, and none has a load to report)
                )
            )
            # `route` writes one check per prompt, in the order of the prompts.
            checks = [suite.checks[i] for i, p in enumerate(data["prompts"]) if (p["kind"], p["target"]) == about]
            yield key, _reached(target.get("precision"), target.get("recall")), {"missed": _missed(checks)}


def _verdict(outcome: dict[str, Any]) -> dict[str, Any]:
    return {"verdict": outcome.get("verdict"), "unclear": _unclear(outcome)}


def _unclear(outcome: dict[str, Any]) -> str:
    """Why there is no verdict, from what the report holds. Empty for a report written before 0.10.0."""
    difference = outcome.get("difference") or {}
    cases = difference.get("paired_cases")
    if outcome.get("verdict") != "no clear difference" or not cases:
        return ""
    in_cases = f"{cases} case{'' if cases == 1 else 's'}"
    if not difference["value"]:
        return f"the same pass rate with it and without it in {in_cases}"
    test = difference.get(
        "test",
        "",  # pragma: no mutate (None reads as a test that is not the exact one, as the empty text does)
    )
    if str(test).startswith("exact"):
        # The verdict of few runs per case is the exact test's, whatever the interval shows.
        alone = (difference.get("p_value") or NO_P_VALUE) <= ALPHA
    else:
        # Reading the report already required both bounds of a difference, so neither default is ever used.
        low = difference.get(
            "ci95_low",
            0,  # pragma: no mutate (the report always has the key)
        )
        high = difference.get(
            "ci95_high",
            0,  # pragma: no mutate (the report always has the key)
        )
        alone = low > 0 or high < 0
    if alone and difference.get("p_value_holm") is not None:
        return (
            f"a difference of {difference['value']:+.0%} in {in_cases} is clear alone and does not survive "
            "the adjustment for the other files of the run"
        )
    shown = f"a difference of {difference['value']:+.0%} is not clear with {in_cases}"
    needed = difference.get("cases_needed")
    return f"{shown}; about {needed} would settle it" if needed else shown


def _lint_dimension(issues: Sequence[LintIssue]) -> float:
    if any(issue.severity == "error" for issue in issues):
        return LINT_ERROR
    return LINT_WARNING if issues else LINT_CLEAN


def build_scorecard(
    suites: Sequence[Suite], config: AgentConfig | None = None, issues: Sequence[LintIssue] = ()
) -> list[Item]:
    """Every item a report measured, and with `config` every item of the configuration, measured or not.

    A later report replaces what an earlier one said about the same dimension of the same item. `issues` are
    the findings of `lint_config` on `config`, and every item of the configuration gets a lint dimension from them.
    """
    agents = {seen_at: name for name, seen_at in config.agents()} if config is not None else {}
    dimensions: dict[tuple[str, str], dict[str, float]] = {}
    findings: dict[tuple[str, str], list[LintIssue]] = {}
    facts: dict[tuple[str, str], dict[str, Any]] = {}
    loaded: dict[tuple[str, str], int] = {}
    renamed: dict[str, str] = {}
    if config is not None:
        for file, _, chars in always_loaded(config):
            loaded[item_key(file, agents)] = chars
        skills = config.skills()
        labels = {skill.label for skill in skills}
        # A report of `compare` or `triggers` names a skill by its frontmatter, and the configuration by its
        # directory. They are one item, under the directory, unless the name is the directory of another skill.
        named = Counter(skill.name for skill in skills if not skill.scope)
        renamed = {
            skill.name: skill.label
            for skill in skills
            if not skill.scope and skill.name not in labels and named[skill.name] == 1
        }
        for artifact in sorted(config.artifacts()):
            key = item_key(artifact, agents)
            # A directory under skills/ without its own SKILL.md, such as a trash folder, is not a skill.
            if key[0] == "skill" and key[1] not in labels:
                continue
            dimensions.setdefault(key, {})
            findings.setdefault(key, [])
        for issue in issues:
            for file in issue.files:
                findings.setdefault(item_key(file, agents), []).append(issue)
    for suite in suites:
        for key, measured, said in _measurements(suite, agents):
            item = ("skill", renamed.get(key[1], key[1])) if key[0] == "skill" else key
            dimensions.setdefault(item, {}).update(measured)
            facts.setdefault(item, {}).update(said)
    items = []
    for key in sorted(dimensions, key=lambda k: (KINDS.index(k[0]), k[1])):
        found = dict(dimensions[key])
        about = findings.get(key)
        if about is not None:
            found["lint"] = _lint_dimension(about)
        ordered = {name: found[name] for name in DIMENSIONS if name in found}
        issues_about = tuple(f"{i.severity} {i.code}" for i in about or ())
        context = loaded.get(key, 0) if config is not None else None
        items.append(Item(key[0], key[1], ordered, issues_about, context_chars=context, **facts.get(key, {})))
    return items


def scorecard_warnings(suites: Sequence[Suite], config: AgentConfig | None = None) -> list[str]:
    """Reports of another configuration, or of an older version of it, whose items would be read as this one's.

    `obey` and `route` record the sha256 of the configuration they ran. The reference is `config` when given,
    and the first report that has a hash otherwise.
    """
    measured = [(suite.source, suite.meta["config_sha256"]) for suite in suites if suite.meta.get("config_sha256")]
    if config is not None:
        reference, origin = config.sha256(), f"the configuration at {config.root}"
    elif measured:
        reference, origin = measured[0][1], f"the one {measured[0][0]} measured"
    else:
        return []
    return [
        f"{source} measured a configuration other than {origin}, or another version of it; "
        "items with the same name are shown as one"
        for source, sha256 in measured
        if sha256 != reference
    ]


def average_score(items: Sequence[Item]) -> float | None:
    scores = [item.score for item in items if item.score is not None]
    return sum(scores) / len(scores) if scores else None


def below(item: Item, min_score: float | None) -> bool:
    """A measured item under the line fails a pipeline. An item that was not measured never does."""
    return min_score is not None and item.score is not None and item.score < min_score


def number(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}"


def scorecard_lines(items: Sequence[Item], min_score: float | None = None) -> list[str]:
    if not items:
        return []
    measured = sum(item.measured for item in items)
    lines = [f"items: {measured} of {len(items)} measured, average score {number(average_score(items))}"]
    for item in items:
        parts = [f"{name} {number(value)}" for name, value in item.dimensions.items()]
        if not item.measured:
            parts.insert(0, "not measured")
        flag = f"  BELOW {min_score:.0f}" if below(item, min_score) else ""
        lines.append(f"  {number(item.score):>3}  {item.kind:<6} {item.name}  {', '.join(parts)}{flag}")
    return lines


def _cost(item: Item) -> str:
    return f"; it costs {item.context_chars} chars in every session" if item.context_chars else ""


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def advise(item: Item, min_score: float | None = None) -> tuple[str, str]:
    """(action, reason): what the facts about `item` say to do with it. The first rule that applies wins.

    remove    the runs without it did better
    improve   it has a lint finding, a prompt about it failed its check, or its score is under `min_score`
    retest    no difference was found with it or without it
    measure   no eval covers it
    keep      it was measured and nothing above applies
    """
    if item.verdict == "hurts":
        return "remove", f"the runs without it did better{_cost(item)}"
    reasons = []
    if below(item, min_score):
        reasons.append(f"score {number(item.score)} is under {number(min_score)}")
    if item.missed:
        reasons.append(f"{_plural(item.missed, 'prompt')} about it failed")
    if item.issues:
        reasons.append(f"lint: {', '.join(item.issues)}")
    if reasons:
        return "improve", "; ".join(reasons)
    if item.verdict == "no clear difference":
        return "retest", f"{item.unclear or 'no difference found with it or without it'}{_cost(item)}"
    if not item.measured:
        return "measure", "no eval covers it"
    return "keep", "measured, and nothing against it"


def action_counts(items: Sequence[Item], min_score: float | None = None) -> list[tuple[str, int]]:
    """How many items got each action, in the order of ACTIONS, without the ones nobody got."""
    found = [advise(item, min_score)[0] for item in items]
    return [(action, found.count(action)) for action in ACTIONS if action in found]


def action_lines(items: Sequence[Item], min_score: float | None = None) -> list[str]:
    """The count of each action, then one line per item to act on now. `measure` and `keep` are only counted."""
    if not items:
        return []
    counts = ", ".join(f"{count} {action}" for action, count in action_counts(items, min_score))
    lines = [f"actions: {counts}"]
    for item in items:
        action, reason = advise(item, min_score)
        if action in ("remove", "improve", "retest"):
            lines.append(f"  {action:<7}  {item.kind:<6} {item.name}  {reason}")
    return lines


# An item that was fine and now is not. Any other move is a change to read, not a reason to fail.
REGRESSIONS = frozenset({("keep", "improve"), ("keep", "remove")})


@dataclass(frozen=True)
class Change:
    """One item of the scorecard next to what an earlier scorecard said about it."""

    kind: str
    name: str
    score_before: float | None
    score_after: float | None
    action_before: str | None  # None when the earlier scorecard did not have the item
    action_after: str

    @property
    def new(self) -> bool:
        return self.action_before is None

    @property
    def regressed(self) -> bool:
        return (self.action_before, self.action_after) in REGRESSIONS

    @property
    def changed(self) -> bool:
        """The action moved, or the score as it is printed did."""
        scores = number(self.score_before) != number(self.score_after)
        return not self.new and (self.action_before != self.action_after or scores)


def compare_scorecards(before: Sequence[Item], after: Sequence[Item], min_score: float | None = None) -> list[Change]:
    """A change for each item of `after`, in its order. An item only `before` had is gone and is not listed."""
    earlier = {(item.kind, item.name): item for item in before}
    changes = []
    for item in after:
        was = earlier.get((item.kind, item.name))
        changes.append(
            Change(
                item.kind,
                item.name,
                None if was is None else was.score,
                item.score,
                None if was is None else advise(was, min_score)[0],
                advise(item, min_score)[0],
            )
        )
    return changes


def change_lines(changes: Sequence[Change]) -> list[str]:
    """The count of each kind of change, then one line per item that regressed or changed."""
    regressed = [change for change in changes if change.regressed]
    moved = [change for change in changes if change.changed and not change.regressed]
    new = sum(change.new for change in changes)
    same = len(changes) - len(regressed) - len(moved) - new
    counts = [(len(regressed), "regressed"), (len(moved), "changed"), (same, "the same"), (new, "new")]
    lines = [f"baseline: {', '.join(f'{count} {label}' for count, label in counts if count) or 'no items'}"]
    for label, group in (("REGRESSED", regressed), ("changed  ", moved)):
        for change in group:
            lines.append(
                f"  {label}  {change.kind:<6} {change.name}  score {number(change.score_before)} -> "
                f"{number(change.score_after)}  {change.action_before} -> {change.action_after}"
            )
    return lines
