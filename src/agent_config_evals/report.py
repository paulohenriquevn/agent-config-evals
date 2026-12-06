"""Stored reports as checks: a JUnit file a pipeline reads, a page a person reads, and a pass or fail.

`triggers` and `route` give one check per prompt, decided by how often the prompt did what it was expected to.
`compare` and `obey` give one check per skill or file, decided by the verdict the report already holds.
Nothing here calls a model: every number comes from the JSON a measuring command wrote.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from .scorecard import Change, Item, advise, average_score, below, number

REPORT_NAMES = ("triggers", "compare", "obey", "route")
STATUSES = ("passed", "failed", "error", "skipped")
DEFAULT_MIN_RATE = 0.5

# XML 1.0 has no way to write these, escaped or not; a prompt can hold any of them.
_NOT_XML = re.compile("[^\t\n\r -퟿-�\U00010000-\U0010ffff]")


class ReportError(Exception):
    """A path holds no report, or a file is not a report this command reads."""


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    message: str
    kind: str  # what decided it: "rate" or "verdict"
    rate: float | None = None
    properties: dict[str, str] = field(default_factory=dict)
    tags: tuple[str, ...] = ()  # what the name says before the prompt, for a page that shows them apart
    text: str = ""  # the prompt, or the skill or file


@dataclass(frozen=True)
class Suite:
    command: str
    subject: str
    source: str
    meta: dict[str, Any]
    summary: dict[str, str]
    cost_usd: float
    checks: list[Check]
    data: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)  # the stored report itself

    def counts(self) -> Counter[str]:
        return Counter(check.status for check in self.checks)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _field(item: Any, key: str, source: str, command: str) -> Any:
    if not isinstance(item, dict) or key not in item:
        raise ReportError(f"{source}: {command} report is missing {key!r}")
    return item[key]


def _items(data: dict[str, Any], key: str, source: str, command: str) -> list[Any]:
    items = _field(data, key, source, command)
    if not isinstance(items, list):
        raise ReportError(f"{source}: {command} report: {key!r} is not a list")
    return items


def _rate_check(
    tags: tuple[str, ...],
    text: str,
    name: str,
    verb: str,
    hits: int,
    runs: int,
    expected: bool,
    wanted: tuple[str, str],
    item: dict[str, Any],
    min_rate: float,
) -> Check:
    """A prompt passes when the share of runs that did what was expected is at least `min_rate`."""
    errors = int(item.get("errors") or 0)
    if runs == 0:
        reasons = ", ".join(f"{reason} {count}" for reason, count in (item.get("error_reasons") or {}).items())
        detail = f"{errors} error(s)" + (f" ({reasons})" if reasons else "")
        return Check(name, "error", f"no run could be graded: {detail}", "rate", tags=tags, text=text)
    right = hits if expected else runs - hits
    rate = right / runs
    passed = rate >= min_rate
    message = f"{verb} in {hits} of {runs} runs ({_pct(hits / runs)}), expected {wanted[0] if expected else wanted[1]}"
    if not passed:
        message += f", needs {_pct(min_rate)}"
    properties = {
        "status": "passed" if passed else "failed",
        "rate": f"{rate:.4f}",
        "hits": str(hits),
        "runs": str(runs),
        "expected": "true" if expected else "false",
    }
    if errors:
        properties["errors"] = str(errors)
    return Check(name, properties["status"], message, "rate", rate, properties, tags, text)


def _trigger_checks(data: dict[str, Any], source: str, min_rate: float) -> list[Check]:
    checks = []
    for item in _items(data, "prompts", source, "triggers"):
        prompt, should = (_field(item, key, source, "triggers") for key in ("prompt", "should_trigger"))
        fired, runs = (_field(item, key, source, "triggers") for key in ("fired", "runs"))
        tag = "should fire" if should else "should not fire"
        wanted = ("to fire", "not to fire")
        checks.append(
            _rate_check((tag,), prompt, f"[{tag}] {prompt}", "fired", fired, runs, bool(should), wanted, item, min_rate)
        )
    return checks


def _route_checks(data: dict[str, Any], source: str, min_rate: float) -> list[Check]:
    checks = []
    for item in _items(data, "prompts", source, "route"):
        prompt, kind, target = (_field(item, key, source, "route") for key in ("prompt", "kind", "target"))
        expected, hits, runs = (_field(item, key, source, "route") for key in ("expected", "hits", "runs"))
        name = f"[{kind} {target}] [{'yes' if expected else 'no'}] {prompt}"
        tags = (f"{kind} {target}", "should reach" if expected else "should stay away")
        wanted = ("to reach", "to stay away")
        checks.append(_rate_check(tags, prompt, name, "reached", hits, runs, bool(expected), wanted, item, min_rate))
    return checks


def _arm_rate(arm: dict[str, Any]) -> float | None:
    """The pass rate over every admitted run. None when the arm admitted no run, and in a report before 0.4.0."""
    value: float | None = arm.get("operational_pass_rate")
    return value


def _verdict_check(name: str, with_arm: Any, without_arm: Any, item: dict[str, Any]) -> Check:
    """One skill or file: `helps` passes, `hurts` and `no clear difference` fail, as the exit code of compare does."""
    with_rate = _arm_rate(with_arm)
    if without_arm is None:
        return Check(name, "skipped", f"no baseline: with {_pct(with_rate)}", "verdict", with_rate)
    if any(arm.get("admitted") and not arm.get("decided") for arm in (with_arm, without_arm)):
        return Check(name, "error", "an arm had no run that could be graded", "verdict")
    verdict = str(item.get("verdict"))
    without_rate = _arm_rate(without_arm)
    message = f"{verdict}: with {_pct(with_rate)}, without {_pct(without_rate)}"
    properties = {"verdict": verdict}
    for key, value in (("with_rate", with_rate), ("without_rate", without_rate)):
        if value is not None:
            properties[key] = f"{value:.4f}"
    difference = item.get("difference")
    if difference:
        value, low, high = difference["value"], difference["ci95_low"], difference["ci95_high"]
        message += f", difference {value:+.0%} [{low:+.0%}, {high:+.0%}]"
        properties.update(difference=f"{value:.4f}", ci95_low=f"{low:.4f}", ci95_high=f"{high:.4f}")
    status = "passed" if verdict == "helps" else "failed"
    return Check(name, status, message, "verdict", with_rate, {"status": status, **properties})


def _compare_checks(data: dict[str, Any], source: str, min_rate: float) -> list[Check]:
    name, with_arm = (_field(data, key, source, "compare") for key in ("skill", "with_skill"))
    return [_verdict_check(str(name), with_arm, data.get("without_skill"), data)]


def _obey_checks(data: dict[str, Any], source: str, min_rate: float) -> list[Check]:
    checks = []
    for item in _items(data, "artifacts", source, "obey"):
        name, with_arm = (_field(item, key, source, "obey") for key in ("artifact", "with_artifact"))
        checks.append(_verdict_check(str(name), with_arm, item.get("without_artifact"), item))
    return checks


_READERS = {
    "triggers": (_trigger_checks, "skill", ("precision", "recall", "errors")),
    "compare": (_compare_checks, "skill", ("verdict",)),
    "obey": (_obey_checks, "config", ("verdict",)),
    "route": (_route_checks, "config", ("precision", "recall", "errors")),
}


def _summary_value(value: Any) -> str:
    return _pct(value) if isinstance(value, float) or value is None else str(value)


def read_report(data: dict[str, Any], source: str, min_rate: float = DEFAULT_MIN_RATE) -> Suite:
    """The checks of one stored report. `source` names the file in every message."""
    meta = data.get("meta") or {}
    command = meta.get("command")
    if command not in _READERS:
        raise ReportError(f"{source}: report reads triggers, compare, obey and route, not {command!r}")
    reader, subject_key, summary_keys = _READERS[command]
    checks = reader(data, source, min_rate)
    summary = {key: _summary_value(data.get(key)) for key in summary_keys if key in data}
    cost = float(data.get("cost_usd") or 0.0)
    if "cost_usd" in data:
        summary["cost_usd"] = f"{cost:.4f}"
    return Suite(command, str(_field(data, subject_key, source, command)), source, meta, summary, cost, checks, data)


def _load(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))  # pragma: no mutate (UTF-8 hosts)
    except (OSError, json.JSONDecodeError) as exc:
        raise ReportError(f"{path}: cannot read the report: {exc}") from exc
    if not isinstance(data, dict):
        raise ReportError(f"{path}: cannot read the report: not a JSON object")
    return data


def _report_files(path: Path) -> list[Path]:
    """A file is itself; a directory gives the reports in it and in the run directories under it."""
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise ReportError(f"{path}: no such file or directory")
    found = [p for name in REPORT_NAMES for pattern in (f"{name}.json", f"*/{name}.json") for p in path.glob(pattern)]
    if not found:
        raise ReportError(f"{path}: no triggers, compare, obey or route report found")
    # Run directories start with a timestamp, so the path order is the order the reports were written in.
    return sorted(found)


def collect(paths: Iterable[Path], min_rate: float = DEFAULT_MIN_RATE, latest: bool = False) -> list[Suite]:
    """Every report under `paths`. With `latest`, only the newest of each command and subject."""
    suites = [read_report(_load(file), str(file), min_rate) for path in paths for file in _report_files(Path(path))]
    if not latest:
        return suites
    newest = {
        (suite.command, suite.subject): suite for suite in sorted(suites, key=lambda s: Path(s.source).parent.name)
    }
    return sorted(newest.values(), key=lambda s: (s.command, s.subject))


def total_counts(suites: Sequence[Suite]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for suite in suites:
        counts.update(suite.counts())
    return counts


def failed(
    suites: Sequence[Suite],
    items: Sequence[Item] = (),
    min_score: float | None = None,
    changes: Sequence[Change] = (),
) -> bool:
    """A failure or an error fails the gate, and so does a measured item under `min_score` or one that regressed.

    A skipped check had nothing to compare with, and an item no run measured has no score to judge.
    """
    counts = total_counts(suites)
    if counts["failed"] or counts["error"] or any(change.regressed for change in changes):
        return True
    return any(below(item, min_score) for item in items)


def _count_text(counts: Counter[str]) -> str:
    return ", ".join(f"{counts[status]} {status}" for status in STATUSES if counts[status])


def summary_lines(suites: Sequence[Suite]) -> list[str]:
    lines = []
    for suite in suites:
        lines.append(f"{suite.command} {suite.subject}  {_count_text(suite.counts())}  ({suite.source})")
        for check in suite.checks:
            if check.status in ("failed", "error"):
                lines.append(f"  {check.status.upper()}  {check.name}: {check.message}")
    counts = total_counts(suites)
    listed = _count_text(counts)
    lines.append(f"{sum(counts.values())} check(s)" + (f": {listed}" if listed else ""))
    return lines


# --- JUnit ---------------------------------------------------------------------------------------

_META_PROPERTIES = ("claude_cli", "models", "judge_model", "n", "split")
_JUNIT_TAGS = {"failed": "failure", "error": "error", "skipped": "skipped"}


def _xml(text: str) -> str:
    return _NOT_XML.sub("�", text)


def _count_attributes(counts: Counter[str]) -> dict[str, str]:
    return {
        "tests": str(sum(counts.values())),
        "failures": str(counts["failed"]),
        "errors": str(counts["error"]),
        "skipped": str(counts["skipped"]),
    }


def _add_properties(parent: ElementTree.Element, properties: dict[str, str]) -> None:
    if not properties:
        return
    holder = ElementTree.SubElement(parent, "properties")
    for name, value in properties.items():
        ElementTree.SubElement(holder, "property", name=name, value=_xml(value))


def _meta_text(value: Any) -> str:
    return ", ".join(str(v) for v in value) if isinstance(value, list) else str(value)


def _item_status(item: Item, min_score: float | None, change: Change | None = None) -> str:
    if change is not None and change.regressed:
        return "failed"
    if not item.measured:
        return "skipped"
    return "failed" if below(item, min_score) else "passed"


def _item_properties(item: Item, min_score: float | None, change: Change | None = None) -> dict[str, str]:
    properties = {} if item.score is None else {"score": f"{item.score:.1f}"}
    properties.update({name: f"{value:.1f}" for name, value in item.dimensions.items()})
    if item.issues:
        properties["lint_issues"] = "; ".join(item.issues)
    if item.context_chars is not None:
        properties["context_chars"] = str(item.context_chars)
    properties["action"], properties["action_reason"] = advise(item, min_score)
    if change is not None and change.action_before is not None:
        properties["action_before"] = change.action_before
        if change.score_before is not None:
            properties["score_before"] = f"{change.score_before:.1f}"
    return properties


def _add_items(
    root: ElementTree.Element, items: Sequence[Item], min_score: float | None, changes: Sequence[Change] = ()
) -> None:
    """The scorecard as one more testsuite: an item not measured is skipped, one under `min_score` fails.

    With `changes`, an item that regressed against the baseline fails too.
    """
    against = {(change.kind, change.name): change for change in changes}
    statuses = Counter(_item_status(item, min_score, against.get((item.kind, item.name))) for item in items)
    element = ElementTree.SubElement(root, "testsuite", {"name": "items", **_count_attributes(statuses)})
    average = average_score(items)
    summary = {"measured": str(sum(item.measured for item in items)), "items": str(len(items))}
    if average is not None:
        summary["average_score"] = f"{average:.1f}"
    _add_properties(element, summary)
    for item in items:
        case = ElementTree.SubElement(element, "testcase", classname=f"items.{item.kind}", name=_xml(item.name))
        change = against.get((item.kind, item.name))
        _add_properties(case, _item_properties(item, min_score, change))
        status = _item_status(item, min_score, change)
        if status == "skipped":
            ElementTree.SubElement(case, "skipped", message="not measured: no report says anything about this item")
        elif change is not None and change.regressed:
            message = f"was {change.action_before} in the baseline and is {change.action_after} now"
            ElementTree.SubElement(case, "failure", message=message, type="regression")
        elif status == "failed":
            message = f"score {number(item.score)} is under {number(min_score)}"
            ElementTree.SubElement(case, "failure", message=message, type="score")


def to_junit(
    suites: Sequence[Suite],
    items: Sequence[Item] = (),
    min_score: float | None = None,
    changes: Sequence[Change] = (),
) -> str:
    """JUnit XML, the format CI servers read: one testsuite per report, one testcase per check.

    With `items`, a last testsuite named `items` carries the scorecard.
    """
    against = {(change.kind, change.name): change for change in changes}
    counts = total_counts(suites) + Counter(
        _item_status(item, min_score, against.get((item.kind, item.name))) for item in items
    )
    root = ElementTree.Element("testsuites", {"name": "agent-config-evals", **_count_attributes(counts)})
    for suite in suites:
        attributes = {"name": _xml(f"{suite.command}: {suite.subject}"), **_count_attributes(suite.counts())}
        if suite.meta.get("created_at"):
            attributes["timestamp"] = str(suite.meta["created_at"])
        attributes["file"] = _xml(suite.source)
        element = ElementTree.SubElement(root, "testsuite", attributes)
        meta = {key: _meta_text(suite.meta[key]) for key in _META_PROPERTIES if suite.meta.get(key) is not None}
        _add_properties(element, {**suite.summary, **meta})
        for check in suite.checks:
            case = ElementTree.SubElement(
                element, "testcase", classname=_xml(f"{suite.command}.{suite.subject}"), name=_xml(check.name)
            )
            _add_properties(case, check.properties)
            if check.status == "passed":
                continue
            outcome = ElementTree.SubElement(case, _JUNIT_TAGS[check.status], message=_xml(check.message))
            if check.status == "failed":
                outcome.set("type", check.kind)
            elif check.status == "error":
                outcome.set("type", "infrastructure")
    if items:
        _add_items(root, items, min_score, changes)
    ElementTree.indent(root)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ElementTree.tostring(root, encoding="unicode") + "\n"
