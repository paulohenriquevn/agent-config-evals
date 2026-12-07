"""What a report needs so a later run can be compared with it, and the comparison itself."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__
from .stream import RunRecord


def dir_hash(root: Path) -> str:
    """sha256 over every file under `root`, by relative path and content."""
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def tree_hash(root: Path, include_evals: bool) -> str:
    """sha256 over relative paths and contents. `evals/` is in or out, never mixed with the skill."""
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root)
        in_evals = rel.parts[0] == "evals"
        if in_evals != include_evals:
            continue
        digest.update(rel.as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def build_meta(
    command: str,
    skill_dir: Path,
    records: Iterable[RunRecord],
    cli: str,
    n: int,
    seed: int | None = None,
    neighbours: Iterable[str] = (),
    memory: str | None = None,
) -> dict[str, Any]:
    return {
        "command": command,
        "agent_config_evals_version": __version__,
        "claude_cli": cli,
        "models": sorted({r.model for r in records if r.model}),
        "skill_sha256": tree_hash(skill_dir, include_evals=False),
        "evals_sha256": tree_hash(skill_dir, include_evals=True),
        "neighbours": sorted(neighbours),
        "memory_sha256": None if memory is None else hashlib.sha256(memory.encode()).hexdigest(),
        "n": n,
        "seed": seed,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def build_config_meta(
    command: str,
    config_sha256: str,
    suite_dir: Path,
    records: Iterable[RunRecord],
    cli: str,
    n: int,
    seed: int | None,
) -> dict[str, Any]:
    """The receipt of a run on an agent configuration: what was tested, with which cases, on what."""
    return {
        "command": command,
        "agent_config_evals_version": __version__,
        "claude_cli": cli,
        "models": sorted({r.model for r in records if r.model}),
        "config_sha256": config_sha256,
        "suite_sha256": dir_hash(suite_dir),
        "n": n,
        "seed": seed,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


class DiffError(Exception):
    """The two reports cannot be compared."""


_META_KEYS = (
    "claude_cli",
    "models",
    "judge_model",
    "skill_sha256",
    "baseline_skill_sha256",
    "evals_sha256",
    "neighbours",
    "memory_sha256",
    "n",
    "split",
    "test_set_sha256",
)
# What a run on a configuration depends on: `obey` and `route` have no skill directory to hash.
_CONFIG_META_KEYS = (
    "claude_cli",
    "models",
    "judge_model",
    "config_sha256",
    "suite_sha256",
    "n",
    "split",
    "allow_tools",
    "sandbox",
)
_ON_A_CONFIG = ("obey", "route")


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.0%}"


def _delta(a: float | None, b: float | None) -> str:
    if a is None or b is None:
        return ""
    d = b - a
    if abs(d) < 1e-9:  # pragma: no mutate (< or <= at 1e-9 is the same)
        return ""
    return f"  ({d:+.0%})"


def diff_reports(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Readable lines: what changed in the setup, then what changed in the results."""
    old_meta, new_meta = old.get("meta") or {}, new.get("meta") or {}
    command = new_meta.get("command")
    if old_meta.get("command") != command:
        raise DiffError(f"cannot compare a {old_meta.get('command')!r} report with a {command!r} report")
    lines = []
    on_a_config = command in _ON_A_CONFIG
    for key in _CONFIG_META_KEYS if on_a_config else _META_KEYS:
        if old_meta.get(key) != new_meta.get(key):
            lines.append(f"setup  {key}: {old_meta.get(key)} -> {new_meta.get(key)}")
    if not lines:
        tested = "configuration, suite" if on_a_config else "skill, evals"
        lines.append(f"setup  unchanged (same {tested}, model and CLI)")
    if command == "triggers":
        for key in ("precision", "recall"):
            lines.append(f"{key:<10} {_pct(old.get(key))} -> {_pct(new.get(key))}{_delta(old.get(key), new.get(key))}")
        before = {p["prompt"]: p for p in old.get("prompts", [])}
        for p in new.get("prompts", []):
            q = before.get(p["prompt"])
            if q is None:
                lines.append(f"  new prompt  {p['prompt'][:70]}")
            elif q.get("fire_rate") != p.get("fire_rate"):
                lines.append(
                    f"  fire rate {_pct(q.get('fire_rate'))} -> {_pct(p.get('fire_rate'))}  {p['prompt'][:70]}"
                )
    elif command == "compare":
        for arm in ("with_skill", "without_skill"):
            a, b = (old.get(arm) or {}), (new.get(arm) or {})
            # Reports before 0.4.0 have no operational rate; compare like with like.
            key = _rate_key(a, b)
            lines.append(f"{arm:<14} {_pct(a.get(key))} -> {_pct(b.get(key))}{_delta(a.get(key), b.get(key))}")
            for case, now in (b.get("cases") or {}).items():
                was = (a.get("cases") or {}).get(case, {})
                if was.get("pass_at_1") != now.get("pass_at_1"):
                    lines.append(f"  {case}: {_pct(was.get('pass_at_1'))} -> {_pct(now.get('pass_at_1'))}")
        lines.append(f"verdict        {old.get('verdict')} -> {new.get('verdict')}")
        before = {p["case"]: p for p in old.get("pairwise") or []}
        for p in new.get("pairwise") or []:
            q = before.get(p["case"], {})
            lines.append(
                f"preference     {p['case']}: win rate {_pct(q.get('win_rate'))} -> {_pct(p.get('win_rate'))}"
                f"{_delta(q.get('win_rate'), p.get('win_rate'))}"
            )
    elif command == "obey":
        lines.append(f"verdict        {old.get('verdict')} -> {new.get('verdict')}")
        lines.extend(_obey_lines(old, new))
    elif command == "route":
        lines.extend(_route_lines(old, new))
    else:
        raise DiffError(f"diff supports triggers, compare, obey and route reports, not {command!r}")
    return lines


def _rate_key(a: dict[str, Any], b: dict[str, Any]) -> str:
    return "operational_pass_rate" if "operational_pass_rate" in a and "operational_pass_rate" in b else "pass_rate"


def _signed(v: float | None) -> str:
    return "n/a" if v is None else f"{v:+.0%}"


def _obey_lines(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Each artifact of the new report against the same one of the old, then the ones only one of them has."""
    before = {a["artifact"]: a for a in old.get("artifacts") or []}
    lines, added = [], []
    for now in new.get("artifacts") or []:
        was = before.pop(now["artifact"], None)
        if was is None:
            added.append(
                f"new artifact   {now['artifact']}  obeyed {_pct(now.get('obedience'))}, verdict {now.get('verdict')}"
            )
            continue
        without_was, without_now = was.get("without_artifact") or {}, now.get("without_artifact") or {}
        key = _rate_key(without_was, without_now)
        gap_was, gap_now = ((side.get("difference") or {}).get("value") for side in (was, now))
        lines += [
            now["artifact"],
            (
                f"  obeyed         {_pct(was.get('obedience'))} -> {_pct(now.get('obedience'))}"
                f"{_delta(was.get('obedience'), now.get('obedience'))}"
            ),
            (
                f"  without it     {_pct(without_was.get(key))} -> {_pct(without_now.get(key))}"
                f"{_delta(without_was.get(key), without_now.get(key))}"
            ),
            f"  difference     {_signed(gap_was)} -> {_signed(gap_now)}",
            f"  verdict        {was.get('verdict')} -> {now.get('verdict')}",
        ]
        cases_was = (was.get("with_artifact") or {}).get("cases") or {}
        cases_now = (now.get("with_artifact") or {}).get("cases") or {}
        for case, result in cases_now.items():
            rate_was, rate_now = cases_was.get(case, {}).get("pass_at_1"), result.get("pass_at_1")
            if rate_was != rate_now:
                lines.append(f"  {case}: {_pct(rate_was)} -> {_pct(rate_now)}")
        lines += [f"  {case}: not in the new report" for case in cases_was if case not in cases_now]
    return lines + added + [f"not in the new report  {artifact}" for artifact in before]


def _route_lines(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Precision and recall of the run, then each subagent or file with the prompts whose rate moved."""
    lines = [
        f"{key:<10} {_pct(old.get(key))} -> {_pct(new.get(key))}{_delta(old.get(key), new.get(key))}"
        for key in ("precision", "recall")
    ]
    targets = {(t["kind"], t["target"]): t for t in old.get("targets") or []}
    prompts = {(p["kind"], p["target"], p["prompt"]): p for p in old.get("prompts") or []}
    seen: set[tuple[str, str, str]] = set()
    for now in new.get("targets") or []:
        was = targets.pop((now["kind"], now["target"]), {})
        moved = "  ".join(
            f"{key} {_pct(was.get(key))} -> {_pct(now.get(key))}{_delta(was.get(key), now.get(key))}"
            for key in ("precision", "recall")
        )
        lines.append(f"{now['kind']} {now['target']}  {moved}")
        for p in new.get("prompts") or []:
            if (p["kind"], p["target"]) != (now["kind"], now["target"]):
                continue
            # A suite may ask the same prompt of a target twice: both are the prompt the old report has.
            seen.add((p["kind"], p["target"], p["prompt"]))
            q = prompts.get((p["kind"], p["target"], p["prompt"]))
            if q is None:
                lines.append(f"  new prompt  {p['prompt'][:70]}")
            elif q.get("expected") != p.get("expected"):
                reach = "should reach it" if p.get("expected") else "should not reach it"
                lines.append(f"  now {reach}  rate {_pct(q.get('rate'))} -> {_pct(p.get('rate'))}  {p['prompt'][:70]}")
            elif q.get("rate") != p.get("rate"):
                lines.append(f"  rate {_pct(q.get('rate'))} -> {_pct(p.get('rate'))}  {p['prompt'][:70]}")
        lines += [
            f"  not in the new report  {prompt[:70]}"
            for kind, target, prompt in prompts
            if (kind, target) == (now["kind"], now["target"]) and (kind, target, prompt) not in seen
        ]
    return lines + [f"not in the new report  {kind} {target}" for kind, target in targets]
