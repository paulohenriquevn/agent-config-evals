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
    for key in _META_KEYS:
        if old_meta.get(key) != new_meta.get(key):
            lines.append(f"setup  {key}: {old_meta.get(key)} -> {new_meta.get(key)}")
    if not lines:
        lines.append("setup  unchanged (same skill, evals, model and CLI)")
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
            key = (
                "operational_pass_rate"
                if "operational_pass_rate" in a and "operational_pass_rate" in b
                else "pass_rate"
            )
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
    else:
        raise DiffError(f"diff supports triggers and compare reports, not {command!r}")
    return lines
