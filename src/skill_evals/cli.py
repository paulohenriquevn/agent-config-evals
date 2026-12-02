"""Command line: new, validate, triggers, compare."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .checks import ClaudeJudge
from .evals import CompareReport, TriggerReport, run_compare, run_triggers
from .runner import DEFAULT_BLOCKED_TOOLS, ClaudeRunner, RunConfig
from .scaffold import ScaffoldError, new_skill
from .spec import SpecError, load_cases, load_skill, load_triggers, validate

EXIT_OK, EXIT_INVALID, EXIT_USAGE = 0, 1, 2


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _write_report(out_dir: Path, command: str, data: dict[str, Any]) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = out_dir / f"{stamp}-{command}"
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / f"{command}.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _config(args: argparse.Namespace) -> RunConfig:
    return RunConfig(
        claude_bin=args.claude_bin,
        model=args.model,
        timeout_s=args.timeout,
        max_budget_usd=args.max_budget_usd,
        allow_tools=tuple(args.allow_tools),
    )


def cmd_new(args: argparse.Namespace) -> int:
    try:
        path = new_skill(Path(args.dir), args.name, args.description)
    except ScaffoldError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    print(f"created {path}")
    print("next: replace the TODOs in SKILL.md and evals/, then run `skill-evals validate` on it")
    return EXIT_OK


def cmd_validate(args: argparse.Namespace) -> int:
    issues = validate(Path(args.skill))
    for issue in issues:
        print(issue)
    if issues:
        print(f"{len(issues)} problem(s)", file=sys.stderr)
        return EXIT_INVALID
    print("ok")
    return EXIT_OK


def print_triggers(report: TriggerReport) -> None:
    for r in report.results:
        expected = "fire" if r.should_trigger else "skip"
        err = f", {r.errors} error(s)" if r.errors else ""
        print(f"  [{expected}] {r.fired}/{r.runs} fired{err}  {r.prompt[:70]}")
    print(f"precision {_pct(report.precision)}  recall {_pct(report.recall)}  errors {report.errors}  cost ${report.cost_usd:.4f}")


def cmd_triggers(args: argparse.Namespace) -> int:
    try:
        skill = load_skill(Path(args.skill))
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID
    report = run_triggers(skill, load_triggers(skill.path), ClaudeRunner(_config(args)), args.n)
    print_triggers(report)
    print(f"report: {_write_report(Path(args.out), 'triggers', report.to_dict())}")
    return EXIT_OK


def print_compare(report: CompareReport) -> None:
    arms = [report.with_skill] + ([report.without_skill] if report.without_skill else [])
    for arm in arms:
        print(f"  {arm.name:<14} pass {_pct(arm.pass_rate)} ({sum(arm.decided)}/{len(arm.decided)}), errors {arm.errors}")
    interval = report.interval()
    if interval:
        value, low, high = interval
        print(f"difference {value:+.0%}  95% interval [{low:+.0%}, {high:+.0%}]")
    print(f"cost ${report.cost_usd:.4f}")


def cmd_compare(args: argparse.Namespace) -> int:
    try:
        skill = load_skill(Path(args.skill))
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID
    runner = ClaudeRunner(_config(args))
    report = run_compare(
        skill, load_cases(skill.path), runner, ClaudeJudge(runner), args.n, baseline=not args.no_baseline, seed=args.seed
    )
    print_compare(report)
    print(f"report: {_write_report(Path(args.out), 'compare', report.to_dict())}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skill-evals",
        description="Create Claude Code skills with evals, and measure whether they trigger and whether they help.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("new", help="create a skill with evals")
    p.add_argument("name")
    p.add_argument("--description", required=True, help="when the skill should be used; this is what makes it trigger")
    p.add_argument("--dir", default=".", help="parent directory (default: current)")
    p.set_defaults(func=cmd_new)

    p = sub.add_parser("validate", help="check SKILL.md and the eval files")
    p.add_argument("skill")
    p.set_defaults(func=cmd_validate)

    def run_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("skill")
        p.add_argument("-n", type=int, default=3, help="runs per prompt (default: 3)")
        p.add_argument("--model", default=None, help="model alias or id passed to claude")
        p.add_argument("--timeout", type=float, default=300.0, help="seconds per run (default: 300)")
        p.add_argument("--max-budget-usd", type=float, default=None, help="spending cap per claude run")
        p.add_argument(
            "--allow-tools",
            nargs="*",
            default=[],
            choices=DEFAULT_BLOCKED_TOOLS,
            help="unblock tools that are blocked by default",
        )
        p.add_argument("--claude-bin", default="claude")
        p.add_argument("--out", default="runs", help="report directory (default: runs)")

    p = sub.add_parser("triggers", help="measure when the skill fires")
    run_options(p)
    p.set_defaults(func=cmd_triggers)

    p = sub.add_parser("compare", help="run outcome cases with and without the skill")
    run_options(p)
    p.add_argument("--no-baseline", action="store_true", help="run only the arm with the skill")
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed (default: 0)")
    p.set_defaults(func=cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "n", 1) < 1:
        print("error: -n must be at least 1", file=sys.stderr)
        return EXIT_USAGE
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
