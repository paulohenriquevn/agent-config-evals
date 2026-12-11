"""Command line: new, validate, lint, triggers, compare, obey, optimize, regrade, diff, calibrate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import signal
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from . import __version__
from .agent_config import load_agent_config, skill_of
from .checks import ClaudeJudge, ClaudePairJudge
from .cli_help import HELP
from .config_lint import config_summary, lint_config, nested_skill_lines
from .draft import DEFAULT_CASES, DraftError, draft_lines, run_draft
from .draft import failed as draft_failed
from .evals import (
    CalibrationReport,
    CompareReport,
    CostCapError,
    Cut,
    LabeledAnswer,
    ObeyReport,
    RegradeError,
    RouteReport,
    StoppedError,
    TriggerReport,
    case_files_hash,
    case_prompt_hash,
    run_calibration,
    run_compare,
    run_obey,
    run_regrade,
    run_regrade_obey,
    run_route,
    run_triggers,
)
from .lint import DEFAULT_BUDGET_CHARS, DEFAULT_OVERLAP, budget_summary, find_skills, lint
from .optimize import ClaudeProposer, OptimizeResult, run_optimize, with_description
from .progress import META_FILE, RUNS_FILE, RUNS_FORMAT, Progress
from .receipt import DiffError, build_config_meta, build_meta, diff_reports, dir_hash, tree_hash
from .report import DEFAULT_MIN_RATE, ReportError, collect, failed, summary_lines, to_junit
from .report_page import to_html
from .runner import DEFAULT_BLOCKED_TOOLS, ClaudeRunner, RunConfig, allow_runs, cli_version, stop_running
from .scaffold import ScaffoldError, new_skill
from .scorecard import (
    Change,
    action_lines,
    build_scorecard,
    change_lines,
    compare_scorecards,
    scorecard_lines,
    scorecard_warnings,
)
from .spec import (
    CASE_FILE,
    ROUTING_FILE,
    OutcomeCase,
    Skill,
    SpecError,
    TriggerCase,
    ValidationIssue,
    has_routing,
    known_answer_coverage,
    legacy_case_files,
    load_cases,
    load_routing,
    load_skill,
    load_suite,
    load_triggers,
    read_skill_definition,
    routing_files,
    strict_yaml_warning,
    validate,
    validate_routing,
    validate_suite,
)
from .stats import (
    ALPHA,
    EXACT_SEARCH_LIMIT,
    EXACT_UNDER,
    POWER,
    cases_for,
    detectable_difference,
    exact_cases_for,
    exact_detectable_difference,
    min_exact_cases,
)

EXIT_OK, EXIT_INVALID, EXIT_USAGE = 0, 1, 2
# compare and regrade: the verdict as an exit code, so CI never reads "inconclusive" as a pass.
EXIT_INCONCLUSIVE, EXIT_WORSE, EXIT_INFRASTRUCTURE = 3, 4, 5
# triggers, compare and obey: SIGTERM or SIGINT stopped the run; the finished runs are kept for --resume.
EXIT_STOPPED = 6


def compare_exit_code(report: CompareReport) -> int:
    """0 helps, 3 no clear difference, 4 hurts, 5 an arm where no run could be graded."""
    if report.without_skill is None:
        return EXIT_OK
    for arm in (report.with_skill, report.without_skill):
        if arm.results and all(r.is_error for r in arm.results):
            return EXIT_INFRASTRUCTURE
    return {"helps": EXIT_OK, "hurts": EXIT_WORSE}.get(report.verdict, EXIT_INCONCLUSIVE)


def obey_exit_code(report: ObeyReport) -> int:
    """The worst artifact decides: 5 no result, 4 one hurts, 3 one shows no clear difference, 0 all help."""
    codes = {compare_exit_code(artifact) for artifact in report.artifacts}
    return next((code for code in (EXIT_INFRASTRUCTURE, EXIT_WORSE, EXIT_INCONCLUSIVE) if code in codes), EXIT_OK)


def cut_line(cut: Cut, unit: str, run_dir: Path | None = None) -> str:
    """What a run stopped by its cost cap or a signal left out, for the person who reads only the terminal."""
    parts = []
    if cut.not_run:
        more = f" and {len(cut.not_run) - 5} more" if len(cut.not_run) > 5 else ""
        parts.append(f"{len(cut.not_run)} {unit}(s) left out: {', '.join(name[:40] for name in cut.not_run[:5])}{more}")
    if cut.discarded_runs:
        parts.append(
            f"{cut.discarded_runs} run(s) of them finished and are not in the results (${cut.discarded_cost_usd:.4f})"
        )
    if cut.not_judged:
        parts.append(f"{len(cut.not_judged)} case(s) have no pairwise judgment")
    if cut.signal is None:
        return f"stopped at the cost cap of ${cut.max_cost_usd}: {'; '.join(parts)}"
    if run_dir is not None:
        parts.append(f"resume with --resume {run_dir}")
    return f"stopped by {cut.signal}: {'; '.join(parts)}"


def _cut_exit(cut: Cut | None, unit: str, code: int, run_dir: Path | None = None) -> int:
    """A run cut short did not measure what was asked: it never exits 0, and a stopped one exits 6."""
    if cut is None:
        return code
    print(cut_line(cut, unit, run_dir), file=sys.stderr)
    if cut.signal is not None:
        return EXIT_STOPPED
    return code or EXIT_INCONCLUSIVE


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _new_run_dir(out_dir: Path, command: str) -> Path:
    # Microseconds keep two reports of one second apart; mkdir raises on a collision, so it is never an overwrite.
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = out_dir / f"{stamp}-{command}"
    run_dir.mkdir(parents=True)
    return run_dir


def _write_report(out_dir: Path, command: str, data: dict[str, Any], report_name: str | None = None) -> Path:
    return _write_report_in(_new_run_dir(out_dir, command), report_name or command, data)


def _write_report_in(run_dir: Path, report_name: str, data: dict[str, Any]) -> Path:
    path = run_dir / f"{report_name}.json"
    text = json.dumps(
        data,
        indent=2,
        ensure_ascii=False,  # pragma: no mutate (None is just as falsy)
    )
    path.write_text(text, encoding="utf-8")  # pragma: no mutate (UTF-8 hosts)
    return path


def _in_split(items: list[Any], split: str) -> list[Any]:
    return [item for item in items if split == "all" or item.split == split]


def _test_set_hash(prompts: list[tuple[str, str | None]]) -> str | None:
    """Identity of the test set: the prompts (and files) the agent sees. Editing checks or dev items keeps it."""
    if not prompts:
        return None
    return hashlib.sha256(json.dumps(sorted(prompts), separators=(",", ":")).encode()).hexdigest()


def _record_test_exposure(
    meta: dict[str, Any],
    out_dir: Path,
    reports: tuple[str, ...],
    skill: str,
    test_set: str | None,
    run_dir: Path | None = None,
) -> None:
    """Count the earlier reports in `out_dir` that already showed results on this test set.

    `run_dir` is this run's own directory: a report a stopped run left there is this run, not an earlier one.
    """
    meta["test_set_sha256"] = test_set
    meta["test_exposures_before"] = None
    if test_set is None:
        return
    earlier = 0
    # glob on a directory that does not exist yet finds nothing.
    paths = [p for name in reports for p in out_dir.glob(f"*/{name}.json") if p.parent != run_dir]
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))  # pragma: no mutate (UTF-8 hosts)
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("skill") == skill and (data.get("meta") or {}).get("test_set_sha256") == test_set:
            earlier += 1
    meta["test_exposures_before"] = earlier
    if earlier:
        print(
            f"warning: {earlier} earlier report(s) in {out_dir} already showed results on this test set; "
            "each look makes it less independent of the choices made after it",
            file=sys.stderr,
        )


# Reports that show results on the trigger test set: triggers --split test|all, and optimize's final check.
TRIGGER_TEST_REPORTS = ("triggers", "optimize")


def _trigger_test_set(triggers: list[TriggerCase]) -> str | None:
    return _test_set_hash([(t.prompt, None) for t in triggers if t.split == "test"])


def _neighbours(args: argparse.Namespace) -> tuple[Skill, ...]:
    return tuple(read_skill_definition(Path(d)) for d in getattr(args, "neighbour", None) or [])  # pragma: no mutate


def _memory(args: argparse.Namespace) -> str | None:
    """The --memory files joined in order, or None when there are none."""
    if not args.memory:
        return None
    return "\n".join(text if text.endswith("\n") else text + "\n" for text in args.memory)


def _memory_file(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")  # pragma: no mutate (same on a UTF-8 host)
    except OSError as exc:
        raise argparse.ArgumentTypeError(f"cannot read {path}: {exc.strerror or exc}") from exc


def _config(args: argparse.Namespace, neighbours: tuple[Skill, ...] = (), memory: str | None = None) -> RunConfig:
    return RunConfig(
        claude_bin=args.claude_bin,
        model=args.model,
        timeout_s=args.timeout,
        max_budget_usd=args.max_budget_usd,
        allow_tools=tuple(args.allow_tools),
        neighbours=neighbours,
        memory=memory,
        # Only the commands that run the agent have the flag; the others keep the sandbox on.
        sandbox="no_sandbox" not in vars(args) or not args.no_sandbox,
    )


def _skill_hashes(skill: Skill, memory: str | None) -> dict[str, str | None]:
    return {
        "skill_sha256": tree_hash(skill.path, include_evals=False),
        "evals_sha256": tree_hash(skill.path, include_evals=True),
        "memory_sha256": None if memory is None else hashlib.sha256(memory.encode()).hexdigest(),
    }


def _judge_runner(args: argparse.Namespace) -> ClaudeRunner:
    """The judge runs with no skills and no tools, so it grades the text in front of it and nothing else."""
    config = _config(args)
    config.no_tools = True
    return ClaudeRunner(config)


# What a resumed run must share with the run it continues. -j, --timeout and the cost cap may change.
_SAME_FILES_TO_RESUME = {
    "skill_sha256": "the skill",
    "evals_sha256": "the evals",
    "baseline_skill_sha256": "the baseline skill",
    "config_sha256": "the configuration",
    "suite_sha256": "the suite",
    "memory_sha256": "the --memory files",
}
_SAME_FLAGS_TO_RESUME = {
    "model": "--model",
    "n": "-n",
    "seed": "--seed",
    "split": "--split",
    "neighbours": "--neighbour",
    "no_baseline": "--no-baseline",
    "allow_tools": "--allow-tools",
    "no_sandbox": "--no-sandbox",
}


def _run_meta(command: str, args: argparse.Namespace, **hashes: str | None) -> dict[str, Any]:
    """What meta.json records when a run starts: enough to refuse a resume that would measure something else."""
    return {
        "command": command,
        "runs_format": RUNS_FORMAT,
        "agent_config_evals_version": __version__,
        "claude_cli": cli_version(args.claude_bin),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **hashes,
        "model": args.model,
        "n": args.n,
        "seed": getattr(args, "seed", None),
        "split": args.split,
        "neighbours": sorted(s.name for s in _neighbours(args)),
        "no_baseline": getattr(args, "no_baseline", False),
        "allow_tools": sorted(args.allow_tools),
        "no_sandbox": args.no_sandbox,
        "jobs": args.jobs,
        "timeout": args.timeout,
        "max_budget_usd": args.max_budget_usd,
        "max_cost_usd": args.max_cost_usd,
    }


def _resume_problem(run_dir: Path, meta: dict[str, Any]) -> str | None:
    """Why the run in `run_dir` cannot be continued by this one, or None when it can."""
    path = run_dir / META_FILE
    if not path.is_file():
        return f"no {META_FILE} there; it is not a run directory"
    was = json.loads(path.read_text(encoding="utf-8"))  # pragma: no mutate (UTF-8 hosts)
    if was.get("command") != meta["command"]:
        return f"it is a run of {was.get('command')}, not {meta['command']}"
    if was.get("runs_format") != RUNS_FORMAT:
        return f"its {RUNS_FILE} has format {was.get('runs_format')}, and this version reads format {RUNS_FORMAT}"
    for key, what in _SAME_FILES_TO_RESUME.items():
        if was.get(key) != meta.get(key):
            return f"{what} changed since the run started ({key})"
    for key, flag in _SAME_FLAGS_TO_RESUME.items():
        if was.get(key) != meta.get(key):
            return f"{flag} was {was.get(key)!r} and is now {meta.get(key)!r}"
    return None


def _open_run(args: argparse.Namespace, meta: dict[str, Any]) -> tuple[Path, Progress] | None:
    """The run directory and its runs file: a new one under --out, or the one --resume names when it matches."""
    if args.resume is None:
        run_dir = _new_run_dir(Path(args.out), meta["command"])
        text = json.dumps(meta, indent=2, ensure_ascii=False)  # pragma: no mutate (None is just as falsy)
        (run_dir / META_FILE).write_text(text, encoding="utf-8")  # pragma: no mutate (UTF-8 hosts)
        return run_dir, Progress(run_dir / RUNS_FILE)
    run_dir = Path(args.resume)
    problem = _resume_problem(run_dir, meta)
    if problem is not None:
        print(f"error: cannot resume {run_dir}: {problem}", file=sys.stderr)
        return None
    return run_dir, Progress(run_dir / RUNS_FILE)


@contextmanager
def _stop_on_signals(progress: Progress) -> Iterator[None]:
    """SIGTERM and SIGINT stop starting runs and end the ones in flight, so the finished ones get a report."""

    def stop(signum: int, frame: object) -> None:
        progress.stop(signal.Signals(signum).name)
        stop_running()

    previous = {signum: signal.signal(signum, stop) for signum in (signal.SIGTERM, signal.SIGINT)}
    allow_runs()
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        allow_runs()


def _stopped_early(exc: StoppedError, run_dir: Path) -> int:
    print(
        f"error: {exc}; the finished runs are in {run_dir / RUNS_FILE}, resume with --resume {run_dir}",
        file=sys.stderr,
    )
    return EXIT_STOPPED


def cmd_new(args: argparse.Namespace) -> int:
    try:
        path = new_skill(Path(args.dir), args.name, args.description)
    except ScaffoldError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    print(f"created {path}")
    print("next: replace the TODOs in SKILL.md and evals/, then run `agent-config-evals validate` on it")
    return EXIT_OK


def _validate_suite(args: argparse.Namespace) -> int:
    config = load_agent_config(Path(args.config))
    suite = Path(args.skill)
    has_cases, routed = (suite / "cases").is_dir(), has_routing(suite)
    issues = []
    if not has_cases and not routed:
        issues.append(ValidationIssue(str(suite), "suite", f"needs cases/<case-name>/{CASE_FILE} or {ROUTING_FILE}"))
    if has_cases:
        issues.extend(validate_suite(suite, config))
    if routed:
        issues.extend(validate_routing(suite, config))
    if _print_issues(issues):
        return EXIT_INVALID
    if has_cases:
        cases = load_suite(suite)
        print(f"{len(cases)} case(s) over {len({case.artifact for case in cases})} artifact(s)")
    if routed:
        routes = load_routing(suite)
        print(f"{len(routes)} routing prompt(s) over {len({(r.kind, r.target) for r in routes})} target(s)")
    print("ok")
    return EXIT_OK


def _print_issues(issues: list[ValidationIssue]) -> bool:
    """Print each problem and the count. True when there is any."""
    for issue in issues:
        print(issue)
    if issues:
        print(f"{len(issues)} problem(s)", file=sys.stderr)
    return bool(issues)


def cmd_validate(args: argparse.Namespace) -> int:
    if args.config:
        return _validate_suite(args)
    # Before the issues, since a skill whose only cases are case.yaml also fails with "needs at least one".
    for legacy in legacy_case_files(Path(args.skill)):
        print(
            f"warning: {legacy}: agent-config-evals reads outcome.yaml since 0.8.0 and skips this case; "
            "rename it if it is a agent-config-evals case",
            file=sys.stderr,
        )
    issues = validate(Path(args.skill))
    for issue in issues:
        print(issue)
    if issues:
        print(f"{len(issues)} problem(s)", file=sys.stderr)
        return EXIT_INVALID
    warning = strict_yaml_warning(Path(args.skill) / "SKILL.md")
    if warning:
        print(f"warning: {warning}", file=sys.stderr)
    coverage = known_answer_coverage(load_cases(Path(args.skill)))
    print(
        f"known answers: {coverage.with_known_good} of {coverage.cases} case(s) have known_good; "
        f"{coverage.known_bad_rejected_offline} known_bad answer(s) checked offline"
    )
    if coverage.known_bad_left_to_rubric:
        print(
            f"note: {coverage.known_bad_left_to_rubric} known_bad answer(s) pass every offline check and rely on a "
            "rubric; validate cannot run a judge, so grade them with `agent-config-evals calibrate`"
        )
    print("ok")
    return EXIT_OK


def _lint_config(args: argparse.Namespace) -> int:
    config = load_agent_config(Path(args.config))
    repo = Path(args.repo) if args.repo else None
    issues = lint_config(config, budget=args.budget, overlap=args.overlap, repo=repo)
    for issue in issues:
        print(issue)
    errors = sum(i.severity == "error" for i in issues)
    warnings = len(issues) - errors
    for line in nested_skill_lines(config):
        print(line)
    print(f"{config_summary(config, args.budget)}; {errors} error(s), {warnings} warning(s)")
    return EXIT_INVALID if errors or (args.strict and warnings) else EXIT_OK


def cmd_lint(args: argparse.Namespace) -> int:
    if bool(args.dirs) == bool(args.config):
        print("error: give skill directories or --config, one of the two", file=sys.stderr)
        return EXIT_USAGE
    if args.repo and not args.config:
        print("error: --repo needs --config", file=sys.stderr)
        return EXIT_USAGE
    if args.config:
        return _lint_config(args)
    if args.budget is None:
        args.budget = DEFAULT_BUDGET_CHARS
    skills, issues = find_skills([Path(d) for d in args.dirs])
    if not skills and not issues:
        print("error: no SKILL.md found under the given directories", file=sys.stderr)
        return EXIT_USAGE
    issues += lint(skills, budget=args.budget, overlap=args.overlap)
    for issue in issues:
        print(issue)
    errors = sum(i.severity == "error" for i in issues)
    warnings = len(issues) - errors
    print(f"{budget_summary(skills, args.budget)}; {errors} error(s), {warnings} warning(s)")
    return EXIT_INVALID if errors or (args.strict and warnings) else EXIT_OK


def print_triggers(report: TriggerReport) -> None:
    for r in report.results:
        expected = "fire" if r.should_trigger else "skip"
        reasons = ", ".join(f"{reason} {count}" for reason, count in r.error_reasons.most_common())
        err = f", {r.errors} error(s) ({reasons})" if r.errors else ""
        owner = f", {r.owner} won {r.owner_fired}/{r.runs}" if r.owner else ""
        print(f"  [{expected}] {r.fired}/{r.runs} fired{owner}{err}  {r.prompt[:70]}")
    won, total = report.routing
    routing = f"  routing {won}/{total}" if total else ""
    print(
        f"precision {_pct(report.precision)}  recall {_pct(report.recall)}{routing}  "
        f"errors {report.errors}  cost ${report.cost_usd:.4f}"
    )


def cmd_triggers(args: argparse.Namespace) -> int:
    try:
        skill = load_skill(Path(args.skill))
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID
    triggers = _in_split(load_triggers(skill.path), args.split)
    if not triggers:
        print(f"error: no trigger prompts in split {args.split!r}", file=sys.stderr)
        return EXIT_USAGE
    neighbours = _neighbours(args)
    memory = _memory(args)
    opened = _open_run(args, _run_meta("triggers", args, **_skill_hashes(skill, memory)))
    if opened is None:
        return EXIT_USAGE
    run_dir, progress = opened
    resumed = progress.recorded_runs
    runner = ClaudeRunner(_config(args, neighbours, memory))
    try:
        with _stop_on_signals(progress):
            report = run_triggers(
                skill, triggers, runner, args.n, workers=args.jobs, max_cost_usd=args.max_cost_usd, progress=progress
            )
    except StoppedError as exc:
        return _stopped_early(exc, run_dir)
    print_triggers(report)
    data = report.to_dict()
    data["meta"] = build_meta(
        "triggers",
        skill.path,
        report.records,
        cli_version(args.claude_bin),
        args.n,
        neighbours=[s.name for s in neighbours],
        memory=memory,
    )
    data["meta"]["split"] = args.split
    test_set = _trigger_test_set(triggers)
    _record_test_exposure(data["meta"], run_dir.parent, TRIGGER_TEST_REPORTS, skill.name, test_set, run_dir)
    data["meta"]["max_cost_usd"] = args.max_cost_usd
    data["meta"]["resumed_runs"] = resumed
    print(f"report: {_write_report_in(run_dir, 'triggers', data)}")
    return _cut_exit(report.cut, "prompt", EXIT_OK, run_dir)


def _num(v: float | None, fmt: str = ".0f") -> str:
    return "n/a" if v is None else format(v, fmt)


def print_compare(report: CompareReport) -> None:
    arms = [report.with_skill] + ([report.without_skill] if report.without_skill else [])
    k = report.n
    for arm in arms:
        d = arm.to_dict(k)
        hat = [c[f"pass_hat_{k}"] for c in d["cases"].values() if c[f"pass_hat_{k}"] is not None]
        print(
            f"  {arm.name:<14} pass {_pct(arm.operational_pass_rate)} ({sum(arm.admitted)}/{len(arm.admitted)})"
            f"  finished {_pct(arm.pass_rate)} ({sum(arm.decided)}/{len(arm.decided)})"
            f"  pass^{k} {_pct(sum(hat) / len(hat) if hat else None)}  errors {arm.errors}"
            f"  tokens in/out {_num(d['mean_input_tokens'])}/{_num(d['mean_output_tokens'])}"
            f"  {_num(d['mean_duration_ms'] and d['mean_duration_ms'] / 1000, '.1f')}s"
        )
        if d["runs_with_permission_denials"]:
            print(
                f"    warning: {d['runs_with_permission_denials']} run(s) had a tool call denied; "
                "pass --allow-tools if the skill needs that tool"
            )
    interval = report.interval()
    if interval:
        value, low, high = interval
        print(f"difference {value:+.0%}  95% interval [{low:+.0%}, {high:+.0%}]  verdict: {report.verdict}")
        _print_exact_test(report)
        _print_cases_needed(report)
    for p in report.pairwise:
        print(
            f"  preference {p.case}: with skill won {p.wins}, lost {p.losses}, tied {p.ties}"
            f"{f', {p.errors} error(s)' if p.errors else ''}  win rate {_pct(p.win_rate)}"
        )
    print(f"cost ${report.cost_usd:.4f}")


def exact_test_line(pairs: int, p_value: float, unit: str = "case") -> str:
    """Where the verdict came from when it is not the interval printed above it."""
    return (
        f"fewer than {EXACT_UNDER} runs per {unit}: the verdict is from an exact sign-flip test over "
        f"{pairs} {unit}(s), p {'under 0.0001' if p_value < 0.00005 else f'= {p_value:.4f}'}; "
        "the interval is too narrow to judge by"
    )


def _print_exact_test(report: CompareReport, indent: str = "") -> None:
    if report.exact_test:
        p_value = report.p_value()
        assert p_value is not None, "a comparison with paired cases has a p-value"
        print(indent + exact_test_line(len(report.paired()), p_value))


def _print_cases_needed(report: CompareReport, indent: str = "") -> None:
    needed = report.cases_needed()
    if needed:
        has = len(report.paired())
        print(f"{indent}about {needed} cases like these would settle a difference of this size; it has {has}")


def cmd_compare(args: argparse.Namespace) -> int:
    try:
        skill = load_skill(Path(args.skill))
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID
    baseline_skill = None
    if args.baseline:
        baseline_skill = read_skill_definition(Path(args.baseline))
        if baseline_skill.name != skill.name:
            print(f"error: --baseline is skill {baseline_skill.name!r}, expected {skill.name!r}", file=sys.stderr)
            return EXIT_USAGE
        if tree_hash(baseline_skill.path, include_evals=False) == tree_hash(skill.path, include_evals=False):
            print(
                f"error: --baseline {args.baseline} has the same files as the skill under test "
                f"(resolves to {baseline_skill.path.resolve()}); materialize the old version, "
                "for example with git archive",
                file=sys.stderr,
            )
            return EXIT_USAGE
    cases = _in_split(load_cases(skill.path), args.split)
    if not cases:
        print(f"error: no cases in split {args.split!r}", file=sys.stderr)
        return EXIT_USAGE
    memory = _memory(args)
    shipped = [c.name for c in cases if c.files is not None and (c.files / "CLAUDE.md").exists()]
    if memory is not None and shipped:
        print(
            "error: --memory writes CLAUDE.md, and these cases already ship one in files/: "
            f"{', '.join(shipped)}; drop one of the two",
            file=sys.stderr,
        )
        return EXIT_USAGE
    neighbours = _neighbours(args)
    hashes = _skill_hashes(skill, memory)
    if baseline_skill is not None:
        hashes["baseline_skill_sha256"] = tree_hash(baseline_skill.path, include_evals=False)
    opened = _open_run(args, _run_meta("compare", args, **hashes))
    if opened is None:
        return EXIT_USAGE
    run_dir, progress = opened
    resumed = progress.recorded_runs
    runner = ClaudeRunner(_config(args, neighbours, memory))
    judge_runner = _judge_runner(args)
    try:
        with _stop_on_signals(progress):
            report = run_compare(
                skill,
                cases,
                runner,
                ClaudeJudge(judge_runner),
                args.n,
                baseline=not args.no_baseline,
                seed=args.seed,
                workers=args.jobs,
                pair_judge=ClaudePairJudge(judge_runner),
                baseline_skill=baseline_skill,
                max_cost_usd=args.max_cost_usd,
                progress=progress,
            )
    except StoppedError as exc:
        return _stopped_early(exc, run_dir)
    if baseline_skill is not None:
        assert report.without_skill is not None, "a baseline version always runs the second arm"
        report.without_skill.name = "baseline"
    print_compare(report)
    data = report.to_dict()
    data["meta"] = build_meta(
        "compare",
        skill.path,
        report.records,
        cli_version(args.claude_bin),
        args.n,
        seed=args.seed,
        neighbours=[s.name for s in neighbours],
        memory=memory,
    )
    data["meta"]["judge_model"] = args.model
    data["meta"]["split"] = args.split
    _record_test_exposure(data["meta"], run_dir.parent, ("compare",), skill.name, _case_test_set(cases), run_dir)
    if baseline_skill is not None:
        data["meta"]["baseline_skill_sha256"] = hashes["baseline_skill_sha256"]
    data["meta"]["max_cost_usd"] = args.max_cost_usd
    data["meta"]["resumed_runs"] = resumed
    print(f"report: {_write_report_in(run_dir, 'compare', data)}")
    return _cut_exit(report.cut, "case", _report_exit(report), run_dir)


def above_alpha(p_value: float | None) -> str:
    """A p-value above 0.05 with the digits that show it: three, or four when three would read 0.050."""
    if p_value is None:
        return "not known"
    return f"{p_value:.3f}" if round(p_value, 3) > ALPHA else f"{p_value:.4f}"


def print_obey(report: ObeyReport) -> None:
    for artifact in report.artifacts:
        with_it, without_it = artifact.with_skill, artifact.without_skill
        assert without_it is not None, "obey always runs both arms"
        interval = artifact.interval()
        assert interval is not None, "both arms ran every case"
        value, low, high = interval
        errors = with_it.errors + without_it.errors
        print(
            f"  {artifact.skill}  obeyed {_pct(with_it.operational_pass_rate)}"
            f" ({sum(with_it.admitted)}/{len(with_it.admitted)})"
            f"  without it {_pct(without_it.operational_pass_rate)}"
            f" ({sum(without_it.admitted)}/{len(without_it.admitted)})"
            f"  difference {value:+.0%} [{low:+.0%}, {high:+.0%}]  verdict: {artifact.verdict}"
            f"{f'  errors {errors}' if errors else ''}"
        )
        _print_exact_test(artifact, indent="    ")
        _print_cases_needed(artifact, indent="    ")
        if artifact.adjusted_away:
            print(
                f"    the interval alone is clear; after Holm's adjustment for the {len(report.artifacts)} "
                f"artifacts of this run the p-value is {above_alpha(artifact.p_value_holm)}, above 0.05"
            )
        denied = sum(bool(r.run.permission_denials) for arm in (with_it, without_it) for r in arm.results)
        if denied:
            print(
                f"    warning: {denied} run(s) had a tool call denied; pass --allow-tools if the case needs that tool"
            )
    print(f"verdict: {report.verdict}  cost ${report.cost_usd:.4f}")


def nested_under_sandbox(cases: Sequence[OutcomeCase], sandboxed: bool) -> list[str]:
    """The nested skills a sandboxed run would measure without ever loading them, as the documentation has it."""
    nested = sorted(
        {case.artifact for case in cases if case.artifact and (skill_of(case.artifact) or ("", ""))[0]}
        if sandboxed
        else ()
    )
    return [
        f"{artifact} is a nested skill, and the Claude Code documentation says nested skills do not load while "
        "its sandbox is on, which the tools allowed here turn on; pass --no-sandbox to measure it"
        for artifact in nested
    ]


def cmd_obey(args: argparse.Namespace) -> int:
    config = load_agent_config(Path(args.config))
    suite = Path(args.suite)
    issues = validate_suite(suite, config)
    for issue in issues:
        print(issue)
    if issues:
        print(f"{len(issues)} problem(s)", file=sys.stderr)
        return EXIT_INVALID
    cases = _in_split(load_suite(suite), args.split)
    if not cases:
        print(f"error: no cases in split {args.split!r}", file=sys.stderr)
        return EXIT_USAGE
    run_config = _config(args)
    for line in nested_under_sandbox(cases, sandboxed=run_config.sandbox_settings() is not None):
        print(f"warning: {line}", file=sys.stderr)
    opened = _open_run(args, _run_meta("obey", args, config_sha256=config.sha256(), suite_sha256=dir_hash(suite)))
    if opened is None:
        return EXIT_USAGE
    run_dir, progress = opened
    resumed = progress.recorded_runs
    judge_runner = _judge_runner(args)
    try:
        with _stop_on_signals(progress):
            report = run_obey(
                config,
                cases,
                ClaudeRunner(run_config),
                ClaudeJudge(judge_runner),
                args.n,
                seed=args.seed,
                workers=args.jobs,  # pragma: no mutate (parallelism does not change the results)
                pair_judge=ClaudePairJudge(judge_runner),
                max_cost_usd=args.max_cost_usd,
                suite_dir=suite.resolve(),
                progress=progress,
            )
    except StoppedError as exc:
        return _stopped_early(exc, run_dir)
    print_obey(report)
    data = report.to_dict()
    data["meta"] = build_config_meta(
        "obey", config.sha256(), suite, report.records, cli_version(args.claude_bin), args.n, args.seed
    )
    data["meta"].update(
        judge_model=args.model,
        split=args.split,
        allow_tools=sorted(args.allow_tools),
        sandbox=run_config.sandbox,
        max_cost_usd=args.max_cost_usd,
        resumed_runs=resumed,
    )
    print(f"report: {_write_report_in(run_dir, 'obey', data)}")
    return _cut_exit(report.cut, "case", obey_exit_code(report), run_dir)


# What `draft` assumes when it says what its suite could show: the defaults of `obey` and `power`, and a gain
# large enough to be worth a file.
HINT_RUNS, HINT_BASELINE, HINT_GAIN = 3, 0.5, 0.3


def percent_up(share: float) -> int:
    """A share as whole percent, rounded up: 30.08% is 31, so it is never printed as the 30% it does not reach."""
    # 0.07 * 100 is a hair over 7 in binary, and it is 7.
    return math.ceil(share * 100 - 1e-9)


def power_lines(cases: Sequence[OutcomeCase], runs: int, baseline: float, gain: float | None = None) -> list[str]:
    """What `obey` could show about each artifact with these cases, before any run is paid for."""
    counts = Counter(case.artifact for case in cases if case.artifact is not None)
    lines = []
    exact = runs < EXACT_UNDER
    # `obey` reads the p-values of its artifacts together, and Holm's adjustment raises the fewest cases with them.
    floor = (
        min_exact_cases(len(counts))
        if exact
        else 0  # pragma: no mutate (1 is the same: an artifact has a case, and no gain needs fewer)
    )
    for artifact, count in counts.items():
        if count < floor:
            smallest = None
        else:
            smallest = (exact_detectable_difference if exact else detectable_difference)(count, runs, baseline)
        asks = None
        if gain is not None and (smallest is None or smallest > gain):
            needed = exact_cases_for(gain, runs, baseline) if exact else cases_for(gain, runs, baseline)
            if needed is None:
                asks = f"more than {EXACT_SEARCH_LIMIT}"
            elif max(needed, floor) > count:
                asks = f"about {max(needed, floor)}"
            else:
                # The two estimates are worked out apart and can disagree by a case: the cases it has are enough.
                smallest = gain
        shows = "too few to show any gain" if smallest is None else f"shows a gain of {percent_up(smallest)}% or more"
        lines.append(f"  {artifact}  {count} case(s) x {runs} run(s): {shows}")
        if asks is not None and gain is not None:
            lines.append(f"    a gain of {gain:.0%} needs {asks} cases")
    if exact:
        together = f", with the {len(counts)} artifacts of this suite judged together" if len(counts) > 1 else ""
        lines.append(
            f"with fewer than {EXACT_UNDER} runs per case the verdict is from an exact test, which needs "
            f"{floor} cases that differ between the arms, or more{together}; the gains above are for that test"
            + (", each artifact on its own" if together else "")
        )
    lines.append(
        f"assumed: without the file the agent passes {baseline:.0%} of the runs, and a gain counts as shown "
        f"when {POWER:.0%} of the experiments would end in a verdict"
    )
    return lines


def cmd_power(args: argparse.Namespace) -> int:
    if not 0 <= args.baseline < 1:
        print("error: --baseline must be from 0 to under 1", file=sys.stderr)
        return EXIT_USAGE
    room = 1 - args.baseline
    # 1 - 0.9 is a hair under 0.1 in binary, and a gain up to 100% is a fair question.
    if args.gain is not None and not 0 < args.gain <= room + 1e-9:
        print(f"error: --gain must be above 0 and leave room over the baseline of {args.baseline}", file=sys.stderr)
        return EXIT_USAGE
    if args.gain is not None:
        args.gain = min(args.gain, room)
    suite = Path(args.suite)
    if _print_issues(validate_suite(suite, None)):
        return EXIT_INVALID
    cases = _in_split(load_suite(suite), args.split)
    if not cases:
        print(f"error: no cases in split {args.split!r}", file=sys.stderr)
        return EXIT_USAGE
    print("\n".join(power_lines(cases, args.n, args.baseline, args.gain)))
    return EXIT_OK


def print_route(report: RouteReport) -> None:
    for r in report.results:
        reasons = ", ".join(f"{reason} {count}" for reason, count in r.error_reasons.most_common())
        err = f", {r.errors} error(s) ({reasons})" if r.errors else ""
        expected = "yes" if r.case.expected else "no"
        print(f"  [{r.case.kind} {r.case.target}] [{expected}] {r.hits}/{r.runs}{err}  {r.case.prompt[:70]}")
    for kind, target, precision, recall in report.targets():
        print(f"  {kind} {target}  precision {_pct(precision)}  recall {_pct(recall)}")
    print(
        f"precision {_pct(report.precision)}  recall {_pct(report.recall)}  "
        f"errors {report.errors}  cost ${report.cost_usd:.4f}"
    )


def cmd_route(args: argparse.Namespace) -> int:
    config = load_agent_config(Path(args.config))
    suite = Path(args.suite)
    if _print_issues(validate_routing(suite, config)):
        return EXIT_INVALID
    run_config = _config(args)
    run_config.record_instructions = True
    runner = ClaudeRunner(run_config)
    workers = args.jobs  # pragma: no mutate (parallelism does not change the results)
    report = run_route(config, load_routing(suite), runner, args.n, workers, routing_files(suite), args.max_cost_usd)
    print_route(report)
    data = report.to_dict()
    data["meta"] = build_config_meta(
        "route", config.sha256(), suite, report.records, cli_version(args.claude_bin), args.n, None
    )
    data["meta"].update(
        allow_tools=sorted(args.allow_tools), sandbox=run_config.sandbox, max_cost_usd=args.max_cost_usd
    )
    print(f"report: {_write_report(Path(args.out), 'route', data)}")
    return _cut_exit(report.cut, "prompt", EXIT_OK)


def _case_test_set(cases: list[OutcomeCase]) -> str | None:
    test_cases = [case for case in cases if case.split == "test"]
    return _test_set_hash([(case_prompt_hash(case), case_files_hash(case)) for case in test_cases])


def _regrade_receipt(
    args: argparse.Namespace, source_meta: dict[str, Any], runs: list[dict[str, Any]]
) -> dict[str, Any]:
    """What a regraded report says about itself: the judge of now, and the report its answers came from."""
    return {
        "agent_config_evals_version": __version__,
        "judge_model": args.model,
        "judge_cli": cli_version(args.claude_bin),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "regrade_of": {
            "report": str(Path(args.report).resolve()),
            "report_sha256": hashlib.sha256(Path(args.report).read_bytes()).hexdigest(),
            # A regraded source stores its runs at zero cost; the agent cost lives in its own regrade_of.
            "agent_cost_usd": (source_meta.get("regrade_of") or {}).get("agent_cost_usd")
            or sum(run.get("cost_usd") or 0.0 for run in runs),
        },
    }


def _regrade_obey(args: argparse.Namespace, source: dict[str, Any]) -> int:
    suite = Path(args.skill)
    if _print_issues(validate_suite(suite, None)):
        return EXIT_INVALID
    judge_runner = _judge_runner(args)
    try:
        report = run_regrade_obey(
            source,
            load_suite(suite),
            ClaudeJudge(judge_runner),
            pair_judge=ClaudePairJudge(judge_runner),
            workers=args.jobs,  # pragma: no mutate (parallelism does not change the results)
        )
    except RegradeError as exc:
        print(f"error: cannot regrade {args.report}: {exc}", file=sys.stderr)
        return EXIT_USAGE
    print_obey(report)
    print(f"answers reused from {args.report}; the cost above is the judges only")
    source_meta = source.get("meta") or {}
    runs = [
        run
        for artifact in source["artifacts"]
        for arm in ("with_artifact", "without_artifact")
        for run in artifact[arm].get(
            "runs",
            [],  # pragma: no mutate (print_obey has already stopped at an arm that has no runs)
        )
    ]
    data = report.to_dict()
    data["meta"] = {**source_meta, "suite_sha256": dir_hash(suite), **_regrade_receipt(args, source_meta, runs)}
    print(f"report: {_write_report(Path(args.out), 'regrade', data, report_name='obey')}")
    return obey_exit_code(report)


def cmd_regrade(args: argparse.Namespace) -> int:
    try:
        source = _load_json(args.report)
    except DiffError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    source_meta = source.get("meta") or {}
    if source_meta.get("command") == "obey":
        return _regrade_obey(args, source)
    if source_meta.get("command") != "compare":
        print(f"error: {args.report} is not a compare or obey report", file=sys.stderr)
        return EXIT_USAGE
    try:
        skill = load_skill(Path(args.skill))
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID
    if source.get("skill") != skill.name:
        print(f"error: {args.report} is a report of skill {source.get('skill')!r}, not {skill.name!r}", file=sys.stderr)
        return EXIT_USAGE
    evals_now = tree_hash(skill.path, include_evals=True)
    judge_runner = _judge_runner(args)
    try:
        report = run_regrade(
            source,
            load_cases(skill.path),
            ClaudeJudge(judge_runner),
            pair_judge=ClaudePairJudge(judge_runner),
            workers=args.jobs,
            trust_same_evals=source_meta.get("evals_sha256") == evals_now,
        )
    except RegradeError as exc:
        print(f"error: cannot regrade {args.report}: {exc}", file=sys.stderr)
        return EXIT_USAGE
    print_compare(report)
    print(f"answers reused from {args.report}; the cost above is the judges only")
    data = report.to_dict()
    runs = [run for arm in ("with_skill", "without_skill") for run in (source.get(arm) or {}).get("runs", [])]
    data["meta"] = {**source_meta, "evals_sha256": evals_now, **_regrade_receipt(args, source_meta, runs)}
    regraded_cases = [case for case in load_cases(skill.path) if case.name in report.case_fingerprints]
    _record_test_exposure(data["meta"], Path(args.out), ("compare",), skill.name, _case_test_set(regraded_cases))
    print(f"report: {_write_report(Path(args.out), 'regrade', data, report_name='compare')}")
    return _report_exit(report)


def _report_exit(report: CompareReport) -> int:
    code = compare_exit_code(report)
    if code == EXIT_INFRASTRUCTURE:
        print("error: every run of an arm errored; see the report for the errors", file=sys.stderr)
    elif code != EXIT_OK:
        print(f"exit {code}: verdict {report.verdict}", file=sys.stderr)
    return code


def print_optimize(result: OptimizeResult) -> None:
    for c in result.candidates:
        mark = "*" if c is result.winner else " "
        score = f"rejected: {c.rejected}" if c.rejected else f"dev {c.dev_correct}/{c.dev_total}"
        print(f" {mark}[{c.index}] {score}  {c.description[:90]!r}")
    print(f"stopped: {result.stop_reason}")
    interval = result.interval()
    if interval is not None:
        value, low, high = interval
        print(
            f"test: winner against original {value:+.0%}  95% interval [{low:+.0%}, {high:+.0%}]"
            f"  verdict: {result.verdict}"
        )
        judged = result.judged()
        if judged is not None and result.exact_test:
            print("  " + exact_test_line(result.pairs, judged[1], unit="prompt"))
    elif result.winner.index == 0:
        print("test: not run, since no candidate beat the original description on dev")
    print(f"cost ${result.spent_usd:.4f}")


def cmd_optimize(args: argparse.Namespace) -> int:
    try:
        skill = load_skill(Path(args.skill))
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID
    triggers = load_triggers(skill.path)
    dev, test = _in_split(triggers, "dev"), _in_split(triggers, "test")
    if not dev or not test:
        print(
            "error: optimize needs dev trigger prompts and prompts marked split: test, so the winner is checked "
            "on prompts the search never saw",
            file=sys.stderr,
        )
        return EXIT_USAGE
    neighbours = _neighbours(args)
    memory = _memory(args)
    proposer_config = _config(args)
    proposer_config.no_tools = True
    proposer_config.model = args.proposer_model or args.model
    print(
        f"dev {len(dev)} prompt(s) x {args.n} run(s) per candidate, up to {args.iterations} candidate(s); "
        f"test {len(test)} prompt(s) run once at the end; cap ${args.max_cost_usd}"
    )
    result = run_optimize(
        skill,
        dev,
        test,
        ClaudeRunner(_config(args, neighbours, memory)),
        ClaudeProposer(ClaudeRunner(proposer_config)),
        n=args.n,
        iterations=args.iterations,
        patience=args.patience,
        max_cost_usd=args.max_cost_usd,
        workers=args.jobs,
        seed=args.seed,
    )
    print_optimize(result)
    data = result.to_dict()
    reports = [c.dev for c in result.candidates if c.dev] + [r for r in (result.test_original, result.test_winner) if r]
    data["meta"] = build_meta(
        "optimize",
        skill.path,
        [record for report in reports for record in report.records],
        cli_version(args.claude_bin),
        args.n,
        seed=args.seed,
        neighbours=[s.name for s in neighbours],
        memory=memory,
    )
    data["meta"]["proposer_model"] = proposer_config.model
    data["meta"]["max_cost_usd"] = args.max_cost_usd
    test_ran = result.test_winner is not None
    _record_test_exposure(
        data["meta"], Path(args.out), TRIGGER_TEST_REPORTS, skill.name, _trigger_test_set(test) if test_ran else None
    )
    path = _write_report(Path(args.out), "optimize", data)
    winner_file = path.parent / "description.txt"
    winner_text = result.winner.description + "\n"
    winner_file.write_text(winner_text, encoding="utf-8")  # pragma: no mutate (UTF-8 hosts)
    with tempfile.TemporaryDirectory() as tmp:
        copy = with_description(skill.path, result.winner.description, Path(tmp) / skill.name)
        shutil.copyfile(copy / "SKILL.md", path.parent / "SKILL.md")
    print(f"report: {path}")
    print(f"winner: {winner_file} (your SKILL.md was not changed)")
    if result.dev_all_errored:
        print("error: every dev run errored; see the report for the errors", file=sys.stderr)
        return EXIT_INFRASTRUCTURE
    code = {"helps": EXIT_OK, "hurts": EXIT_WORSE}.get(result.verdict or "", EXIT_INCONCLUSIVE)
    if code != EXIT_OK:
        print(f"exit {code}: {result.verdict or 'kept the original description'}", file=sys.stderr)
    return code


def _load_json(path: str) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))  # pragma: no mutate (UTF-8 hosts)
    except (OSError, json.JSONDecodeError) as exc:
        raise DiffError(f"cannot read report {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise DiffError(f"cannot read report {path}: not a JSON object")
    return data


def cmd_diff(args: argparse.Namespace) -> int:
    try:
        lines = diff_reports(_load_json(args.old), _load_json(args.new))
    except DiffError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    print("\n".join(lines))
    return EXIT_OK


def cmd_report(args: argparse.Namespace) -> int:
    """Stored reports as a JUnit file and a page. 1 when a check failed or errored, so a pipeline can gate on it."""
    if not 0.0 <= args.min_rate <= 1.0:
        print("error: --min-rate must be between 0 and 1", file=sys.stderr)
        return EXIT_USAGE
    if args.min_score is not None and not 0.0 <= args.min_score <= 100.0:
        print("error: --min-score must be between 0 and 100", file=sys.stderr)
        return EXIT_USAGE
    if not args.paths and not args.config:
        print("error: give report paths, --config, or both", file=sys.stderr)
        return EXIT_USAGE
    config = load_agent_config(Path(args.config)) if args.config else None
    try:
        suites = collect([Path(p) for p in args.paths], args.min_rate, args.latest)
    except ReportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    lint_issues = lint_config(config) if config is not None else ()
    items = build_scorecard(suites, config, lint_issues)
    changes: list[Change] = []
    if args.baseline:
        try:
            earlier = collect([Path(p) for p in args.baseline], args.min_rate, args.latest)
        except ReportError as exc:
            print(f"error: baseline: {exc}", file=sys.stderr)
            return EXIT_USAGE
        # The lint of today's configuration on both sides: the baseline is about what the runs said then.
        changes = compare_scorecards(build_scorecard(earlier, config, lint_issues), items, args.min_score)
    warnings = scorecard_warnings(suites, config)
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    lines = summary_lines(suites) + scorecard_lines(items, args.min_score) + action_lines(items, args.min_score)
    print("\n".join(lines + (change_lines(changes) if args.baseline else [])))
    pages = (
        ("junit", args.junit, to_junit(suites, items, args.min_score, changes)),
        ("html", args.html, to_html(suites, items, args.min_score, warnings, args.min_rate, changes)),
    )
    for label, target, text in pages:
        if target is None:
            continue
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")  # pragma: no mutate (UTF-8 hosts)
        print(f"{label}: {path}")
    return EXIT_INVALID if failed(suites, items, args.min_score, changes) else EXIT_OK


def cmd_draft(args: argparse.Namespace) -> int:
    if args.cases < 1:
        print("error: --cases must be at least 1", file=sys.stderr)
        return EXIT_USAGE
    config = load_agent_config(Path(args.config))
    proposer_config = _config(args)
    proposer_config.no_tools = True
    suite = Path(args.suite)
    try:
        drafts = run_draft(config, suite, ClaudeProposer(ClaudeRunner(proposer_config)), args.artifact, args.cases)
    except DraftError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    print("\n".join(draft_lines(drafts)))
    if any(draft.drafted for draft in drafts):
        cases = []  # pragma: no mutate (only whether it is empty is read)
        if (suite / "cases").is_dir():
            if validate_suite(suite, None):
                # A case that was there before and does not validate: the draft kept away from it, and so does this.
                print(f"a case of the suite does not validate; run `agent-config-evals validate {suite}`")
            else:
                cases = _in_split(load_suite(suite), "dev")
        if cases:
            # A first suite is small, and a run that could not have ended in a verdict is money spent on nothing.
            print(f"what `obey -n {HINT_RUNS}` could show with the dev cases the suite has now:")
            print("\n".join(power_lines(cases, HINT_RUNS, HINT_BASELINE, HINT_GAIN)))
        print(
            "next: read the drafted cases, since each one says what a model read in the file, then run "
            f"`agent-config-evals validate {suite} --config {args.config}` and `obey`"
        )
    return EXIT_INVALID if draft_failed(drafts) else EXIT_OK


def load_labels(path: Path) -> list[LabeledAnswer]:
    """A YAML list of {rubric, answer, human: pass|fail, note?}."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))  # pragma: no mutate (UTF-8 hosts)
    except (OSError, yaml.YAMLError) as exc:
        raise SpecError(f"{path}: {exc}") from exc
    if not isinstance(data, list) or not data:
        raise SpecError(f"{path}: must be a non-empty list of {{rubric, answer, human}}")
    items = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise SpecError(f"{path}: [{i}] must be a mapping")
        human = item.get("human")
        if human not in ("pass", "fail"):
            raise SpecError(f"{path}: [{i}].human must be pass or fail")
        for key in ("rubric", "answer"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise SpecError(f"{path}: [{i}].{key} must be a non-empty string")
        reference = item.get("reference")
        if reference is not None and (not isinstance(reference, str) or not reference.strip()):
            raise SpecError(f"{path}: [{i}].reference must be a non-empty string")
        items.append(
            LabeledAnswer(item["rubric"], item["answer"], human == "pass", str(item.get("note", "")), reference)
        )
    return items


def print_calibration(report: CalibrationReport) -> None:
    c = report.confusion()
    kappa = "n/a" if report.kappa is None else f"{report.kappa:.2f}"
    print(f"agreement {_pct(report.agreement)}  kappa {kappa}  errors {report.errors}  cost ${report.cost_usd:.4f}")
    print(
        f"  both pass {c['both_pass']}  both fail {c['both_fail']}  "
        f"judge pass/human fail {c['judge_pass_human_fail']}  judge fail/human pass {c['judge_fail_human_pass']}"
    )


def cmd_calibrate(args: argparse.Namespace) -> int:
    try:
        items = load_labels(Path(args.labels))
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID
    report = run_calibration(items, ClaudeJudge(_judge_runner(args)), workers=args.jobs)
    print_calibration(report)
    data = report.to_dict()
    data["meta"] = {"command": "calibrate", "claude_cli": cli_version(args.claude_bin), "model": args.model}
    print(f"report: {_write_report(Path(args.out), 'calibrate', data)}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-config-evals",
        description=(HELP["main description"]),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("new", help=HELP["new"])
    p.add_argument("name")
    p.add_argument("--description", required=True, help=HELP["new --description"])
    p.add_argument("--dir", default=".", help=HELP["new --dir"])
    p.set_defaults(func=cmd_new)

    p = sub.add_parser("validate", help=HELP["validate"])
    p.add_argument("skill", help=HELP["validate skill"])
    p.add_argument("--config", metavar="DIR", help=HELP["validate --config"])
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("lint", help=HELP["lint"])
    p.add_argument("dirs", nargs="*", help=HELP["lint dirs"])
    p.add_argument(
        "--config",
        metavar="DIR",
        help=HELP["lint --config"],
    )
    p.add_argument("--repo", metavar="DIR", help=HELP["lint --repo"])
    p.add_argument(
        "--budget",
        type=int,
        help=f"total description chars (default: {DEFAULT_BUDGET_CHARS}); with --config, chars loaded in every "
        "session (default: no limit)",
    )
    p.add_argument(
        "--overlap",
        type=float,
        default=DEFAULT_OVERLAP,
        help=f"similarity that counts as overlap (default: {DEFAULT_OVERLAP})",
    )
    p.add_argument("--strict", action="store_true", help=HELP["lint --strict"])
    p.set_defaults(func=cmd_lint)

    def claude_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("-j", "--jobs", type=int, default=1, help=HELP["claude --jobs"])
        p.add_argument("--model", help=HELP["claude --model"])
        p.add_argument("--timeout", type=float, default=300.0, help=HELP["claude --timeout"])
        p.add_argument("--max-budget-usd", type=float, help=HELP["claude --max-budget-usd"])
        p.add_argument("--claude-bin", default="claude", help=HELP["claude --claude-bin"])
        p.add_argument("--out", default="runs", help=HELP["claude --out"])

    def cost_cap_option(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--max-cost-usd",
            type=float,
            metavar="USD",
            help=HELP["cost_cap --max-cost-usd"],
        )

    def memory_option(p: argparse.ArgumentParser) -> None:
        # Only on commands that run the agent; the judge and the proposer never see it.
        p.add_argument(
            "--memory",
            action="append",
            default=[],
            type=_memory_file,
            metavar="FILE",
            help=HELP["memory --memory"],
        )

    def tool_options(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--allow-tools",
            nargs="*",
            default=[],
            choices=DEFAULT_BLOCKED_TOOLS,
            help=HELP["tool --allow-tools"],
        )
        p.add_argument(
            "--no-sandbox",
            action="store_true",
            help=HELP["tool --no-sandbox"],
        )

    def split_option(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--split",
            choices=("dev", "test", "all"),
            default="dev",
            help=HELP["split --split"],
        )

    def resume_option(p: argparse.ArgumentParser) -> None:
        p.add_argument("--resume", metavar="DIR", help=HELP["resume --resume"])

    def run_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("skill")
        split_option(p)
        p.add_argument("-n", type=int, default=3, help=HELP["run -n"])
        claude_options(p)
        memory_option(p)
        p.add_argument(
            "--neighbour",
            action="append",
            default=[],
            metavar="DIR",
            help=HELP["run --neighbour"],
        )
        tool_options(p)
        cost_cap_option(p)
        resume_option(p)

    p = sub.add_parser("triggers", help=HELP["triggers"])
    run_options(p)
    p.set_defaults(func=cmd_triggers)

    p = sub.add_parser("optimize", help=HELP["optimize"])
    p.add_argument("skill")
    p.add_argument("-n", type=int, default=3, help=HELP["optimize -n"])
    claude_options(p)
    memory_option(p)
    p.add_argument("--max-cost-usd", type=float, required=True, help=HELP["optimize --max-cost-usd"])
    p.add_argument("--iterations", type=int, default=5, help=HELP["optimize --iterations"])
    p.add_argument("--patience", type=int, default=2, help=HELP["optimize --patience"])
    p.add_argument("--proposer-model", help=HELP["optimize --proposer-model"])
    p.add_argument("--seed", type=int, default=0, help=HELP["optimize --seed"])
    p.add_argument(
        "--neighbour",
        action="append",
        default=[],
        metavar="DIR",
        help=HELP["optimize --neighbour"],
    )
    p.add_argument("--allow-tools", nargs="*", default=[], choices=DEFAULT_BLOCKED_TOOLS, help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_optimize)

    p = sub.add_parser("compare", help=HELP["compare"])
    run_options(p)
    arms = p.add_mutually_exclusive_group()
    arms.add_argument("--no-baseline", action="store_true", help=HELP["compare --no-baseline"])
    arms.add_argument(
        "--baseline",
        metavar="DIR",
        help=HELP["compare --baseline"],
    )
    p.add_argument("--seed", type=int, default=0, help=HELP["compare --seed"])
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("obey", help=HELP["obey"])
    p.add_argument("suite", help=HELP["obey suite"])
    p.add_argument("--config", required=True, metavar="DIR", help=HELP["obey --config"])
    split_option(p)
    p.add_argument("-n", type=int, default=3, help=HELP["obey -n"])
    claude_options(p)
    tool_options(p)
    cost_cap_option(p)
    p.add_argument("--seed", type=int, default=0, help=HELP["obey --seed"])
    resume_option(p)
    p.set_defaults(func=cmd_obey)

    p = sub.add_parser("power", help=HELP["power"])
    p.add_argument("suite", help=HELP["power suite"])
    split_option(p)
    p.add_argument("-n", type=int, default=3, help=HELP["power -n"])
    p.add_argument(
        "--baseline",
        type=float,
        default=0.5,
        metavar="RATE",
        help=HELP["power --baseline"],
    )
    p.add_argument("--gain", type=float, metavar="RATE", help=HELP["power --gain"])
    p.set_defaults(func=cmd_power)

    p = sub.add_parser("route", help=HELP["route"])
    p.add_argument("suite", help=HELP["route suite"])
    p.add_argument("--config", required=True, metavar="DIR", help=HELP["route --config"])
    p.add_argument("-n", type=int, default=3, help=HELP["route -n"])
    claude_options(p)
    tool_options(p)
    cost_cap_option(p)
    p.set_defaults(func=cmd_route)

    p = sub.add_parser("regrade", help=HELP["regrade"])
    p.add_argument("report", help=HELP["regrade report"])
    p.add_argument(
        "skill",
        metavar="checks",
        help=HELP["regrade skill"],
    )
    claude_options(p)
    p.add_argument("--allow-tools", nargs="*", default=[], choices=DEFAULT_BLOCKED_TOOLS, help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_regrade)

    p = sub.add_parser("diff", help=HELP["diff"])
    p.add_argument("old")
    p.add_argument("new")
    p.set_defaults(func=cmd_diff)

    p = sub.add_parser("report", help=HELP["report"])
    p.add_argument(
        "paths",
        nargs="*",
        help=HELP["report paths"],
    )
    p.add_argument("--junit", metavar="FILE", help=HELP["report --junit"])
    p.add_argument("--html", metavar="FILE", help=HELP["report --html"])
    p.add_argument(
        "--min-rate",
        type=float,
        default=DEFAULT_MIN_RATE,
        metavar="X",
        help=HELP["report --min-rate"],
    )
    p.add_argument("--latest", action="store_true", help=HELP["report --latest"])
    p.add_argument(
        "--config",
        metavar="DIR",
        help=HELP["report --config"],
    )
    p.add_argument("--min-score", type=float, metavar="N", help=HELP["report --min-score"])
    p.add_argument(
        "--baseline",
        action="append",
        default=[],
        metavar="PATH",
        help=HELP["report --baseline"],
    )
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("draft", help=HELP["draft"])
    p.add_argument("suite", help=HELP["draft suite"])
    p.add_argument("--config", required=True, metavar="DIR", help=HELP["draft --config"])
    p.add_argument(
        "--artifact",
        action="append",
        default=[],
        metavar="PATH",
        help=HELP["draft --artifact"],
    )
    p.add_argument("--cases", type=int, default=DEFAULT_CASES, help=f"cases per item (default: {DEFAULT_CASES})")
    # The drafter makes one call per item and writes no report, so it takes no --jobs and no --out.
    p.add_argument("--model", help=HELP["draft --model"])
    p.add_argument("--timeout", type=float, default=300.0, help=HELP["draft --timeout"])
    p.add_argument("--max-budget-usd", type=float, help=HELP["draft --max-budget-usd"])
    p.add_argument("--claude-bin", default="claude", help=HELP["draft --claude-bin"])
    p.set_defaults(func=cmd_draft, allow_tools=[])

    p = sub.add_parser("calibrate", help=HELP["calibrate"])
    p.add_argument("labels", help=HELP["calibrate labels"])
    claude_options(p)
    p.add_argument("--allow-tools", nargs="*", default=[], choices=DEFAULT_BLOCKED_TOOLS, help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_calibrate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Commands without -n or --jobs default to a valid count, so these defaults never decide anything.
    for flag, dest in (("-n", "n"), ("--jobs", "jobs")):
        value = getattr(args, dest, 1)  # pragma: no mutate
        if value < 1:
            print(f"error: {flag} must be at least 1", file=sys.stderr)
            return EXIT_USAGE
    cap = getattr(args, "max_cost_usd", None)
    if cap is not None and cap <= 0:
        print("error: --max-cost-usd must be above 0", file=sys.stderr)
        return EXIT_USAGE
    command: Callable[[argparse.Namespace], int] = args.func
    try:
        return command(args)
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID
    except CostCapError as exc:
        # Runs were paid for and none of them is a result: there is no report to write.
        print(f"error: {exc}; raise --max-cost-usd", file=sys.stderr)
        return EXIT_INFRASTRUCTURE


if __name__ == "__main__":
    sys.exit(main())
