"""The eval loops: does the skill trigger, does it change the outcome, and does the judge agree with people."""

from __future__ import annotations

import hashlib
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Generic, TypeVar

from .agent_config import AgentConfig
from .checks import CaseResult, CheckResult, Judge, JudgeError, PairJudge, evaluate_case
from .progress import Progress, ResumeError, decode_record, encode_record
from .receipt import dir_hash
from .runner import ConfigRunner, Runner
from .spec import OutcomeCase, RouteCase, Skill, TriggerCase, capture_paths, file_commands, uses_skill_dir
from .stats import (
    ALPHA,
    CONFIDENCE,
    Paired,
    cases_needed,
    cohen_kappa,
    holm,
    min_exact_cases,
    needs_exact_test,
    paired_bootstrap,
    paired_judgement,
    pass_at_k,
    pass_hat_k,
    percentile_interval,
    rate,
    verdict,
    wilson_interval,
)
from .stream import RunRecord

T = TypeVar("T")


def run_jobs(jobs: Sequence[Callable[[], T]], workers: int) -> list[T]:
    """Run jobs with up to `workers` at a time; results come back in job order."""
    if workers <= 1:  # pragma: no mutate (threads or not, the results come back in job order)
        return [job() for job in jobs]
    with ThreadPoolExecutor(max_workers=workers) as pool:  # pragma: no mutate
        return list(pool.map(lambda job: job(), jobs))


class CostCapError(Exception):
    """The cost cap stopped the run before one case or prompt had every run it needs."""


class StoppedError(Exception):
    """A signal stopped the run before one case or prompt had every run it needs."""


@dataclass
class Cut:
    """What a cost cap or a signal kept a run from finishing. The report covers the cases or prompts that had
    every run."""

    max_cost_usd: float | None
    not_run: list[str]  # the cases or prompts left out, whether some of their runs finished or none did
    discarded_runs: int = 0  # runs that finished for a case or prompt the cap kept from finishing
    discarded_cost_usd: float = 0.0
    signal: str | None = None  # set when SIGTERM or SIGINT stopped the run, cap or not
    not_judged: list[str] = field(default_factory=list)  # cases the stop left without their pairwise judgment

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "max_cost_usd": self.max_cost_usd,
            "not_run": self.not_run,
            "discarded_runs": self.discarded_runs,
            "discarded_cost_usd": self.discarded_cost_usd,
        }
        if self.signal is not None:
            data.update(signal=self.signal, not_judged=self.not_judged)
        return data


def _discarded(cut: Cut | None) -> float:
    """What was paid for runs the report leaves out: they are part of what the run cost."""
    return 0.0 if cut is None else cut.discarded_cost_usd


def _cut_dict(cut: Cut | None) -> dict[str, Any] | None:
    return None if cut is None else cut.to_dict()


def _stop_dicts(cut: Cut | None) -> dict[str, dict[str, Any] | None]:
    """Why the report covers less than was asked: a cost cap or a signal, each under its own key."""
    by_signal = cut is not None and cut.signal is not None
    return {
        "stopped_at_cost_cap": None if by_signal else _cut_dict(cut),
        "stopped_by_signal": _cut_dict(cut) if by_signal else None,
    }


def _signal_cut(
    cut: Cut | None, progress: Progress | None, max_cost_usd: float | None, not_judged: list[str]
) -> Cut | None:
    """The cut a stop request leaves, also when it came after every run, while the judges were at work."""
    if progress is None or progress.signal is None:
        return cut
    cut = cut or Cut(max_cost_usd, [])
    cut.signal = progress.signal
    cut.not_judged = not_judged
    return cut


@dataclass(frozen=True)
class RunCodec(Generic[T]):
    """How the runs of a command go into the runs file and come back out of it on a resume."""

    unit_key: str  # what a unit is, as a line of the runs file names it: "case" or "prompt"
    arms: tuple[str, ...]  # the jobs of a unit are `n` runs of each arm, in this order
    n: int
    encode: Callable[[T], dict[str, Any]]
    decode: Callable[[int, dict[str, Any]], T]  # from the unit's index and the stored result

    def label(self, unit: str, job: int) -> dict[str, Any]:
        return {self.unit_key: unit, "arm": self.arms[job // self.n], "repetition": job % self.n}


def run_units(
    units: Sequence[tuple[str, Sequence[Callable[[], T]]]],
    workers: int,
    max_cost_usd: float | None,
    cost: Callable[[T], float],
    progress: Progress | None = None,
    codec: RunCodec[T] | None = None,
) -> tuple[list[list[T] | None], Cut | None]:
    """Run the jobs of each named unit, a case or a prompt, and stop starting jobs once `max_cost_usd` is spent.

    A unit comes back as None unless every job of it ran: half of a comparison says nothing. The jobs in
    flight when the cap is reached finish, so the total can pass the cap by up to `workers` runs.

    With `progress` and `codec`, each job's result is written to the runs file as it ends, and a job found
    there is not run again. A stop request starts no new job, and a job in flight when it came is not kept:
    its process was ended, so its result says nothing about the skill.
    """
    spent = 0.0
    lock = threading.Lock()
    skipped = object()  # pragma: no mutate (a sentinel; no job of a case or prompt returns None)

    def guarded(unit_index: int, name: str, job_index: int, job: Callable[[], T]) -> Any:
        nonlocal spent
        with lock:
            if progress is not None and progress.stopped:
                return skipped
            if max_cost_usd is not None and spent >= max_cost_usd:
                return skipped
        result = job()
        if progress is not None and progress.stopped:
            return skipped
        if progress is not None and codec is not None:
            progress.record_run(unit_index, job_index, codec.label(name, job_index), codec.encode(result))
        with lock:
            spent += cost(result)
        return result

    flat: list[Any] = []
    pending: list[tuple[int, Callable[[], Any]]] = []
    for unit_index, (name, jobs) in enumerate(units):
        for job_index, job in enumerate(jobs):
            stored = (
                None
                if progress is None or codec is None
                else progress.recorded_run(unit_index, name, job_index, codec.unit_key)
            )
            if stored is None:
                pending.append((len(flat), partial(guarded, unit_index, name, job_index, job)))
                flat.append(skipped)
            else:
                assert codec is not None, "a stored run is only looked up with a codec"
                kept = codec.decode(unit_index, stored)
                spent += cost(kept)  # what the earlier part of the run paid counts toward the cap
                flat.append(kept)
    ran = run_jobs([job for _, job in pending], workers)
    for (position, _), result in zip(
        pending,
        ran,
        strict=True,  # pragma: no mutate (`run_jobs` gives one result per job)
    ):
        flat[position] = result
    done: list[list[T] | None] = []
    cut = Cut(max_cost_usd, [], signal=None if progress is None else progress.signal)
    start = 0
    for name, jobs in units:
        ran = [result for result in flat[start : start + len(jobs)] if result is not skipped]
        start += len(jobs)
        if len(ran) == len(jobs):
            done.append(ran)
            continue
        done.append(None)
        cut.not_run.append(name)
        cut.discarded_runs += len(ran)
        cut.discarded_cost_usd += sum(cost(result) for result in ran)
    if not cut.not_run:
        return done, None
    if all(unit is None for unit in done):
        if cut.signal is not None:
            raise StoppedError(f"stopped by {cut.signal} before any case or prompt had all its runs")
        raise CostCapError(f"the cost cap of ${max_cost_usd} was reached before any case or prompt had all its runs")
    return done, cut


def _encode_case_result(result: CaseResult) -> dict[str, Any]:
    return {
        "run": encode_record(result.run),
        "checks": [
            {"type": c.check.type, "passed": c.passed, "detail": c.detail, "cost_usd": c.cost_usd}
            for c in result.checks
        ],
    }


def _decode_case_result(case: OutcomeCase, data: dict[str, Any]) -> CaseResult:
    """A stored run with its check results. An errored run was stored with no checks; any other has them all."""
    stored = data["checks"]
    if stored and [c["type"] for c in stored] != [check.type for check in case.checks]:
        raise ResumeError(f"case {case.name}: the stored runs were graded by other checks")
    checks = [
        CheckResult(check, c["passed"], c["detail"], c["cost_usd"])
        for check, c in zip(
            case.checks[: len(stored)],
            stored,
            strict=True,  # pragma: no mutate (the lengths were compared above)
        )
    ]
    return CaseResult(case.name, decode_record(data["run"]), checks)


def _case_codec(cases: list[OutcomeCase], arms: tuple[str, ...], n: int) -> RunCodec[CaseResult]:
    return RunCodec("case", arms, n, _encode_case_result, lambda index, data: _decode_case_result(cases[index], data))


def _interval_dict(successes: int, total: int) -> dict[str, float] | None:
    interval = wilson_interval(successes, total)
    return None if interval is None else {"low": interval[0], "high": interval[1]}


# --- triggers ---------------------------------------------------------------------------------


@dataclass
class TriggerResult:
    prompt: str
    should_trigger: bool
    owner: str | None = None
    fired: int = 0
    owner_fired: int = 0  # runs where the expected owner fired and the skill under test did not
    runs: int = 0
    errors: int = 0
    cost_usd: float = 0.0
    skills_seen: Counter[str] = field(default_factory=Counter)
    error_reasons: Counter[str] = field(default_factory=Counter)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "should_trigger": self.should_trigger,
            "owner": self.owner,
            "fired": self.fired,
            "runs": self.runs,
            "fire_rate": rate(self.fired, self.runs),
            "fire_rate_ci95": _interval_dict(self.fired, self.runs),
            "owner_fired": self.owner_fired if self.owner else None,
            "skills_seen": dict(self.skills_seen),
            "errors": self.errors,
            "error_reasons": dict(self.error_reasons),
            "cost_usd": self.cost_usd,
        }


@dataclass
class TriggerReport:
    skill: str
    results: list[TriggerResult]
    records: list[RunRecord] = field(default_factory=list, repr=False)
    cut: Cut | None = None  # set when a cost cap stopped the run

    def _counts(self) -> tuple[int, int, int]:
        tp = sum(r.fired for r in self.results if r.should_trigger)
        fp = sum(r.fired for r in self.results if not r.should_trigger)
        fn = sum(r.runs - r.fired for r in self.results if r.should_trigger)
        return tp, fp, fn

    @property
    def precision(self) -> float | None:
        tp, fp, _ = self._counts()
        return rate(tp, tp + fp)

    @property
    def recall(self) -> float | None:
        tp, _, fn = self._counts()
        return rate(tp, tp + fn)

    @property
    def routing(self) -> tuple[int, int]:
        """(runs won by the declared owner, runs of prompts that declare an owner)."""
        owned = [r for r in self.results if r.owner]
        return sum(r.owner_fired for r in owned), sum(r.runs for r in owned)

    @property
    def errors(self) -> int:
        return sum(r.errors for r in self.results)

    @property
    def cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.results) + _discarded(self.cut)

    def to_dict(self) -> dict[str, Any]:
        won, total = self.routing
        return {
            "skill": self.skill,
            "precision": self.precision,
            "recall": self.recall,
            "routing": None if not total else {"owner_won": won, "runs": total, "rate": rate(won, total)},
            "errors": self.errors,
            "cost_usd": self.cost_usd,
            **_stop_dicts(self.cut),
            "prompts": [r.to_dict() for r in self.results],
        }


def run_triggers(
    skill: Skill,
    cases: list[TriggerCase],
    runner: Runner,
    n: int,
    workers: int = 1,  # pragma: no mutate
    max_cost_usd: float | None = None,
    progress: Progress | None = None,
) -> TriggerReport:
    units = [(case.prompt, [lambda case=case: runner(case.prompt, skill) for _ in range(n)]) for case in cases]
    codec = RunCodec("prompt", ("with_skill",), n, encode_record, lambda index, data: decode_record(data))
    ran, cut = run_units(units, workers, max_cost_usd, lambda record: record.cost_usd, progress, codec)
    results = []
    for case, records_of_case in zip(
        cases,
        ran,
        strict=True,  # pragma: no mutate (`run_units` gives one entry per unit)
    ):
        if records_of_case is None:
            continue
        result = TriggerResult(prompt=case.prompt, should_trigger=case.should_trigger, owner=case.owner)
        for record in records_of_case:
            result.cost_usd += record.cost_usd
            if record.is_error:
                result.errors += 1  # an errored run says nothing about triggering
                result.error_reasons[record.error or "error"] += 1
                continue
            result.runs += 1
            result.skills_seen.update(set(record.skills_invoked))
            fired = record.fired(skill.name)
            result.fired += int(fired)
            if case.owner and record.fired(case.owner) and not fired:
                result.owner_fired += 1
        results.append(result)
    records = [record for records_of_case in ran if records_of_case is not None for record in records_of_case]
    return TriggerReport(skill=skill.name, results=results, records=records, cut=cut)


# --- compare ----------------------------------------------------------------------------------


@dataclass
class ArmResults:
    name: str
    results: list[CaseResult] = field(default_factory=list)

    @property
    def decided(self) -> list[bool]:
        return [r.passed for r in self.results if not r.is_error]

    @property
    def admitted(self) -> list[bool]:
        """Every run, with an errored or timed-out run counted as a failure."""
        return [r.passed for r in self.results]

    @property
    def operational_pass_rate(self) -> float | None:
        return rate(sum(self.admitted), len(self.admitted))

    def admitted_by_case(self) -> dict[str, list[bool]]:
        out: dict[str, list[bool]] = {}
        for r in self.results:
            out.setdefault(r.case, []).append(r.passed)
        return out

    @property
    def errors(self) -> int:
        return sum(r.is_error for r in self.results)

    @property
    def pass_rate(self) -> float | None:
        return rate(sum(self.decided), len(self.decided))

    @property
    def cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.results)

    def _mean(self, attr: str) -> float | None:
        runs = [r.run for r in self.results if not r.run.is_error]
        return sum(getattr(run, attr) for run in runs) / len(runs) if runs else None

    def by_case(self) -> dict[str, list[bool]]:
        out: dict[str, list[bool]] = {}
        for r in self.results:
            if not r.is_error:
                out.setdefault(r.case, []).append(r.passed)
        return out

    def to_dict(self, k: int) -> dict[str, Any]:
        cases = {}
        for name, passed in self.by_case().items():
            cases[name] = {
                "decided": len(passed),
                "passed": sum(passed),
                "pass_at_1": rate(sum(passed), len(passed)),
                f"pass_at_{k}": pass_at_k(passed, k),
                f"pass_hat_{k}": pass_hat_k(passed, k),
            }
        return {
            "name": self.name,
            "operational_pass_rate": self.operational_pass_rate,
            "operational_pass_rate_ci95": _interval_dict(sum(self.admitted), len(self.admitted)),
            "admitted": len(self.admitted),
            "pass_rate": self.pass_rate,
            "pass_rate_ci95": _interval_dict(sum(self.decided), len(self.decided)),
            "decided": len(self.decided),
            "errors": self.errors,
            "cost_usd": self.cost_usd,
            "mean_input_tokens": self._mean("input_tokens"),
            "mean_output_tokens": self._mean("output_tokens"),
            "mean_duration_ms": self._mean("duration_ms"),
            "mean_turns": self._mean("num_turns"),
            "runs_with_permission_denials": sum(bool(r.run.permission_denials) for r in self.results),
            "cases": cases,
            "runs": [
                {
                    "case": r.case,
                    "passed": r.passed,
                    "is_error": r.is_error,
                    "run_is_error": r.run.is_error,
                    "error": r.run.error,
                    "skill_fired": r.run.skill_fired,
                    "skills_invoked": r.run.skills_invoked,
                    "tools_used": r.run.tools_used,
                    "tool_calls": r.run.tool_calls,
                    "captured_files": r.run.captured_files,
                    "file_command_results": r.run.file_command_results,
                    "model": r.run.model,
                    "cost_usd": r.run.cost_usd,
                    "num_turns": r.run.num_turns,
                    "input_tokens": r.run.input_tokens,
                    "output_tokens": r.run.output_tokens,
                    "duration_ms": r.run.duration_ms,
                    "permission_denials": r.run.permission_denials,
                    "checks": [{"type": c.check.type, "passed": c.passed, "detail": c.detail} for c in r.checks],
                    "final_text": r.run.final_text,
                }
                for r in self.results
            ],
        }


@dataclass
class PairwiseResult:
    case: str
    criterion: str
    wins: int = 0  # the judge preferred the answer with the skill in both orders
    losses: int = 0  # it preferred the answer without the skill in both orders
    ties: int = 0  # a tie, or a verdict that flipped with the order (position bias)
    errors: int = 0
    cost_usd: float = 0.0
    reasons: list[str] = field(default_factory=list)

    @property
    def decided(self) -> int:
        return self.wins + self.losses + self.ties

    @property
    def win_rate(self) -> float | None:
        """Ties count as half a win, the usual convention for pairwise preference."""
        return (self.wins + 0.5 * self.ties) / self.decided if self.decided else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case": self.case,
            "criterion": self.criterion,
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "errors": self.errors,
            "win_rate": self.win_rate,
            "cost_usd": self.cost_usd,
            "reasons": self.reasons,
        }


@dataclass
class CompareReport:
    skill: str
    with_skill: ArmResults
    without_skill: ArmResults | None
    seed: int
    n: int
    pairwise: list[PairwiseResult] = field(default_factory=list)
    case_fingerprints: dict[str, dict[str, str | None]] = field(default_factory=dict)
    # Set when this comparison is one of several read together: its p-value after Holm's adjustment.
    p_value_holm: float | None = None
    # How many comparisons were read together, this one included.
    family: int = 1
    cut: Cut | None = None  # set when a cost cap stopped the run
    # The last bootstrap and the runs it was drawn from: a report is asked for its interval many times.
    _drawn: tuple[Any, tuple[float, list[float]]] | None = field(default=None, repr=False, compare=False)

    def paired(self) -> Paired:
        """Paired by case, over every admitted run: an error or timeout is a failure of its arm."""
        if self.without_skill is None:
            return []
        with_runs, without_runs = self.with_skill.admitted_by_case(), self.without_skill.admitted_by_case()
        return [(with_runs[name], without_runs[name]) for name in with_runs if without_runs.get(name)]

    def _bootstrap(self) -> tuple[float, list[float]] | None:
        """The difference and its replicates, drawn again only when the runs or the seed changed."""
        cases = self.paired()
        if not cases:
            return None
        key = (self.seed, [(list(with_runs), list(without_runs)) for with_runs, without_runs in cases])
        if self._drawn is None or self._drawn[0] != key:
            self._drawn = (key, paired_bootstrap(cases, seed=self.seed))
        return self._drawn[1]

    def interval(self) -> tuple[float, float, float] | None:
        drawn = self._bootstrap()
        if drawn is None:
            return None
        low, high = percentile_interval(drawn[1], CONFIDENCE)
        return drawn[0], low, high

    def _judged(self) -> tuple[str, float] | None:
        """(verdict, p-value) of this comparison read alone; None when there is nothing to compare."""
        drawn = self._bootstrap()
        return None if drawn is None else paired_judgement(self.paired(), drawn[0], drawn[1])

    @property
    def exact_test(self) -> bool:
        """True when a case has too few runs for the interval, and the verdict is from the sign-flip test."""
        return needs_exact_test(self.paired())

    def p_value(self) -> float | None:
        judged = self._judged()
        return None if judged is None else judged[1]

    @property
    def verdict(self) -> str:
        """What the comparison says alone, unless it is one of several and does not survive the adjustment."""
        judged = self._judged()
        if judged is None:
            return verdict(None)
        return "no clear difference" if self.adjusted_away else judged[0]

    @property
    def adjusted_away(self) -> bool:
        """The comparison alone gives a verdict, and the adjustment for the other comparisons takes it back."""
        judged = self._judged()
        alone = verdict(None) if judged is None else judged[0]
        return alone in ("helps", "hurts") and self.p_value_holm is not None and self.p_value_holm > ALPHA

    def cases_needed(self) -> int | None:
        """About how many cases would turn the difference into a verdict; None with a verdict or no difference.

        None too when the adjustment took the verdict back: the estimate is for one comparison, and how many
        cases the adjusted one needs depends on what the other artifacts show.
        """
        cases = self.paired()
        if not cases or self.verdict != "no clear difference" or self.adjusted_away:
            return None
        needed = cases_needed(cases)
        if needed is None:
            return None
        # The sign-flip test cannot go under 5% with fewer cases than this, whatever they show.
        exact_floor = (
            min_exact_cases(self.family)
            if self.exact_test
            else 0  # pragma: no mutate (one more case than it has is already above any floor under 2)
        )
        return max(needed, len(cases) + 1, exact_floor)

    @property
    def records(self) -> list[RunRecord]:
        arms = [self.with_skill] + ([self.without_skill] if self.without_skill else [])
        return [r.run for arm in arms for r in arm.results]

    @property
    def cost_usd(self) -> float:
        return (
            self.with_skill.cost_usd
            + (self.without_skill.cost_usd if self.without_skill else 0.0)
            + sum(p.cost_usd for p in self.pairwise)
            + _discarded(self.cut)
        )

    def to_dict(self) -> dict[str, Any]:
        interval = self.interval()
        return {
            "skill": self.skill,
            "seed": self.seed,
            "n": self.n,
            "with_skill": self.with_skill.to_dict(self.n),
            "without_skill": None if self.without_skill is None else self.without_skill.to_dict(self.n),
            "difference": None
            if interval is None
            else {
                "value": interval[0],
                "ci95_low": interval[1],
                "ci95_high": interval[2],
                "method": "percentile bootstrap over cases, paired, repetitions resampled inside each case",
                "test": "exact paired sign-flip over cases" if self.exact_test else "bootstrap interval",
                "counts_errors_as_failures": True,
                "paired_cases": len(self.paired()),
                "p_value": self.p_value(),
                "p_value_holm": self.p_value_holm,
                "cases_needed": self.cases_needed(),
            },
            "verdict": self.verdict,
            "pairwise": [p.to_dict() for p in self.pairwise],
            "cost_usd": self.cost_usd,
            **_stop_dicts(self.cut),
            "cases": self.case_fingerprints,
        }


def case_prompt_hash(case: OutcomeCase) -> str:
    return hashlib.sha256(case.prompt.encode()).hexdigest()


def case_files_hash(case: OutcomeCase) -> str | None:
    return dir_hash(case.files) if case.files else None


def case_fingerprint(case: OutcomeCase) -> dict[str, str | None]:
    """What the agent saw for a case. A stored answer can be graded again only while this holds."""
    return {"prompt_sha256": case_prompt_hash(case), "files_sha256": case_files_hash(case)}


def _ask(judge: PairJudge, criterion: str, a: str, b: str, reference: str | None) -> tuple[str, str, float]:
    return judge(criterion, a, b, reference) if reference else judge(criterion, a, b)


def _pairwise(
    case: OutcomeCase, with_runs: list[CaseResult], without_runs: list[CaseResult], judge: PairJudge, workers: int
) -> PairwiseResult:
    assert case.preference
    criterion = case.preference
    result = PairwiseResult(case=case.name, criterion=criterion)
    pairs = [
        (a.run.final_text, b.run.final_text)
        for a, b in zip(
            with_runs,
            without_runs,
            strict=True,  # pragma: no mutate (a run and a regrade both give the arms the same runs per case)
        )
        if not a.run.is_error and not b.run.is_error
    ]
    # Each pair is judged twice with the positions swapped; a verdict counts only if it survives the swap.
    jobs: list[Callable[[], tuple[str, str, float]]] = []
    for with_text, without_text in pairs:
        jobs.append(partial(_ask, judge, criterion, with_text, without_text, case.reference))
        jobs.append(partial(_ask, judge, criterion, without_text, with_text, case.reference))

    def safe(job: Callable[[], tuple[str, str, float]]) -> tuple[str, str, float] | None:
        try:
            return job()
        except JudgeError:
            return None

    verdicts = run_jobs([partial(safe, job) for job in jobs], workers)
    for first, second in zip(
        verdicts[0::2],
        verdicts[1::2],
        strict=True,  # pragma: no mutate (the jobs were added two at a time)
    ):
        if first is None or second is None:
            result.errors += 1
            result.cost_usd += sum(v[2] for v in (first, second) if v is not None)
            continue
        result.cost_usd += first[2] + second[2]
        result.reasons.append(first[1])
        # In the first call A is the answer with the skill; in the second, B is.
        if first[0] == "A" and second[0] == "B":
            result.wins += 1
        elif first[0] == "B" and second[0] == "A":
            result.losses += 1
        else:
            result.ties += 1
    return result


def run_case(runner: Runner, case: OutcomeCase, skill: Skill | None, skill_dir: Path | None = None) -> RunRecord:
    """One agent run of a case. The runner is asked to read files back or run graders only when a check needs it.

    `skill_dir` is what a grader sees as {skill_dir}: the skill under test, whichever arm this run is.
    """
    capture = capture_paths(case)
    graders = file_commands(case, skill_dir)
    if graders:
        return runner(case.prompt, skill, case.files, capture, graders=graders)
    if capture:
        return runner(case.prompt, skill, case.files, capture)
    return runner(case.prompt, skill, case.files)


def run_compare(
    skill: Skill,
    cases: list[OutcomeCase],
    runner: Runner,
    judge: Judge | None,
    n: int,
    baseline: bool = True,
    seed: int = 0,  # pragma: no mutate (at 10,000 iterations the interval barely moves with the seed)
    workers: int = 1,
    pair_judge: PairJudge | None = None,
    baseline_skill: Skill | None = None,
    max_cost_usd: float | None = None,
    progress: Progress | None = None,
) -> CompareReport:
    """Run every case with the skill and, as the baseline, without it or with `baseline_skill`."""
    if baseline_skill is not None and baseline_skill.name != skill.name:
        raise ValueError(f"baseline skill is named {baseline_skill.name!r}, expected {skill.name!r}")
    arms = [("with_skill", skill)] + ([("without_skill", baseline_skill)] if baseline else [])
    # Case by case, so that a run stopped by the cost cap leaves whole cases and not one arm without the other.
    units = [
        (
            case.name,
            [
                lambda case=case, arm_skill=arm_skill: evaluate_case(
                    case, run_case(runner, case, arm_skill, skill.path), judge
                )
                for _, arm_skill in arms
                for _ in range(n)
            ],
        )
        for case in cases
    ]
    codec = _case_codec(cases, tuple(name for name, _ in arms), n)
    ran, cut = run_units(units, workers, max_cost_usd, lambda result: result.cost_usd, progress, codec)
    finished = [
        (case, outcomes)
        for case, outcomes in zip(
            cases,
            ran,
            strict=True,  # pragma: no mutate (`run_units` gives one entry per unit)
        )
        if outcomes is not None
    ]
    results = {
        name: ArmResults(name, [r for _, outcomes in finished for r in outcomes[i * n : (i + 1) * n]])
        for i, (name, _) in enumerate(arms)
    }
    report = CompareReport(skill.name, results["with_skill"], results.get("without_skill"), seed, n, cut=cut)
    report.case_fingerprints = {case.name: case_fingerprint(case) for case, _ in finished}
    not_judged = _add_pairwise(report, [case for case, _ in finished], pair_judge, workers, progress)
    report.cut = _signal_cut(cut, progress, max_cost_usd, not_judged)
    return report


def _add_pairwise(
    report: CompareReport,
    cases: list[OutcomeCase],
    pair_judge: PairJudge | None,
    workers: int,
    progress: Progress | None = None,
) -> list[str]:
    """Judge each case with a preference, one case at a time, and return the cases a stop left unjudged.

    With `progress`, a case's judgment goes to the runs file once all its pairs are judged, and a case found
    there is not judged again.
    """
    not_judged: list[str] = []
    if pair_judge is None or report.without_skill is None:
        return not_judged
    for case in cases:
        if not case.preference:
            continue
        stored = None if progress is None else progress.recorded_judgement(case.name)
        if stored is not None:
            report.pairwise.append(PairwiseResult(**stored))
            continue
        if progress is not None and progress.stopped:
            not_judged.append(case.name)
            continue
        with_runs = [r for r in report.with_skill.results if r.case == case.name]
        without_runs = [r for r in report.without_skill.results if r.case == case.name]
        judged = _pairwise(case, with_runs, without_runs, pair_judge, workers)
        if progress is not None:
            if progress.stopped:
                not_judged.append(case.name)  # its judges were ended halfway, so their verdicts say nothing
                continue
            progress.record_judgement(case.name, asdict(judged))
        report.pairwise.append(judged)
    return not_judged


# --- route ------------------------------------------------------------------------------------


@dataclass
class RouteResult:
    case: RouteCase
    hits: int = 0  # runs where the subagent was called, or the file was loaded
    runs: int = 0
    errors: int = 0
    cost_usd: float = 0.0
    seen: Counter[str] = field(default_factory=Counter)
    error_reasons: Counter[str] = field(default_factory=Counter)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.case.prompt,
            "kind": self.case.kind,
            "target": self.case.target,
            "expected": self.case.expected,
            "hits": self.hits,
            "runs": self.runs,
            "rate": rate(self.hits, self.runs),
            "rate_ci95": _interval_dict(self.hits, self.runs),
            "seen": dict(self.seen),
            "errors": self.errors,
            "error_reasons": dict(self.error_reasons),
            "cost_usd": self.cost_usd,
        }


def _precision_recall(results: Sequence[RouteResult]) -> tuple[float | None, float | None]:
    right = sum(r.hits for r in results if r.case.expected)
    wrong = sum(r.hits for r in results if not r.case.expected)
    missed = sum(r.runs - r.hits for r in results if r.case.expected)
    return rate(right, right + wrong), rate(right, right + missed)


@dataclass
class RouteReport:
    config: str
    results: list[RouteResult]
    n: int
    records: list[RunRecord] = field(default_factory=list, repr=False)
    cut: Cut | None = None  # set when a cost cap stopped the run

    def targets(self) -> list[tuple[str, str, float | None, float | None]]:
        """(kind, target, precision, recall) for each subagent or file, in the order they first appear."""
        keys = dict.fromkeys((r.case.kind, r.case.target) for r in self.results)
        return [
            (
                kind,
                target,
                *_precision_recall([r for r in self.results if (r.case.kind, r.case.target) == (kind, target)]),
            )
            for kind, target in keys
        ]

    @property
    def precision(self) -> float | None:
        return _precision_recall(self.results)[0]

    @property
    def recall(self) -> float | None:
        return _precision_recall(self.results)[1]

    @property
    def errors(self) -> int:
        return sum(r.errors for r in self.results)

    @property
    def cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.results) + _discarded(self.cut)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config,
            "n": self.n,
            "precision": self.precision,
            "recall": self.recall,
            "errors": self.errors,
            "cost_usd": self.cost_usd,
            "stopped_at_cost_cap": _cut_dict(self.cut),
            "targets": [
                {"kind": kind, "target": target, "precision": precision, "recall": recall}
                for kind, target, precision, recall in self.targets()
            ],
            "prompts": [r.to_dict() for r in self.results],
        }


def run_route(
    config: AgentConfig,
    cases: list[RouteCase],
    runner: ConfigRunner,
    n: int,
    workers: int = 1,  # pragma: no mutate (parallelism does not change the results)
    files: Path | None = None,
    max_cost_usd: float | None = None,
) -> RouteReport:
    """Run every prompt with the whole configuration and count the subagent calls and the file loads.

    `files` is a project the prompts work on, copied into every run: a rule with `paths` loads only when
    the agent reads a file that matches.
    """
    units = [
        (case.prompt, [lambda case=case: runner.run_config(case.prompt, config, None, files) for _ in range(n)])
        for case in cases
    ]
    ran, cut = run_units(units, workers, max_cost_usd, lambda record: record.cost_usd)
    results = []
    for case, records_of_case in zip(
        cases,
        ran,
        strict=True,  # pragma: no mutate (`run_units` gives one entry per unit)
    ):
        if records_of_case is None:
            continue
        result = RouteResult(case)
        for record in records_of_case:
            result.cost_usd += record.cost_usd
            if record.is_error:
                result.errors += 1  # an errored run says nothing about routing
                result.error_reasons[record.error or "error"] += 1
                continue
            result.runs += 1
            observed = (
                record.agents_invoked()
                if case.kind == "agent"
                else [load["path"] for load in record.instructions_loaded]
            )
            result.seen.update(set(observed))
            result.hits += int(case.target in observed)
        results.append(result)
    records = [record for records_of_case in ran if records_of_case is not None for record in records_of_case]
    return RouteReport(str(config.root), results, n, records, cut=cut)


# --- obey -------------------------------------------------------------------------------------

# From the worst to the best: one artifact that hurts decides the verdict of the whole configuration.
_VERDICTS_WORST_FIRST = ("hurts", "no clear difference", "helps")


@dataclass
class ObeyReport:
    """One comparison per artifact: the whole configuration against the configuration without it."""

    config: str
    artifacts: list[CompareReport]
    seed: int
    n: int
    cut: Cut | None = None  # set when a cost cap stopped the run

    @property
    def verdict(self) -> str:
        verdicts = {artifact.verdict for artifact in self.artifacts}
        return next(v for v in _VERDICTS_WORST_FIRST if v in verdicts)

    @property
    def records(self) -> list[RunRecord]:
        return [record for artifact in self.artifacts for record in artifact.records]

    @property
    def cost_usd(self) -> float:
        return sum(artifact.cost_usd for artifact in self.artifacts) + _discarded(self.cut)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config,
            "seed": self.seed,
            "n": self.n,
            "verdict": self.verdict,
            "cost_usd": self.cost_usd,
            **_stop_dicts(self.cut),
            "artifacts": [_artifact_dict(artifact) for artifact in self.artifacts],
        }


def _artifact_dict(report: CompareReport) -> dict[str, Any]:
    compared = report.to_dict()
    followed = report.with_skill.admitted
    return {
        "artifact": report.skill,
        "cases": list(report.case_fingerprints),
        # Obedience is the pass rate with the artifact installed; an errored run counts as not obeyed.
        "obeyed": sum(followed),
        "runs": len(followed),
        "obedience": rate(sum(followed), len(followed)),
        "obedience_ci95": _interval_dict(sum(followed), len(followed)),
        "with_artifact": compared["with_skill"],
        "without_artifact": compared["without_skill"],
        "difference": compared["difference"],
        "verdict": compared["verdict"],
        "pairwise": compared["pairwise"],
        "fingerprints": compared["cases"],
        "cost_usd": compared["cost_usd"],
    }


def run_obey(
    config: AgentConfig,
    cases: list[OutcomeCase],
    runner: ConfigRunner,
    judge: Judge | None,
    n: int,
    seed: int = 0,  # pragma: no mutate (at 10,000 iterations the interval barely moves with the seed)
    workers: int = 1,  # pragma: no mutate (parallelism does not change the results)
    pair_judge: PairJudge | None = None,
    max_cost_usd: float | None = None,
    suite_dir: Path | None = None,
    progress: Progress | None = None,
) -> ObeyReport:
    """Run every case with the whole configuration and with the configuration minus the case's artifact.

    The first arm says how often the artifact is followed. The difference between the arms says whether
    the behaviour depends on the artifact, or the agent does it anyway. A file_command grader sees `suite_dir`,
    the suite the cases came from, as {skill_dir}.
    """
    for case in cases:
        if case.artifact is None:
            raise ValueError(f"case {case.name}: no artifact")
        if not config.has(case.artifact):
            raise ValueError(f"case {case.name}: artifact {case.artifact} is not in the configuration")
        if suite_dir is None and any(c.type == "file_command" and uses_skill_dir(c.value) for c in case.checks):
            raise ValueError(
                f"case {case.name}: a file_command check uses {{skill_dir}}, and no suite directory was given"
            )
    # Case by case, so that a run stopped by the cost cap leaves whole cases and not one arm without the other.
    units = [
        (
            case.name,
            [
                lambda case=case, ablated=ablated: evaluate_case(
                    case, _run_config_case(runner, config, case, ablated, suite_dir), judge
                )
                for ablated in (False, True)
                for _ in range(n)
            ],
        )
        for case in cases
    ]
    codec = _case_codec(cases, ("with_artifact", "without_artifact"), n)
    ran, cut = run_units(units, workers, max_cost_usd, lambda result: result.cost_usd, progress, codec)
    finished = {
        case.name: outcomes
        for case, outcomes in zip(
            cases,
            ran,
            strict=True,  # pragma: no mutate (`run_units` gives one entry per unit)
        )
        if outcomes is not None
    }
    report = ObeyReport(str(config.root), [], seed, n, cut=cut)
    not_judged: list[str] = []
    for artifact in dict.fromkeys(case.artifact for case in cases if case.artifact is not None):
        tested = [case for case in cases if case.artifact == artifact and case.name in finished]
        if not tested:
            continue  # the cap left this artifact without one whole case; `cut.not_run` names its cases
        compared = CompareReport(
            artifact,
            ArmResults("with_artifact", [r for case in tested for r in finished[case.name][:n]]),
            ArmResults("without_artifact", [r for case in tested for r in finished[case.name][n:]]),
            seed,
            n,
        )
        compared.case_fingerprints = {case.name: case_fingerprint(case) for case in tested}
        not_judged += _add_pairwise(compared, tested, pair_judge, workers, progress)
        report.artifacts.append(compared)
    report.cut = _signal_cut(cut, progress, max_cost_usd, not_judged)
    _judge_together(report)
    return report


def _run_config_case(
    runner: ConfigRunner, config: AgentConfig, case: OutcomeCase, ablated: bool, suite_dir: Path | None
) -> RunRecord:
    without = case.artifact if ablated else None
    graders = file_commands(case, suite_dir)
    if graders:
        return runner.run_config(case.prompt, config, without, case.files, capture_paths(case), graders=graders)
    return runner.run_config(case.prompt, config, without, case.files, capture_paths(case))


def _judge_together(report: ObeyReport) -> None:
    """Several artifacts are judged in one run, so each verdict has to survive the others being there."""
    if len(report.artifacts) > 1:
        p_values = [
            compared.p_value() or 1.0  # pragma: no mutate (Holm stops at 1, so a larger stand-in adjusts the same)
            for compared in report.artifacts
        ]
        adjusted = holm(p_values)
        for compared, p_value in zip(
            report.artifacts,
            adjusted,
            strict=True,  # pragma: no mutate (Holm returns one value per value given)
        ):
            compared.p_value_holm = p_value
            compared.family = len(report.artifacts)


# --- regrade ----------------------------------------------------------------------------------


class RegradeError(Exception):
    """A stored report whose answers cannot be graded again with the current cases."""


def _stored_run(run: dict[str, Any]) -> RunRecord:
    # Reports before 0.5.0 lack run_is_error; a run that errored was stored with no checks at all.
    run_is_error = run.get("run_is_error", bool(run.get("is_error")) and not run.get("checks"))
    return RunRecord(
        final_text=run.get("final_text") or "",
        is_error=run_is_error,
        error=run.get("error") or "",
        skill_fired=bool(run.get("skill_fired")),
        skills_invoked=list(run.get("skills_invoked") or []),
        tools_used=list(run.get("tools_used") or []),
        tool_calls=list(run.get("tool_calls") or []),
        captured_files=dict(run.get("captured_files") or {}),
        file_command_results=list(run.get("file_command_results") or []),
        model=run.get("model") or "",
        num_turns=run.get("num_turns") or 0,
        input_tokens=run.get("input_tokens") or 0,
        output_tokens=run.get("output_tokens") or 0,
        duration_ms=run.get("duration_ms") or 0,
        permission_denials=list(run.get("permission_denials") or []),
        cost_usd=0.0,  # pragma: no mutate (the default; the agent was paid for by the source report)
    )


def check_regradable(
    source: dict[str, Any], cases: list[OutcomeCase], trust_same_evals: bool = False, command: str = "compare"
) -> None:
    """Raise unless every case in the report exists now and its agent saw the same prompt and files.

    `trust_same_evals` admits a report written before case fingerprints existed; the caller sets it only
    after checking that the evals directory is byte-identical to the one that produced the report.
    """
    current = {case.name: case for case in cases}
    arms = [source.get("with_skill"), source.get("without_skill")]
    names = list(dict.fromkeys(run["case"] for arm in arms if arm for run in arm.get("runs", [])))
    missing = [name for name in names if name not in current]
    if missing:
        raise RegradeError(f"cases in the report but not in the suite: {', '.join(missing)}")
    with_arm, without_arm = arms
    if with_arm and without_arm:
        # The pairwise judge compares run i of one arm with run i of the other, so the counts must match.
        counts = [Counter(run["case"] for run in arm.get("runs", [])) for arm in (with_arm, without_arm)]
        uneven = [
            f"{name} ({counts[0][name]} against {counts[1][name]})"
            for name in names
            if counts[0][name] != counts[1][name]
        ]
        if uneven:
            raise RegradeError(
                f"the arms have a different number of runs for: {', '.join(uneven)}; the report is incomplete"
            )
    # Reports before 0.9.0 kept tool names only; a check on commands or files would grade an empty record.
    unrecorded = [
        name
        for name in names
        if any(check.is_on_run for check in current[name].checks)
        and any("tool_calls" not in run for arm in arms if arm for run in arm["runs"] if run["case"] == name)
    ]
    if unrecorded:
        raise RegradeError(
            f"{', '.join(unrecorded)}: the report stored no tool calls or files (written before version 0.9.0), "
            f"so checks on commands, tools and files cannot grade it; run {command} again"
        )
    _check_graders_stored(arms, names, current, command)
    stored = source.get("cases")
    if stored is None:
        if not trust_same_evals:
            raise RegradeError(
                "the report has no case fingerprints (written before version 0.5.0) and the evals changed "
                "since, so the stored answers may answer different prompts"
            )
        return
    changed = []
    for name in names:
        now = case_fingerprint(current[name])
        was = stored.get(name) or {}
        for key, label in (("prompt_sha256", "prompt"), ("files_sha256", "files")):
            if was.get(key) != now[key]:
                changed.append(f"{name} ({label})")
    if changed:
        raise RegradeError(
            f"the agent saw a different prompt or files for: {', '.join(changed)}; run {command} again for these cases"
        )


def _check_graders_stored(arms: list[Any], names: list[str], current: dict[str, OutcomeCase], command: str) -> None:
    """A grader ran on the agent's files while they existed. A stored run without its result cannot be graded."""
    for name in names:
        graders = [c for c in current[name].checks if c.type == "file_command"]
        runs = [run for arm in arms if arm for run in arm["runs"] if run["case"] == name]
        for check in graders:
            for run in runs:
                if _stored_run(run).is_error:
                    continue  # an errored run is a failure whatever its checks say
                ran = {(r.get("path"), r.get("run")) for r in run.get("file_command_results") or []}
                if (check.path, check.value) not in ran:
                    raise RegradeError(
                        f"{name}: the report stored no result for the file_command {check.value!r} on {check.path}; "
                        f"a grader runs only while the run's working directory exists, so run {command} again"
                    )


def run_regrade(
    source: dict[str, Any],
    cases: list[OutcomeCase],
    judge: Judge | None,
    pair_judge: PairJudge | None = None,
    workers: int = 1,  # pragma: no mutate (parallelism does not change the results)
    trust_same_evals: bool = False,
) -> CompareReport:
    """Grade the answers stored in a compare report with the current checks and judges. No agent runs."""
    check_regradable(source, cases, trust_same_evals)
    if source.get("with_skill") is None:
        raise RegradeError("the report has no with_skill arm")
    return _regraded(
        str(source.get("skill")), source, ("with_skill", "without_skill"), cases, judge, pair_judge, workers
    )


def _regraded(
    name: str,
    source: dict[str, Any],
    arms: tuple[str, str],
    cases: list[OutcomeCase],
    judge: Judge | None,
    pair_judge: PairJudge | None,
    workers: int,
) -> CompareReport:
    """The comparison stored under the two `arms` of `source`, with every run graded by the current `cases`."""
    current = {case.name: case for case in cases}

    def arm(key: str) -> ArmResults | None:
        data = source.get(key)
        if data is None:
            return None
        jobs = [
            lambda run=run: evaluate_case(current[run["case"]], _stored_run(run), judge) for run in data.get("runs", [])
        ]
        return ArmResults(data.get("name", key), run_jobs(jobs, workers))

    with_arm = arm(arms[0])
    assert with_arm is not None, "the caller checked that the report has the first arm"
    report = CompareReport(name, with_arm, arm(arms[1]), int(source.get("seed") or 0), int(source.get("n") or 0))
    used = [current[name] for name in dict.fromkeys(r.case for r in with_arm.results)]
    report.case_fingerprints = {case.name: case_fingerprint(case) for case in used}
    _add_pairwise(report, used, pair_judge, workers)
    return report


def run_regrade_obey(
    source: dict[str, Any],
    cases: list[OutcomeCase],
    judge: Judge | None,
    pair_judge: PairJudge | None = None,
    workers: int = 1,  # pragma: no mutate (parallelism does not change the results)
) -> ObeyReport:
    """Grade the answers stored in an obey report with the current checks and judges of its suite. No agent runs."""
    artifacts = source.get("artifacts") or []
    if not artifacts:
        raise RegradeError("the report has no artifacts")
    current = {case.name: case for case in cases}
    report = ObeyReport(str(source.get("config")), [], int(source.get("seed") or 0), int(source.get("n") or 0))
    for stored in artifacts:
        name = stored["artifact"]
        if not stored.get("with_artifact") or not stored.get("without_artifact"):
            raise RegradeError(f"{name}: the report lacks one of its two arms")
        if not stored["with_artifact"].get("runs") or not stored["without_artifact"].get("runs"):
            raise RegradeError(f"{name}: the report has an arm with no runs")
        moved = [
            f"{case} (now about {current[case].artifact})"
            for case in stored.get("fingerprints") or {}
            if case in current and current[case].artifact != name
        ]
        if moved:
            raise RegradeError(f"{name}: cases that are about another artifact in the suite: {', '.join(moved)}")
        compared = {
            "with_skill": stored["with_artifact"],
            "without_skill": stored["without_artifact"],
            "cases": stored.get("fingerprints") or {},
            "seed": source.get("seed"),
            "n": source.get("n"),
        }
        check_regradable(compared, cases, command="obey")
        report.artifacts.append(
            _regraded(name, compared, ("with_skill", "without_skill"), cases, judge, pair_judge, workers)
        )
    _judge_together(report)
    return report


# --- judge calibration ------------------------------------------------------------------------


@dataclass(frozen=True)
class LabeledAnswer:
    rubric: str
    answer: str
    human: bool
    note: str = ""
    reference: str | None = None


@dataclass
class CalibrationReport:
    items: list[tuple[LabeledAnswer, bool | None, str]]  # (item, judge verdict or None on error, reason)
    cost_usd: float = 0.0

    def _decided(self) -> tuple[list[bool], list[bool]]:
        pairs = [(item.human, j) for item, j, _ in self.items if j is not None]
        return [h for h, _ in pairs], [j for _, j in pairs]

    @property
    def agreement(self) -> float | None:
        human, judge = self._decided()
        return rate(sum(h == j for h, j in zip(human, judge, strict=True)), len(human))

    @property
    def kappa(self) -> float | None:
        human, judge = self._decided()
        return cohen_kappa(human, judge)

    @property
    def errors(self) -> int:
        return sum(j is None for _, j, _ in self.items)

    def confusion(self) -> dict[str, int]:
        human, judge = self._decided()
        pairs = list(
            zip(
                human,
                judge,
                strict=True,  # pragma: no mutate (`_decided` splits one list of pairs)
            )
        )
        return {
            "both_pass": sum(h and j for h, j in pairs),
            "both_fail": sum(not h and not j for h, j in pairs),
            "judge_pass_human_fail": sum(j and not h for h, j in pairs),
            "judge_fail_human_pass": sum(h and not j for h, j in pairs),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": len(self.items),
            "errors": self.errors,
            "agreement": self.agreement,
            "kappa": self.kappa,
            "confusion": self.confusion(),
            "cost_usd": self.cost_usd,
            "disagreements": [
                {"rubric": item.rubric, "answer": item.answer[:500], "human": item.human, "judge": j, "reason": reason}
                for item, j, reason in self.items
                if j is not None and j != item.human
            ],
        }


def run_calibration(
    items: list[LabeledAnswer],
    judge: Judge,
    workers: int = 1,  # pragma: no mutate
) -> CalibrationReport:
    def grade(item: LabeledAnswer) -> tuple[bool | None, str, float]:
        try:
            if item.reference:
                return judge(item.rubric, item.answer, item.reference)
            return judge(item.rubric, item.answer)
        except JudgeError as exc:
            return None, f"judge error: {exc}", 0.0

    graded = run_jobs([partial(grade, item) for item in items], workers)
    judged = zip(
        items,
        graded,
        strict=True,  # pragma: no mutate (one grade per item)
    )
    report = CalibrationReport(items=[(item, g[0], g[1]) for item, g in judged])
    report.cost_usd = sum(g[2] for g in graded)
    return report
