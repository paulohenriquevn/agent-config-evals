"""The eval loops: does the skill trigger, does it change the outcome, and does the judge agree with people."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, TypeVar

from .checks import CaseResult, Judge, JudgeError, PairJudge, evaluate_case
from .runner import Runner
from .spec import OutcomeCase, Skill, TriggerCase
from .stats import paired_bootstrap_diff_ci, cohen_kappa, pass_at_k, pass_hat_k, rate, verdict, wilson_interval
from .stream import RunRecord

T = TypeVar("T")


def run_jobs(jobs: Sequence[Callable[[], T]], workers: int) -> list[T]:
    """Run jobs with up to `workers` at a time; results come back in job order."""
    if workers <= 1:
        return [job() for job in jobs]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda job: job(), jobs))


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
            "cost_usd": self.cost_usd,
        }


@dataclass
class TriggerReport:
    skill: str
    results: list[TriggerResult]
    records: list[RunRecord] = field(default_factory=list, repr=False)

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
        return sum(r.cost_usd for r in self.results)

    def to_dict(self) -> dict[str, Any]:
        won, total = self.routing
        return {
            "skill": self.skill,
            "precision": self.precision,
            "recall": self.recall,
            "routing": None if not total else {"owner_won": won, "runs": total, "rate": rate(won, total)},
            "errors": self.errors,
            "cost_usd": self.cost_usd,
            "prompts": [r.to_dict() for r in self.results],
        }


def run_triggers(skill: Skill, cases: list[TriggerCase], runner: Runner, n: int, workers: int = 1) -> TriggerReport:
    jobs = [lambda case=case: runner(case.prompt, skill) for case in cases for _ in range(n)]
    records = run_jobs(jobs, workers)
    results = []
    for i, case in enumerate(cases):
        result = TriggerResult(prompt=case.prompt, should_trigger=case.should_trigger, owner=case.owner)
        for record in records[i * n : (i + 1) * n]:
            result.cost_usd += record.cost_usd
            if record.is_error:
                result.errors += 1  # an errored run says nothing about triggering
                continue
            result.runs += 1
            result.skills_seen.update(set(record.skills_invoked))
            fired = record.fired(skill.name)
            result.fired += int(fired)
            if case.owner and record.fired(case.owner) and not fired:
                result.owner_fired += 1
        results.append(result)
    return TriggerReport(skill=skill.name, results=results, records=records)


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
                    "error": r.run.error,
                    "skill_fired": r.run.skill_fired,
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

    def interval(self) -> tuple[float, float, float] | None:
        """Paired by case, over every admitted run: an error or timeout is a failure of its arm."""
        if self.without_skill is None:
            return None
        with_runs, without_runs = self.with_skill.admitted_by_case(), self.without_skill.admitted_by_case()
        cases = [(with_runs[name], without_runs[name]) for name in with_runs if without_runs.get(name)]
        return paired_bootstrap_diff_ci(cases, seed=self.seed) if cases else None

    @property
    def verdict(self) -> str:
        return verdict(self.interval())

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
                "counts_errors_as_failures": True,
            },
            "verdict": self.verdict,
            "pairwise": [p.to_dict() for p in self.pairwise],
            "cost_usd": self.cost_usd,
        }


def _ask(judge: PairJudge, criterion: str, a: str, b: str, reference: str | None) -> tuple[str, str, float]:
    return judge(criterion, a, b, reference) if reference else judge(criterion, a, b)


def _pairwise(
    case: OutcomeCase, with_runs: list[CaseResult], without_runs: list[CaseResult], judge: PairJudge, workers: int
) -> PairwiseResult:
    assert case.preference
    result = PairwiseResult(case=case.name, criterion=case.preference)
    pairs = [
        (a.run.final_text, b.run.final_text)
        for a, b in zip(with_runs, without_runs)
        if not a.run.is_error and not b.run.is_error
    ]
    # Each pair is judged twice with the positions swapped; a verdict counts only if it survives the swap.
    jobs = []
    for with_text, without_text in pairs:
        jobs.append(lambda a=with_text, b=without_text: _ask(judge, case.preference, a, b, case.reference))
        jobs.append(lambda a=with_text, b=without_text: _ask(judge, case.preference, b, a, case.reference))

    def safe(job: Callable[[], tuple[str, str, float]]) -> tuple[str, str, float] | None:
        try:
            return job()
        except JudgeError:
            return None

    verdicts = run_jobs([lambda job=job: safe(job) for job in jobs], workers)
    for first, second in zip(verdicts[0::2], verdicts[1::2]):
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


def run_compare(
    skill: Skill,
    cases: list[OutcomeCase],
    runner: Runner,
    judge: Judge | None,
    n: int,
    baseline: bool = True,
    seed: int = 0,
    workers: int = 1,
    pair_judge: PairJudge | None = None,
    baseline_skill: Skill | None = None,
) -> CompareReport:
    """Run every case with the skill and, as the baseline, without it or with `baseline_skill`."""
    if baseline_skill is not None and baseline_skill.name != skill.name:
        raise ValueError(f"baseline skill is named {baseline_skill.name!r}, expected {skill.name!r}")
    arms = [("with_skill", skill)] + ([("without_skill", baseline_skill)] if baseline else [])
    jobs = [
        lambda case=case, arm_skill=arm_skill: evaluate_case(
            case, runner(case.prompt, arm_skill, case.files) if case.files else runner(case.prompt, arm_skill), judge
        )
        for _, arm_skill in arms
        for case in cases
        for _ in range(n)
    ]
    outcomes = run_jobs(jobs, workers)
    per_arm = len(cases) * n
    results = {name: ArmResults(name, outcomes[i * per_arm : (i + 1) * per_arm]) for i, (name, _) in enumerate(arms)}
    report = CompareReport(skill.name, results["with_skill"], results.get("without_skill"), seed, n)
    if pair_judge is not None and report.without_skill is not None:
        for i, case in enumerate(cases):
            if case.preference:
                with_runs = report.with_skill.results[i * n : (i + 1) * n]
                without_runs = report.without_skill.results[i * n : (i + 1) * n]
                report.pairwise.append(_pairwise(case, with_runs, without_runs, pair_judge, workers))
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
        return [h for h, _ in pairs], [j for _, j in pairs]  # type: ignore[misc]

    @property
    def agreement(self) -> float | None:
        human, judge = self._decided()
        return rate(sum(h == j for h, j in zip(human, judge)), len(human))

    @property
    def kappa(self) -> float | None:
        human, judge = self._decided()
        return cohen_kappa(human, judge)

    @property
    def errors(self) -> int:
        return sum(j is None for _, j, _ in self.items)

    def confusion(self) -> dict[str, int]:
        human, judge = self._decided()
        return {
            "both_pass": sum(h and j for h, j in zip(human, judge)),
            "both_fail": sum(not h and not j for h, j in zip(human, judge)),
            "judge_pass_human_fail": sum(j and not h for h, j in zip(human, judge)),
            "judge_fail_human_pass": sum(h and not j for h, j in zip(human, judge)),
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


def run_calibration(items: list[LabeledAnswer], judge: Judge, workers: int = 1) -> CalibrationReport:
    def grade(item: LabeledAnswer) -> tuple[bool | None, str, float]:
        try:
            if item.reference:
                return judge(item.rubric, item.answer, item.reference)
            return judge(item.rubric, item.answer)
        except JudgeError as exc:
            return None, f"judge error: {exc}", 0.0

    graded = run_jobs([lambda item=item: grade(item) for item in items], workers)
    report = CalibrationReport(items=[(item, g[0], g[1]) for item, g in zip(items, graded)])
    report.cost_usd = sum(g[2] for g in graded)
    return report
