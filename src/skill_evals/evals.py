"""The two eval loops: does the skill trigger, and does it change the outcome."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .checks import CaseResult, Judge, evaluate_case
from .runner import Runner
from .spec import OutcomeCase, Skill, TriggerCase
from .stats import bootstrap_diff_ci, rate


@dataclass
class TriggerResult:
    prompt: str
    should_trigger: bool
    fired: int = 0
    runs: int = 0
    errors: int = 0
    cost_usd: float = 0.0


@dataclass
class TriggerReport:
    skill: str
    results: list[TriggerResult]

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
    def errors(self) -> int:
        return sum(r.errors for r in self.results)

    @property
    def cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill": self.skill,
            "precision": self.precision,
            "recall": self.recall,
            "errors": self.errors,
            "cost_usd": self.cost_usd,
            "prompts": [r.__dict__ for r in self.results],
        }


def run_triggers(skill: Skill, cases: list[TriggerCase], runner: Runner, n: int) -> TriggerReport:
    results = []
    for case in cases:
        result = TriggerResult(prompt=case.prompt, should_trigger=case.should_trigger)
        for _ in range(n):
            record = runner(case.prompt, skill)
            result.cost_usd += record.cost_usd
            if record.is_error:
                result.errors += 1  # an errored run says nothing about triggering
                continue
            result.runs += 1
            result.fired += int(record.fired(skill.name))
        results.append(result)
    return TriggerReport(skill=skill.name, results=results)


@dataclass
class ArmResults:
    name: str
    results: list[CaseResult] = field(default_factory=list)

    @property
    def decided(self) -> list[bool]:
        return [r.passed for r in self.results if not r.is_error]

    @property
    def errors(self) -> int:
        return sum(r.is_error for r in self.results)

    @property
    def pass_rate(self) -> float | None:
        return rate(sum(self.decided), len(self.decided))

    @property
    def cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.results)


@dataclass
class CompareReport:
    skill: str
    with_skill: ArmResults
    without_skill: ArmResults | None
    seed: int

    def interval(self) -> tuple[float, float, float] | None:
        if self.without_skill is None or not self.with_skill.decided or not self.without_skill.decided:
            return None
        return bootstrap_diff_ci(self.with_skill.decided, self.without_skill.decided, seed=self.seed)

    @property
    def cost_usd(self) -> float:
        return self.with_skill.cost_usd + (self.without_skill.cost_usd if self.without_skill else 0.0)

    def to_dict(self) -> dict[str, Any]:
        def arm(a: ArmResults | None) -> dict[str, Any] | None:
            if a is None:
                return None
            return {
                "pass_rate": a.pass_rate,
                "decided": len(a.decided),
                "errors": a.errors,
                "cost_usd": a.cost_usd,
                "runs": [
                    {
                        "case": r.case,
                        "passed": r.passed,
                        "is_error": r.is_error,
                        "error": r.run.error,
                        "skill_fired": r.run.skill_fired,
                        "checks": [{"type": c.check.type, "passed": c.passed, "detail": c.detail} for c in r.checks],
                        "final_text": r.run.final_text,
                    }
                    for r in a.results
                ],
            }

        interval = self.interval()
        return {
            "skill": self.skill,
            "seed": self.seed,
            "with_skill": arm(self.with_skill),
            "without_skill": arm(self.without_skill),
            "difference": None if interval is None else {"value": interval[0], "ci95_low": interval[1], "ci95_high": interval[2]},
            "cost_usd": self.cost_usd,
        }


def run_compare(
    skill: Skill,
    cases: list[OutcomeCase],
    runner: Runner,
    judge: Judge | None,
    n: int,
    baseline: bool = True,
    seed: int = 0,
) -> CompareReport:
    arms = [("with_skill", skill)] + ([("without_skill", None)] if baseline else [])
    results: dict[str, ArmResults] = {}
    for arm_name, arm_skill in arms:
        arm = ArmResults(arm_name)
        for case in cases:
            for _ in range(n):
                arm.results.append(evaluate_case(case, runner(case.prompt, arm_skill), judge))
        results[arm_name] = arm
    return CompareReport(skill.name, results["with_skill"], results.get("without_skill"), seed)
