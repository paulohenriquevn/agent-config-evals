"""What the agent and the judges receive, and every number a report writes, checked by value."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_config_evals.checks import JudgeError
from agent_config_evals.evals import (
    LabeledAnswer,
    RegradeError,
    check_regradable,
    run_calibration,
    run_compare,
    run_regrade,
    run_triggers,
)
from agent_config_evals.spec import Check, OutcomeCase, Skill, TriggerCase
from agent_config_evals.stream import RunRecord

from .conftest import FakeRunner

PREFERENCE = "Prefer the answer that names the code."


class RecordingPairJudge:
    """Prefers the answer containing GOOD, unless scripted otherwise; keeps every call."""

    def __init__(self, *script: str | Exception) -> None:
        self.script = list(script)
        self.calls: list[tuple[str, str, str, str | None]] = []

    def __call__(self, criterion: str, a: str, b: str, reference: str | None = None) -> tuple[str, str, float]:
        self.calls.append((criterion, a, b, reference))
        if self.script:
            step = self.script.pop(0)
            if isinstance(step, Exception):
                raise step
            return step, f"reason {len(self.calls)}", 0.25
        if ("GOOD" in a) == ("GOOD" in b):
            return "tie", "same", 0.25
        return ("A" if "GOOD" in a else "B"), "has GOOD", 0.25


def _case(**fields: object) -> OutcomeCase:
    return OutcomeCase("c", "What is the code?", [Check("contains", "GOOD")], **fields)  # type: ignore[arg-type]


def _texts(with_text: str, without_text: str) -> FakeRunner:
    return FakeRunner(lambda p, s: RunRecord(final_text=with_text if s else without_text))


# --- pairwise preference ----------------------------------------------------------------------


def test_pair_judge_gets_the_criterion_both_answers_in_both_orders_and_the_reference(skill: Skill) -> None:
    judge = RecordingPairJudge()
    run_compare(
        skill, [_case(preference=PREFERENCE, reference="GOOD-1")], _texts("GOOD", "bad"), None, 1, pair_judge=judge
    )
    assert judge.calls == [(PREFERENCE, "GOOD", "bad", "GOOD-1"), (PREFERENCE, "bad", "GOOD", "GOOD-1")]


def test_pair_judge_is_called_without_a_reference_when_the_case_has_none(skill: Skill) -> None:
    calls: list[tuple[str, str, str]] = []

    def three_arguments_only(criterion: str, a: str, b: str) -> tuple[str, str, float]:
        calls.append((criterion, a, b))
        return "tie", "", 0.0

    run_compare(skill, [_case(preference=PREFERENCE)], _texts("x", "y"), None, 1, pair_judge=three_arguments_only)
    assert calls == [(PREFERENCE, "x", "y"), (PREFERENCE, "y", "x")]


def test_pairwise_counts_wins_losses_and_ties_by_order(skill: Skill) -> None:
    # Pairs in order: skill wins in both orders, loses in both (twice), flips (tie), and a judged tie.
    judge = RecordingPairJudge("A", "B", "B", "A", "B", "A", "A", "A", "tie", "tie")
    report = run_compare(skill, [_case(preference=PREFERENCE)], _texts("x", "y"), None, 5, pair_judge=judge)
    pair = report.pairwise[0]
    assert (pair.case, pair.criterion) == ("c", PREFERENCE)
    assert (pair.wins, pair.losses, pair.ties, pair.errors) == (1, 2, 2, 0)
    assert pair.cost_usd == pytest.approx(10 * 0.25)
    assert pair.reasons == ["reason 1", "reason 3", "reason 5", "reason 7", "reason 9"]  # the first order's reason


def test_pairwise_error_in_one_order_counts_the_other_call_cost(skill: Skill) -> None:
    judge = RecordingPairJudge("A", JudgeError("unreadable"), JudgeError("unreadable"), JudgeError("x"))
    report = run_compare(skill, [_case(preference=PREFERENCE)], _texts("x", "y"), None, 2, pair_judge=judge)
    pair = report.pairwise[0]
    assert (pair.wins, pair.losses, pair.ties, pair.errors) == (0, 0, 0, 2)
    assert pair.cost_usd == pytest.approx(0.25)
    assert pair.reasons == []


def test_pairwise_leaves_out_pairs_where_either_run_errored(skill: Skill) -> None:
    answers = {"demo": RunRecord(final_text="GOOD"), None: RunRecord(is_error=True, error="timeout")}
    judge = RecordingPairJudge()
    report = run_compare(
        skill,
        [_case(preference=PREFERENCE)],
        FakeRunner(lambda p, s: answers[s.name if s else None]),
        None,
        2,
        pair_judge=judge,
    )
    assert judge.calls == []
    assert report.pairwise[0].decided == 0


# --- compare -------------------------------------------------------------------------------------


def test_compare_runs_the_case_prompt_in_each_arm(skill: Skill, tmp_path: Path) -> None:
    files = tmp_path / "files"
    files.mkdir()
    runner = _texts("GOOD", "bad")
    run_compare(skill, [_case(), OutcomeCase("d", "Second?", [Check("contains", "x")], files=files)], runner, None, 1)
    # Case by case: a run stopped by a cost cap then leaves whole cases.
    assert runner.calls == [
        ("What is the code?", "demo"),
        ("What is the code?", None),
        ("Second?", "demo"),
        ("Second?", None),
    ]
    assert runner.files == [None, None, files, files]


def test_compare_refuses_a_baseline_of_another_skill(skill: Skill) -> None:
    other = Skill("other", "Use when.", skill.path)
    with pytest.raises(ValueError, match=r"^baseline skill is named 'other', expected 'demo'$"):
        run_compare(skill, [_case()], _texts("x", "y"), None, 1, baseline_skill=other)


def test_compare_report_writes_the_interval_and_the_seed(skill: Skill) -> None:
    cases = [_case(), OutcomeCase("d", "Other?", [Check("contains", "GOOD")])]
    runner = FakeRunner(lambda p, s: RunRecord(final_text="GOOD" if s and p == "Other?" else "bad"))
    report = run_compare(skill, cases, runner, None, n=2, seed=5)
    data = report.to_dict()
    value, low, high = report.interval()
    assert report.seed == 5 and data["seed"] == 5
    assert data["difference"]["value"] == value
    assert (data["difference"]["ci95_low"], data["difference"]["ci95_high"]) == (low, high)
    assert low < high  # one case helps, one does not: the interval has width
    assert data["difference"]["counts_errors_as_failures"] is True
    assert report.interval() == run_compare(skill, cases, runner, None, n=2, seed=5).interval()


def test_compare_without_baseline_has_no_interval_or_second_arm(skill: Skill) -> None:
    data = run_compare(skill, [_case()], _texts("GOOD", "bad"), None, 1, baseline=False).to_dict()
    assert data["without_skill"] is None
    assert data["difference"] is None


def test_arm_counts_runs_with_permission_denials(skill: Skill) -> None:
    denied = RunRecord(final_text="GOOD", permission_denials=[{"tool_name": "Bash"}])
    answers = iter([denied, RunRecord(final_text="GOOD")])
    report = run_compare(skill, [_case()], FakeRunner(lambda p, s: next(answers)), None, 2, baseline=False)
    assert report.to_dict()["with_skill"]["runs_with_permission_denials"] == 1


# --- triggers ------------------------------------------------------------------------------------


def test_trigger_report_fields(skill: Skill) -> None:
    answers = iter(
        [
            RunRecord(skill_fired=True, skills_invoked=["demo"]),
            RunRecord(is_error=True, error="timeout"),
            RunRecord(is_error=True, error="timeout"),
            RunRecord(skills_invoked=[]),
        ]
    )
    report = run_triggers(skill, [TriggerCase("p", True)], FakeRunner(lambda p, s: next(answers)), n=4)
    data = report.to_dict()
    prompt = data["prompts"][0]
    assert data["skill"] == "demo"
    assert (prompt["fired"], prompt["runs"], prompt["errors"]) == (1, 2, 2)
    assert prompt["fire_rate"] == 0.5
    assert prompt["fire_rate_ci95"]["low"] < 0.5 < prompt["fire_rate_ci95"]["high"]
    assert prompt["owner_fired"] is None  # no owner named
    assert data["routing"] is None
    assert len(report.records) == 4


def test_trigger_report_with_an_owner_writes_routing(skill: Skill) -> None:
    runner = FakeRunner(lambda p, s: RunRecord(skills_invoked=["other"]))
    data = run_triggers(skill, [TriggerCase("p", False, owner="other")], runner, n=2).to_dict()
    assert data["prompts"][0]["owner_fired"] == 2
    assert data["routing"] == {"owner_won": 2, "runs": 2, "rate": 1.0}


# --- calibration ---------------------------------------------------------------------------------


def test_calibration_passes_rubric_answer_and_reference_to_the_judge() -> None:
    calls: list[tuple[str, ...]] = []

    def judge(rubric: str, answer: str, reference: str | None = None) -> tuple[bool, str, float]:
        calls.append((rubric, answer) if reference is None else (rubric, answer, reference))
        return True, "", 0.0

    run_calibration([LabeledAnswer("r1", "a1", True, reference="ref"), LabeledAnswer("r2", "a2", True)], judge)
    assert calls == [("r1", "a1", "ref"), ("r2", "a2")]


def test_calibration_confusion_counts_every_cell() -> None:
    # Every cell has a different count, so swapping any two of them fails the test.
    labels = [(True, True)] * 4 + [(False, False)] * 3 + [(False, True)] + [(True, False)] * 2
    items = [LabeledAnswer("r", f"answer {i}", human) for i, (human, _) in enumerate(labels)]
    verdicts = {f"answer {i}": judged for i, (_, judged) in enumerate(labels)}

    report = run_calibration(items, lambda rubric, answer: (verdicts[answer], f"why {answer}", 0.0))
    assert report.confusion() == {
        "both_pass": 4,
        "both_fail": 3,
        "judge_pass_human_fail": 1,
        "judge_fail_human_pass": 2,
    }
    first = report.to_dict()["disagreements"][0]
    assert first == {"rubric": "r", "answer": "answer 7", "human": False, "judge": True, "reason": "why answer 7"}


def test_calibration_judge_error_costs_nothing_and_long_answers_are_cut_at_500() -> None:
    def judge(rubric: str, answer: str) -> tuple[bool, str, float]:
        if answer == "boom":
            raise JudgeError("unreadable")
        return False, "", 0.5

    report = run_calibration([LabeledAnswer("r", "boom", True), LabeledAnswer("r", "x" * 600, True)], judge)
    assert report.cost_usd == 0.5
    assert report.to_dict()["disagreements"][0]["answer"] == "x" * 500


# --- regrade -------------------------------------------------------------------------------------


def _stored(**run: object) -> dict[str, object]:
    base: dict[str, object] = {"case": "c", "final_text": "GOOD", "checks": []}
    base.update(run)
    return base


def test_regrade_keeps_every_stored_field_of_a_run() -> None:
    stored = _stored(
        skill_fired=True,
        skills_invoked=["demo"],
        tools_used=["Read"],
        model="m",
        num_turns=3,
        input_tokens=10,
        output_tokens=20,
        duration_ms=30,
        permission_denials=[{"tool_name": "Bash"}],
        cost_usd=9.0,
    )
    source = {"skill": "demo", "seed": 4, "n": 1, "with_skill": {"name": "with_skill", "runs": [stored]}}
    report = run_regrade(source, [_case()], judge=None, trust_same_evals=True)
    run = report.with_skill.results[0].run
    assert (run.skill_fired, run.skills_invoked, run.tools_used, run.model) == (True, ["demo"], ["Read"], "m")
    assert (run.num_turns, run.input_tokens, run.output_tokens, run.duration_ms) == (3, 10, 20, 30)
    assert run.permission_denials == [{"tool_name": "Bash"}]
    assert run.cost_usd == 0.0  # the agent was paid for in the source report
    assert (report.seed, report.n, report.with_skill.name) == (4, 1, "with_skill")
    assert report.without_skill is None


def test_regrade_fills_missing_stored_fields_with_empty_values() -> None:
    source = {"skill": "demo", "with_skill": {"runs": [{"case": "c"}]}, "without_skill": {"runs": [{"case": "c"}]}}
    report = run_regrade(source, [_case()], judge=None, trust_same_evals=True)
    run = report.with_skill.results[0].run
    assert (run.final_text, run.skills_invoked, run.tools_used, run.model) == ("", [], [], "")
    assert (run.num_turns, run.input_tokens, run.output_tokens, run.duration_ms) == (0, 0, 0, 0)
    assert (run.skill_fired, run.permission_denials, run.is_error) == (False, [], False)
    assert (report.seed, report.n) == (0, 0)
    assert (report.with_skill.name, report.without_skill.name) == ("with_skill", "without_skill")


@pytest.mark.parametrize(
    ("stored", "is_error"),
    [
        ({"run_is_error": True, "checks": [{"passed": False}]}, True),
        ({"is_error": True, "checks": []}, True),  # before 0.5.0: an errored run had no checks
        ({"is_error": True, "checks": [{"passed": False}]}, False),  # a failed check, not a failed run
        ({"is_error": False, "checks": []}, False),
    ],
)
def test_regrade_reads_errored_runs_from_old_and_new_reports(stored: dict[str, object], is_error: bool) -> None:
    source = {"skill": "demo", "with_skill": {"runs": [_stored(**stored)]}}
    report = run_regrade(source, [_case()], judge=None, trust_same_evals=True)
    assert report.with_skill.results[0].run.is_error is is_error


def test_regrade_needs_a_with_skill_arm() -> None:
    with pytest.raises(RegradeError, match=r"^the report has no with_skill arm$"):
        run_regrade({"skill": "demo", "without_skill": {"runs": []}}, [_case()], judge=None, trust_same_evals=True)


def test_regrade_does_not_trust_a_report_without_fingerprints_by_default() -> None:
    source = {"skill": "demo", "with_skill": {"runs": [_stored()]}}
    with pytest.raises(RegradeError, match="fingerprint"):
        run_regrade(source, [_case()], judge=None)


def test_regradable_check_reads_case_names_from_both_arms() -> None:
    source = {"skill": "demo", "with_skill": {"runs": []}, "without_skill": {"runs": [_stored(case="gone")]}}
    with pytest.raises(RegradeError, match="gone"):
        check_regradable(source, [_case()], trust_same_evals=True)


def test_regrade_round_trips_a_compare_report(skill: Skill) -> None:
    report = run_compare(skill, [_case()], _texts("GOOD", "bad"), None, n=2, seed=3)
    source = json.loads(json.dumps({**report.to_dict(), "skill": "demo"}))
    regraded = run_regrade(source, [_case()], judge=None)
    assert (regraded.seed, regraded.n) == (3, 2)
    assert regraded.interval() == report.interval()


def test_regradable_check_reads_case_names_from_the_with_skill_arm_too() -> None:
    source = {"skill": "demo", "with_skill": {"runs": [_stored(case="gone")]}, "without_skill": {"runs": []}}
    with pytest.raises(RegradeError, match="gone"):
        check_regradable(source, [_case()], trust_same_evals=True)


def test_regradable_check_does_not_trust_missing_fingerprints_by_default() -> None:
    with pytest.raises(RegradeError, match="fingerprint"):
        check_regradable({"skill": "demo", "with_skill": {"runs": [_stored()]}}, [_case()])


def test_regrade_accepts_an_arm_with_no_runs_and_keeps_the_arm_name() -> None:
    source = {"skill": "demo", "with_skill": {"name": "with_skill"}, "without_skill": {"name": "baseline", "runs": []}}
    report = run_regrade(source, [_case()], judge=None, trust_same_evals=True)
    assert report.with_skill.results == []
    assert report.without_skill is not None and report.without_skill.name == "baseline"


def test_compare_with_no_cases_has_no_interval(skill: Skill) -> None:
    report = run_compare(skill, [], _texts("x", "y"), None, 1)

    assert (report.interval(), report.p_value(), report.cases_needed()) == (None, None, None)


def test_compare_interval_uses_the_report_seed(skill: Skill, monkeypatch: pytest.MonkeyPatch) -> None:
    seeds: list[object] = []

    def bootstrap(cases: object, **kwargs: object) -> tuple[float, list[float]]:
        seeds.append(kwargs.get("seed", "not passed"))
        return 0.0, [0.0]

    monkeypatch.setattr("agent_config_evals.evals.paired_bootstrap", bootstrap)
    report = run_compare(skill, [_case()], _texts("GOOD", "bad"), None, 1, seed=5)

    assert (report.interval(), report.p_value(), report.verdict) == ((0.0, 0.0, 0.0), 1.0, "no clear difference")
    assert seeds == [5]


def test_the_bootstrap_is_drawn_again_only_when_the_runs_or_the_seed_change(
    skill: Skill, monkeypatch: pytest.MonkeyPatch
) -> None:
    draws: list[object] = []

    def bootstrap(cases: object, **kwargs: object) -> tuple[float, list[float]]:
        draws.append(kwargs["seed"])
        return float(len(draws)), [float(len(draws))]

    monkeypatch.setattr("agent_config_evals.evals.paired_bootstrap", bootstrap)
    # Three runs per case, so the verdict and the p-value are read from the replicates.
    report = run_compare(skill, [_case()], _texts("GOOD", "bad"), None, 3, seed=5)

    first = (report.interval(), report.p_value(), report.verdict, report.to_dict()["verdict"])
    report.seed = 6
    second = report.interval()
    report.with_skill.results.pop()
    third = report.interval()

    assert first == ((1.0, 1.0, 1.0), 1.0, "helps", "helps")
    assert (second, third, draws) == ((2.0, 2.0, 2.0), (3.0, 3.0, 3.0), [5, 6, 6])
