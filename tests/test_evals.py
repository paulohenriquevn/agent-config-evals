from __future__ import annotations

import pytest

from agent_config_evals.checks import ClaudeJudge, JudgeError, evaluate_case, evaluate_check, parse_verdict
from agent_config_evals.cli import print_compare
from agent_config_evals.evals import run_compare, run_triggers
from agent_config_evals.spec import Check, OutcomeCase, Skill, TriggerCase
from agent_config_evals.stats import paired_bootstrap_diff_ci
from agent_config_evals.stream import RunRecord

from .conftest import FakeRunner


def fired(skill_name: str, cost: float = 0.01) -> RunRecord:
    return RunRecord(skill_fired=True, skills_invoked=[skill_name], final_text="ok", cost_usd=cost)


def silent(cost: float = 0.01) -> RunRecord:
    return RunRecord(final_text="ok", cost_usd=cost)


def test_trigger_metrics(skill: Skill) -> None:
    cases = [
        TriggerCase("positive one", True),
        TriggerCase("positive two", True),
        TriggerCase("negative that fires", False),
    ]
    runner = FakeRunner(lambda prompt, s: fired("demo"))

    report = run_triggers(skill, cases, runner, n=1)

    assert report.precision == pytest.approx(2 / 3)
    assert report.recall == 1.0
    assert all(call[1] == "demo" for call in runner.calls)


def test_trigger_counts_another_skill_as_not_fired(skill: Skill) -> None:
    report = run_triggers(skill, [TriggerCase("p", True)], FakeRunner(lambda p, s: fired("other-skill")), n=2)
    assert report.results[0].fired == 0
    assert report.recall == 0.0


def test_trigger_errors_excluded_and_counted(skill: Skill) -> None:
    answers = iter([fired("demo"), RunRecord(is_error=True, error="timeout"), fired("demo")])
    report = run_triggers(skill, [TriggerCase("p", True)], FakeRunner(lambda p, s: next(answers)), n=3)

    result = report.results[0]
    assert (result.fired, result.runs, result.errors) == (2, 2, 1)
    assert report.recall == 1.0
    assert report.to_dict()["errors"] == 1


@pytest.mark.parametrize(
    ("check", "text", "expected"),
    [
        (Check("contains", "Pix"), "pagar por Pix", True),
        (Check("contains", "Pix"), "pagar por pics", False),
        (Check("not_contains", "—"), "sem travessão", True),
        (Check("not_contains", "—"), "com — travessão", False),
        (Check("regex", r"^R\$ \d"), "R$ 2.500", True),
        (Check("regex", r"^R\$ \d"), "2.500 reais", False),
        (Check("not_regex", r"\bdelve\b"), "we dig in", True),
        (Check("not_regex", r"\bdelve\b"), "let us delve", False),
    ],
)
def test_checks_deterministic(check: Check, text: str, expected: bool) -> None:
    assert evaluate_check(check, text, judge=None).passed is expected


def test_parse_verdict_reads_json_inside_prose() -> None:
    assert parse_verdict('Sure.\n{"pass": true, "reason": "clear"}') == (True, "clear")


@pytest.mark.parametrize("reply", ["looks good to me", '{"pass": "yes"}', '{"reason": "x"}', "{not json}"])
def test_judge_unparseable_is_error(reply: str) -> None:
    with pytest.raises(JudgeError):
        parse_verdict(reply)
    judge = ClaudeJudge(FakeRunner(lambda p, s: RunRecord(final_text=reply)))
    result = evaluate_check(Check("rubric", "is it clear?"), "answer", judge)
    assert result.passed is None
    assert "judge error" in result.detail


def test_judge_runs_without_skill_and_reports_cost() -> None:
    runner = FakeRunner(lambda p, s: RunRecord(final_text='{"pass": false, "reason": "vague"}', cost_usd=0.002))
    result = evaluate_check(Check("rubric", "is it specific?"), "it is great", ClaudeJudge(runner))
    assert (result.passed, result.detail, result.cost_usd) == (False, "vague", 0.002)
    assert runner.calls[0][1] is None
    assert "it is great" in runner.calls[0][0]


def test_errored_run_is_not_a_pass() -> None:
    result = evaluate_case(
        OutcomeCase("c", "p", [Check("not_contains", "x")]), RunRecord(is_error=True, error="timeout"), None
    )
    assert result.is_error is True
    assert result.passed is False


def test_compare_reports_delta_and_interval(skill: Skill) -> None:
    counters = {"demo": 0, None: 0}

    def answer(prompt: str, s: Skill | None) -> RunRecord:
        key = s.name if s else None
        counters[key] += 1
        good = counters[key] <= (9 if s else 3)
        return RunRecord(final_text="GOOD" if good else "bad", cost_usd=0.01)

    report = run_compare(skill, [OutcomeCase("c", "p", [Check("contains", "GOOD")])], FakeRunner(answer), None, n=10)

    assert report.with_skill.pass_rate == pytest.approx(0.9)
    assert report.without_skill is not None and report.without_skill.pass_rate == pytest.approx(0.3)
    value, low, high = report.interval()
    assert value == pytest.approx(0.6)
    assert low > 0 and high <= 1
    data = report.to_dict()
    assert data["difference"]["value"] == pytest.approx(0.6)


def test_compare_without_baseline_runs_one_arm(skill: Skill) -> None:
    runner = FakeRunner(lambda p, s: silent())
    report = run_compare(skill, [OutcomeCase("c", "p", [Check("contains", "ok")])], runner, None, n=2, baseline=False)
    assert report.without_skill is None
    assert report.interval() is None
    assert {call[1] for call in runner.calls} == {"demo"}


def test_bootstrap_is_deterministic() -> None:
    cases = [([True] * 7 + [False] * 3, [True] * 4 + [False] * 6), ([True, False], [False, False])]
    assert paired_bootstrap_diff_ci(cases, seed=7) == paired_bootstrap_diff_ci(cases, seed=7)


def test_paired_bootstrap_rejects_a_case_missing_an_arm() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap_diff_ci([([True], [])])


def test_report_sums_cost(skill: Skill) -> None:
    judge = ClaudeJudge(FakeRunner(lambda p, s: RunRecord(final_text='{"pass": true, "reason": ""}', cost_usd=0.002)))
    case = OutcomeCase("c", "p", [Check("rubric", "ok?")])
    report = run_compare(skill, [case], FakeRunner(lambda p, s: silent(0.01)), judge, n=2)
    # 2 arms x 2 runs x (0.01 run + 0.002 judge)
    assert report.cost_usd == pytest.approx(4 * 0.012)
    assert report.to_dict()["cost_usd"] == pytest.approx(0.048)


def test_errored_runs_count_as_failures_in_the_verdict(skill: Skill) -> None:
    # A version that times out more often must not tie with one that finishes every run.
    calls = {"demo": 0}

    def answer(prompt: str, s: Skill | None) -> RunRecord:
        if s is not None:
            calls["demo"] += 1
            if calls["demo"] <= 4:
                return RunRecord(is_error=True, error="timeout")
        return RunRecord(final_text="GOOD", cost_usd=0.01)

    case = OutcomeCase("c", "p", [Check("contains", "GOOD")])
    report = run_compare(skill, [case], FakeRunner(answer), None, n=10)

    assert report.with_skill.pass_rate == pytest.approx(1.0)  # over finished runs, kept for diagnosis
    assert report.with_skill.operational_pass_rate == pytest.approx(0.6)  # over every run
    value, _, high = report.interval()
    assert value == pytest.approx(-0.4)
    assert high < 0
    assert report.verdict == "hurts"
    data = report.to_dict()["with_skill"]
    assert (data["operational_pass_rate"], data["admitted"], data["errors"]) == (pytest.approx(0.6), 10, 4)


def test_interval_resamples_cases_not_repetitions(skill: Skill) -> None:
    # One case where the skill always wins and one where neither arm passes. With two cases the
    # evidence is one case out of two; ten repetitions each must not read as twenty observations.
    def answer(prompt: str, s: Skill | None) -> RunRecord:
        return RunRecord(final_text="GOOD" if (prompt == "a" and s is not None) else "bad")

    cases = [OutcomeCase("a", "a", [Check("contains", "GOOD")]), OutcomeCase("b", "b", [Check("contains", "GOOD")])]
    report = run_compare(skill, cases, FakeRunner(answer), None, n=10)

    value, low, _ = report.interval()
    assert value == pytest.approx(0.5)
    assert low == pytest.approx(0.0)
    assert report.verdict == "no clear difference"


def test_compare_says_about_how_many_cases_would_settle_an_unclear_difference(
    skill: Skill, capsys: pytest.CaptureFixture[str]
) -> None:
    def answer(prompt: str, s: Skill | None) -> RunRecord:
        return RunRecord(final_text="GOOD" if (prompt == "a" and s is not None) else "bad")

    cases = [OutcomeCase("a", "a", [Check("contains", "GOOD")]), OutcomeCase("b", "b", [Check("contains", "GOOD")])]
    report = run_compare(skill, cases, FakeRunner(answer), None, n=10)

    print_compare(report)

    # Differences 1 and 0: mean 0.5, spread 0.25, no noise inside. ((1.96 + 0.8416) * 0.5 / 0.5) squared is 7.85.
    difference = report.to_dict()["difference"]
    assert (difference["cases_needed"], difference["paired_cases"], difference["p_value_holm"]) == (8, 2, None)
    lines = capsys.readouterr().out.splitlines()
    assert "about 8 cases like these would settle a difference of this size; it has 2" in lines
