"""The search loop of `optimize` in detail: what the proposer is shown, the cost cap at its edges, the stop
rules, and every value the report writes."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from agent_config_evals.evals import TriggerReport, TriggerResult
from agent_config_evals.optimize import (
    ClaudeProposer,
    OptimizeResult,
    ProposerError,
    correct_runs,
    run_optimize,
    with_description,
)
from agent_config_evals.spec import Skill, TriggerCase, read_frontmatter
from agent_config_evals.stream import RunRecord

from .test_optimize import DEV, GOOD, TEST, WEAK, KeywordRunner, ScriptedProposer, reply


class CodeRunner:
    """Fires when the description names the zebra code in the prompt, and checks the installed copy."""

    def __init__(self, cost: float = 0.25) -> None:
        self.cost = cost

    def __call__(self, prompt: str, skill: Skill | None, files: Path | None = None) -> RunRecord:
        assert skill is not None
        # The runner gets the copy with the candidate's description, on disk as well as in the Skill.
        assert read_frontmatter(skill.path / "SKILL.md")["description"] == skill.description
        codes = re.findall(r"zebra-\d+", prompt)
        fires = bool(codes) and all(code in skill.description for code in codes)
        return RunRecord(skills_invoked=[skill.name] if fires else [], skill_fired=fires, cost_usd=self.cost)


def _search(skill: Skill, proposer: ScriptedProposer, runner: object, **options: object) -> OptimizeResult:
    settings: dict[str, object] = {"n": 2, "iterations": 5, "patience": 5, "max_cost_usd": 100.0}
    settings.update(options)
    return run_optimize(skill, DEV, TEST, runner, proposer, **settings)  # type: ignore[arg-type]


@pytest.fixture
def weak_skill(skill_dir: Path) -> Skill:
    md = skill_dir / "SKILL.md"
    md.write_text(md.read_text().replace("Use when the user asks for a demo.", WEAK))
    from agent_config_evals.spec import load_skill

    return load_skill(skill_dir)


# --- what the proposer sees ----------------------------------------------------------------------


def test_proposer_prompt_names_the_skill_its_body_the_misses_and_the_limits(weak_skill: Skill) -> None:
    (weak_skill.path / "SKILL.md").write_text(
        f"---\nname: demo\ndescription: {WEAK}\n---\n\n# Demo\n\nLooks up zebra status codes.\n"
    )
    neighbour = TriggerCase("What does zebra-99 mean for the other service?", False, owner="other-skill")
    dev = [*DEV, neighbour]
    proposer = ScriptedProposer(reply(WEAK + " One."), reply(WEAK + " Two."), cost=0.5)
    runner = KeywordRunner(keyword="example service")  # fires on every zebra prompt, the neighbour's too
    run_optimize(weak_skill, dev, TEST, runner, proposer, n=2, iterations=2, patience=5, max_cost_usd=100.0)

    first, second = proposer.prompts
    assert "Skill name: demo\n" in first
    assert f"Current description:\n{WEAK}\n" in first
    assert "<skill_body>\n# Demo\n\nLooks up zebra status codes.\n</skill_body>" in first
    assert "(2 runs each):" in first
    assert "out of 8:" in first
    assert "At most 1024 characters." in first
    assert (
        "- fired when it should not: 2 of 2 runs: 'What does zebra-99 mean for the other service?'"
        " (this prompt belongs to the skill 'other-skill')"
    ) in first
    assert "- missed" not in first  # every positive fired
    assert f"- [6/8] '{WEAK}'" in first
    assert f"- [6/8] '{WEAK} One.'" in second


def test_proposer_prompt_lists_misses_and_counts_errors_as_runs(weak_skill: Skill) -> None:
    answers = iter([RunRecord(is_error=True, error="timeout")] + [RunRecord()] * 50)
    proposer = ScriptedProposer(reply(WEAK + " One."))
    run_optimize(
        weak_skill,
        DEV,
        TEST,
        lambda prompt, skill, files=None: next(answers),
        proposer,
        n=2,
        iterations=1,
        patience=5,
        max_cost_usd=100.0,
    )
    assert "- missed: fired 0 of 2 runs: 'What is the zebra-77 code?'" in proposer.prompts[0]
    assert "- missed: fired 0 of 2 runs: 'Explain zebra-12 for the example service.'" in proposer.prompts[0]
    assert "fired when it should not" not in proposer.prompts[0]


def test_failures_name_every_wrong_or_errored_prompt() -> None:
    from agent_config_evals.optimize import _failures

    results = [
        TriggerResult("positive", True, None, fired=1, runs=2, errors=1),
        TriggerResult("right positive", True, None, fired=3, runs=3),
        TriggerResult("neighbour", False, "other-skill", fired=1, runs=2, errors=1),
        TriggerResult("stranger", False, None, fired=2, runs=2),
        TriggerResult("timed out", False, None, fired=0, runs=0, errors=3),
    ]
    assert _failures(TriggerReport("demo", results, [])) == (
        "- missed: fired 1 of 3 runs: 'positive'\n"
        "- errored in 1 of 3 runs, counted as wrong: 'positive'\n"
        "- fired when it should not: 1 of 3 runs: 'neighbour' (this prompt belongs to the skill 'other-skill')\n"
        "- errored in 1 of 3 runs, counted as wrong: 'neighbour'\n"
        "- fired when it should not: 2 of 2 runs: 'stranger'\n"
        "- errored in 3 of 3 runs, counted as wrong: 'timed out'"
    )
    assert _failures(TriggerReport("demo", results[1:2], [])) == "- none"


def test_history_shows_rejections_with_their_reason(weak_skill: Skill) -> None:
    proposer = ScriptedProposer("not json", reply(WEAK + " One."))
    _search(weak_skill, proposer, KeywordRunner(), iterations=2)
    assert "- [rejected (reply is not a JSON object: " in proposer.prompts[1]


def test_claude_proposer_asks_without_a_skill_and_reports_the_cost() -> None:
    calls: list[tuple[str, Skill | None]] = []

    def runner(prompt: str, skill: Skill | None, files: Path | None = None) -> RunRecord:
        calls.append((prompt, skill))
        return RunRecord(final_text='{"description": "d"}', cost_usd=0.03)

    assert ClaudeProposer(runner)("the prompt") == ('{"description": "d"}', 0.03)
    assert calls == [("the prompt", None)]
    failing = ClaudeProposer(lambda prompt, skill, files=None: RunRecord(is_error=True, error="timeout"))
    with pytest.raises(ProposerError, match=r"^proposer run failed: timeout$"):
        failing("p")


# --- the cost cap at its edges -------------------------------------------------------------------
# With these costs every sum is exact in binary floating point. A dev measurement is 3 prompts x 2 runs x
# $0.25 = $1.50, a proposal $0.50, and the reserved final test 5 prompts x 2 runs x 2 descriptions x $0.25 = $5.
# Before candidate k the check is: spent + mean proposal cost + 1.50 + 5.00 > cap.
#   candidate 1: 1.50 + 0.00 + 6.50 =  8.00
#   candidate 2: 3.50 + 0.50 + 6.50 = 10.50
#   candidate 3: 5.50 + 0.50 + 6.50 = 12.50
#   candidate 4: 7.50 + 0.50 + 6.50 = 14.50


def _capped(weak_skill: Skill, cap: float) -> OptimizeResult:
    proposer = ScriptedProposer(*(reply(f"{WEAK} {i}.") for i in range(6)), cost=0.5)
    return _search(weak_skill, proposer, KeywordRunner(cost=0.25), max_cost_usd=cap)


@pytest.mark.parametrize(
    ("cap", "candidates", "spent"),
    [
        (10.25, 2, 3.5),  # candidate 2 would need 10.50
        (10.5, 3, 5.5),  # exactly at the cap is allowed
        (13.0, 4, 7.5),  # candidate 4 would need 14.50
    ],
)
def test_cost_cap_edges(weak_skill: Skill, cap: float, candidates: int, spent: float) -> None:
    result = _capped(weak_skill, cap)
    assert len(result.candidates) == candidates
    assert result.spent_usd == spent
    assert result.stop_reason == (
        f"cost cap: ${spent:.4f} spent, the next candidate and the final test run would cross ${cap}"
    )


def test_spent_includes_proposals_dev_runs_and_the_final_test(weak_skill: Skill) -> None:
    proposer = ScriptedProposer(reply(GOOD), cost=0.5)
    result = _search(weak_skill, proposer, KeywordRunner(cost=0.25))
    assert result.spent_usd == 1.5 + 0.5 + 1.5 + 5.0
    assert result.candidates[1].proposer_cost_usd == 0.5


# --- stop rules ----------------------------------------------------------------------------------


def test_iterations_used_up(weak_skill: Skill) -> None:
    result = _search(
        weak_skill, ScriptedProposer(reply(WEAK + " 1."), reply(WEAK + " 2.")), KeywordRunner(), iterations=2
    )
    assert result.stop_reason == "2 iteration(s)"
    assert [c.index for c in result.candidates] == [0, 1, 2]


def test_the_last_iteration_reaching_all_correct_says_so(weak_skill: Skill) -> None:
    result = _search(weak_skill, ScriptedProposer(reply(GOOD)), KeywordRunner(), iterations=1)
    assert result.stop_reason == "dev all correct"


def test_every_dev_run_errored(weak_skill: Skill) -> None:
    proposer = ScriptedProposer(reply(GOOD))
    result = _search(weak_skill, proposer, lambda p, s, f=None: RunRecord(is_error=True, error="no claude"))
    assert result.stop_reason == "every dev run errored"
    assert proposer.prompts == []
    assert result.dev_all_errored


def test_a_single_run_per_prompt_is_not_an_infrastructure_failure(weak_skill: Skill) -> None:
    result = _search(weak_skill, ScriptedProposer(reply(GOOD)), KeywordRunner(), n=1)
    assert result.stop_reason == "dev all correct"


def test_a_gain_resets_patience(weak_skill: Skill) -> None:
    # No gain, gain (zebra-77 now fires), no gain, no gain: patience 2 stops after the fourth candidate.
    proposer = ScriptedProposer(
        reply(WEAK + " a."),
        reply(WEAK + " zebra-77."),
        reply(WEAK + " zebra-77 b."),
        reply(WEAK + " zebra-77 c."),
        reply(WEAK + " zebra-77 zebra-12."),
    )
    result = _search(weak_skill, proposer, CodeRunner(), patience=2)
    assert result.stop_reason == "no gain in 2 candidate(s)"
    assert [c.dev_correct for c in result.candidates] == [2, 2, 4, 4, 4]
    assert result.winner.index == 2


def test_a_proposer_error_is_recorded_and_the_search_goes_on(weak_skill: Skill) -> None:
    class FailingOnce(ScriptedProposer):
        def __call__(self, prompt: str) -> tuple[str, float]:
            if not self.prompts:
                self.prompts.append(prompt)
                raise ProposerError("proposer run failed: timeout")
            return super().__call__(prompt)

    result = _search(weak_skill, FailingOnce(reply(GOOD)), KeywordRunner())
    assert result.candidates[1].rejected == "proposer run failed: timeout"
    assert result.winner.description == GOOD


def test_a_repeat_of_any_earlier_candidate_is_rejected(weak_skill: Skill) -> None:
    proposer = ScriptedProposer(
        reply(WEAK + " 1."), reply(WEAK + " 1."), reply(WEAK + " 2."), reply(WEAK + " 1."), reply(WEAK + " 2.")
    )
    result = _search(weak_skill, proposer, KeywordRunner())
    assert [c.rejected for c in result.candidates[1:6]] == [
        None,
        "already tried",
        None,
        "already tried",
        "already tried",
    ]


def test_a_description_of_exactly_1024_characters_is_accepted(weak_skill: Skill) -> None:
    longest = (WEAK + " " + "x" * 1024)[:1024]
    result = _search(weak_skill, ScriptedProposer(reply(longest)), KeywordRunner(), iterations=1)
    assert result.candidates[1].rejected is None


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('{"hypothesis": "h"}', "reply has no description string"),
        ('{"description": 5}', "reply has no description string"),
    ],
)
def test_reply_without_a_description_string(weak_skill: Skill, text: str, message: str) -> None:
    result = _search(weak_skill, ScriptedProposer(text), KeywordRunner(), iterations=1)
    assert result.candidates[1].rejected == message


def test_a_hypothesis_that_is_not_a_string_is_dropped(weak_skill: Skill) -> None:
    result = _search(
        weak_skill, ScriptedProposer('{"description": "D.", "hypothesis": 3}'), KeywordRunner(), iterations=1
    )
    assert result.candidates[1].hypothesis == ""


@pytest.mark.parametrize(
    ("dev", "test", "message"),
    [
        ([], TEST, "optimize needs dev and test trigger prompts"),
        (DEV, [], "optimize needs dev and test trigger prompts"),
        ([*DEV, TEST[0]], TEST, "dev and test prompts must come from their own splits"),
        (DEV, [*TEST, DEV[0]], "dev and test prompts must come from their own splits"),
    ],
)
def test_run_optimize_rejects_wrong_inputs(
    weak_skill: Skill, dev: list[TriggerCase], test: list[TriggerCase], message: str
) -> None:
    with pytest.raises(ValueError, match=f"^{message}$"):
        run_optimize(weak_skill, dev, test, KeywordRunner(), ScriptedProposer(), 1, 1, 1, 1.0)


# --- the report ----------------------------------------------------------------------------------


def test_correct_runs_counts_errors_as_wrong() -> None:
    quiet = TriggerResult("p", False, None, fired=1, runs=3, errors=1)
    loud = TriggerResult("p", True, None, fired=1, runs=3, errors=1)
    assert correct_runs(quiet) == [True, True, False, False]
    assert correct_runs(loud) == [True, False, False, False]


def test_report_values(weak_skill: Skill, monkeypatch: pytest.MonkeyPatch) -> None:
    result = _search(weak_skill, ScriptedProposer("not json", reply(GOOD)), KeywordRunner(), seed=9)
    data = result.to_dict()
    value, low, high = result.interval()
    assert (data["skill"], data["n"], data["seed"]) == ("demo", 2, 9)
    assert data["test"]["difference"] | {"method": ""} == {
        "value": value,
        "ci95_low": low,
        "ci95_high": high,
        "method": "",
        # Two runs per prompt and 5 prompts: the exact test decides.
        "test": "exact paired sign-flip over prompts",
        "p_value": 0.125,
    }
    assert low != high
    assert data["test"]["original"]["correct"] == 2 and data["test"]["original"]["total"] == 10
    assert data["test"]["winner"]["correct"] == 10 and data["test"]["winner"]["total"] == 10
    assert data["test"]["winner"]["report"]["skill"] == "demo"
    rejected, measured = data["candidates"][1], data["candidates"][2]
    assert (rejected["dev_correct"], rejected["dev_total"], rejected["dev"]) == (None, None, None)
    assert (measured["dev_correct"], measured["dev_total"]) == (6, 6)
    assert measured["dev"]["skill"] == "demo"

    seeds: list[object] = []

    def bootstrap(pairs: object, **kwargs: object) -> tuple[float, float, float]:
        seeds.append(kwargs.get("seed", "not passed"))
        return 0.0, 0.0, 0.0

    monkeypatch.setattr("agent_config_evals.optimize.paired_bootstrap_diff_ci", bootstrap)
    result.interval()
    assert seeds == [9]


def test_report_without_a_final_test(weak_skill: Skill) -> None:
    result = _search(weak_skill, ScriptedProposer(reply(WEAK + " 1.")), KeywordRunner(), iterations=1)
    assert result.to_dict()["test"] is None
    half = OptimizeResult(result.candidates, result.winner, "", 0.0, test_original=result.candidates[0].dev)
    assert half.interval() is None


def test_with_description_writes_a_stable_one_line_frontmatter(skill_dir: Path, tmp_path: Path) -> None:
    (skill_dir / "SKILL.md").write_text("---\nname: demo\ndescription: old\nversion: 2\n---\n\n# Body\nline\n")
    long = "Use when the user asks about the café menu. " * 5
    out = with_description(skill_dir, long.strip(), tmp_path / "copy" / "demo")
    assert (out / "SKILL.md").read_text(encoding="utf-8") == (
        f"---\nname: demo\ndescription: {long.strip()}\nversion: 2\n---\n\n# Body\nline\n"
    )


OPTIMIZE_KEYS = {
    "skill", "n", "seed", "stop_reason", "spent_usd", "winner", "winner.index", "winner.description", "candidates",
    "candidates[].index", "candidates[].parent", "candidates[].description", "candidates[].chars",
    "candidates[].hypothesis", "candidates[].rejected", "candidates[].dev_correct", "candidates[].dev_total",
    "candidates[].proposer_cost_usd", "candidates[].dev", "test", "test.original", "test.original.correct",
    "test.original.total", "test.original.report", "test.winner", "test.winner.correct", "test.winner.total",
    "test.winner.report", "test.difference", "test.difference.value", "test.difference.ci95_low",
    "test.difference.ci95_high", "test.difference.method", "test.difference.test", "test.difference.p_value",
    "test.verdict",
}  # fmt: skip


def test_optimize_report_keys(weak_skill: Skill) -> None:
    from .test_report_schema import key_paths

    # Three runs per prompt, so the verdict on the test set is the one of the interval.
    data = _search(weak_skill, ScriptedProposer(reply(GOOD)), KeywordRunner(), n=3).to_dict()
    # The nested trigger reports have their own contract in test_report_schema.
    nested = ("candidates[].dev.", "test.original.report.", "test.winner.report.")
    assert {k for k in key_paths(data) if not k.startswith(nested)} == OPTIMIZE_KEYS
    assert data["test"]["verdict"] == "helps"


def test_history_lists_every_candidate_on_its_own_line(weak_skill: Skill) -> None:
    proposer = ScriptedProposer("  ", reply("   "), reply(WEAK + " 1."))
    result = _search(weak_skill, proposer, KeywordRunner(), iterations=3)
    assert result.candidates[1].description == ""  # the proposer gave nothing usable
    assert result.candidates[2].rejected == "empty description"
    history = proposer.prompts[2].split("Descriptions tried so far")[1].split("\n\nWrite one new")[0]
    assert history.splitlines()[1:] == [
        f"- [2/6] '{WEAK}'",
        "- [rejected (reply is not a JSON object: no JSON object in the reply: '  ')] ''",
        "- [rejected (empty description)] ''",
    ]
