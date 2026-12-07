from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from agent_config_evals.cli import main, print_optimize
from agent_config_evals.evals import TriggerReport, TriggerResult
from agent_config_evals.optimize import Candidate, OptimizeResult, ProposerError, run_optimize, with_description
from agent_config_evals.spec import Skill, TriggerCase, load_skill, read_frontmatter
from agent_config_evals.stats import paired_bootstrap, paired_judgement
from agent_config_evals.stream import RunRecord

CANARY = "canary-7f3a: what is the zebra-99 code?"

DEV = [
    TriggerCase("What is the zebra-77 code?", True),
    TriggerCase("Explain zebra-12 for the example service.", True),
    TriggerCase("How many stripes does a zebra have?", False),
]
TEST = [
    TriggerCase(CANARY, True, split="test"),
    TriggerCase("Tell me about zebra-31.", True, split="test"),
    TriggerCase("Is zebra-40 an error?", True, split="test"),
    TriggerCase("What does zebra-55 say about the service?", True, split="test"),
    TriggerCase("What does HTTP 404 mean?", False, split="test"),
]


class KeywordRunner:
    """Fires when the description of the installed skill contains `keyword` and the prompt names a zebra code."""

    def __init__(self, keyword: str = "status code", cost: float = 0.01) -> None:
        self.keyword, self.cost = keyword, cost
        self.calls: list[tuple[str, str]] = []

    def __call__(self, prompt: str, skill: Skill | None, files: Path | None = None) -> RunRecord:
        assert skill is not None
        self.calls.append((prompt, skill.description))
        fires = self.keyword in skill.description and "zebra-" in prompt
        return RunRecord(skills_invoked=[skill.name] if fires else [], skill_fired=fires, cost_usd=self.cost)


class ScriptedProposer:
    """Returns the scripted replies in order and keeps every prompt it was shown."""

    def __init__(self, *replies: str, cost: float = 0.02) -> None:
        self.replies, self.cost = list(replies), cost
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> tuple[str, float]:
        self.prompts.append(prompt)
        if not self.replies:
            raise ProposerError("no more scripted replies")
        return self.replies.pop(0), self.cost


def reply(description: str, hypothesis: str = "h") -> str:
    return json.dumps({"description": description, "hypothesis": hypothesis})


GOOD = "Use when the user asks what a zebra-NN status code means for the example service."
WEAK = "Use when the user asks about the example service."


def _optimize(skill: Skill, proposer: ScriptedProposer, runner: KeywordRunner, **kwargs: object):
    options = {"n": 2, "iterations": 3, "patience": 2, "max_cost_usd": 10.0}
    options.update(kwargs)
    return run_optimize(skill, DEV, TEST, runner, proposer, **options)


@pytest.fixture
def weak_skill(skill_dir: Path) -> Skill:
    md = skill_dir / "SKILL.md"
    md.write_text(md.read_text().replace("Use when the user asks for a demo.", WEAK))
    return load_skill(skill_dir)


def test_optimizer_keeps_a_better_description_and_checks_it_once_on_test(weak_skill: Skill) -> None:
    runner, proposer = KeywordRunner(), ScriptedProposer(reply(GOOD, "name the zebra status codes"))
    # Three runs per prompt: with fewer, the verdict on the test set is from the exact test and needs six prompts.
    result = _optimize(weak_skill, proposer, runner, n=3)

    assert result.winner.description == GOOD
    assert [c.parent for c in result.candidates] == [None, 0]
    assert result.candidates[1].hypothesis == "name the zebra status codes"
    assert (result.candidates[0].dev_correct, result.candidates[1].dev_correct) == (3, 9)
    assert result.stop_reason == "dev all correct"
    assert result.verdict == "helps"
    test_prompts = {t.prompt for t in TEST}
    first_test_call = next(i for i, (p, _) in enumerate(runner.calls) if p in test_prompts)
    assert all(p in test_prompts for p, _ in runner.calls[first_test_call:])  # the test set runs last
    assert {d for p, d in runner.calls if p in test_prompts} == {WEAK, GOOD}  # once for each description


def test_with_two_runs_per_prompt_the_test_set_is_judged_by_the_exact_test(
    weak_skill: Skill, capsys: pytest.CaptureFixture[str]
) -> None:
    result = _optimize(weak_skill, ScriptedProposer(reply(GOOD)), KeywordRunner(), n=2)
    print_optimize(result)

    interval, judged = result.interval(), result.judged()
    assert interval is not None and judged is not None
    # The winner is right in every run where the original was wrong, and the prompts are too few to say so.
    assert (interval[1] > 0, result.pairs < 6, result.exact_test) == (True, True, True)
    assert result.verdict == "no clear difference"
    difference = result.to_dict()["test"]["difference"]
    assert (difference["test"], difference["p_value"]) == ("exact paired sign-flip over prompts", judged[1])
    assert (
        f"  fewer than 3 runs per prompt: the verdict is from an exact sign-flip test over {result.pairs} "
        f"prompt(s), p = {judged[1]:.4f}; the interval is too narrow to judge by"
    ) in capsys.readouterr().out.splitlines()


def test_with_three_runs_per_prompt_the_test_set_is_judged_by_the_interval(
    weak_skill: Skill, capsys: pytest.CaptureFixture[str]
) -> None:
    result = _optimize(weak_skill, ScriptedProposer(reply(GOOD)), KeywordRunner(), n=3)
    print_optimize(result)

    assert (result.exact_test, result.to_dict()["test"]["difference"]["test"]) == (False, "bootstrap interval")
    assert "exact sign-flip" not in capsys.readouterr().out


def _tested(winner_fired: list[int], original_fired: list[int], runs: int, seed: int = 0) -> OptimizeResult:
    """A finished search whose test prompts all should trigger, with how many runs of each fired."""

    def report(fired: list[int]) -> TriggerReport:
        return TriggerReport(
            "demo", [TriggerResult(f"prompt {i}", True, fired=f, runs=runs) for i, f in enumerate(fired)]
        )

    winner = Candidate(1, 0, GOOD)
    return OptimizeResult([winner], winner, "", 0.0, report(original_fired), report(winner_fired), seed=seed, n=runs)


def test_the_test_set_is_judged_with_the_seed_of_the_search() -> None:
    winner, original = [3, 2, 1, 3, 0, 2, 1, 2], [1, 2, 2, 1, 1, 2, 0, 2]

    def runs(fired: int) -> list[bool]:
        return [True] * fired + [False] * (3 - fired)

    pairs = [(runs(winner[i]), runs(original[i])) for i in range(8)]

    def with_seed(seed: int) -> tuple[str, float]:
        return paired_judgement(pairs, *paired_bootstrap(pairs, seed=seed))

    assert _tested(winner, original, runs=3, seed=7).judged() == with_seed(7)
    assert with_seed(7) != with_seed(0)  # or the seed would not show in the p-value


def test_a_winner_right_on_six_prompts_of_one_run_each_gets_a_verdict_from_the_exact_test() -> None:
    assert _tested([1] * 6, [0] * 6, runs=1).judged() == ("helps", 2 / 64)
    assert _tested([0] * 6, [1] * 6, runs=1).judged() == ("hurts", 2 / 64)


def test_the_proposer_never_sees_the_test_set(weak_skill: Skill) -> None:
    proposer = ScriptedProposer(reply(WEAK + " Also zebra."), reply(GOOD))
    _optimize(weak_skill, proposer, KeywordRunner())
    assert proposer.prompts
    for prompt in proposer.prompts:
        assert "canary-7f3a" not in prompt and "HTTP 404" not in prompt


def test_proposer_sees_the_misses_and_the_history(weak_skill: Skill) -> None:
    proposer = ScriptedProposer(reply(WEAK + " Covers zebra."), reply(GOOD))
    _optimize(weak_skill, proposer, KeywordRunner())
    second = proposer.prompts[1]
    assert "What is the zebra-77 code?" in second  # a miss of the incumbent
    assert WEAK + " Covers zebra." in second  # an earlier candidate and its score


def test_no_gain_keeps_the_original_and_never_touches_the_test_set(weak_skill: Skill) -> None:
    runner = KeywordRunner()
    proposer = ScriptedProposer(reply(WEAK + " One."), reply(WEAK + " Two."))
    result = _optimize(weak_skill, proposer, runner)

    assert result.winner.index == 0
    assert result.stop_reason == "no gain in 2 candidate(s)"
    assert result.verdict is None
    assert not any(p in {t.prompt for t in TEST} for p, _ in runner.calls)


def test_the_cost_cap_stops_the_search_before_it_is_crossed(weak_skill: Skill) -> None:
    # One dev measurement costs 3 prompts x 2 runs x $0.01 = $0.06 and a proposal $0.02. The final test
    # run is reserved from the start: 5 prompts x 2 runs x 2 descriptions x $0.01 = $0.20.
    # Candidate 1 fits (0.06 + 0.06 + 0.20 = 0.32); candidate 2 would not (0.14 + 0.02 + 0.06 + 0.20 = 0.42).
    runner, proposer = KeywordRunner(), ScriptedProposer(reply(WEAK + " One."), reply(WEAK + " Two."), reply(GOOD))
    result = _optimize(weak_skill, proposer, runner, max_cost_usd=0.35, patience=5)

    assert result.stop_reason.startswith("cost cap")
    assert result.spent_usd <= 0.35
    assert len(result.candidates) == 2


def test_invalid_candidates_are_rejected_without_a_run(weak_skill: Skill) -> None:
    runner = KeywordRunner()
    proposer = ScriptedProposer(
        "not json",
        reply("x" * 1025),
        reply(WEAK),  # the original again
        reply("Use when asked: What is the zebra-77 code?"),  # quotes a dev prompt
        reply(GOOD),
    )
    result = _optimize(weak_skill, proposer, runner, iterations=5, patience=5)

    reasons = [c.rejected for c in result.candidates if c.rejected]
    assert len(reasons) == 4
    assert any("JSON" in r for r in reasons)
    assert any("1024" in r for r in reasons)
    assert any("already tried" in r for r in reasons)
    assert any("quotes a dev prompt" in r for r in reasons)
    evaluated = {d for p, d in runner.calls}
    assert evaluated == {WEAK, GOOD}
    assert result.winner.description == GOOD


def test_with_description_keeps_the_other_keys_and_the_body(skill_dir: Path, tmp_path: Path) -> None:
    md = skill_dir / "SKILL.md"
    md.write_text("---\nname: demo\ndescription: old\nallowed-tools: Read, Grep\n---\n\n# Body\n\nKeep me: here.\n")
    out = with_description(skill_dir, 'Use when: "quoted" text and a colon.', tmp_path / "copy" / "demo")

    assert read_frontmatter(out / "SKILL.md") == {
        "name": "demo",
        "description": 'Use when: "quoted" text and a colon.',
        "allowed-tools": "Read, Grep",
    }
    assert (out / "SKILL.md").read_text().endswith("\n# Body\n\nKeep me: here.\n")
    assert not (out / "evals").exists()
    assert md.read_text().startswith("---\nname: demo\ndescription: old\n")


def _with_splits(skill_dir: Path) -> None:
    items = [{"prompt": t.prompt, "should_trigger": t.should_trigger} for t in DEV]
    items += [{"prompt": t.prompt, "should_trigger": t.should_trigger, "split": "test"} for t in TEST]
    (skill_dir / "evals" / "triggers.yaml").write_text(yaml.safe_dump(items))


def test_cli_requires_a_test_split_and_a_cost_cap(
    skill_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    common = [str(skill_dir), "--claude-bin", str(tmp_path / "no-claude"), "--out", str(tmp_path / "runs")]
    with pytest.raises(SystemExit) as exc:
        main(["optimize", *common])
    assert exc.value.code == 2
    assert main(["optimize", *common, "--max-cost-usd", "1"]) == 2
    assert "split: test" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_cli_writes_the_winner_and_leaves_the_skill_alone(skill_dir: Path, tmp_path: Path) -> None:
    # With no claude binary every proposal fails, so the original stays and nothing reaches the test set.
    _with_splits(skill_dir)
    before = hashlib.sha256((skill_dir / "SKILL.md").read_bytes()).hexdigest()
    code = main(
        [
            "optimize",
            str(skill_dir),
            "--max-cost-usd",
            "1",
            "--claude-bin",
            str(tmp_path / "no-claude"),
            "--out",
            str(tmp_path / "runs"),
        ]
    )

    (run_dir,) = (tmp_path / "runs").glob("*-optimize")
    report = json.loads((run_dir / "optimize.json").read_text())
    assert code == 5  # no run could be graded: an infrastructure failure
    assert report["winner"]["index"] == 0
    assert (run_dir / "description.txt").read_text() == "Use when the user asks for a demo.\n"
    assert read_frontmatter(run_dir / "SKILL.md")["description"] == "Use when the user asks for a demo."
    assert report["meta"]["test_exposures_before"] is None
    assert hashlib.sha256((skill_dir / "SKILL.md").read_bytes()).hexdigest() == before


def test_optimize_counts_earlier_looks_at_the_trigger_test_set(tmp_path: Path) -> None:
    # A triggers --split test report and an optimize final check look at the same prompts.
    from agent_config_evals.cli import TRIGGER_TEST_REPORTS, _record_test_exposure, _trigger_test_set

    test_set = _trigger_test_set(TEST)
    for name in TRIGGER_TEST_REPORTS:
        report = tmp_path / f"run-{name}" / f"{name}.json"
        report.parent.mkdir()
        report.write_text(json.dumps({"skill": "demo", "meta": {"test_set_sha256": test_set}}))
    meta: dict = {}
    _record_test_exposure(meta, tmp_path, TRIGGER_TEST_REPORTS, "demo", test_set)
    assert meta["test_exposures_before"] == 2
