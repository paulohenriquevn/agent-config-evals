from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from agent_config_evals.checks import JudgeError, parse_pair_verdict
from agent_config_evals.cli import main
from agent_config_evals.evals import LabeledAnswer, run_calibration, run_compare, run_jobs, run_triggers
from agent_config_evals.receipt import DiffError, build_meta, diff_reports, tree_hash
from agent_config_evals.runner import prepare_workspace
from agent_config_evals.spec import Check, OutcomeCase, Skill, TriggerCase, load_triggers, validate
from agent_config_evals.stream import RunRecord, parse_stream

from .conftest import FakeRunner


def fired(*names: str, text: str = "ok") -> RunRecord:
    return RunRecord(skill_fired=bool(names), skills_invoked=list(names), final_text=text, cost_usd=0.01)


# --- routing between neighbouring skills -------------------------------------------------------


def test_neighbour_owner_wins(skill: Skill) -> None:
    answers = {"deploy it": fired("deploy-helper"), "do the demo": fired("demo")}
    cases = [TriggerCase("do the demo", True), TriggerCase("deploy it", False, owner="deploy-helper")]

    report = run_triggers(skill, cases, FakeRunner(lambda p, s: answers[p]), n=2)

    owned = report.results[1]
    assert (owned.fired, owned.owner_fired, owned.runs) == (0, 2, 2)
    assert report.routing == (2, 2)
    assert report.to_dict()["routing"]["rate"] == 1.0


def test_owner_does_not_win_when_both_fire(skill: Skill) -> None:
    case = TriggerCase("deploy it", False, owner="deploy-helper")
    report = run_triggers(skill, [case], FakeRunner(lambda p, s: fired("deploy-helper", "demo")), n=1)
    assert report.results[0].owner_fired == 0
    assert report.results[0].skills_seen == {"deploy-helper": 1, "demo": 1}


def test_owner_field_is_validated_and_loaded(skill_dir: Path) -> None:
    path = skill_dir / "evals" / "triggers.yaml"
    path.write_text(
        "- {prompt: do the demo, should_trigger: true}\n"
        "- {prompt: deploy it, should_trigger: false, owner: deploy-helper}\n"
    )
    assert validate(skill_dir) == []
    assert load_triggers(skill_dir)[1].owner == "deploy-helper"
    path.write_text(
        "- {prompt: a, should_trigger: true, owner: x}\n- {prompt: b, should_trigger: false, owner: Bad_Name}\n"
    )
    fields = {i.field for i in validate(skill_dir)}
    assert {"[0].owner", "[1].owner"} <= fields


def test_workspace_installs_neighbours_in_both_arms(tmp_path: Path, skill: Skill) -> None:
    other = tmp_path / "deploy-helper"
    other.mkdir()
    (other / "SKILL.md").write_text("---\nname: deploy-helper\ndescription: Use when deploying.\n---\n")
    neighbour = Skill("deploy-helper", "Use when deploying.", other)

    with_arm, without_arm = tmp_path / "with", tmp_path / "without"
    prepare_workspace(with_arm, skill, (neighbour,))
    prepare_workspace(without_arm, None, (neighbour,))

    assert sorted(p.name for p in (with_arm / ".claude" / "skills").iterdir()) == ["demo", "deploy-helper"]
    assert [p.name for p in (without_arm / ".claude" / "skills").iterdir()] == ["deploy-helper"]
    assert not (with_arm / ".claude" / "skills" / "demo" / "evals").exists()


# --- parallel runs ------------------------------------------------------------------------------


def test_parallel_keeps_order() -> None:
    def job(i: int):
        def run() -> int:
            time.sleep(0.02 * (5 - i))  # later jobs finish first
            return i

        return run

    assert run_jobs([job(i) for i in range(5)], workers=5) == list(range(5))


def test_parallel_triggers_match_sequential(skill: Skill) -> None:
    lock = threading.Lock()
    seen: list[str] = []

    def answer(prompt: str, s) -> RunRecord:
        with lock:
            seen.append(prompt)
        return fired("demo") if prompt.startswith("yes") else fired()

    cases = [TriggerCase(f"yes {i}", True) for i in range(3)] + [TriggerCase(f"no {i}", False) for i in range(3)]
    sequential = run_triggers(skill, cases, FakeRunner(answer), n=2).to_dict()
    parallel = run_triggers(skill, cases, FakeRunner(answer), n=2, workers=4).to_dict()
    assert parallel == sequential
    assert len(seen) == 24


# --- stream fields ------------------------------------------------------------------------------


def test_parse_stream_reads_tokens_duration_and_model() -> None:
    lines = [
        json.dumps({"type": "system", "subtype": "init", "model": "claude-haiku-5-5"}),
        json.dumps(
            {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "num_turns": 2,
                "duration_ms": 1500,
                "total_cost_usd": 0.002,
                "result": "done",
                "usage": {
                    "input_tokens": 10,
                    "cache_creation_input_tokens": 100,
                    "cache_read_input_tokens": 1000,
                    "output_tokens": 42,
                },
            }
        ),
    ]
    record = parse_stream(lines)
    assert (record.model, record.input_tokens, record.output_tokens, record.duration_ms) == (
        "claude-haiku-5-5",
        1110,
        42,
        1500,
    )


# --- compare: pass^k, verdict, blind pairwise judge --------------------------------------------


def test_compare_reports_pass_hat_k_and_verdict(skill: Skill) -> None:
    case = OutcomeCase("c", "p", [Check("contains", "GOOD")])
    with_answers = iter(["GOOD", "GOOD", "bad"])

    def answer(prompt, s) -> RunRecord:
        return RunRecord(
            final_text=next(with_answers) if s else "bad", input_tokens=100, output_tokens=10, duration_ms=1000
        )

    report = run_compare(skill, [case], FakeRunner(answer), None, n=3)
    data = report.to_dict()

    assert data["with_skill"]["cases"]["c"]["pass_at_1"] == pytest.approx(2 / 3)
    assert data["with_skill"]["cases"]["c"]["pass_at_3"] == 1.0
    assert data["with_skill"]["cases"]["c"]["pass_hat_3"] == 0.0
    assert data["with_skill"]["mean_input_tokens"] == 100
    assert data["verdict"] in ("helps", "no clear difference")


class FakePairJudge:
    """Prefers the answer that contains GOOD; can be made to always pick position A."""

    def __init__(self, position_biased: bool = False) -> None:
        self.position_biased = position_biased
        self.calls = 0

    def __call__(self, criterion: str, a: str, b: str):
        self.calls += 1
        if self.position_biased:
            return "A", "first one", 0.001
        if ("GOOD" in a) == ("GOOD" in b):
            return "tie", "same", 0.001
        return ("A" if "GOOD" in a else "B"), "has GOOD", 0.001


def test_pairwise_counts_only_order_consistent_wins(skill: Skill) -> None:
    case = OutcomeCase("c", "p", [Check("contains", "x")], preference="Prefer the answer that says GOOD.")
    runner = FakeRunner(lambda p, s: RunRecord(final_text="GOOD" if s else "meh"))

    fair = run_compare(skill, [case], runner, None, n=2, pair_judge=(judge := FakePairJudge()))
    assert (fair.pairwise[0].wins, fair.pairwise[0].losses, fair.pairwise[0].ties) == (2, 0, 0)
    assert judge.calls == 4  # every pair judged in both orders

    biased = run_compare(skill, [case], runner, None, n=2, pair_judge=FakePairJudge(position_biased=True))
    assert (biased.pairwise[0].wins, biased.pairwise[0].ties) == (0, 2)
    assert biased.pairwise[0].win_rate == 0.5


def test_pairwise_skipped_without_preference_or_baseline(skill: Skill) -> None:
    case = OutcomeCase("c", "p", [Check("contains", "x")])
    runner = FakeRunner(lambda p, s: RunRecord(final_text="x"))
    assert run_compare(skill, [case], runner, None, n=1, pair_judge=FakePairJudge()).pairwise == []
    with_pref = OutcomeCase("c", "p", [Check("contains", "x")], preference="any")
    assert run_compare(skill, [with_pref], runner, None, n=1, baseline=False, pair_judge=FakePairJudge()).pairwise == []


def test_pairwise_judge_error_is_counted_not_scored(skill: Skill) -> None:
    def broken(criterion, a, b):
        raise JudgeError("garbage")

    case = OutcomeCase("c", "p", [Check("contains", "x")], preference="any")
    report = run_compare(
        skill, [case], FakeRunner(lambda p, s: RunRecord(final_text="x")), None, n=2, pair_judge=broken
    )
    assert (report.pairwise[0].errors, report.pairwise[0].decided) == (2, 0)
    assert report.pairwise[0].win_rate is None


@pytest.mark.parametrize("reply", ['{"winner": "A"}', 'text {"winner": "tie", "reason": "same"} text'])
def test_parse_pair_verdict_accepts(reply: str) -> None:
    assert parse_pair_verdict(reply)[0] in ("A", "tie")


@pytest.mark.parametrize("reply", ["A is better", '{"winner": "C"}', '{"pass": true}'])
def test_parse_pair_verdict_rejects(reply: str) -> None:
    with pytest.raises(JudgeError):
        parse_pair_verdict(reply)


# --- receipt and diff ---------------------------------------------------------------------------


def test_meta_hashes_skill_and_evals_separately(skill_dir: Path) -> None:
    before = build_meta("triggers", skill_dir, [RunRecord(model="m1")], "2.1.325 (Claude Code)", n=3)
    (skill_dir / "evals" / "triggers.yaml").write_text(
        (skill_dir / "evals" / "triggers.yaml").read_text() + "\n# changed\n"
    )
    after = build_meta("triggers", skill_dir, [RunRecord(model="m1")], "2.1.325 (Claude Code)", n=3)

    assert before["skill_sha256"] == after["skill_sha256"]
    assert before["evals_sha256"] != after["evals_sha256"]
    assert before["models"] == ["m1"]
    assert tree_hash(skill_dir, include_evals=False) == before["skill_sha256"]


def _trigger_report(rate: float, model: str) -> dict:
    return {
        "meta": {"command": "triggers", "models": [model], "skill_sha256": "a", "evals_sha256": "b", "n": 2},
        "precision": 1.0,
        "recall": rate,
        "prompts": [{"prompt": "p", "fire_rate": rate}],
    }


def test_diff_reports_setup_and_result_changes() -> None:
    lines = diff_reports(_trigger_report(1.0, "m1"), _trigger_report(0.5, "m2"))
    text = "\n".join(lines)
    assert "models: ['m1'] -> ['m2']" in text
    assert "recall     100% -> 50%  (-50%)" in text
    assert "fire rate 100% -> 50%  p" in text


def test_diff_refuses_different_commands() -> None:
    other = {"meta": {"command": "compare"}}
    with pytest.raises(DiffError):
        diff_reports(_trigger_report(1.0, "m"), other)


def test_diff_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(_trigger_report(1.0, "m")))
    b.write_text(json.dumps(_trigger_report(1.0, "m")))
    assert main(["diff", str(a), str(b)]) == 0
    assert "setup  unchanged" in capsys.readouterr().out
    assert main(["diff", str(a), str(tmp_path / "missing.json")]) == 2


# --- judge calibration --------------------------------------------------------------------------


def test_calibrate_agreement_and_kappa() -> None:
    items = [
        LabeledAnswer("r", "good one", True),
        LabeledAnswer("r", "good two", True),
        LabeledAnswer("r", "bad one", False),
        LabeledAnswer("r", "bad but judged good", False),
    ]

    def judge(rubric, answer):
        return "good" in answer, "reason", 0.01

    report = run_calibration(items, judge)
    assert report.agreement == 0.75
    assert report.kappa == pytest.approx(0.5)
    assert report.confusion()["judge_pass_human_fail"] == 1
    assert len(report.to_dict()["disagreements"]) == 1
    assert report.cost_usd == pytest.approx(0.04)


def test_calibrate_judge_error_left_out() -> None:
    def judge(rubric, answer):
        if answer == "boom":
            raise JudgeError("unreadable")
        return True, "", 0.0

    report = run_calibration([LabeledAnswer("r", "boom", True), LabeledAnswer("r", "fine", True)], judge)
    assert report.errors == 1
    assert report.agreement == 1.0


def test_calibrate_rejects_bad_labels(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    labels = tmp_path / "labels.yaml"
    labels.write_text("- {rubric: r, answer: a, human: maybe}\n")
    assert (
        main(["calibrate", str(labels), "--claude-bin", str(tmp_path / "no-claude"), "--out", str(tmp_path / "runs")])
        == 1
    )
    assert "human must be pass or fail" in capsys.readouterr().err


# --- what the judges see ------------------------------------------------------------------------


def test_judge_runs_without_tools() -> None:
    from agent_config_evals.runner import RunConfig, build_command

    cmd = build_command("grade this", RunConfig(no_tools=True))
    assert cmd[cmd.index("--tools") + 1] == ""
    assert "--disallowed-tools" not in cmd


def test_reference_reaches_both_judges(skill: Skill) -> None:
    from agent_config_evals.checks import ClaudeJudge, ClaudePairJudge

    prompts: list[str] = []

    def answer(prompt, s) -> RunRecord:
        prompts.append(prompt)
        return RunRecord(final_text='{"pass": true, "winner": "A", "reason": "ok"}')

    runner = FakeRunner(answer)
    ClaudeJudge(runner)("rubric", "answer", "zebra-77 is ZEBRA-OK-4419")
    ClaudePairJudge(runner)("criterion", "a", "b", "zebra-77 is ZEBRA-OK-4419")
    ClaudeJudge(runner)("rubric", "answer")
    assert all("<reference>\nzebra-77 is ZEBRA-OK-4419\n</reference>" in p for p in prompts[:2])
    assert "<reference>" not in prompts[2]


def test_case_reference_is_validated(skill_dir: Path) -> None:
    path = skill_dir / "evals" / "cases" / "example" / "outcome.yaml"
    path.write_text('prompt: p\nchecks: [{contains: x}]\nreference: ""\n')
    assert any(i.field == "reference" for i in validate(skill_dir))


def test_diff_shows_pairwise_win_rate() -> None:
    def report(win_rate: float) -> dict:
        return {
            "meta": {"command": "compare"},
            "with_skill": {"pass_rate": 1.0, "cases": {}},
            "without_skill": {"pass_rate": 0.0, "cases": {}},
            "verdict": "helps",
            "pairwise": [{"case": "c", "win_rate": win_rate}],
        }

    assert "preference     c: win rate 0% -> 100%  (+100%)" in diff_reports(report(0.0), report(1.0))


# --- fixtures and versus-version comparison -----------------------------------------------------


def test_case_files_are_loaded_and_copied(tmp_path: Path, skill_dir: Path, skill: Skill) -> None:
    from agent_config_evals.spec import load_cases

    files = skill_dir / "evals" / "cases" / "example" / "files"
    (files / "src").mkdir(parents=True)
    (files / "src" / "app.py").write_text("print('hi')\n")
    case = load_cases(skill_dir)[0]
    assert case.files == files

    workdir = tmp_path / "run"
    prepare_workspace(workdir, skill, files=files)
    assert (workdir / "src" / "app.py").read_text() == "print('hi')\n"
    assert (workdir / ".claude" / "skills" / "demo" / "SKILL.md").is_file()

    runner = FakeRunner(lambda p, s: RunRecord(final_text="x"))
    run_compare(skill, [case], runner, None, n=1)
    assert runner.files == [files, files]


def test_compare_against_another_version(tmp_path: Path, skill: Skill) -> None:
    old_dir = tmp_path / "old" / "demo"
    old_dir.mkdir(parents=True)
    (old_dir / "SKILL.md").write_text("---\nname: demo\ndescription: Old.\n---\n")
    old = Skill("demo", "Old.", old_dir)
    case = OutcomeCase("c", "p", [Check("contains", "new")])
    runner = FakeRunner(lambda p, s: RunRecord(final_text="new" if s.path == skill.path else "old"))

    report = run_compare(skill, [case], runner, None, n=2, baseline_skill=old)
    assert (report.with_skill.pass_rate, report.without_skill.pass_rate) == (1.0, 0.0)

    with pytest.raises(ValueError):
        run_compare(skill, [case], runner, None, n=1, baseline_skill=Skill("other", "x", old_dir))


def test_compare_refuses_baseline_identical_to_skill(
    skill_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A baseline that is a symlink to (or a copy of) the skill under test measures nothing.
    link = tmp_path / "baseline" / "demo"
    link.parent.mkdir()
    link.symlink_to(skill_dir)
    # A missing binary and a temp --out keep a regression from spending real model calls.
    args = ["compare", str(skill_dir), "--baseline", str(link), "--claude-bin", str(tmp_path / "no-claude")]
    assert main([*args, "--out", str(tmp_path / "runs")]) == 2
    assert "same files as the skill under test" in capsys.readouterr().err
