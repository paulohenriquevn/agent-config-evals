"""The exact text `diff` prints, and the hashes and metadata a report carries."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from agent_config_evals.receipt import DiffError, build_meta, diff_reports, dir_hash, tree_hash


def test_trigger_diff_lines() -> None:
    long_prompt, new_prompt = "s" * 80, "n" * 80
    old = {
        "meta": {"command": "triggers", "models": ["m1"], "n": 3},
        "precision": 1.0,
        "recall": 0.8,
        "prompts": [{"prompt": long_prompt, "fire_rate": 0.5}, {"prompt": "stable", "fire_rate": 1.0}],
    }
    new = {
        "meta": {"command": "triggers", "models": ["m2"], "n": 3},
        "precision": 0.5,
        "recall": 0.8,
        "prompts": [
            {"prompt": long_prompt, "fire_rate": 1.0},
            {"prompt": "stable", "fire_rate": 1.0},
            {"prompt": new_prompt, "fire_rate": 0.0},
        ],
    }
    assert diff_reports(old, new) == [
        "setup  models: ['m1'] -> ['m2']",
        "precision  100% -> 50%  (-50%)",
        "recall     80% -> 80%",
        f"  fire rate 50% -> 100%  {'s' * 70}",
        f"  new prompt  {'n' * 70}",
    ]


def test_trigger_diff_with_missing_rates_and_prompts() -> None:
    old = {"meta": {"command": "triggers"}, "recall": 0.5}
    new = {"meta": {"command": "triggers"}, "precision": 0.5}
    assert diff_reports(old, new) == [
        "setup  unchanged (same skill, evals, model and CLI)",
        "precision  n/a -> 50%",
        "recall     50% -> n/a",
    ]


def test_compare_diff_lines() -> None:
    old = {
        "meta": {"command": "compare", "judge_model": "j1"},
        "with_skill": {
            "pass_rate": 0.4,
            "operational_pass_rate": 0.5,
            "cases": {"c1": {"pass_at_1": 0.5}, "c2": {"pass_at_1": 1.0}},
        },
        "without_skill": {"pass_rate": 0.2},
        "verdict": "inconclusive",
        "pairwise": [{"case": "c1", "win_rate": 0.25}],
    }
    new = {
        "meta": {"command": "compare", "judge_model": "j2"},
        "with_skill": {
            "pass_rate": 0.4,
            "operational_pass_rate": 0.75,
            "cases": {"c1": {"pass_at_1": 1.0}, "c2": {"pass_at_1": 1.0}, "c3": {"pass_at_1": 0.0}},
        },
        # Only the new report has the operational rate, so this arm compares pass_rate.
        "without_skill": {"pass_rate": 0.2, "operational_pass_rate": 0.9, "cases": {"c1": {"pass_at_1": 0.0}}},
        "verdict": "skill helps",
        "pairwise": [{"case": "c1", "win_rate": 0.75}, {"case": "c9", "win_rate": 0.5}],
    }
    assert diff_reports(old, new) == [
        "setup  judge_model: j1 -> j2",
        "with_skill     50% -> 75%  (+25%)",
        "  c1: 50% -> 100%",
        "  c3: n/a -> 0%",
        "without_skill  20% -> 20%",
        "  c1: n/a -> 0%",
        "verdict        inconclusive -> skill helps",
        "preference     c1: win rate 25% -> 75%  (+50%)",
        "preference     c9: win rate n/a -> 50%",
    ]


def test_diff_error_messages() -> None:
    with pytest.raises(DiffError) as exc:
        diff_reports({"meta": {"command": "triggers"}}, {"meta": {"command": "compare"}})
    assert str(exc.value) == "cannot compare a 'triggers' report with a 'compare' report"
    with pytest.raises(DiffError) as exc:
        diff_reports({"meta": {"command": "calibrate"}}, {"meta": {"command": "calibrate"}})
    assert str(exc.value) == "diff supports triggers, compare, obey and route reports, not 'calibrate'"


def obeyed(artifact: str, with_rate: float, without_rate: float, verdict: str, cases: dict[str, float]) -> dict:
    return {
        "artifact": artifact,
        "obedience": with_rate,
        "with_artifact": {"cases": {name: {"pass_at_1": rate} for name, rate in cases.items()}},
        "without_artifact": {"operational_pass_rate": without_rate},
        "difference": {"value": with_rate - without_rate},
        "verdict": verdict,
    }


def test_obey_diff_lines() -> None:
    old = {
        "meta": {"command": "obey", "config_sha256": "aaa", "suite_sha256": "s", "allow_tools": []},
        "verdict": "no clear difference",
        "artifacts": [
            obeyed("CLAUDE.md", 0.5, 0.25, "no clear difference", {"branch": 0.0, "commit": 1.0}),
            obeyed(".claude/rules/old.md", 1.0, 1.0, "no clear difference", {}),
            obeyed(".claude/rules/same.md", 1.0, 0.0, "helps", {"one": 1.0}),
        ],
    }
    new = {
        "meta": {"command": "obey", "config_sha256": "bbb", "suite_sha256": "s", "allow_tools": ["Bash"]},
        "verdict": "helps",
        "artifacts": [
            obeyed("CLAUDE.md", 1.0, 0.25, "helps", {"branch": 1.0, "commit": 1.0, "push": 1.0}),
            obeyed(".claude/rules/same.md", 1.0, 0.0, "helps", {"one": 1.0}),
            obeyed(".claude/rules/new.md", 0.0, 0.5, "hurts", {}),
        ],
    }

    assert diff_reports(old, new) == [
        "setup  config_sha256: aaa -> bbb",
        "setup  allow_tools: [] -> ['Bash']",
        "verdict        no clear difference -> helps",
        "CLAUDE.md",
        "  obeyed         50% -> 100%  (+50%)",
        "  without it     25% -> 25%",
        "  difference     +25% -> +75%",
        "  verdict        no clear difference -> helps",
        "  branch: 0% -> 100%",
        "  push: n/a -> 100%",
        ".claude/rules/same.md",
        "  obeyed         100% -> 100%",
        "  without it     0% -> 0%",
        "  difference     +100% -> +100%",
        "  verdict        helps -> helps",
        "new artifact   .claude/rules/new.md  obeyed 0%, verdict hurts",
        "not in the new report  .claude/rules/old.md",
    ]


def test_obey_diff_goes_on_after_a_new_artifact_and_shows_a_difference_that_was_not_measured() -> None:
    was, now = obeyed("CLAUDE.md", 1.0, 0.25, "helps", {}), obeyed("CLAUDE.md", 1.0, 0.25, "helps", {})
    was["difference"] = None
    old = {"meta": {"command": "obey"}, "artifacts": [was]}
    new = {"meta": {"command": "obey"}, "artifacts": [obeyed(".claude/rules/new.md", 0.0, 0.5, "hurts", {}), now]}

    assert diff_reports(old, new)[2:] == [
        "CLAUDE.md",
        "  obeyed         100% -> 100%",
        "  without it     25% -> 25%",
        "  difference     n/a -> +75%",
        "  verdict        helps -> helps",
        "new artifact   .claude/rules/new.md  obeyed 0%, verdict hurts",
    ]


def test_obey_diff_of_reports_with_nothing_in_them() -> None:
    report = {"meta": {"command": "obey"}}

    assert diff_reports(report, report) == [
        "setup  unchanged (same configuration, suite, model and CLI)",
        "verdict        None -> None",
    ]


def routed(kind: str, target: str, prompt: str, rate: float | None) -> dict:
    return {"kind": kind, "target": target, "prompt": prompt, "rate": rate}


def test_route_diff_lines() -> None:
    long_prompt = "p" * 80
    old = {
        "meta": {"command": "route", "suite_sha256": "one"},
        "precision": 1.0,
        "recall": 0.5,
        "targets": [
            {"kind": "agent", "target": "helper", "precision": 1.0, "recall": 0.5},
            {"kind": "rule", "target": "aws.md", "precision": 1.0, "recall": 1.0},
        ],
        "prompts": [
            routed("agent", "helper", long_prompt, 0.0),
            routed("agent", "helper", "stable", 1.0),
            routed("rule", "aws.md", "stable", 1.0),
        ],
    }
    new = {
        "meta": {"command": "route", "suite_sha256": "two"},
        "precision": 0.75,
        "recall": 1.0,
        "targets": [
            {"kind": "agent", "target": "helper", "precision": 0.5, "recall": 1.0},
            {"kind": "rule", "target": "aws.md", "precision": 1.0, "recall": 1.0},
            {"kind": "agent", "target": "writer", "precision": None, "recall": 0.0},
        ],
        "prompts": [
            routed("agent", "helper", long_prompt, 1.0),
            routed("agent", "helper", "stable", 1.0),
            routed("rule", "aws.md", "stable", 1.0),
            routed("agent", "writer", "draft the notes", 0.0),
        ],
    }

    assert diff_reports(old, new) == [
        "setup  suite_sha256: one -> two",
        "precision  100% -> 75%  (-25%)",
        "recall     50% -> 100%  (+50%)",
        "agent helper  precision 100% -> 50%  (-50%)  recall 50% -> 100%  (+50%)",
        f"  rate 0% -> 100%  {'p' * 70}",
        "rule aws.md  precision 100% -> 100%  recall 100% -> 100%",
        "agent writer  precision n/a -> n/a  recall n/a -> 0%",
        "  new prompt  draft the notes",
    ]


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    (tmp_path / "sub").mkdir()
    (tmp_path / "evals").mkdir()
    (tmp_path / "a.txt").write_bytes(b"A")
    (tmp_path / "sub" / "b.txt").write_bytes(b"B")
    (tmp_path / "evals" / "c.yaml").write_bytes(b"C")
    return tmp_path


def _sha(*entries: bytes) -> str:
    return hashlib.sha256(b"".join(entries)).hexdigest()


def test_hashes_cover_path_and_content_with_separators(tree: Path) -> None:
    assert dir_hash(tree) == _sha(b"a.txt\0A\0", b"evals/c.yaml\0C\0", b"sub/b.txt\0B\0")
    assert tree_hash(tree, include_evals=False) == _sha(b"a.txt\0A\0", b"sub/b.txt\0B\0")
    assert tree_hash(tree, include_evals=True) == _sha(b"evals/c.yaml\0C\0")


def test_meta_timestamp_is_utc(tree: Path) -> None:
    assert build_meta("triggers", tree, [], "cli", n=1)["created_at"].endswith("+00:00")


def test_meta_records_the_whole_setup(tree: Path) -> None:
    from agent_config_evals import __version__
    from agent_config_evals.stream import RunRecord

    records = [RunRecord(model="m2"), RunRecord(model=""), RunRecord(model="m1"), RunRecord(model="m2")]
    meta = build_meta("compare", tree, records, "2.1.325 (Claude Code)", n=4, seed=7, neighbours=["z", "a"])
    created_at = meta.pop("created_at")
    assert meta == {
        "command": "compare",
        "agent_config_evals_version": __version__,
        "claude_cli": "2.1.325 (Claude Code)",
        "models": ["m1", "m2"],
        "skill_sha256": tree_hash(tree, include_evals=False),
        "evals_sha256": tree_hash(tree, include_evals=True),
        "neighbours": ["a", "z"],
        "memory_sha256": None,
        "n": 4,
        "seed": 7,
    }
    assert created_at.endswith("+00:00")


def test_diff_shows_a_changed_memory_between_neighbours_and_n() -> None:
    old = {"meta": {"command": "triggers", "neighbours": ["a"], "memory_sha256": None, "n": 3}, "prompts": []}
    new = {"meta": {"command": "triggers", "neighbours": ["b"], "memory_sha256": "abc", "n": 2}, "prompts": []}
    assert diff_reports(old, new)[:3] == [
        "setup  neighbours: ['a'] -> ['b']",
        "setup  memory_sha256: None -> abc",
        "setup  n: 3 -> 2",
    ]


def test_obey_diff_says_which_cases_are_gone_and_how_the_rate_without_the_file_moved() -> None:
    old = {
        "meta": {"command": "obey"},
        "artifacts": [obeyed("CLAUDE.md", 1.0, 0.5, "helps", {"kept": 1.0, "gone": 1.0})],
    }
    new = {"meta": {"command": "obey"}, "artifacts": [obeyed("CLAUDE.md", 1.0, 0.25, "helps", {"kept": 1.0})]}

    assert diff_reports(old, new)[2:] == [
        "CLAUDE.md",
        "  obeyed         100% -> 100%",
        "  without it     50% -> 25%  (-25%)",
        "  difference     +50% -> +75%",
        "  verdict        helps -> helps",
        "  gone: not in the new report",
    ]


@pytest.mark.parametrize(
    ("key", "was", "now"),
    [
        ("n", 1, 3),
        ("split", "dev", "test"),
        ("sandbox", True, False),
        ("suite_sha256", "a", "b"),
        ("claude_cli", "1", "2"),
    ],
)
def test_the_setup_of_a_run_on_a_configuration_includes_how_it_was_run(key: str, was: object, now: object) -> None:
    old, new = {"meta": {"command": "route", key: was}}, {"meta": {"command": "route", key: now}}

    assert diff_reports(old, new)[0] == f"setup  {key}: {was} -> {now}"


def test_route_diff_says_what_is_gone_and_what_changed_sides() -> None:
    def expecting(expected: bool, rate: float) -> dict:
        return routed("agent", "helper", "review this", rate) | {"expected": expected}

    old = {
        "meta": {"command": "route"},
        "targets": [
            {"kind": "agent", "target": "helper", "precision": 1.0, "recall": 1.0},
            {"kind": "agent", "target": "retired", "precision": 1.0, "recall": 1.0},
        ],
        "prompts": [
            expecting(True, 1.0),
            routed("agent", "helper", "dropped prompt", 1.0),
            routed("agent", "retired", "old prompt", 1.0),
        ],
    }
    new = {
        "meta": {"command": "route"},
        "targets": [
            {"kind": "agent", "target": "helper", "precision": 0.0, "recall": None},
            {"kind": "rule", "target": "helper", "precision": 1.0, "recall": 1.0},
        ],
        "prompts": [expecting(False, 1.0), routed("rule", "helper", "dropped prompt", 0.5)],
    }

    assert diff_reports(old, new)[3:] == [
        "agent helper  precision 100% -> 0%  (-100%)  recall 100% -> n/a",
        "  now should not reach it  rate 100% -> 100%  review this",
        "  not in the new report  dropped prompt",
        "rule helper  precision n/a -> 100%  recall n/a -> 100%",
        # The same words aimed at a rule are another prompt.
        "  new prompt  dropped prompt",
        "not in the new report  agent retired",
    ]


def test_route_diff_tells_a_prompt_that_changed_sides_from_one_whose_rate_moved() -> None:
    def expecting(prompt: str, expected: bool, rate: float) -> dict:
        return routed("agent", "helper", prompt, rate) | {"expected": expected}

    target = {"kind": "agent", "target": "helper", "precision": 1.0, "recall": 1.0}
    old = {
        "meta": {"command": "route"},
        "targets": [target],
        "prompts": [expecting("review this", True, 0.5), expecting("write the notes", False, 0.25)],
    }
    new = {
        "meta": {"command": "route"},
        "targets": [target],
        "prompts": [expecting("review this", True, 1.0), expecting("write the notes", True, 0.25)],
    }

    assert diff_reports(old, new)[4:] == [
        "  rate 50% -> 100%  review this",
        "  now should reach it  rate 25% -> 25%  write the notes",
    ]


def test_a_prompt_asked_twice_of_a_target_is_not_a_new_prompt() -> None:
    report = {
        "meta": {"command": "route"},
        "targets": [{"kind": "agent", "target": "helper", "precision": 1.0, "recall": 1.0}],
        "prompts": [routed("agent", "helper", "review this", 1.0)] * 2,
    }

    assert diff_reports(report, report)[3:] == ["agent helper  precision 100% -> 100%  recall 100% -> 100%"]
