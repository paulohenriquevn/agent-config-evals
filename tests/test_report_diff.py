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
    assert str(exc.value) == "diff supports triggers and compare reports, not 'calibrate'"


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
