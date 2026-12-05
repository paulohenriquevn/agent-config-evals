from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from agent_config_evals.cli import main
from agent_config_evals.spec import load_cases, load_triggers, validate

TRIGGERS = [
    {"prompt": "What is the zebra-77 code?", "should_trigger": True},
    {"prompt": "How many stripes does a zebra have?", "should_trigger": False},
    {"prompt": "Explain zebra-77 to me.", "should_trigger": True, "split": "test"},
    {"prompt": "What does HTTP 404 mean?", "should_trigger": False, "split": "test"},
]


def _triggers(skill_dir: Path, items: list[dict]) -> None:
    (skill_dir / "evals" / "triggers.yaml").write_text(yaml.safe_dump(items))


def _case(skill_dir: Path, name: str, prompt: str, split: str | None = None) -> None:
    data: dict = {"prompt": prompt, "checks": [{"contains": "ZEBRA-OK-4419"}]}
    if split:
        data["split"] = split
    path = skill_dir / "evals" / "cases" / name / "outcome.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data))


def _no_claude(tmp_path: Path) -> list[str]:
    return ["--claude-bin", str(tmp_path / "no-claude"), "--out", str(tmp_path / "runs")]


def _reports(tmp_path: Path, command: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((tmp_path / "runs").glob(f"*-{command}/{command}.json"))]


def test_split_defaults_to_dev_and_is_read_from_the_files(skill_dir: Path) -> None:
    _triggers(skill_dir, TRIGGERS)
    _case(skill_dir, "final", "What is zebra-78?", split="test")
    assert validate(skill_dir) == []
    assert [t.split for t in load_triggers(skill_dir)] == ["dev", "dev", "test", "test"]
    assert {c.name: c.split for c in load_cases(skill_dir)} == {"example": "dev", "final": "test"}


def test_validate_needs_both_kinds_of_trigger_in_each_split(skill_dir: Path) -> None:
    # Precision needs a negative and recall a positive, in the set that is measured.
    _triggers(skill_dir, TRIGGERS[:3])
    issues = validate(skill_dir)
    assert [(i.field, "test" in i.message) for i in issues] == [("should_trigger", True)]


def test_validate_rejects_an_unknown_split(skill_dir: Path) -> None:
    _triggers(skill_dir, [*TRIGGERS[:2], {"prompt": "zebra?", "should_trigger": True, "split": "holdout"}])
    _case(skill_dir, "final", "What is zebra-78?", split="final")
    fields = [i.field for i in validate(skill_dir)]
    assert "[2].split" in fields and "split" in fields


def test_validate_rejects_the_same_prompt_in_dev_and_test(skill_dir: Path) -> None:
    # A prompt in both sets leaks the test set into development; case and spacing do not make it new.
    _triggers(
        skill_dir, [*TRIGGERS, {"prompt": "  what is the ZEBRA-77 code? ", "should_trigger": True, "split": "test"}]
    )
    _case(skill_dir, "final", "What is the zebra-77 code?", split="test")
    _case(skill_dir, "dev-copy", "what is the zebra-77 code?")
    messages = [i.message for i in validate(skill_dir)]
    assert sum("both dev and test" in m for m in messages) == 2


def test_runs_use_the_dev_split_unless_asked(skill_dir: Path, tmp_path: Path) -> None:
    _triggers(skill_dir, TRIGGERS)
    _case(skill_dir, "final", "What is zebra-78?", split="test")

    main(["triggers", str(skill_dir), "-n", "1", *_no_claude(tmp_path)])
    main(["compare", str(skill_dir), "-n", "1", *_no_claude(tmp_path)])
    (triggers,) = _reports(tmp_path, "triggers")
    (compare,) = _reports(tmp_path, "compare")
    assert [p["prompt"] for p in triggers["prompts"]] == [t["prompt"] for t in TRIGGERS[:2]]
    assert {r["case"] for r in compare["with_skill"]["runs"]} == {"example"}
    assert (triggers["meta"]["split"], compare["meta"]["split"]) == ("dev", "dev")

    main(["compare", str(skill_dir), "-n", "1", "--split", "all", *_no_claude(tmp_path)])
    assert {r["case"] for r in _reports(tmp_path, "compare")[-1]["with_skill"]["runs"]} == {"example", "final"}


def test_a_split_with_nothing_in_it_is_a_usage_error(
    skill_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["compare", str(skill_dir), "--split", "test", *_no_claude(tmp_path)]) == 2
    assert "no cases in split 'test'" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_each_look_at_the_test_set_is_counted(
    skill_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _case(skill_dir, "final", "What is zebra-78?", split="test")
    run = ["compare", str(skill_dir), "-n", "1", "--split", "test", *_no_claude(tmp_path)]

    main(run)
    # Editing a dev case changes the evals but not the test set, so it does not reset the count.
    _case(skill_dir, "example", "What is the zebra-77 code, again?")
    main(run)
    main(["compare", str(skill_dir), "-n", "1", *_no_claude(tmp_path)])  # dev only: not a look at the test set

    reports = _reports(tmp_path, "compare")
    assert [r["meta"]["test_exposures_before"] for r in reports] == [0, 1, None]
    assert reports[0]["meta"]["test_set_sha256"] == reports[1]["meta"]["test_set_sha256"]
    assert reports[2]["meta"]["test_set_sha256"] is None
    assert "1 earlier report(s)" in capsys.readouterr().err


def test_diff_names_a_change_of_split(skill_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _case(skill_dir, "final", "What is zebra-78?", split="test")
    main(["compare", str(skill_dir), "-n", "1", *_no_claude(tmp_path)])
    main(["compare", str(skill_dir), "-n", "1", "--split", "all", *_no_claude(tmp_path)])
    old, new = sorted((tmp_path / "runs").glob("*-compare/compare.json"))
    capsys.readouterr()
    main(["diff", str(old), str(new)])
    assert "split: dev -> all" in capsys.readouterr().out


def test_reports_written_in_the_same_second_do_not_overwrite_each_other(skill_dir: Path, tmp_path: Path) -> None:
    for _ in range(3):
        main(["compare", str(skill_dir), "-n", "1", *_no_claude(tmp_path)])
    assert len(_reports(tmp_path, "compare")) == 3
