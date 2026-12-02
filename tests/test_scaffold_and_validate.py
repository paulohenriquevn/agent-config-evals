from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from skill_evals.cli import main
from skill_evals.spec import read_frontmatter, validate


def test_new_creates_skill_with_evals(tmp_path: Path) -> None:
    code = main(["new", "demo", "--description", "Use when the user asks for a demo.", "--dir", str(tmp_path)])

    assert code == 0
    meta = read_frontmatter(tmp_path / "demo" / "SKILL.md")
    assert meta == {"name": "demo", "description": "Use when the user asks for a demo."}
    triggers = yaml.safe_load((tmp_path / "demo" / "evals" / "triggers.yaml").read_text())
    assert {t["should_trigger"] for t in triggers} == {True, False}
    assert (tmp_path / "demo" / "evals" / "cases" / "example" / "case.yaml").is_file()


def test_validate_accepts_generated_skill(skill_dir: Path) -> None:
    assert validate(skill_dir) == []
    assert main(["validate", str(skill_dir)]) == 0


@pytest.mark.parametrize("name", ["Demo", "my_skill", "-demo", "demo--x", "a" * 65])
def test_new_rejects_invalid_name(tmp_path: Path, name: str, capsys: pytest.CaptureFixture[str]) -> None:
    # "--" lets a name that starts with a hyphen reach the validator instead of argparse.
    code = main(["new", "--description", "Use when.", "--dir", str(tmp_path), "--", name])

    assert code == 2
    assert "kebab-case" in capsys.readouterr().err
    assert not (tmp_path / name).exists()


def test_new_refuses_to_overwrite(skill_dir: Path) -> None:
    assert main(["new", "demo", "--description", "Use when.", "--dir", str(skill_dir.parent)]) == 2


def _fields(skill_dir: Path) -> set[str]:
    return {issue.field for issue in validate(skill_dir)}


def test_validate_reports_missing_name(skill_dir: Path) -> None:
    md = skill_dir / "SKILL.md"
    md.write_text(md.read_text().replace("name: demo\n", ""))
    assert "name" in _fields(skill_dir)
    assert main(["validate", str(skill_dir)]) == 1


def test_validate_reports_name_not_matching_directory(skill_dir: Path) -> None:
    md = skill_dir / "SKILL.md"
    md.write_text(md.read_text().replace("name: demo", "name: other"))
    issues = validate(skill_dir)
    assert any(i.field == "name" and "directory" in i.message for i in issues)


def test_validate_reports_missing_negative_trigger(skill_dir: Path) -> None:
    path = skill_dir / "evals" / "triggers.yaml"
    path.write_text(yaml.safe_dump([{"prompt": "do the demo", "should_trigger": True}]))
    issues = validate(skill_dir)
    assert any(i.file == str(path) and "should_trigger: false" in i.message for i in issues)


def test_validate_reports_missing_positive_trigger(skill_dir: Path) -> None:
    path = skill_dir / "evals" / "triggers.yaml"
    path.write_text(yaml.safe_dump([{"prompt": "unrelated", "should_trigger": False}]))
    assert any("should_trigger: true" in i.message for i in validate(skill_dir))


def test_validate_reports_case_without_prompt(skill_dir: Path) -> None:
    path = skill_dir / "evals" / "cases" / "example" / "case.yaml"
    path.write_text(yaml.safe_dump({"checks": [{"contains": "x"}]}))
    issues = validate(skill_dir)
    assert any(i.file == str(path) and i.field == "prompt" for i in issues)


def test_validate_rejects_unknown_check(skill_dir: Path) -> None:
    path = skill_dir / "evals" / "cases" / "example" / "case.yaml"
    path.write_text(yaml.safe_dump({"prompt": "p", "checks": [{"equals": "x"}]}))
    issues = validate(skill_dir)
    assert any("unknown check type 'equals'" in i.message for i in issues)


def test_validate_rejects_invalid_regex(skill_dir: Path) -> None:
    path = skill_dir / "evals" / "cases" / "example" / "case.yaml"
    path.write_text(yaml.safe_dump({"prompt": "p", "checks": [{"regex": "("}]}))
    assert any("invalid regex" in i.message for i in validate(skill_dir))
