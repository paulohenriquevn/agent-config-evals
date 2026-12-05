from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from agent_config_evals.cli import main
from agent_config_evals.spec import read_frontmatter, validate


def test_new_creates_skill_with_evals(tmp_path: Path) -> None:
    code = main(["new", "demo", "--description", "Use when the user asks for a demo.", "--dir", str(tmp_path)])

    assert code == 0
    meta = read_frontmatter(tmp_path / "demo" / "SKILL.md")
    assert meta == {"name": "demo", "description": "Use when the user asks for a demo."}
    triggers = yaml.safe_load((tmp_path / "demo" / "evals" / "triggers.yaml").read_text())
    assert {t["should_trigger"] for t in triggers} == {True, False}
    assert (tmp_path / "demo" / "evals" / "cases" / "example" / "outcome.yaml").is_file()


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
    path = skill_dir / "evals" / "cases" / "example" / "outcome.yaml"
    path.write_text(yaml.safe_dump({"checks": [{"contains": "x"}]}))
    issues = validate(skill_dir)
    assert any(i.file == str(path) and i.field == "prompt" for i in issues)


def test_validate_rejects_unknown_check(skill_dir: Path) -> None:
    path = skill_dir / "evals" / "cases" / "example" / "outcome.yaml"
    path.write_text(yaml.safe_dump({"prompt": "p", "checks": [{"equals": "x"}]}))
    issues = validate(skill_dir)
    assert any("unknown check type 'equals'" in i.message for i in issues)


def test_validate_rejects_invalid_regex(skill_dir: Path) -> None:
    path = skill_dir / "evals" / "cases" / "example" / "outcome.yaml"
    path.write_text(yaml.safe_dump({"prompt": "p", "checks": [{"regex": "("}]}))
    assert any("invalid regex" in i.message for i in validate(skill_dir))


def _write_case(skill_dir: Path, **fields: object) -> Path:
    case = {
        "prompt": "What is the zebra-77 code?",
        "checks": [{"contains": "ZEBRA-OK-4419"}, {"not_contains": "not sure"}],
    }
    case.update(fields)
    path = skill_dir / "evals" / "cases" / "example" / "outcome.yaml"
    path.write_text(yaml.safe_dump(case))
    return path


def test_validate_accepts_known_answers_that_the_checks_tell_apart(skill_dir: Path) -> None:
    _write_case(
        skill_dir,
        known_good="The code is ZEBRA-OK-4419.",
        known_bad=["I am not sure.", "ZEBRA-OK-4419, but I am not sure."],
    )
    assert validate(skill_dir) == []


def test_validate_reports_known_good_that_fails_a_check(skill_dir: Path) -> None:
    # The checks would fail a correct answer, so every run of this case is graded wrong.
    _write_case(skill_dir, known_good="zebra-ok-4419")
    issues = [i for i in validate(skill_dir) if i.field == "known_good"]
    assert len(issues) == 1 and "checks[0]" in issues[0].message


def test_validate_reports_known_bad_that_passes_every_check(skill_dir: Path) -> None:
    # Nothing in the checks rejects this wrong answer, so the case cannot fail it.
    _write_case(skill_dir, known_bad=["The code is ZEBRA-OK-4419 for every service."])
    assert [i.field for i in validate(skill_dir)] == ["known_bad[0]"]


def test_validate_leaves_known_bad_to_the_rubric_and_says_so(
    skill_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_case(
        skill_dir,
        checks=[{"contains": "ZEBRA-OK-4419"}, {"rubric": "Says the service is healthy."}],
        known_good="ZEBRA-OK-4419: healthy.",
        known_bad=["ZEBRA-OK-4419: the service is down."],
    )
    assert validate(skill_dir) == []
    assert main(["validate", str(skill_dir)]) == 0
    out = capsys.readouterr().out
    assert "1 known_bad answer(s) pass every offline check and rely on a rubric" in out


def test_validate_rejects_unknown_case_keys(skill_dir: Path) -> None:
    # A typo such as known_god would otherwise switch the offline check off without a word.
    _write_case(skill_dir, known_god="ZEBRA-OK-4419")
    issues = validate(skill_dir)
    assert [i.field for i in issues] == ["known_god"]
    assert "unknown key" in issues[0].message


@pytest.mark.parametrize(
    ("key", "value"), [("known_good", ""), ("known_good", 3), ("known_bad", "one answer"), ("known_bad", [""])]
)
def test_validate_rejects_malformed_known_answers(skill_dir: Path, key: str, value: object) -> None:
    _write_case(skill_dir, **{key: value})
    assert any(i.field.startswith(key) for i in validate(skill_dir))


def test_validate_summarizes_known_answer_coverage(skill_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write_case(skill_dir, known_good="ZEBRA-OK-4419", known_bad=["not sure"])
    other = skill_dir / "evals" / "cases" / "other" / "outcome.yaml"
    other.parent.mkdir()
    other.write_text(yaml.safe_dump({"prompt": "p", "checks": [{"contains": "x"}]}))
    assert main(["validate", str(skill_dir)]) == 0
    out = capsys.readouterr().out
    assert "known answers: 1 of 2 case(s) have known_good; 1 known_bad answer(s) checked offline" in out


@pytest.mark.parametrize(
    "description",
    [
        r"Use for paths like C:\temp\new files",
        "Use for tab\\t and backslash \\ text",
        'Use when the user says "ship it"',
        "Use for line one\nand line two",
        "Use para revisão de código",
    ],
)
def test_new_keeps_the_description_exactly(tmp_path: Path, description: str) -> None:
    assert main(["new", "demo", "--description", description, "--dir", str(tmp_path)]) == 0
    text = (tmp_path / "demo" / "SKILL.md").read_text(encoding="utf-8")
    frontmatter = yaml.safe_load(text.split("---")[1])
    assert frontmatter["description"] == description
    assert read_frontmatter(tmp_path / "demo" / "SKILL.md")["description"] == description


def test_new_skill_file_text(tmp_path: Path) -> None:
    from agent_config_evals.scaffold import new_skill

    skill_dir = new_skill(tmp_path, "code-review-pt", "Use para revisão de código")
    assert (skill_dir / "SKILL.md").read_text(encoding="utf-8") == (
        '---\nname: code-review-pt\ndescription: "Use para revisão de código"\n---\n\n# Code review pt\n\n'
        "Write what the skill does, step by step. Keep it short: every line here is loaded\n"
        "into the model's context each time the skill fires.\n"
    )


def test_new_skill_errors(tmp_path: Path) -> None:
    from agent_config_evals.scaffold import ScaffoldError, new_skill

    with pytest.raises(ScaffoldError) as exc:
        new_skill(tmp_path, "demo", "  ")
    assert str(exc.value) == "the description cannot be empty: it is what makes the skill trigger"
    new_skill(tmp_path, "demo", "d")
    with pytest.raises(ScaffoldError) as exc:
        new_skill(tmp_path, "demo", "d")
    assert str(exc.value) == f"{tmp_path / 'demo'} already exists"
