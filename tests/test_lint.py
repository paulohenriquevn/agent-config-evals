from __future__ import annotations

from pathlib import Path

import pytest

from agent_config_evals.cli import main
from agent_config_evals.lint import find_skills, lint, similarity
from agent_config_evals.spec import Skill


def write_skill(root: Path, name: str, description: str) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n\nBody.\n")
    return d


def codes(issues) -> list[str]:
    return [i.code for i in issues]


def test_lint_accepts_distinct_short_descriptions(tmp_path: Path) -> None:
    write_skill(tmp_path, "release-notes", "Use when drafting release notes from merged pull requests.")
    write_skill(tmp_path, "sql-review", "Use when reviewing a Postgres migration for locking problems.")
    skills, issues = find_skills([tmp_path])
    assert len(skills) == 2
    assert issues + lint(skills) == []
    assert main(["lint", str(tmp_path)]) == 0


def test_lint_reports_description_over_1024_chars(tmp_path: Path) -> None:
    write_skill(tmp_path, "long", "Use when " + "x" * 1100)
    skills, _ = find_skills([tmp_path])
    assert "description-length" in codes(lint(skills))
    assert main(["lint", str(tmp_path)]) == 1


def test_lint_reports_total_over_budget(tmp_path: Path) -> None:
    for i in range(3):
        write_skill(tmp_path, f"s{i}", f"Use when topic {i} " + "word " * 100)
    skills, _ = find_skills([tmp_path])
    assert "description-budget" not in codes(lint(skills, budget=10_000, overlap=1.1))
    assert "description-budget" in codes(lint(skills, budget=1_000, overlap=1.1))


def test_lint_reports_overlapping_descriptions(tmp_path: Path) -> None:
    write_skill(tmp_path, "sandbox-next", "Use when building Cloudflare sandbox apps on the next preview SDK.")
    write_skill(tmp_path, "sandbox-stable", "Use when building Cloudflare sandbox apps on the stable SDK.")
    write_skill(tmp_path, "release-notes", "Use when drafting release notes from merged pull requests.")
    skills, _ = find_skills([tmp_path])
    overlaps = [i for i in lint(skills) if i.code == "trigger-overlap"]
    assert len(overlaps) == 1
    assert "sandbox-next ~ sandbox-stable" in overlaps[0].message
    # A warning alone keeps the exit code at 0 unless --strict is given.
    assert main(["lint", str(tmp_path)]) == 0
    assert main(["lint", "--strict", str(tmp_path)]) == 1


def test_lint_reports_duplicate_names(tmp_path: Path) -> None:
    a = write_skill(tmp_path / "a", "demo", "Use when one.")
    b = write_skill(tmp_path / "b", "demo", "Use when two.")
    assert "duplicate-name" in codes(lint([Skill("demo", "Use when one.", a), Skill("demo", "Use when two.", b)]))


def test_lint_reports_unreadable_frontmatter(tmp_path: Path) -> None:
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "SKILL.md").write_text("no frontmatter\n")
    _, issues = find_skills([tmp_path])
    assert codes(issues) == ["frontmatter"]


def test_lint_without_skills_is_usage_error(tmp_path: Path) -> None:
    assert main(["lint", str(tmp_path)]) == 2


def test_similarity_ignores_stopwords() -> None:
    assert similarity("Use when the user asks", "Use when you ask") == 0.0
    assert similarity("deploy kubernetes cluster", "deploy kubernetes cluster") == pytest.approx(1.0)


def test_lint_reads_unquoted_colon_like_claude_code(tmp_path: Path) -> None:
    write_skill(tmp_path, "issues", "Use when you file an issue. Free-form syntax: describe the finding.")
    skills, issues = find_skills([tmp_path])
    assert skills[0].description == "Use when you file an issue. Free-form syntax: describe the finding."
    assert codes(issues) == ["frontmatter-yaml"]
    assert issues[0].severity == "warning"
