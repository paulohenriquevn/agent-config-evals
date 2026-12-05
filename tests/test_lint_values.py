"""The exact issues `lint` reports, at the edges of each limit."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from agent_config_evals.lint import DESCRIPTION_MAX_CHARS, LintIssue, budget_summary, find_skills, lint, similarity
from agent_config_evals.spec import Skill, SpecError, read_frontmatter_lenient, read_skill_definition

from .test_lint import write_skill


def test_a_root_that_is_itself_a_skill(tmp_path: Path) -> None:
    root = write_skill(tmp_path, "solo", "Use when testing a single root.")
    skills, issues = find_skills([root])
    assert ([s.name for s in skills], issues) == (["solo"], [])


def test_frontmatter_issues_keep_going_and_say_why(tmp_path: Path) -> None:
    for name in ("a-broken", "b-broken"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "SKILL.md").write_text("no frontmatter\n")
    write_skill(tmp_path, "c-colon", "Use when: the value has a colon")
    write_skill(tmp_path, "d-good", "Use when everything is fine.")
    skills, issues = find_skills([tmp_path])

    errors = []
    for name in ("a-broken", "b-broken"):
        with pytest.raises(SpecError) as exc:
            read_skill_definition(tmp_path / name)
        errors.append(LintIssue("error", "frontmatter", str(exc.value)))
    _, strict_error = read_frontmatter_lenient(tmp_path / "c-colon" / "SKILL.md")
    assert strict_error
    colon_warning = LintIssue(
        "warning",
        "frontmatter-yaml",
        f"{tmp_path / 'c-colon' / 'SKILL.md'}: Claude Code reads it, strict YAML parsers do not ({strict_error}); "
        "quote the value",
    )
    assert [s.name for s in skills] == ["c-colon", "d-good"]
    assert issues == [*errors, colon_warning]


def test_terms_shorter_than_three_letters_are_ignored() -> None:
    assert similarity("api", "api") == 1.0
    assert similarity("go", "go") == 0.0


def test_similarity_is_the_cosine_of_term_counts() -> None:
    # alpha=2, beta=1 against alpha=1, gamma=1: dot 2, norms sqrt(5) and sqrt(2).
    assert similarity("alpha alpha beta", "alpha gamma") == pytest.approx(2 / math.sqrt(10))
    # alpha=2, beta=1 against alpha=3, gamma=1: dot 6, norms sqrt(5) and sqrt(10).
    assert similarity("alpha alpha beta", "alpha alpha alpha gamma") == pytest.approx(6 / math.sqrt(50))


def skill(name: str, description: str, path: str = "") -> Skill:
    return Skill(name, description, Path(path or f"/skills/{name}"))


def test_duplicate_names_point_at_the_first_definition() -> None:
    skills = [skill("x", "one", "/a/x"), skill("x", "two", "/b/x"), skill("x", "three", "/c/x")]
    assert [i for i in lint(skills) if i.code == "duplicate-name"] == [
        LintIssue("error", "duplicate-name", "x: defined in /a/x and /b/x"),
        LintIssue("error", "duplicate-name", "x: defined in /a/x and /c/x"),
    ]


def test_description_length_limit_is_inclusive() -> None:
    at_limit = skill("at", "a" * DESCRIPTION_MAX_CHARS)
    over = skill("over", "b" * (DESCRIPTION_MAX_CHARS + 1))
    assert lint([at_limit], budget=10_000) == []
    assert lint([over], budget=10_000) == [
        LintIssue(
            "error", "description-length", f"over: {DESCRIPTION_MAX_CHARS + 1} chars, limit {DESCRIPTION_MAX_CHARS}"
        )
    ]


def test_budget_is_inclusive() -> None:
    skills = [skill("one", "q" * 6), skill("two", "z" * 4)]
    assert lint(skills, budget=10) == []
    assert lint(skills, budget=9) == [
        LintIssue(
            "error",
            "description-budget",
            "2 descriptions total 10 chars, over the budget of 9; some may never reach the model",
        )
    ]
    assert budget_summary(skills, 9) == "2 skills, descriptions 10 / 9 chars"


def test_overlap_threshold_is_inclusive_and_lists_eight_shared_terms() -> None:
    shared = "alpha bravo charlie delta echoes foxtrot golfer hotel india"
    a, b = skill("a", "aardvark " + shared), skill("b", "abacus " + shared)
    score = similarity(a.description, b.description)
    assert lint([a, b], overlap=score) == [
        LintIssue(
            "warning",
            "trigger-overlap",
            f"a ~ b: similarity {score:.2f}; shared: alpha, bravo, charlie, delta, echoes, foxtrot, golfer, hotel",
        )
    ]
    assert lint([a, b], overlap=score + 0.01) == []
