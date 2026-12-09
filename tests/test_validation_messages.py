"""Each problem `validate` reports names the file, the field and what is wrong; these tests pin all three."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from agent_config_evals.spec import (
    Check,
    OutcomeCase,
    SpecError,
    deterministic_check_passes,
    known_answer_coverage,
    load_cases,
    load_skill,
    load_triggers,
    read_frontmatter,
    read_frontmatter_lenient,
    read_skill_definition,
    validate,
)

CHECK_TYPES = (
    "contains, not_contains, regex, not_regex, rubric, command, not_command, tool, not_tool, file_exists, file_regex, "
    "file_command"
)
CASE_KEYS = "prompt, checks, preference, reference, known_good, known_bad, split"
CASE = "evals/cases/example/outcome.yaml"
TRIGGERS = "evals/triggers.yaml"


def issues(skill_dir: Path) -> list[tuple[str, str, str]]:
    """The issues with paths made relative to the skill, so the expected values read like the CLI output."""
    root = f"{skill_dir}/"
    return [(i.file.replace(root, ""), i.field, i.message.replace(root, "<skill>/")) for i in validate(skill_dir)]


def write_skill_md(skill_dir: Path, text: str) -> None:
    (skill_dir / "SKILL.md").write_text(text)


def write_triggers(skill_dir: Path, items: Any) -> None:
    (skill_dir / "evals" / "triggers.yaml").write_text(yaml.safe_dump(items))


def write_case(skill_dir: Path, data: Any, name: str = "example") -> None:
    path = skill_dir / "evals" / "cases" / name / "outcome.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else yaml.safe_dump(data))


# --- SKILL.md ------------------------------------------------------------------------------------


def test_missing_skill_md(skill_dir: Path) -> None:
    (skill_dir / "SKILL.md").unlink()
    assert issues(skill_dir) == [("SKILL.md", "file", "SKILL.md not found")]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("# no frontmatter\n", "<skill>/SKILL.md: missing frontmatter (the file must start with '---')"),
        ("---\nname: demo\n", "<skill>/SKILL.md: frontmatter is not closed with '---'"),
        ("---\n- a\n- b\n---\n", "<skill>/SKILL.md: frontmatter must be a mapping"),
    ],
)
def test_broken_frontmatter(skill_dir: Path, text: str, message: str) -> None:
    write_skill_md(skill_dir, text)
    assert issues(skill_dir) == [("SKILL.md", "frontmatter", message)]


@pytest.mark.parametrize(
    ("frontmatter", "expected"),
    [
        ("description: d", [("SKILL.md", "name", "missing")]),
        (
            "name: Demo_Skill\ndescription: d",
            [("SKILL.md", "name", "'Demo_Skill' must be kebab-case, at most 64 characters")],
        ),
        ("name: other\ndescription: d", [("SKILL.md", "name", "'other' must match the directory name 'demo'")]),
        ("name: demo", [("SKILL.md", "description", "missing")]),
    ],
)
def test_name_and_description(skill_dir: Path, frontmatter: str, expected: list[tuple[str, str, str]]) -> None:
    write_skill_md(skill_dir, f"---\n{frontmatter}\n---\nbody\n")
    assert issues(skill_dir) == expected


# --- triggers.yaml -------------------------------------------------------------------------------


def test_missing_triggers(skill_dir: Path) -> None:
    (skill_dir / TRIGGERS).unlink()
    assert issues(skill_dir) == [(TRIGGERS, "file", "triggers.yaml not found")]


def test_triggers_that_are_not_yaml(skill_dir: Path) -> None:
    (skill_dir / TRIGGERS).write_text("- prompt: [unclosed\n")
    ((file, field, message),) = issues(skill_dir)
    assert (file, field) == (TRIGGERS, "yaml")
    assert message.startswith(f"<skill>/{TRIGGERS}: not valid YAML: ")


@pytest.mark.parametrize("content", [{"prompt": "p"}, []])
def test_triggers_root_must_be_a_non_empty_list(skill_dir: Path, content: Any) -> None:
    write_triggers(skill_dir, content)
    assert issues(skill_dir) == [(TRIGGERS, "root", "must be a non-empty list of {prompt, should_trigger}")]


def test_each_trigger_item_is_checked(skill_dir: Path) -> None:
    write_triggers(
        skill_dir,
        [
            {"prompt": "p", "should_trigger": True, "split": "holdout"},
            "a bare string",
            {"prompt": "  ", "should_trigger": False},
            {"should_trigger": True},
            {"prompt": "q", "should_trigger": "yes"},
            {"prompt": "r", "should_trigger": True, "owner": "other"},
            {"prompt": "s", "should_trigger": False, "owner": "Bad Name"},
            {"prompt": "t", "should_trigger": False, "owner": 7},
            {"prompt": "u", "should_trigger": False, "owner": "fine-name"},
        ],
    )
    assert issues(skill_dir) == [
        (TRIGGERS, "[0].split", "must be one of dev, test"),
        (TRIGGERS, "[1].prompt", "missing"),
        (TRIGGERS, "[2].prompt", "missing"),
        (TRIGGERS, "[3].prompt", "missing"),
        (TRIGGERS, "[4].should_trigger", "must be true or false"),
        (TRIGGERS, "[5].owner", "only makes sense with should_trigger: false"),
        (TRIGGERS, "[6].owner", "must be the kebab-case name of another skill"),
        (TRIGGERS, "[7].owner", "must be the kebab-case name of another skill"),
    ]


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        (
            [{"prompt": "a", "should_trigger": True}],
            [(TRIGGERS, "should_trigger", "needs at least one case with should_trigger: false")],
        ),
        (
            [{"prompt": "a", "should_trigger": False}],
            [(TRIGGERS, "should_trigger", "needs at least one case with should_trigger: true")],
        ),
        (
            [
                {"prompt": "a", "should_trigger": True},
                {"prompt": "b", "should_trigger": False},
                {"prompt": "c", "should_trigger": False, "split": "test"},
            ],
            [(TRIGGERS, "should_trigger", "split 'test' needs at least one case with should_trigger: true")],
        ),
        (
            [
                {"prompt": "a", "should_trigger": True, "split": "test"},
                {"prompt": "b", "should_trigger": False, "split": "test"},
            ],
            [],
        ),
    ],
)
def test_each_split_needs_both_kinds_of_prompt(
    skill_dir: Path, items: list[dict[str, Any]], expected: list[tuple[str, str, str]]
) -> None:
    write_triggers(skill_dir, items)
    assert issues(skill_dir) == expected


def test_a_trigger_prompt_in_both_splits(skill_dir: Path) -> None:
    write_triggers(
        skill_dir,
        [
            {"prompt": "Same Prompt", "should_trigger": True},
            {"prompt": "b", "should_trigger": False},
            {"prompt": "same  prompt", "should_trigger": True, "split": "test"},
            {"prompt": "c", "should_trigger": False, "split": "test"},
        ],
    )
    assert issues(skill_dir) == [(TRIGGERS, "prompt", "'same prompt' is in both dev and test")]


# --- cases ---------------------------------------------------------------------------------------


def test_no_cases(skill_dir: Path) -> None:
    (skill_dir / CASE).unlink()
    assert issues(skill_dir) == [("evals/cases", "cases", "needs at least one <case-name>/outcome.yaml")]


def test_case_that_is_not_yaml_or_not_a_mapping(skill_dir: Path) -> None:
    write_case(skill_dir, "prompt: [unclosed\n")
    write_case(skill_dir, ["a list"], name="listed")
    found = issues(skill_dir)
    assert found[0][:2] == (CASE, "yaml")
    assert found[0][2].startswith(f"<skill>/{CASE}: not valid YAML: ")
    assert found[1:] == [("evals/cases/listed/outcome.yaml", "root", "must be a mapping with prompt and checks")]


def test_each_case_field_is_checked(skill_dir: Path) -> None:
    write_case(
        skill_dir,
        {
            "prompt": " ",
            "checks": [{"contains": "x"}],
            "colour": "blue",
            "split": "holdout",
            "preference": "",
            "reference": 3,
            "known_good": "  ",
            "known_bad": "not a list",
        },
    )
    assert issues(skill_dir) == [
        (CASE, "colour", f"unknown key, expected one of {CASE_KEYS}"),
        (CASE, "prompt", "missing"),
        (CASE, "split", "must be one of dev, test"),
        (CASE, "preference", "must be a non-empty string"),
        (CASE, "reference", "must be a non-empty string"),
        (CASE, "known_good", "must be a non-empty string"),
        (CASE, "known_bad", "must be a non-empty list of answers"),
    ]


def test_known_bad_entries(skill_dir: Path) -> None:
    write_case(skill_dir, {"prompt": "p", "checks": [{"contains": "x"}], "known_bad": []}, name="empty")
    write_case(skill_dir, {"prompt": "q", "checks": [{"contains": "x"}], "known_bad": ["no", " ", 4]})
    assert issues(skill_dir) == [
        ("evals/cases/empty/outcome.yaml", "known_bad", "must be a non-empty list of answers"),
        (CASE, "known_bad[1]", "must be a non-empty string"),
        (CASE, "known_bad[2]", "must be a non-empty string"),
    ]


@pytest.mark.parametrize(
    ("checks", "expected"),
    [
        (None, [(CASE, "checks", "needs at least one check")]),
        ([], [(CASE, "checks", "needs at least one check")]),
        (["contains"], [(CASE, "checks[0]", f"must be a single-key mapping, one of {CHECK_TYPES}")]),
        (
            [{"contains": "a", "regex": "b"}],
            [(CASE, "checks[0]", f"must be a single-key mapping, one of {CHECK_TYPES}")],
        ),
        (
            [{"contains": "a"}, {"matches": "b"}],
            [(CASE, "checks[1]", f"unknown check type 'matches', expected one of {CHECK_TYPES}")],
        ),
        ([{"contains": " "}], [(CASE, "checks[0].contains", "must be a non-empty string")]),
        ([{"rubric": 5}], [(CASE, "checks[0].rubric", "must be a non-empty string")]),
        (
            [{"not_regex": "a("}],
            [(CASE, "checks[0].not_regex", "invalid regex: missing ), unterminated subpattern at position 1")],
        ),
        ([{"regex": "^ok$"}, {"not_regex": "TODO"}], []),
    ],
)
def test_each_check_is_checked(skill_dir: Path, checks: Any, expected: list[tuple[str, str, str]]) -> None:
    write_case(skill_dir, {"prompt": "p", "checks": checks})
    assert issues(skill_dir) == expected


def test_known_answers_are_graded_by_the_deterministic_checks(skill_dir: Path) -> None:
    write_case(
        skill_dir,
        {
            "prompt": "p",
            "checks": [{"contains": "CODE"}, {"not_contains": "TODO"}],
            "known_good": "CODE but TODO",
            "known_bad": ["CODE and done", "nothing"],
        },
    )
    assert issues(skill_dir) == [
        (CASE, "known_good", "fails checks[1] (not_contains: 'TODO')"),
        (CASE, "known_bad[0]", "passes every check, so the case cannot fail this answer"),
    ]


def test_a_rubric_can_still_reject_a_known_bad_answer(skill_dir: Path) -> None:
    write_case(
        skill_dir, {"prompt": "p", "checks": [{"contains": "CODE"}, {"rubric": "Is right."}], "known_bad": ["CODE"]}
    )
    assert issues(skill_dir) == []


def test_known_answers_are_not_graded_when_their_fields_are_broken(skill_dir: Path) -> None:
    write_case(skill_dir, {"prompt": "p", "checks": [{"contains": "CODE"}], "known_good": "", "known_bad": ["CODE"]})
    assert issues(skill_dir) == [(CASE, "known_good", "must be a non-empty string")]


def test_a_case_prompt_in_both_splits(skill_dir: Path) -> None:
    write_case(skill_dir, {"prompt": "What is X?", "checks": [{"contains": "x"}]})
    write_case(skill_dir, {"prompt": "what is x?", "checks": [{"contains": "x"}], "split": "test"}, name="held")
    write_case(skill_dir, {"prompt": "what is x?", "checks": [{"contains": "x"}], "split": "holdout"}, name="odd")
    assert issues(skill_dir)[-1] == ("evals/cases", "prompt", "'what is x?' is in both dev and test")


# --- loading and coverage ------------------------------------------------------------------------


def test_loaders_read_every_field(skill_dir: Path) -> None:
    write_triggers(
        skill_dir,
        [
            {"prompt": "a", "should_trigger": True},
            {"prompt": "b", "should_trigger": False, "owner": "other", "split": "test"},
        ],
    )
    files = skill_dir / "evals" / "cases" / "example" / "files"
    files.mkdir()
    write_case(
        skill_dir,
        {
            "prompt": "p",
            "checks": [{"contains": "x"}, {"rubric": "Is right."}],
            "preference": "pref",
            "reference": "ref",
            "known_good": "x",
            "known_bad": ["y"],
            "split": "test",
        },
    )
    assert [(t.prompt, t.should_trigger, t.owner, t.split) for t in load_triggers(skill_dir)] == [
        ("a", True, None, "dev"),
        ("b", False, "other", "test"),
    ]
    (case,) = load_cases(skill_dir)
    assert case == OutcomeCase(
        "example",
        "p",
        [Check("contains", "x"), Check("rubric", "Is right.")],
        preference="pref",
        reference="ref",
        files=files,
        known_good="x",
        known_bad=("y",),
        split="test",
    )


def test_known_answer_coverage_counts_what_only_a_rubric_can_reject() -> None:
    cases = [
        OutcomeCase("a", "p", [Check("contains", "OK")], known_good="OK", known_bad=("no", "OK too")),
        OutcomeCase("b", "p", [Check("rubric", "Is right.")], known_bad=("anything",)),
        OutcomeCase("c", "p", [Check("contains", "OK")]),
    ]
    coverage = known_answer_coverage(cases)
    assert (coverage.cases, coverage.with_known_good) == (3, 1)
    assert (coverage.known_bad_rejected_offline, coverage.known_bad_left_to_rubric) == (1, 2)


def test_read_skill_definition_needs_a_name_and_a_description(skill_dir: Path) -> None:
    write_skill_md(skill_dir, "---\ndescription: d\n---\n")
    with pytest.raises(SpecError, match=r"SKILL.md: frontmatter has no name$"):
        read_skill_definition(skill_dir)
    write_skill_md(skill_dir, "---\nname: demo\ndescription: '  '\n---\n")
    with pytest.raises(SpecError, match=r"SKILL.md: frontmatter has no description$"):
        read_skill_definition(skill_dir)
    write_skill_md(skill_dir, "---\nname: demo\ndescription: Use when: a colon is unquoted.\n---\n")
    skill = read_skill_definition(skill_dir)
    assert (skill.name, skill.description, skill.path) == ("demo", "Use when: a colon is unquoted.", skill_dir)


def test_lenient_frontmatter_reads_what_strict_yaml_rejects(skill_dir: Path) -> None:
    write_skill_md(skill_dir, '---\nname: demo\ndescription: "Use when: x"\nother-key: v: w\n---\n')
    meta, error = read_frontmatter_lenient(skill_dir / "SKILL.md")
    assert meta == {"name": "demo", "description": "Use when: x", "other-key": "v: w"}
    assert error == "frontmatter is not valid YAML: mapping values are not allowed here"  # first line only
    write_skill_md(skill_dir, "---\n- a\n---\n")
    assert read_frontmatter_lenient(skill_dir / "SKILL.md") == ({}, "frontmatter must be a mapping")
    write_skill_md(skill_dir, "---\n---\n")
    assert read_frontmatter_lenient(skill_dir / "SKILL.md") == ({}, None)
    assert read_frontmatter(skill_dir / "SKILL.md") == {}


def test_strict_frontmatter_names_the_file_and_the_yaml_error(skill_dir: Path) -> None:
    write_skill_md(skill_dir, "---\nname: [unclosed\n---\n")
    with pytest.raises(SpecError, match=r"SKILL.md: frontmatter is not valid YAML: "):
        read_frontmatter(skill_dir / "SKILL.md")


def test_strict_frontmatter_that_is_no_mapping_names_the_file_and_says_so(skill_dir: Path) -> None:
    write_skill_md(skill_dir, "---\n- a\n---\n")
    with pytest.raises(SpecError, match=r"SKILL.md: frontmatter must be a mapping$"):
        read_frontmatter(skill_dir / "SKILL.md")


def test_regex_checks_match_at_the_start_of_any_line() -> None:
    answer = "Summary\nCODE-42 is healthy"
    assert deterministic_check_passes(Check("regex", "^CODE-\\d+"), answer)
    assert not deterministic_check_passes(Check("not_regex", "^CODE-\\d+"), answer)


def test_a_rubric_cannot_be_graded_without_a_judge() -> None:
    with pytest.raises(ValueError, match=r"^check type 'rubric' needs a judge$"):
        deterministic_check_passes(Check("rubric", "Is right."), "anything")


@pytest.mark.parametrize(("length", "valid"), [(64, True), (65, False)])
def test_skill_name_length_limit(skill_dir: Path, length: int, valid: bool) -> None:
    name = "a" * length
    target = skill_dir.rename(skill_dir.parent / name)
    write_skill_md(target, f"---\nname: {name}\ndescription: d\n---\n")
    assert (issues(target) == []) is valid


def test_every_case_is_checked_after_a_broken_one(skill_dir: Path) -> None:
    write_case(skill_dir, "prompt: [unclosed\n", name="a-unreadable")
    write_case(skill_dir, ["a list"], name="a-listed")
    write_case(skill_dir, {"prompt": "p"}, name="b-no-checks")
    write_case(skill_dir, {"prompt": "q", "checks": [{"contains": " "}]}, name="c-empty-check")
    write_case(skill_dir, {"prompt": "r", "checks": [{"contains": "x"}], "colour": "x"}, name="d-unknown-key")
    fields = [(file.split("/")[2], field) for file, field, _ in issues(skill_dir)]
    assert fields == [
        ("a-listed", "root"),
        ("a-unreadable", "yaml"),
        ("b-no-checks", "checks"),
        ("c-empty-check", "checks[0].contains"),
        ("d-unknown-key", "colour"),
    ]


def test_a_prompt_repeated_in_one_split_is_not_a_leak(skill_dir: Path) -> None:
    # The same prompt with an explicit and an implicit dev split is still only in dev.
    write_triggers(
        skill_dir,
        [
            {"prompt": "same", "should_trigger": True},
            {"prompt": "same", "should_trigger": True, "split": "dev"},
            {"prompt": "other", "should_trigger": False},
        ],
    )
    write_case(skill_dir, {"prompt": "same", "checks": [{"contains": "x"}]})
    write_case(skill_dir, {"prompt": "same", "checks": [{"contains": "x"}], "split": "dev"}, name="again")
    assert issues(skill_dir) == []


def test_missing_prompts_in_both_splits_are_not_a_leak(skill_dir: Path) -> None:
    write_triggers(
        skill_dir,
        [
            {"should_trigger": True},
            {"should_trigger": True, "split": "test"},
            {"prompt": "a", "should_trigger": True},
            {"prompt": "b", "should_trigger": False},
            {"prompt": "c", "should_trigger": False, "split": "test"},
        ],
    )
    write_case(skill_dir, {"checks": [{"contains": "x"}]})
    write_case(skill_dir, {"checks": [{"contains": "x"}], "split": "test"}, name="held")
    assert [(file, field) for file, field, _ in issues(skill_dir)] == [
        (TRIGGERS, "[0].prompt"),
        (TRIGGERS, "[1].prompt"),
        (CASE, "prompt"),
        ("evals/cases/held/outcome.yaml", "prompt"),
    ]


def test_known_answer_coverage_counts_each_rejected_answer() -> None:
    case = OutcomeCase("a", "p", [Check("contains", "OK")], known_bad=("no", "nope", "OK"))
    coverage = known_answer_coverage([case])
    assert (coverage.known_bad_rejected_offline, coverage.known_bad_left_to_rubric) == (2, 1)


def test_load_skill_lists_every_issue(skill_dir: Path) -> None:
    write_skill_md(skill_dir, "---\nname: other\n---\n")
    root = f"{skill_dir}/SKILL.md"
    message = (
        f"invalid skill:\n  {root}: name: 'other' must match the directory name 'demo'\n  {root}: description: missing"
    )
    with pytest.raises(SpecError) as exc:
        load_skill(skill_dir)
    assert str(exc.value) == message


def test_lenient_frontmatter_keeps_capitalized_keys_and_strips_only_quotes(skill_dir: Path) -> None:
    write_skill_md(skill_dir, "---\nname: demo\nExtra-Key: 'X: kept'\ndescription: Use for X: XML X\n---\n")
    meta, _ = read_frontmatter_lenient(skill_dir / "SKILL.md")
    assert meta == {"name": "demo", "Extra-Key": "X: kept", "description": "Use for X: XML X"}
