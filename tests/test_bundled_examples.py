"""The examples the README runs must load. Only live tests used to open them, and CI never runs those."""

from __future__ import annotations

from pathlib import Path

from skill_evals.spec import load_cases, load_triggers, read_skill_definition, validate

EXAMPLES = Path(__file__).parent.parent / "examples"


def test_the_zebra_probe_example_is_a_valid_skill() -> None:
    assert validate(EXAMPLES / "zebra-probe") == []


def test_the_zebra_probe_example_has_a_case_and_trigger_prompts() -> None:
    assert [case.name for case in load_cases(EXAMPLES / "zebra-probe")] == ["status-code"]
    assert {t.should_trigger for t in load_triggers(EXAMPLES / "zebra-probe")} == {True, False}


def test_the_neighbour_example_is_a_skill_definition() -> None:
    assert read_skill_definition(EXAMPLES / "neighbours" / "zebra-legacy").name == "zebra-legacy"
