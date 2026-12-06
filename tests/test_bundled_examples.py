"""The examples the README runs must load. Only live tests used to open them, and CI never runs those."""

from __future__ import annotations

from pathlib import Path

from agent_config_evals.agent_config import load_agent_config
from agent_config_evals.spec import (
    load_cases,
    load_routing,
    load_triggers,
    read_skill_definition,
    validate,
    validate_routing,
)

EXAMPLES = Path(__file__).parent.parent / "examples"


def test_the_zebra_probe_example_is_a_valid_skill() -> None:
    assert validate(EXAMPLES / "zebra-probe") == []


def test_the_zebra_probe_example_has_a_case_and_trigger_prompts() -> None:
    assert [case.name for case in load_cases(EXAMPLES / "zebra-probe")] == ["status-code"]
    assert {t.should_trigger for t in load_triggers(EXAMPLES / "zebra-probe")} == {True, False}


def test_the_neighbour_example_is_a_skill_definition() -> None:
    assert read_skill_definition(EXAMPLES / "neighbours" / "zebra-legacy").name == "zebra-legacy"


def test_the_zebra_routing_example_is_valid_and_ships_the_file_its_rule_matches() -> None:
    suite = EXAMPLES / "zebra-routing" / "suite"
    config = load_agent_config(EXAMPLES / "zebra-routing" / "config")

    assert validate_routing(suite, config) == []
    assert {(r.kind, r.expected) for r in load_routing(suite)} == {
        ("agent", True),
        ("agent", False),
        ("loads", True),
        ("loads", False),
    }
    assert (suite / "files" / "src" / "app.py").is_file()
