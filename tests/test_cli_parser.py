"""What the argument parser accepts, converts, rejects and documents."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from agent_config_evals import __version__
from agent_config_evals.cli import build_parser
from agent_config_evals.draft import DEFAULT_CASES

RUN_COMMANDS = {
    "triggers": ["triggers", "s"],
    "compare": ["compare", "s"],
    "optimize": ["optimize", "s", "--max-cost-usd", "1"],
    "regrade": ["regrade", "r.json", "s"],
    "calibrate": ["calibrate", "labels.yaml"],
}


def subparsers() -> dict[str, argparse.ArgumentParser]:
    parser = build_parser()
    (action,) = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    return dict(action.choices)


def test_every_command_and_option_has_help() -> None:
    parser = build_parser()
    (action,) = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    assert {c.dest: bool(c.help) for c in action._choices_actions} == dict.fromkeys(action.choices, True)
    for name, sub in action.choices.items():
        for option in sub._actions:
            if not isinstance(option, argparse._HelpAction) and option.dest not in ("name", "skill", "old", "new"):
                assert option.help, f"{name} {option.option_strings or option.dest} has no help"


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--version"])
    assert (exc.value.code, capsys.readouterr().out) == (0, f"agent-config-evals {__version__}\n")


def test_a_command_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args([])
    assert exc.value.code == 2
    assert "the following arguments are required: command" in capsys.readouterr().err


@pytest.mark.parametrize("command", RUN_COMMANDS)
def test_allow_tools_takes_several_known_tools(command: str) -> None:
    argv = RUN_COMMANDS[command]
    args = build_parser().parse_args([*argv, "--allow-tools", "Bash", "Write"])
    assert args.allow_tools == ["Bash", "Write"]
    with pytest.raises(SystemExit):
        build_parser().parse_args([*argv, "--allow-tools", "Telnet"])


@pytest.mark.parametrize("command", RUN_COMMANDS)
def test_claude_options_are_converted(command: str) -> None:
    argv = [*RUN_COMMANDS[command], "-j", "4", "--timeout", "1.5", "--max-budget-usd", "0.25", "--model", "m"]
    args = build_parser().parse_args([*argv, "--claude-bin", "c", "--out", "o"])
    assert (args.jobs, args.timeout, args.max_budget_usd, args.model, args.claude_bin, args.out) == (
        4,
        1.5,
        0.25,
        "m",
        "c",
        "o",
    )


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["triggers", "s", "-n", "2", "--split", "all"], {"n": 2, "split": "all"}),
        (["compare", "s", "--seed", "9", "--split", "test"], {"seed": 9, "split": "test"}),
        (
            ["optimize", "s", "--max-cost-usd", "2.5", "--iterations", "7", "--patience", "1", "--seed", "4"],
            {"max_cost_usd": 2.5, "iterations": 7, "patience": 1, "seed": 4},
        ),
        (["optimize", "s", "--max-cost-usd", "1", "-n", "5", "--proposer-model", "p"], {"n": 5, "proposer_model": "p"}),
        (["lint", "a", "b", "--budget", "100", "--overlap", "0.75", "--strict"], {"budget": 100, "overlap": 0.75}),
        (
            ["draft", "s", "--config", "c", "--timeout", "1.5", "--max-budget-usd", "0.25"],
            {"timeout": 1.5, "max_budget_usd": 0.25},
        ),
    ],
)
def test_typed_options(argv: list[str], expected: dict[str, object]) -> None:
    args = vars(build_parser().parse_args(argv))
    assert {key: args[key] for key in expected} == expected
    assert all(type(args[key]) is type(value) for key, value in expected.items())


@pytest.mark.parametrize(
    "argv",
    [
        ["optimize", "s"],
        ["new", "x"],
        ["triggers", "s", "--split", "train"],
        ["compare", "s", "--no-baseline", "--baseline", "old"],
        ["route", "s"],
        ["obey", "s"],
        ["draft", "s"],
    ],
)
def test_rejected_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(argv)
    assert exc.value.code == 2


def test_neighbours_repeat_and_directories_are_named_dir() -> None:
    args = build_parser().parse_args(["triggers", "s", "--neighbour", "a", "--neighbour", "b"])
    assert args.neighbour == ["a", "b"]
    parsers = subparsers()
    for command in ("triggers", "compare", "optimize"):
        assert "--neighbour DIR" in parsers[command].format_help()
    assert "--baseline DIR" in parsers["compare"].format_help()
    for command in ("optimize", "regrade", "calibrate"):
        assert "--allow-tools" not in parsers[command].format_help()


def test_draft_defaults() -> None:
    values = vars(build_parser().parse_args(["draft", "suite", "--config", "cfg"]))
    values.pop("func")

    assert values == {
        "command": "draft",
        "suite": "suite",
        "config": "cfg",
        "artifact": [],
        "cases": DEFAULT_CASES,
        "model": None,
        "timeout": 300.0,
        "max_budget_usd": None,
        "claude_bin": "claude",
        "allow_tools": [],
    }


@pytest.mark.parametrize(
    ("command", "shown"),
    [
        ("validate", "--config DIR"),
        ("lint", "--config DIR"),
        ("lint", "--repo DIR"),
        ("triggers", "--memory FILE"),
        ("triggers", "--max-cost-usd USD"),
        ("obey", "--config DIR"),
        ("power", "--baseline RATE"),
        ("power", "--gain RATE"),
        ("route", "--config DIR"),
        ("report", "--junit FILE"),
        ("report", "--html FILE"),
        ("report", "--min-rate X"),
        ("report", "--config DIR"),
        ("report", "--min-score N"),
        ("report", "--baseline PATH"),
        ("draft", "--config DIR"),
        ("draft", "--artifact PATH"),
    ],
)
def test_usage_names_what_each_option_takes(command: str, shown: str) -> None:
    # Without a name argparse shows the option in capitals, as in `--min-rate MIN_RATE`.
    assert shown in " ".join(subparsers()[command].format_usage().split())


def test_regrade_usage_calls_its_second_argument_checks() -> None:
    # It takes a skill directory or the suite of an obey report, so the usage names neither.
    assert " ".join(subparsers()["regrade"].format_usage().split()).endswith(" report checks")


def test_validate_documents_the_directory_it_takes() -> None:
    (directory,) = [action for action in subparsers()["validate"]._actions if action.dest == "skill"]

    assert directory.help


def test_a_memory_file_that_cannot_be_read_is_a_usage_error_that_names_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "missing.md"

    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["triggers", "s", "--memory", str(missing)])

    assert exc.value.code == 2
    assert f"argument --memory: cannot read {missing}: No such file or directory" in capsys.readouterr().err
