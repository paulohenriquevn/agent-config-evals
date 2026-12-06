"""What the argument parser accepts, converts, rejects and documents."""

from __future__ import annotations

import argparse

import pytest

from agent_config_evals import __version__
from agent_config_evals.cli import build_parser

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
