"""`report` through `main`: what it prints, what it writes, and the exit code a pipeline gates on."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest

from agent_config_evals.cli import build_parser, main
from agent_config_evals.scaffold import new_skill

FAKE = str(Path(__file__).parent / "fake_claude.py")
EXAMPLES = Path(__file__).parent.parent / "examples"

TRIGGERS = """\
- prompt: "show me the demo"
  should_trigger: true
- prompt: "write a poem"
  should_trigger: false
"""
CASE = """\
prompt: "Give me the demo code."
checks:
  - contains: "ZEBRA"
"""


def prompt(text: str, expected: bool, hits: int) -> dict[str, Any]:
    return {"prompt": text, "kind": "agent", "target": "helper", "expected": expected, "hits": hits, "runs": 4}


def route_file(root: Path, run: str, *prompts: dict[str, Any]) -> Path:
    path = root / run / "route.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"meta": {"command": "route"}, "config": "cfg", "cost_usd": 0.5, "prompts": prompts}))
    return path


def test_a_passing_report_exits_0_and_prints_the_totals(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = route_file(tmp_path, "run", prompt("ask the helper", True, 4), prompt("write a poem", False, 0))

    code = main(["report", str(path)])

    out, err = capsys.readouterr()
    assert (code, err) == (0, "")
    assert out == f"route cfg  2 passed  ({path})\n2 check(s): 2 passed\n"
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == ["route.json"]


def test_a_failed_check_exits_1_and_still_writes_both_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = route_file(tmp_path, "run", prompt("ask the helper", True, 1))
    junit, page = tmp_path / "out" / "deep" / "report.xml", tmp_path / "out" / "index.html"

    code = main(["report", str(tmp_path), "--junit", str(junit), "--html", str(page)])

    out, err = capsys.readouterr()
    assert (code, err) == (1, "")
    assert out == (
        f"route cfg  1 failed  ({path})\n"
        "  FAILED  [agent helper] [yes] ask the helper: reached in 1 of 4 runs (25%), expected to reach, needs 50%\n"
        "1 check(s): 1 failed\n"
        f"junit: {junit}\n"
        f"html: {page}\n"
    )
    assert ElementTree.fromstring(junit.read_text(encoding="utf-8")).get("failures") == "1"
    assert page.read_text(encoding="utf-8").startswith("<!doctype html>\n")


def test_min_rate_and_latest_reach_the_checks(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    route_file(tmp_path, "20261201-route", prompt("ask the helper", True, 4))
    newest = route_file(tmp_path, "20261202-route", prompt("ask the helper", True, 1))

    strict = main(["report", str(tmp_path), "--latest"])
    first = capsys.readouterr().out
    lenient = main(["report", str(tmp_path), "--latest", "--min-rate", "0.25"])
    second = capsys.readouterr().out

    assert (strict, lenient) == (1, 0)
    assert first.splitlines()[0] == f"route cfg  1 failed  ({newest})"
    assert second == f"route cfg  1 passed  ({newest})\n1 check(s): 1 passed\n"


def test_a_path_without_a_report_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["report", str(tmp_path), "--junit", str(tmp_path / "report.xml")])

    assert (code, capsys.readouterr().err) == (
        2,
        f"error: {tmp_path}: no triggers, compare, obey or route report found\n",
    )
    assert not (tmp_path / "report.xml").exists()


@pytest.mark.parametrize("value", ["-0.1", "1.5"])
def test_min_rate_outside_0_and_1_exits_2(value: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = route_file(tmp_path, "run", prompt("ask the helper", True, 4))

    code = main(["report", str(path), f"--min-rate={value}"])

    assert (code, capsys.readouterr().err) == (2, "error: --min-rate must be between 0 and 1\n")


@pytest.mark.parametrize("value", ["0", "1"])
def test_min_rate_accepts_its_two_ends(value: str, tmp_path: Path) -> None:
    path = route_file(tmp_path, "run", prompt("ask the helper", True, 4))

    assert main(["report", str(path), "--min-rate", value]) == 0


def test_report_parser_defaults() -> None:
    values = vars(build_parser().parse_args(["report", "runs", "more"]))
    values.pop("func")

    assert values == {
        "command": "report",
        "paths": ["runs", "more"],
        "junit": None,
        "html": None,
        "min_rate": 0.5,
        "latest": False,
        "config": None,
        "min_score": None,
        "baseline": [],
    }


def test_report_reads_what_the_four_measuring_commands_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(tmp_path / "log.jsonl"))
    skill = new_skill(tmp_path, "demo", "Use when the user asks for a demo.")
    (skill / "evals" / "triggers.yaml").write_text(TRIGGERS)
    (skill / "evals" / "cases" / "example" / "outcome.yaml").write_text(CASE)
    out = str(tmp_path / "runs")
    common = ["--claude-bin", FAKE, "--out", out, "-n", "2"]
    routing, conventions = EXAMPLES / "zebra-routing", EXAMPLES / "git-conventions"
    main(["triggers", str(skill), *common])
    main(["compare", str(skill), *common])
    main(["route", str(routing / "suite"), "--config", str(routing / "config"), *common])
    main(["obey", str(conventions / "suite"), "--config", str(conventions / "config"), *common])
    capsys.readouterr()
    junit, page = tmp_path / "report.xml", tmp_path / "report.html"

    code = main(["report", out, "--junit", str(junit), "--html", str(page)])

    (warning,) = capsys.readouterr().err.splitlines()
    assert warning.startswith("warning: ") and "obey.json measured a configuration other than the one" in warning
    assert code in (0, 1)
    root = ElementTree.fromstring(junit.read_text(encoding="utf-8"))
    suites = {suite.attrib["name"].split(":")[0]: int(suite.attrib["tests"]) for suite in root.findall("testsuite")}
    assert suites == {"triggers": 2, "compare": 1, "route": 4, "obey": 1, "items": 4}
    assert root.get("tests") == "12"
    items = root.findall("testsuite")[-1]
    assert [(case.get("classname"), case.get("name")) for case in items.findall("testcase")] == [
        ("items.memory", "CLAUDE.md"),
        ("items.rule", ".claude/rules/python.md"),
        ("items.agent", "zebra-reporter"),
        ("items.skill", "demo"),
    ]
    assert page.read_text(encoding="utf-8").count('<li class="check ') == 8


def test_the_page_alone_is_written_when_only_the_page_is_asked_for(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = route_file(tmp_path, "run", prompt("ask the helper", True, 4))
    page = tmp_path / "report.html"

    code = main(["report", str(path), "--html", str(page)])

    assert code == 0
    assert capsys.readouterr().out.splitlines()[-1] == f"html: {page}"
    assert page.exists()
    assert not list(tmp_path.glob("*.xml"))


CONFIG = {
    "CLAUDE.md": "Use git switch.\n",
    ".claude/rules/git.md": "Never force push.\n",
    ".claude/agents/helper.md": "---\nname: helper\ndescription: Helps with tables.\n---\nHelp.\n",
}


def config_dir(root: Path) -> Path:
    for rel, text in CONFIG.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def targeted(root: Path, precision: float | None, recall: float) -> Path:
    path = root / "runs" / "run" / "route.json"
    path.parent.mkdir(parents=True)
    data = {
        "meta": {"command": "route"},
        "config": "cfg",
        "prompts": [prompt("ask the helper", True, 4)],
        "targets": [{"kind": "agent", "target": "helper", "precision": precision, "recall": recall}],
    }
    path.write_text(json.dumps(data))
    return path


def test_the_scorecard_is_printed_after_the_checks(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = targeted(tmp_path, 1.0, 0.5)

    code = main(["report", str(path)])

    assert code == 0
    assert capsys.readouterr().out == (
        f"route cfg  1 passed  ({path})\n"
        "1 check(s): 1 passed\n"
        "items: 1 of 1 measured, average score 67\n"
        "   67  agent  helper  reached 67\n"
        "actions: 1 keep\n"
    )


def test_config_lists_every_item_and_adds_its_lint_result(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = targeted(tmp_path, 1.0, 1.0)
    config = config_dir(tmp_path / "cfg")

    code = main(["report", str(path), "--config", str(config)])

    out, err = capsys.readouterr()
    assert (code, err) == (0, "")
    assert out.splitlines()[2:] == [
        "items: 1 of 3 measured, average score 100",
        "    -  memory CLAUDE.md  not measured, lint 100",
        "    -  rule   .claude/rules/git.md  not measured, lint 100",
        "  100  agent  helper  reached 100, lint 100",
        "actions: 2 measure, 1 keep",
    ]


def test_a_measured_item_under_min_score_fails_the_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = targeted(tmp_path, 1.0, 0.5)
    junit = tmp_path / "report.xml"

    passing = main(["report", str(path), "--min-score", "66"])
    capsys.readouterr()
    failing = main(
        ["report", str(path), "--min-score", "70", "--junit", str(junit), "--html", str(tmp_path / "r.html")]
    )

    assert (passing, failing) == (0, 1)
    out = capsys.readouterr().out
    assert "   67  agent  helper  reached 67  BELOW 70\n" in out
    assert "actions: 1 improve\n  improve  agent  helper  score 67 is under 70\n" in out
    failure = ElementTree.fromstring(junit.read_text()).find("testsuite[@name='items']/testcase/failure")
    assert failure is not None and failure.get("message") == "score 67 is under 70"
    assert '<tr class="below" ' in (tmp_path / "r.html").read_text()


@pytest.mark.parametrize("value", ["-1", "100.5"])
def test_min_score_outside_0_and_100_exits_2(value: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = targeted(tmp_path, 1.0, 1.0)

    code = main(["report", str(path), f"--min-score={value}"])

    assert (code, capsys.readouterr().err) == (2, "error: --min-score must be between 0 and 100\n")


@pytest.mark.parametrize("value", ["0", "100"])
def test_min_score_accepts_its_two_ends(value: str, tmp_path: Path) -> None:
    assert main(["report", str(targeted(tmp_path, 1.0, 1.0)), "--min-score", value]) == 0


def test_a_report_of_another_configuration_is_warned_about_on_stderr_and_on_the_page(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = targeted(tmp_path, 1.0, 1.0)
    data = json.loads(path.read_text())
    data["meta"]["config_sha256"] = "0" * 64
    path.write_text(json.dumps(data))
    config = config_dir(tmp_path / "cfg")
    page = tmp_path / "r.html"

    code = main(["report", str(path), "--config", str(config), "--html", str(page)])

    text = (
        f"{path} measured a configuration other than the configuration at {config}, or another version of it; "
        "items with the same name are shown as one"
    )
    assert (code, capsys.readouterr().err) == (0, f"warning: {text}\n")
    assert f'<p class="notice">warning: {text}</p>' in page.read_text()


def test_a_config_that_is_not_one_exits_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["report", str(targeted(tmp_path, 1.0, 1.0)), "--config", str(tmp_path / "nowhere")])

    assert (code, capsys.readouterr().err) == (1, f"error: {tmp_path / 'nowhere'}: not a directory\n")


def test_min_rate_reaches_the_page(tmp_path: Path) -> None:
    path = route_file(tmp_path, "run", prompt("ask the helper", True, 3))
    page = tmp_path / "r.html"

    main(["report", str(path), "--min-rate", "0.75", "--html", str(page)])

    assert "as expected, needs 75%</p>" in page.read_text()


def test_config_alone_lists_its_items_as_not_measured(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = config_dir(tmp_path / "cfg")
    page = tmp_path / "r.html"

    code = main(["report", "--config", str(config), "--html", str(page)])

    out, err = capsys.readouterr()
    assert (code, err) == (0, "")
    assert out == (
        "0 check(s)\n"
        "items: 0 of 3 measured, average score -\n"
        "    -  memory CLAUDE.md  not measured, lint 100\n"
        "    -  rule   .claude/rules/git.md  not measured, lint 100\n"
        "    -  agent  helper  not measured, lint 100\n"
        "actions: 3 measure\n"
        f"html: {page}\n"
    )
    assert page.read_text().count('<tr class="unmeasured"') == 3


def test_no_path_and_no_config_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["report"]) == 2
    assert capsys.readouterr().err == "error: give report paths, --config, or both\n"


def test_the_lint_findings_of_the_configuration_reach_the_scorecard(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = config_dir(tmp_path / "cfg")
    (config / "AGENTS.md").write_text("Also read this.\n")

    code = main(["report", "--config", str(config)])

    out = capsys.readouterr().out
    assert code == 0
    assert "    -  memory AGENTS.md  not measured, lint 0\n" in out
    assert "  improve  memory AGENTS.md  lint: error agents-md-ignored\n" in out


# --- against a baseline ------------------------------------------------------------------------------


def targeted_at(root: Path, run: str, recall: float) -> Path:
    path = root / run / "route.json"
    path.parent.mkdir(parents=True)
    data = {
        "meta": {"command": "route"},
        "config": "cfg",
        "prompts": [prompt("ask the helper", True, 4)],
        "targets": [{"kind": "agent", "target": "helper", "precision": 1.0, "recall": recall}],
    }
    path.write_text(json.dumps(data))
    return path


def test_an_item_that_was_fine_in_the_baseline_and_is_not_now_fails_the_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before, now = targeted_at(tmp_path, "before", 1.0), targeted_at(tmp_path, "now", 0.2)
    junit, page = tmp_path / "r.xml", tmp_path / "r.html"
    options = ["--min-score", "50", "--junit", str(junit), "--html", str(page)]

    alone = main(["report", str(now)])
    capsys.readouterr()
    against = main(["report", str(now), "--baseline", str(before), *options])

    out, err = capsys.readouterr()
    assert (alone, against, err) == (0, 1, "")
    assert out.splitlines()[4:8] == [
        "actions: 1 improve",
        "  improve  agent  helper  score 33 is under 50",
        "baseline: 1 regressed",
        "  REGRESSED  agent  helper  score 100 -> 33  keep -> improve",
    ]
    case = ElementTree.fromstring(junit.read_text()).find("testsuite[@name='items']/testcase")
    assert case is not None
    properties = {p.get("name"): p.get("value") for p in case.findall("properties/property")}
    assert (properties["action_before"], properties["score_before"]) == ("keep", "100.0")
    failure = case.find("failure")
    assert failure is not None and (failure.get("type"), failure.get("message")) == (
        "regression",
        "was keep in the baseline and is improve now",
    )
    text = page.read_text()
    assert '<td class="before">100 keep<span class="flag">regressed</span></td>' in text
    assert "under the line 1</button>" in text and text.count('data-state="below"') == 1
    assert "1 item is under 50 and 1 item regressed against the baseline." in text


def test_a_regression_fails_the_report_without_a_line_for_the_score(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under no `--min-score`, a lint finding is what turns keep into improve; here it is a failed prompt."""
    before = targeted_at(tmp_path, "before", 1.0)
    now = route_file(tmp_path, "now", prompt("ask the helper", True, 0))
    data = json.loads(now.read_text())
    data["targets"] = [{"kind": "agent", "target": "helper", "precision": 1.0, "recall": 1.0}]
    now.write_text(json.dumps(data))
    junit = tmp_path / "r.xml"

    code = main(["report", str(now), "--baseline", str(before), "--latest", "--junit", str(junit)])

    out = capsys.readouterr().out
    assert code == 1 and "  REGRESSED  agent  helper  score 100 -> 100  keep -> improve\n" in out
    root = ElementTree.fromstring(junit.read_text())
    assert root.find("testsuite[@name='items']").get("failures") == "1"
    assert root.find("testsuite[@name='items']/testcase/failure").get("type") == "regression"


def test_a_baseline_that_says_the_same_changes_nothing_but_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before, now = targeted_at(tmp_path, "before", 1.0), targeted_at(tmp_path, "now", 1.0)
    page = tmp_path / "r.html"

    code = main(["report", str(now), "--baseline", str(before), "--html", str(page)])

    out = capsys.readouterr().out
    assert code == 0 and out.splitlines()[-2] == "baseline: 1 the same"
    assert '<td class="before">100 keep</td>' in page.read_text()
    assert ">before</th>" in page.read_text()


def test_without_a_baseline_the_page_and_the_file_say_nothing_of_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    now, junit, page = targeted_at(tmp_path, "now", 1.0), tmp_path / "r.xml", tmp_path / "r.html"

    main(["report", str(now), "--junit", str(junit), "--html", str(page)])

    assert "\nbaseline:" not in capsys.readouterr().out
    assert "_before" not in junit.read_text() and ">before</th>" not in page.read_text()


def test_an_item_the_baseline_did_not_have_is_new(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    now, page = targeted_at(tmp_path, "now", 1.0), tmp_path / "r.html"
    before = route_file(tmp_path, "before", prompt("ask someone else", True, 4))
    junit = tmp_path / "r.xml"

    code = main(["report", str(now), "--baseline", str(before), "--html", str(page), "--junit", str(junit)])

    assert code == 0 and "baseline: 1 new\n" in capsys.readouterr().out
    assert '<td class="before none">new</td>' in page.read_text()
    assert "action_before" not in junit.read_text()


def test_a_baseline_without_a_report_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    now = targeted_at(tmp_path, "now", 1.0)
    (tmp_path / "empty").mkdir()

    assert main(["report", str(now), "--baseline", str(tmp_path / "empty")]) == 2

    assert capsys.readouterr().err.startswith("error: baseline: ")


def test_a_regressed_item_over_the_line_is_not_shown_as_under_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = targeted_at(tmp_path, "before", 1.0)
    now = route_file(tmp_path, "now", prompt("ask the helper", True, 0))
    data = json.loads(now.read_text())
    data["targets"] = [{"kind": "agent", "target": "helper", "precision": 1.0, "recall": 1.0}]
    now.write_text(json.dumps(data))
    page = tmp_path / "r.html"

    code = main(["report", str(now), "--baseline", str(before), "--min-score", "5", "--html", str(page)])

    text = page.read_text()
    assert code == 1 and '<span class="flag">regressed</span>' in text
    assert "under the line 0</button>" in text and 'data-state="below"' not in text and ">under 5<" not in text


def test_latest_keeps_only_the_newest_report_of_the_baseline_too(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    now = targeted_at(tmp_path, "now", 1.0)
    targeted_at(tmp_path / "before", "20261201-route", 1.0)
    # The newest report of the baseline measured another subagent, so the helper has nothing to compare with.
    newest = route_file(tmp_path / "before", "20261202-route", prompt("ask the helper", True, 4))
    data = json.loads(newest.read_text())
    data["targets"] = [{"kind": "agent", "target": "other", "precision": 1.0, "recall": 1.0}]
    newest.write_text(json.dumps(data))

    every = main(["report", str(now), "--baseline", str(tmp_path / "before")])
    first = capsys.readouterr().out
    latest = main(["report", str(now), "--baseline", str(tmp_path / "before"), "--latest"])
    second = capsys.readouterr().out

    assert (every, latest) == (0, 0)
    assert (first.splitlines()[-1], second.splitlines()[-1]) == ("baseline: 1 the same", "baseline: 1 new")


def test_the_baseline_is_read_with_the_configuration_and_its_lint_of_today(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before, now = targeted_at(tmp_path, "before", 1.0), targeted_at(tmp_path, "now", 1.0)
    config = config_dir(tmp_path / "cfg")
    (config / "AGENTS.md").write_text("Also read this.\n")

    code = main(["report", str(now), "--config", str(config), "--baseline", str(before)])

    out = capsys.readouterr().out
    # The items no run measured were there before, and the lint finding of AGENTS.md is not a change.
    assert code == 0 and out.splitlines()[-1] == "baseline: 4 the same"


def test_a_regression_fails_the_report_even_when_no_check_failed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The check of a comparison without its second arm is skipped, so only the baseline is left to fail it."""
    arm = {"operational_pass_rate": 1.0, "admitted": 3, "decided": 3}
    stored = {"meta": {"command": "compare"}, "skill": "demo", "with_skill": arm}
    before, now = tmp_path / "before" / "compare.json", tmp_path / "now" / "compare.json"
    for path, rest in ((before, {"without_skill": arm, "verdict": "helps"}), (now, {"verdict": "hurts"})):
        path.parent.mkdir()
        path.write_text(json.dumps({**stored, **rest}))

    alone = main(["report", str(now)])
    capsys.readouterr()
    against = main(["report", str(now), "--baseline", str(before)])

    assert (alone, against) == (0, 1)
    assert capsys.readouterr().out.splitlines()[-1] == "  REGRESSED  skill  demo  score 100 -> 100  keep -> remove"
