"""Stored reports turned into checks a pipeline can gate on, a JUnit file and a page."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest

from agent_config_evals.report import ReportError, collect, failed, read_report, summary_lines, to_junit

META = {"claude_cli": "2.1.325 (Claude Code)", "models": ["haiku"], "n": 3, "created_at": "2026-12-05T10:00:00+00:00"}


def route_prompt(prompt: str, expected: bool, hits: int, runs: int, **extra: Any) -> dict[str, Any]:
    return {
        "prompt": prompt,
        "kind": "agent",
        "target": "zebra-reporter",
        "expected": expected,
        "hits": hits,
        "runs": runs,
        "errors": 0,
        "error_reasons": {},
        "cost_usd": 0.01,
        **extra,
    }


def route_report(*prompts: dict[str, Any]) -> dict[str, Any]:
    return {
        "meta": {"command": "route", **META},
        "config": "cfg",
        "n": 3,
        "precision": 1.0,
        "recall": 0.5,
        "errors": 0,
        "cost_usd": 0.03,
        "targets": [{"kind": "agent", "target": "zebra-reporter", "precision": 1.0, "recall": 0.5}],
        "prompts": list(prompts),
    }


def trigger_report(*prompts: dict[str, Any]) -> dict[str, Any]:
    return {
        "meta": {"command": "triggers", **META},
        "skill": "demo",
        "precision": 1.0,
        "recall": 0.75,
        "errors": 0,
        "cost_usd": 0.5,
        "prompts": list(prompts),
    }


def arm(rate: float, decided: int = 6) -> dict[str, Any]:
    return {"operational_pass_rate": rate, "admitted": 6, "decided": decided, "errors": 6 - decided}


def compare_report(verdict: str, with_rate: float = 1.0, without: dict[str, Any] | None = None) -> dict[str, Any]:
    difference = None
    if without is not None and verdict != "not measured":
        difference = {"value": with_rate - without["operational_pass_rate"], "ci95_low": 0.5, "ci95_high": 1.0}
    return {
        "meta": {"command": "compare", **META},
        "skill": "demo",
        "with_skill": arm(with_rate),
        "without_skill": without,
        "difference": difference,
        "verdict": verdict,
        "cost_usd": 1.25,
    }


def artifact(name: str, verdict: str, obeyed: int, baseline: float) -> dict[str, Any]:
    return {
        "artifact": name,
        "obeyed": obeyed,
        "runs": 10,
        "obedience": obeyed / 10,
        "with_artifact": arm(obeyed / 10),
        "without_artifact": arm(baseline),
        "difference": {"value": obeyed / 10 - baseline, "ci95_low": 0.5, "ci95_high": 1.0},
        "verdict": verdict,
        "cost_usd": 0.2,
    }


def obey_report(*artifacts: dict[str, Any]) -> dict[str, Any]:
    return {
        "meta": {"command": "obey", **META},
        "config": "cfg",
        "verdict": "helps",
        "cost_usd": 0.4,
        "artifacts": list(artifacts),
    }


def statuses(data: dict[str, Any], min_rate: float = 0.5) -> list[str]:
    return [check.status for check in read_report(data, "r.json", min_rate).checks]


# --- one check per prompt, by rate ----------------------------------------------------------------


def test_a_route_prompt_passes_when_at_least_half_of_its_runs_gave_the_expected_result() -> None:
    report = route_report(
        route_prompt("reached in 2 of 3", True, 2, 3),
        route_prompt("reached in 1 of 3", True, 1, 3),
        route_prompt("reached in 1 of 2", True, 1, 2),
    )

    assert statuses(report) == ["passed", "failed", "passed"]


def test_a_prompt_expected_not_to_reach_passes_when_it_stays_away() -> None:
    report = route_report(route_prompt("stays away", False, 1, 3), route_prompt("reaches anyway", False, 2, 3))

    assert statuses(report) == ["passed", "failed"]


def test_min_rate_moves_the_line() -> None:
    report = route_report(route_prompt("reached in 2 of 3", True, 2, 3), route_prompt("always", True, 3, 3))

    assert statuses(report, min_rate=1.0) == ["failed", "passed"]


def test_a_failed_route_prompt_says_what_was_measured() -> None:
    report = route_report(route_prompt("report the zebra", True, 1, 3))

    (check,) = read_report(report, "r.json", 0.5).checks

    assert check.name == "[agent zebra-reporter] [yes] report the zebra"
    assert check.message == "reached in 1 of 3 runs (33%), expected to reach, needs 50%"
    assert check.rate == pytest.approx(1 / 3)


def test_a_passing_prompt_expected_to_stay_away_says_so() -> None:
    (check,) = read_report(route_report(route_prompt("write a poem", False, 0, 3)), "r.json", 0.5).checks

    assert check.name == "[agent zebra-reporter] [no] write a poem"
    assert check.message == "reached in 0 of 3 runs (0%), expected to stay away"
    assert check.rate == 1.0


def test_a_prompt_whose_runs_all_errored_is_an_error_and_not_a_failure() -> None:
    prompt = route_prompt("p", True, 0, 0, errors=3, error_reasons={"error_max_budget_usd": 2, "timeout": 1})

    (check,) = read_report(route_report(prompt), "r.json", 0.5).checks

    assert check.status == "error"
    assert check.message == "no run could be graded: 3 error(s) (error_max_budget_usd 2, timeout 1)"
    assert check.rate is None


def test_a_trigger_prompt_is_judged_by_its_fire_rate() -> None:
    report = trigger_report(
        {"prompt": "show the demo", "should_trigger": True, "fired": 3, "runs": 3},
        {"prompt": "run the demo", "should_trigger": True, "fired": 1, "runs": 3},
        {"prompt": "write a poem", "should_trigger": False, "fired": 0, "runs": 3},
        {"prompt": "format a table", "should_trigger": False, "fired": 3, "runs": 3},
    )

    suite = read_report(report, "r.json", 0.5)

    assert [(c.name, c.status) for c in suite.checks] == [
        ("[should fire] show the demo", "passed"),
        ("[should fire] run the demo", "failed"),
        ("[should not fire] write a poem", "passed"),
        ("[should not fire] format a table", "failed"),
    ]
    assert suite.checks[1].message == "fired in 1 of 3 runs (33%), expected to fire, needs 50%"
    assert suite.checks[3].message == "fired in 3 of 3 runs (100%), expected not to fire, needs 50%"
    assert (suite.command, suite.subject) == ("triggers", "demo")


# --- one check per skill or file, by verdict --------------------------------------------------------


@pytest.mark.parametrize(
    ("verdict", "status"),
    [("helps", "passed"), ("hurts", "failed"), ("no clear difference", "failed")],
)
def test_a_compare_report_is_one_check_decided_by_the_verdict(verdict: str, status: str) -> None:
    (check,) = read_report(compare_report(verdict, 1.0, arm(0.2)), "r.json", 0.5).checks

    assert (check.name, check.status) == ("demo", status)
    assert check.message == f"{verdict}: with 100%, without 20%, difference +80% [+50%, +100%]"
    assert check.rate == 1.0


def test_a_compare_without_a_baseline_is_skipped() -> None:
    (check,) = read_report(compare_report("not measured", 0.5), "r.json", 0.5).checks

    assert check.status == "skipped"
    assert check.message == "no baseline: with 50%"


def test_a_compare_arm_with_no_graded_run_is_an_error() -> None:
    (check,) = read_report(compare_report("not measured", 0.0, arm(0.0, decided=0)), "r.json", 0.5).checks

    assert check.status == "error"
    assert check.message == "an arm had no run that could be graded"


def test_an_obey_report_is_one_check_per_artifact() -> None:
    report = obey_report(artifact("CLAUDE.md", "helps", 10, 0.2), artifact(".claude/rules/git.md", "hurts", 3, 0.9))

    suite = read_report(report, "r.json", 0.5)

    assert [(c.name, c.status, c.rate) for c in suite.checks] == [
        ("CLAUDE.md", "passed", 1.0),
        (".claude/rules/git.md", "failed", 0.3),
    ]
    assert suite.checks[0].message == "helps: with 100%, without 20%, difference +80% [+50%, +100%]"
    assert (suite.command, suite.subject) == ("obey", "cfg")


def test_the_suite_summary_carries_the_numbers_of_the_report() -> None:
    assert read_report(route_report(), "r.json", 0.5).summary == {
        "precision": "100%",
        "recall": "50%",
        "errors": "0",
        "cost_usd": "0.0300",
    }
    assert read_report(obey_report(), "r.json", 0.5).summary == {"verdict": "helps", "cost_usd": "0.4000"}


# --- what is not a report ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"meta": {"command": "optimize"}}, "r.json: report reads triggers, compare, obey and route, not 'optimize'"),
        ({"prompts": []}, "r.json: report reads triggers, compare, obey and route, not None"),
        ({"meta": {"command": "route"}, "prompts": [{"prompt": "p"}]}, "r.json: route report is missing 'kind'"),
        ({"meta": {"command": "obey"}, "artifacts": {}}, "r.json: obey report: 'artifacts' is not a list"),
        ({"meta": {"command": "triggers"}, "prompts": 3}, "r.json: triggers report: 'prompts' is not a list"),
        (
            {"meta": {"command": "triggers"}, "prompts": [{"prompt": "p"}]},
            "r.json: triggers report is missing 'should_trigger'",
        ),
        (
            {"meta": {"command": "triggers"}, "prompts": [{"prompt": "p", "should_trigger": True}]},
            "r.json: triggers report is missing 'fired'",
        ),
        ({"meta": {"command": "triggers"}, "prompts": []}, "r.json: triggers report is missing 'skill'"),
        ({"meta": {"command": "route"}}, "r.json: route report is missing 'prompts'"),
        (
            {"meta": {"command": "route"}, "prompts": [{"prompt": "p", "kind": "agent", "target": "t"}]},
            "r.json: route report is missing 'expected'",
        ),
        ({"meta": {"command": "route"}, "prompts": ["p"]}, "r.json: route report is missing 'prompt'"),
        ({"meta": {"command": "compare"}}, "r.json: compare report is missing 'skill'"),
        ({"meta": {"command": "compare"}, "skill": "s"}, "r.json: compare report is missing 'with_skill'"),
        ({"meta": {"command": "obey"}, "artifacts": [{}]}, "r.json: obey report is missing 'artifact'"),
        (
            {"meta": {"command": "obey"}, "artifacts": [{"artifact": "CLAUDE.md"}]},
            "r.json: obey report is missing 'with_artifact'",
        ),
    ],
)
def test_a_report_of_another_shape_is_refused(data: dict[str, Any], message: str) -> None:
    with pytest.raises(ReportError) as error:
        read_report(data, "r.json", 0.5)

    assert str(error.value) == message


# --- finding reports -----------------------------------------------------------------------------


def store(root: Path, run: str, name: str, data: Any) -> Path:
    path = root / run / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


def test_a_directory_gives_every_report_in_its_runs_in_order(tmp_path: Path) -> None:
    store(tmp_path, "20261205T02-route", "route", route_report())
    store(tmp_path, "20261205T01-obey", "obey", obey_report())
    store(tmp_path, "20261205T03-regrade", "compare", compare_report("helps", 1.0, arm(0.0)))
    store(tmp_path, "20261205T04-optimize", "optimize", {"meta": {"command": "optimize"}})
    store(tmp_path, "20261205T05-calibrate", "calibrate", {"items": 3})

    suites = collect([tmp_path], 0.5)

    assert [(s.command, Path(s.source).parent.name) for s in suites] == [
        ("obey", "20261205T01-obey"),
        ("route", "20261205T02-route"),
        ("compare", "20261205T03-regrade"),
    ]


def test_a_run_directory_and_a_file_are_read_as_given(tmp_path: Path) -> None:
    route = store(tmp_path, "run-a", "route", route_report())
    store(tmp_path, "run-b", "triggers", trigger_report())

    suites = collect([route, tmp_path / "run-b"], 0.5)

    assert [s.command for s in suites] == ["route", "triggers"]
    assert suites[0].source == str(route)


def test_latest_keeps_the_newest_report_of_each_command_and_subject(tmp_path: Path) -> None:
    store(tmp_path, "20261201-route", "route", route_report(route_prompt("old", True, 0, 3)))
    store(tmp_path, "20261202-route", "route", route_report(route_prompt("new", True, 3, 3)))
    store(tmp_path, "20261203-route", "route", {**route_report(), "config": "other"})
    store(tmp_path, "20261201-obey", "obey", obey_report())

    suites = collect([tmp_path], 0.5, latest=True)

    assert [(s.command, s.subject, Path(s.source).parent.name) for s in suites] == [
        ("obey", "cfg", "20261201-obey"),
        ("route", "cfg", "20261202-route"),
        ("route", "other", "20261203-route"),
    ]


def test_a_path_with_no_report_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()

    with pytest.raises(ReportError, match=r"empty: no triggers, compare, obey or route report found$"):
        collect([tmp_path / "empty"], 0.5)
    with pytest.raises(ReportError, match=r"nowhere: no such file or directory$"):
        collect([tmp_path / "nowhere"], 0.5)


def test_a_file_that_is_not_json_is_an_error(tmp_path: Path) -> None:
    bad = tmp_path / "route.json"
    bad.write_text("{not json")
    listed = tmp_path / "list.json"
    listed.write_text("[]")

    with pytest.raises(ReportError, match=r"route.json: cannot read the report: "):
        collect([bad], 0.5)
    with pytest.raises(ReportError, match=r"list.json: cannot read the report: not a JSON object$"):
        collect([listed], 0.5)


# --- the text a terminal shows ----------------------------------------------------------------------


def suites_with_every_status() -> list[Any]:
    return [
        read_report(
            route_report(route_prompt("hit", True, 3, 3), route_prompt("miss", True, 0, 3)), "a/route.json", 0.5
        ),
        read_report(compare_report("not measured", 0.5), "b/compare.json", 0.5),
        read_report(
            route_report(route_prompt("p", True, 0, 0, errors=1, error_reasons={"timeout": 1})), "c/route.json", 0.5
        ),
    ]


def test_the_summary_lists_what_did_not_pass_and_the_totals() -> None:
    assert summary_lines(suites_with_every_status()) == [
        "route cfg  1 passed, 1 failed  (a/route.json)",
        "  FAILED  [agent zebra-reporter] [yes] miss: reached in 0 of 3 runs (0%), expected to reach, needs 50%",
        "compare demo  1 skipped  (b/compare.json)",
        "route cfg  1 error  (c/route.json)",
        "  ERROR  [agent zebra-reporter] [yes] p: no run could be graded: 1 error(s) (timeout 1)",
        "4 check(s): 1 passed, 1 failed, 1 error, 1 skipped",
    ]


def test_a_failure_or_an_error_fails_the_gate_and_a_skip_does_not() -> None:
    passing, skipped, errored = (
        read_report(route_report(route_prompt("hit", True, 3, 3)), "r.json", 0.5),
        read_report(compare_report("not measured", 0.5), "r.json", 0.5),
        read_report(route_report(route_prompt("p", True, 0, 0, errors=1)), "r.json", 0.5),
    )
    failing = read_report(route_report(route_prompt("miss", True, 0, 3)), "r.json", 0.5)

    assert failed([passing, skipped]) is False
    assert failed([passing, failing]) is True
    assert failed([errored]) is True
    assert failed([]) is False


# --- JUnit ---------------------------------------------------------------------------------------


def test_junit_counts_and_names_every_check() -> None:
    root = ElementTree.fromstring(to_junit(suites_with_every_status()))

    assert root.tag == "testsuites"
    assert root.attrib == {
        "name": "agent-config-evals",
        "tests": "4",
        "failures": "1",
        "errors": "1",
        "skipped": "1",
    }
    first, second, third = root.findall("testsuite")
    assert first.attrib == {
        "name": "route: cfg",
        "tests": "2",
        "failures": "1",
        "errors": "0",
        "skipped": "0",
        "timestamp": "2026-12-05T10:00:00+00:00",
        "file": "a/route.json",
    }
    assert [(case.get("classname"), case.get("name")) for case in first.findall("testcase")] == [
        ("route.cfg", "[agent zebra-reporter] [yes] hit"),
        ("route.cfg", "[agent zebra-reporter] [yes] miss"),
    ]
    assert (second.get("skipped"), third.get("errors")) == ("1", "1")


def test_junit_marks_failure_error_and_skip_with_the_message() -> None:
    root = ElementTree.fromstring(to_junit(suites_with_every_status()))
    hit, miss, skipped, errored = root.iter("testcase")

    assert [child.tag for child in hit] == ["properties"]
    failure = miss.find("failure")
    assert failure is not None
    assert failure.attrib == {
        "type": "rate",
        "message": "reached in 0 of 3 runs (0%), expected to reach, needs 50%",
    }
    skip = skipped.find("skipped")
    assert skip is not None and skip.get("message") == "no baseline: with 50%"
    error = errored.find("error")
    assert error is not None
    assert error.attrib == {"type": "infrastructure", "message": "no run could be graded: 1 error(s) (timeout 1)"}


def test_junit_calls_a_verdict_failure_a_verdict() -> None:
    root = ElementTree.fromstring(to_junit([read_report(compare_report("hurts", 0.2, arm(0.9)), "r.json", 0.5)]))

    failure = root.find("testsuite/testcase/failure")

    assert failure is not None and failure.get("type") == "verdict"


def properties(element: ElementTree.Element) -> dict[str, str]:
    return {p.attrib["name"]: p.attrib["value"] for p in element.findall("properties/property")}


def test_junit_keeps_the_numbers_as_properties() -> None:
    root = ElementTree.fromstring(to_junit(suites_with_every_status()))
    suite = root.find("testsuite")
    assert suite is not None
    hit = suite.find("testcase")
    assert hit is not None

    assert properties(suite) == {
        "precision": "100%",
        "recall": "50%",
        "errors": "0",
        "cost_usd": "0.0300",
        "claude_cli": "2.1.325 (Claude Code)",
        "models": "haiku",
        "n": "3",
    }
    assert properties(hit) == {"status": "passed", "rate": "1.0000", "hits": "3", "runs": "3", "expected": "true"}


def test_junit_stays_well_formed_with_markup_and_control_characters_in_a_prompt() -> None:
    prompt = 'say <b>"hi"</b> & ring\x07 the bell\x00'
    text = to_junit([read_report(route_report(route_prompt(prompt, True, 3, 3)), "r.json", 0.5)])

    case = ElementTree.fromstring(text).find("testsuite/testcase")

    assert text.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<testsuites ')
    assert case is not None
    assert case.get("name") == '[agent zebra-reporter] [yes] say <b>"hi"</b> & ring� the bell�'


# --- the details a pipeline reads ----------------------------------------------------------------


def test_a_rate_check_records_what_decided_it_and_its_counts() -> None:
    report = route_report(route_prompt("stays away", False, 1, 4, errors=2))

    (check,) = read_report(report, "r.json", 0.5).checks

    assert check.kind == "rate"
    assert check.properties == {
        "status": "passed",
        "rate": "0.7500",
        "hits": "1",
        "runs": "4",
        "expected": "false",
        "errors": "2",
    }


def test_an_errored_prompt_without_reasons_says_only_the_count() -> None:
    (check,) = read_report(route_report(route_prompt("p", True, 0, 0, errors=2)), "r.json", 0.5).checks

    assert (check.kind, check.message, check.properties) == ("rate", "no run could be graded: 2 error(s)", {})


def test_a_verdict_check_records_the_two_rates_and_the_interval() -> None:
    (check,) = read_report(compare_report("helps", 1.0, arm(0.2)), "r.json", 0.5).checks

    assert check.kind == "verdict"
    assert check.properties == {
        "status": "passed",
        "verdict": "helps",
        "with_rate": "1.0000",
        "without_rate": "0.2000",
        "difference": "0.8000",
        "ci95_low": "0.5000",
        "ci95_high": "1.0000",
    }


def test_a_skipped_and_an_errored_verdict_check_are_still_verdict_checks() -> None:
    (skipped,) = read_report(compare_report("not measured", 0.5), "r.json", 0.5).checks
    (errored,) = read_report(compare_report("not measured", 0.0, arm(0.0, decided=0)), "r.json", 0.5).checks

    assert (skipped.kind, skipped.properties) == ("verdict", {})
    assert (errored.name, errored.kind, errored.rate) == ("demo", "verdict", None)


def test_an_arm_without_a_rate_is_shown_as_not_available() -> None:
    report = compare_report("not measured", 0.5)
    report["with_skill"] = {"operational_pass_rate": None, "admitted": 0, "decided": 0}
    without_rate = compare_report("no clear difference", 0.5, arm(0.5))
    without_rate["without_skill"] = {"admitted": 3, "decided": 3}
    without_rate["difference"] = None

    (skipped,) = read_report(report, "r.json", 0.5).checks
    (compared,) = read_report(without_rate, "r.json", 0.5).checks

    assert (skipped.message, skipped.rate) == ("no baseline: with n/a", None)
    assert compared.message == "no clear difference: with 50%, without n/a"
    assert compared.properties == {"status": "failed", "verdict": "no clear difference", "with_rate": "0.5000"}


def test_a_report_without_a_cost_counts_as_no_cost() -> None:
    report = route_report()
    del report["cost_usd"]

    suite = read_report(report, "r.json", 0.5)

    assert suite.cost_usd == 0.0
    assert "cost_usd" not in suite.summary


def test_several_models_are_listed_in_the_junit_properties() -> None:
    report = route_report()
    report["meta"] = {"command": "route", "models": ["haiku", "opus"], "judge_model": "sonnet", "split": "dev"}

    root = ElementTree.fromstring(to_junit([read_report(report, "r.json", 0.5)]))
    suite = root.find("testsuite")
    assert suite is not None

    assert "timestamp" not in suite.attrib
    assert properties(suite) == {
        "precision": "100%",
        "recall": "50%",
        "errors": "0",
        "cost_usd": "0.0300",
        "models": "haiku, opus",
        "judge_model": "sonnet",
        "split": "dev",
    }
