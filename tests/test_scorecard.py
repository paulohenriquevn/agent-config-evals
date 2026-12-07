"""The scorecard: which item of a configuration each report speaks about, and the score that follows."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest

from agent_config_evals.agent_config import load_agent_config
from agent_config_evals.config_lint import lint_config
from agent_config_evals.lint import LintIssue
from agent_config_evals.report import failed, read_report, to_junit
from agent_config_evals.scorecard import (
    ACTIONS,
    Change,
    Item,
    action_counts,
    action_lines,
    advise,
    average_score,
    below,
    build_scorecard,
    change_lines,
    compare_scorecards,
    f1,
    item_key,
    scorecard_lines,
    scorecard_warnings,
)


def suite(command: str, source: str = "r.json", **data: Any) -> Any:
    meta = {"command": command, **data.pop("meta", {})}
    subject = {"skill": "demo"} if command in ("triggers", "compare") else {"config": "cfg"}
    return read_report({"meta": meta, **subject, **data}, source)


def arm(rate: float | None) -> dict[str, Any]:
    return {"operational_pass_rate": rate, "admitted": 4, "decided": 4}


def obey(*artifacts: tuple[str, float | None, float | None], **extra: Any) -> Any:
    listed = [
        {
            "artifact": name,
            "with_artifact": arm(rate),
            "without_artifact": arm(0.0),
            "difference": None if value is None else {"value": value, "ci95_low": 0.0, "ci95_high": 1.0},
            "verdict": "helps",
        }
        for name, rate, value in artifacts
    ]
    return suite("obey", artifacts=listed, **extra)


def route(*targets: tuple[str, str, float | None, float | None], **extra: Any) -> Any:
    listed = [{"kind": k, "target": t, "precision": p, "recall": r} for k, t, p, r in targets]
    return suite("route", prompts=[], targets=listed, **extra)


def write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def agent_file(name: str, description: str = "Reviews pull requests.") -> str:
    return f"---\nname: {name}\ndescription: {description}\n---\nBody.\n"


# --- which item a path names ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("artifact", "key"),
    [
        ("CLAUDE.md", ("memory", "CLAUDE.md")),
        ("AGENTS.md", ("memory", "AGENTS.md")),
        (".claude/CLAUDE.md", ("memory", ".claude/CLAUDE.md")),
        (".claude/rules/git.md", ("rule", ".claude/rules/git.md")),
        (".claude/rules/python/style.md", ("rule", ".claude/rules/python/style.md")),
        (".claude/rules", ("other", ".claude/rules")),
        (".claude/rules/notes.txt", ("other", ".claude/rules/notes.txt")),
        (".claude/agents/reviewer.md", ("agent", "reviewer")),
        (".claude/agents/mapped.md", ("agent", "code-reviewer")),
        (".claude/agents/data.json", ("other", ".claude/agents/data.json")),
        (".claude/skills/demo", ("skill", "demo")),
        (".claude/skills/demo/SKILL.md", ("skill", "demo")),
        (".claude/skills/demo/scripts/run.py", ("skill", "demo")),
        (".claude/skills", ("other", ".claude/skills")),
        ("docs/CLAUDE.md", ("other", "docs/CLAUDE.md")),
        ("skills/demo/SKILL.md", ("other", "skills/demo/SKILL.md")),
    ],
)
def test_a_path_names_an_item(artifact: str, key: tuple[str, str]) -> None:
    assert item_key(artifact, {".claude/agents/mapped.md": "code-reviewer"}) == key


@pytest.mark.parametrize(
    ("precision", "recall", "expected"),
    [
        (1.0, 1.0, 1.0),
        (1.0, 0.5, 2 / 3),
        (0.5, 1.0, 2 / 3),
        (None, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (1.0, None, None),
        # A report edited by hand, or cut short: a recall with no precision still scores 0.
        (None, 0.5, 0.0),
    ],
)
def test_f1(precision: float | None, recall: float | None, expected: float | None) -> None:
    assert f1(precision, recall) == pytest.approx(expected)


# --- what each report says -----------------------------------------------------------------------


def test_obey_gives_followed_and_effect_per_artifact() -> None:
    items = build_scorecard([obey(("CLAUDE.md", 1.0, 0.8), (".claude/rules/git.md", 0.75, 0.25))])

    assert items == [
        Item("memory", "CLAUDE.md", {"followed": 100.0, "effect": 80.0}, verdict="helps"),
        Item("rule", ".claude/rules/git.md", {"followed": 75.0, "effect": 25.0}, verdict="helps"),
    ]
    assert [item.score for item in items] == [90.0, 50.0]


@pytest.mark.parametrize(("value", "effect"), [(-0.4, 0.0), (0.0, 0.0), (1.0, 100.0), (1.5, 100.0)])
def test_effect_stays_between_0_and_100(value: float, effect: float) -> None:
    (item,) = build_scorecard([obey(("CLAUDE.md", 0.5, value))])

    assert item.dimensions == {"followed": 50.0, "effect": effect}


def test_an_arm_without_a_rate_or_a_difference_gives_no_dimension() -> None:
    (item,) = build_scorecard([obey(("CLAUDE.md", None, None))])

    assert (item.dimensions, item.measured, item.score) == ({}, False, None)


def test_compare_and_triggers_speak_about_the_skill() -> None:
    compare = suite(
        "compare",
        with_skill=arm(0.5),
        without_skill=arm(0.0),
        difference={"value": 0.5, "ci95_low": 0.1, "ci95_high": 0.9},
        verdict="helps",
    )
    triggers = suite("triggers", prompts=[], precision=1.0, recall=0.5)

    (item,) = build_scorecard([compare, triggers])

    reached = pytest.approx(200 / 3)
    assert item == Item("skill", "demo", {"followed": 50.0, "effect": 50.0, "reached": reached}, verdict="helps")
    assert item.score == pytest.approx((50 + 50 + 200 / 3) / 3)


def test_a_compare_without_a_baseline_has_no_effect_and_triggers_without_recall_no_reach() -> None:
    compare = suite("compare", with_skill=arm(1.0), without_skill=None, difference=None, verdict="not measured")
    triggers = suite("triggers", prompts=[])

    (item,) = build_scorecard([compare, triggers])

    assert item.dimensions == {"followed": 100.0}


def test_route_speaks_about_the_subagent_and_the_file_it_loads() -> None:
    items = build_scorecard(
        [route(("agent", "zebra-reporter", 1.0, 1 / 3), ("loads", ".claude/rules/python.md", 1.0, 1.0))]
    )

    assert items == [
        Item("rule", ".claude/rules/python.md", {"reached": 100.0}),
        Item("agent", "zebra-reporter", {"reached": 50.0}),
    ]


def test_a_route_report_without_targets_measures_nothing() -> None:
    assert build_scorecard([suite("route", prompts=[])]) == []


def test_a_later_report_replaces_the_same_dimension_and_keeps_the_others() -> None:
    first = obey(("CLAUDE.md", 0.5, 0.5))
    reach = route(("loads", "CLAUDE.md", 1.0, 1.0))
    second = obey(("CLAUDE.md", 1.0, None))

    (item,) = build_scorecard([first, reach, second])

    assert item.dimensions == {"followed": 100.0, "effect": 50.0, "reached": 100.0}


def test_items_are_ordered_by_kind_and_then_by_name() -> None:
    items = build_scorecard(
        [
            obey(
                (".claude/skills/zeta", 1.0, None),
                ("notes.md", 1.0, None),
                (".claude/agents/b.md", 1.0, None),
                (".claude/rules/b.md", 1.0, None),
                (".claude/rules/a.md", 1.0, None),
                ("CLAUDE.md", 1.0, None),
                ("AGENTS.md", 1.0, None),
            )
        ]
    )

    assert [(item.kind, item.name) for item in items] == [
        ("memory", "AGENTS.md"),
        ("memory", "CLAUDE.md"),
        ("rule", ".claude/rules/a.md"),
        ("rule", ".claude/rules/b.md"),
        ("agent", "b"),
        ("skill", "zeta"),
        ("other", "notes.md"),
    ]


# --- with the configuration ----------------------------------------------------------------------


def test_the_configuration_lists_every_item_measured_or_not(tmp_path: Path) -> None:
    config = load_agent_config(
        write(
            tmp_path,
            {
                "CLAUDE.md": "Memory.\n",
                ".claude/rules/git.md": "Rule.\n",
                ".claude/agents/reviewer-file.md": agent_file("reviewer"),
                ".claude/skills/demo/SKILL.md": "---\nname: demo\ndescription: Demo.\n---\n",
                ".claude/skills/demo/scripts/run.py": "print()\n",
            },
        )
    )
    reports = [obey((".claude/agents/reviewer-file.md", 1.0, 1.0)), route(("agent", "reviewer", 1.0, 1.0))]

    items = build_scorecard(reports, config, lint_config(config))

    assert items == [
        Item("memory", "CLAUDE.md", {"lint": 100.0}, context_chars=8),
        Item("rule", ".claude/rules/git.md", {"lint": 100.0}, context_chars=6),
        Item("agent", "reviewer", dict.fromkeys(("followed", "effect", "reached", "lint"), 100.0), (), "helps", 0, 22),
        Item("skill", "demo", {"lint": 100.0}, context_chars=5),
    ]
    assert [item.measured for item in items] == [False, False, True, False]
    assert [item.score for item in items] == [None, None, 100.0, None]


def test_a_directory_of_skills_without_its_own_skill_file_is_not_an_item(tmp_path: Path) -> None:
    skill = "---\nname: demo\ndescription: Demo.\n---\n"
    config = load_agent_config(
        write(
            tmp_path,
            {
                ".claude/skills/demo/SKILL.md": skill,
                ".claude/skills/.trash/old/SKILL.md": skill,
                ".claude/skills/synced/notes.md": "Notes.\n",
            },
        )
    )

    assert build_scorecard([], config) == [Item("skill", "demo", {"lint": 100.0}, context_chars=5)]


def test_lint_is_100_clean_50_with_a_warning_and_0_with_an_error(tmp_path: Path) -> None:
    config = load_agent_config(
        write(
            tmp_path,
            {
                "CLAUDE.md": "Memory.\n",
                "AGENTS.md": "Ignored.\n",
                ".claude/rules/broken.md": "---\nglobs: [a\n---\nRule.\n",
                ".claude/agents/a.md": agent_file("a", "Reviews pull requests for bugs."),
                ".claude/agents/b.md": agent_file("b", "Reviews pull requests for bugs."),
            },
        )
    )

    items = {item.name: item for item in build_scorecard([], config, lint_config(config))}

    assert items["CLAUDE.md"].dimensions == {"lint": 100.0}
    assert (items["AGENTS.md"].dimensions, items["AGENTS.md"].issues) == ({"lint": 0.0}, ("error agents-md-ignored",))
    assert items[".claude/rules/broken.md"].dimensions == {"lint": 50.0}
    assert items[".claude/rules/broken.md"].issues == ("warning rule-frontmatter",)
    assert (items["a"].issues, items["b"].issues) == (("warning agent-overlap",), ("warning agent-overlap",))


def test_an_error_outweighs_a_warning_on_the_same_item(tmp_path: Path) -> None:
    config = load_agent_config(write(tmp_path, {"CLAUDE.md": "Memory.\n"}))
    issues = [LintIssue("warning", "w", "m", ("CLAUDE.md",)), LintIssue("error", "e", "m", ("CLAUDE.md",))]

    (item,) = build_scorecard([], config, issues)

    assert (item.dimensions, item.issues) == ({"lint": 0.0}, ("warning w", "error e"))


def test_lint_counts_in_the_score_of_a_measured_item(tmp_path: Path) -> None:
    config = load_agent_config(write(tmp_path, {"CLAUDE.md": "Memory.\n"}))
    issue = LintIssue("warning", "w", "m", ("CLAUDE.md",))

    (item,) = build_scorecard([obey(("CLAUDE.md", 1.0, None))], config, [issue])

    assert item.dimensions == {"followed": 100.0, "lint": 50.0}
    assert item.score == 75.0


def test_an_issue_about_no_file_touches_no_item(tmp_path: Path) -> None:
    config = load_agent_config(write(tmp_path, {"CLAUDE.md": "Memory.\n"}))

    (item,) = build_scorecard([], config, [LintIssue("error", "always-loaded-budget", "too much")])

    assert item.dimensions == {"lint": 100.0}


def test_every_lint_issue_about_a_file_names_it(tmp_path: Path) -> None:
    config = load_agent_config(
        write(
            tmp_path / "cfg",
            {
                "CLAUDE.md": "Memory.\n",
                "AGENTS.md": "Ignored.\n",
                ".claude/rules/broken.md": "---\nglobs: [a\n---\nRule.\n",
                ".claude/rules/paths.md": "---\npaths: [a\n---\nRule.\n",
                ".claude/rules/unmatched.md": "---\npaths: src/**/*.go\n---\nRule.\n",
                ".claude/agents/plain.md": "No frontmatter.\n",
                ".claude/agents/nameless.md": "---\ndescription: Something.\n---\n",
                ".claude/agents/a.md": agent_file("a", "Reviews pull requests for bugs."),
                ".claude/agents/b.md": agent_file("b", "Reviews pull requests for bugs."),
                ".claude/agents/c.md": agent_file("a", "Writes release notes."),
            },
        )
    )
    (tmp_path / "repo").mkdir()

    found = {(i.code, i.files) for i in lint_config(config, budget=1, repo=tmp_path / "repo")}

    assert found == {
        ("always-loaded-budget", ()),
        ("agents-md-ignored", ("AGENTS.md",)),
        ("rule-frontmatter", (".claude/rules/broken.md",)),
        ("rule-frontmatter", (".claude/rules/paths.md",)),
        ("rule-paths-unmatched", (".claude/rules/unmatched.md",)),
        ("agent-frontmatter", (".claude/agents/plain.md",)),
        ("agent-frontmatter", (".claude/agents/nameless.md",)),
        ("duplicate-agent", (".claude/agents/a.md", ".claude/agents/c.md")),
        ("agent-overlap", (".claude/agents/a.md", ".claude/agents/b.md")),
    }


def test_the_agents_of_a_configuration_come_with_their_file(tmp_path: Path) -> None:
    config = load_agent_config(
        write(
            tmp_path,
            {
                ".claude/agents/file-one.md": agent_file("one"),
                ".claude/agents/plain.md": "No frontmatter.\n",
                ".claude/agents/blank.md": "---\nname: '  '\n---\n",
            },
        )
    )

    assert config.agents() == [("one", ".claude/agents/file-one.md")]
    assert config.agent_names() == ["one"]


# --- score, average and the line a pipeline draws ------------------------------------------------------


def test_the_average_is_over_measured_items_only() -> None:
    items = [
        Item("memory", "a", {"followed": 100.0}),
        Item("rule", "b", {"lint": 0.0}),
        Item("rule", "c", {"reached": 50.0}),
    ]

    assert average_score(items) == 75.0
    assert average_score(items[1:2]) is None
    assert average_score([]) is None


def test_only_a_measured_item_can_be_below_the_line() -> None:
    measured, unmeasured = Item("rule", "a", {"reached": 50.0}), Item("rule", "b", {"lint": 0.0})

    assert below(measured, 50.1) is True
    assert below(measured, 50.0) is False
    assert below(measured, None) is False
    assert below(unmeasured, 100.0) is False


def test_the_scorecard_lines() -> None:
    items = [
        Item("memory", "CLAUDE.md", {"followed": 100.0, "effect": 80.0, "lint": 100.0}),
        Item("rule", ".claude/rules/git.md", {"lint": 50.0}, ("warning rule-frontmatter",)),
        Item("agent", "helper", {"reached": 49.6}),
        Item("skill", "demo", {}),
    ]

    assert scorecard_lines(items, 60) == [
        "items: 2 of 4 measured, average score 71",
        "   93  memory CLAUDE.md  followed 100, effect 80, lint 100",
        "    -  rule   .claude/rules/git.md  not measured, lint 50",
        "   50  agent  helper  reached 50  BELOW 60",
        "    -  skill  demo  not measured",
    ]
    assert scorecard_lines(items)[3] == "   50  agent  helper  reached 50"
    assert scorecard_lines([]) == []
    assert scorecard_lines(items[3:])[0] == "items: 0 of 1 measured, average score -"


# --- reports of another configuration ----------------------------------------------------------------


def test_reports_of_two_configurations_are_warned_about() -> None:
    first = obey(source="a/obey.json", meta={"config_sha256": "aaa"})
    same = route(source="b/route.json", meta={"config_sha256": "aaa"})
    other = route(source="c/route.json", meta={"config_sha256": "bbb"})
    no_hash = suite("triggers", prompts=[])

    assert scorecard_warnings([no_hash, first, same]) == []
    assert scorecard_warnings([no_hash]) == []
    assert scorecard_warnings([no_hash, first, other]) == [
        (
            "c/route.json measured a configuration other than the one a/obey.json measured, or another version of it; "
            "items with the same name are shown as one"
        )
    ]


def test_a_report_is_compared_with_the_configuration_given(tmp_path: Path) -> None:
    config = load_agent_config(write(tmp_path, {"CLAUDE.md": "Memory.\n"}))
    current = obey(source="a/obey.json", meta={"config_sha256": config.sha256()})
    stale = obey(source="b/obey.json", meta={"config_sha256": "old"})

    assert scorecard_warnings([current], config) == []
    assert scorecard_warnings([], config) == []
    assert scorecard_warnings([stale, current], config) == [
        (
            f"b/obey.json measured a configuration other than the configuration at {tmp_path}, "
            "or another version of it; items with the same name are shown as one"
        )
    ]


# --- in the JUnit file and on the page ---------------------------------------------------------------

ITEMS = [
    Item("memory", "CLAUDE.md", {"followed": 100.0, "effect": 80.0, "lint": 100.0}),
    Item(
        "rule", ".claude/rules/<git>.md", {"lint": 50.0}, ("warning rule-frontmatter", "warning rule-paths-unmatched")
    ),
    Item("agent", "helper", {"reached": 50.0}),
]


def properties(element: ElementTree.Element) -> dict[str, str]:
    return {p.attrib["name"]: p.attrib["value"] for p in element.findall("properties/property")}


def test_junit_carries_the_scorecard_as_a_last_suite() -> None:
    checks = route(("agent", "helper", 1.0, 1.0))

    root = ElementTree.fromstring(to_junit([checks], ITEMS, 60))

    assert root.attrib == {"name": "agent-config-evals", "tests": "3", "failures": "1", "errors": "0", "skipped": "1"}
    items = root.findall("testsuite")[-1]
    assert items.attrib == {"name": "items", "tests": "3", "failures": "1", "errors": "0", "skipped": "1"}
    assert properties(items) == {"measured": "2", "items": "3", "average_score": "71.7"}
    memory, rule, agent = items.findall("testcase")
    assert memory.attrib == {"classname": "items.memory", "name": "CLAUDE.md"}
    assert properties(memory) == {
        "score": "93.3",
        "followed": "100.0",
        "effect": "80.0",
        "lint": "100.0",
        "action": "keep",
        "action_reason": "measured, and nothing against it",
    }
    assert [child.tag for child in memory] == ["properties"]
    assert properties(rule) == {
        "lint": "50.0",
        "lint_issues": "warning rule-frontmatter; warning rule-paths-unmatched",
        "action": "improve",
        "action_reason": "lint: warning rule-frontmatter, warning rule-paths-unmatched",
    }
    assert properties(agent)["action_reason"] == "score 50 is under 60"
    assert "context_chars" not in properties(agent)
    with_cost = ElementTree.fromstring(to_junit([], [Item("rule", "r", {}, context_chars=0)]))
    assert properties(with_cost.findall("testsuite/testcase")[0])["context_chars"] == "0"
    skipped = rule.find("skipped")
    assert skipped is not None
    assert skipped.attrib == {"message": "not measured: no report says anything about this item"}
    failure = agent.find("failure")
    assert failure is not None
    assert failure.attrib == {"message": "score 50 is under 60", "type": "score"}


def test_junit_without_a_line_fails_no_item_and_without_items_has_no_such_suite() -> None:
    with_items = ElementTree.fromstring(to_junit([], ITEMS))
    without = ElementTree.fromstring(to_junit([], []))

    assert with_items.attrib["failures"] == "0"
    assert without.findall("testsuite") == []
    assert "average_score" not in properties(ElementTree.fromstring(to_junit([], ITEMS[1:2])).findall("testsuite")[0])


def test_junit_fails_an_item_that_regressed_even_when_no_run_measured_it() -> None:
    item = Item("rule", "r", {"lint": 50.0}, ("warning rule-frontmatter",))
    other = Item("rule", "s", {"lint": 100.0})
    changes = [Change("rule", "r", None, None, "keep", "improve"), Change("rule", "s", None, None, "keep", "measure")]

    root = ElementTree.fromstring(to_junit([], [item, other], None, changes))

    assert root.attrib == {"name": "agent-config-evals", "tests": "2", "failures": "1", "errors": "0", "skipped": "1"}
    regressed, same = root.findall("testsuite/testcase")
    assert [child.tag for child in regressed] == ["properties", "failure"]
    assert regressed.find("failure").attrib == {  # type: ignore[union-attr]
        "message": "was keep in the baseline and is improve now",
        "type": "regression",
    }
    assert [child.tag for child in same] == ["properties", "skipped"]


def test_an_item_under_the_line_fails_the_gate() -> None:
    assert failed([], ITEMS, 60) is True
    assert failed([], ITEMS, 50) is False
    assert failed([], ITEMS) is False


# --- what an item costs and what to do with it -------------------------------------------------------


def test_the_context_of_an_item_is_what_it_loads_in_every_session(tmp_path: Path) -> None:
    config = load_agent_config(
        write(
            tmp_path,
            {
                "CLAUDE.md": "Memory.\n",
                ".claude/rules/always.md": "Always.\n",
                ".claude/rules/scoped.md": "---\npaths: ['src/**']\n---\nOnly under src.\n",
                ".claude/agents/reviewer-file.md": agent_file("reviewer", "Reviews."),
                ".claude/skills/demo/SKILL.md": "---\nname: demo\ndescription: A long demo.\n---\nBody not loaded.\n",
            },
        )
    )

    with_config = {item.name: item.context_chars for item in build_scorecard([], config)}
    without = build_scorecard([obey(("CLAUDE.md", 1.0, 1.0))])

    assert with_config == {
        "CLAUDE.md": 8,
        ".claude/rules/always.md": 8,
        ".claude/rules/scoped.md": 0,
        "reviewer": 8,
        "demo": 12,
    }
    assert [item.context_chars for item in without] == [None]


def checked_route(*prompts: tuple[str, str, int], **extra: Any) -> Any:
    """A route report with one target per (kind, target) and one prompt per entry, hit in `hits` of 3 runs."""
    listed = [
        {"prompt": f"p{i}", "kind": k, "target": t, "expected": True, "hits": hits, "runs": 3}
        for i, (k, t, hits) in enumerate(prompts)
    ]
    targets = [
        {"kind": k, "target": t, "precision": 1.0, "recall": 1.0}
        for k, t in dict.fromkeys((k, t) for k, t, _ in prompts)
    ]
    return suite("route", prompts=listed, targets=targets, **extra)


def test_route_counts_the_failed_prompts_of_each_target_and_only_of_it() -> None:
    report = checked_route(
        ("agent", "helper", 0), ("agent", "helper", 3), ("agent", "helper", 0), ("agent", "other", 3)
    )

    helper, other = build_scorecard([report])

    assert (helper.name, helper.missed, other.name, other.missed) == ("helper", 2, "other", 0)


def test_a_prompt_in_error_is_not_a_failed_prompt() -> None:
    errored = {"prompt": "p", "kind": "agent", "target": "helper", "expected": True, "hits": 0, "runs": 0, "errors": 1}
    target = {"kind": "agent", "target": "helper", "precision": 1.0, "recall": 1.0}

    (item,) = build_scorecard([suite("route", prompts=[errored], targets=[target])])

    assert item.missed == 0


def test_triggers_counts_every_failed_prompt_of_the_skill() -> None:
    prompts = [
        {"prompt": f"p{i}", "should_trigger": True, "fired": fired, "runs": 2} for i, fired in enumerate((0, 2, 0))
    ]

    (item,) = build_scorecard([suite("triggers", prompts=prompts, precision=1.0, recall=0.5)])

    assert item.missed == 2


def test_a_later_report_replaces_the_verdict_and_the_failed_prompts() -> None:
    hurting = obey(("CLAUDE.md", 0.5, -0.5))
    hurting.data["artifacts"][0]["verdict"] = "hurts"
    target = ("memory", "CLAUDE.md", 0)
    first, second = checked_route(target), checked_route(("memory", "CLAUDE.md", 3))

    (old_first,) = build_scorecard([obey(("CLAUDE.md", 1.0, 1.0)), second, hurting, first])
    (new_first,) = build_scorecard([hurting, first, obey(("CLAUDE.md", 1.0, 1.0)), second])

    assert (old_first.verdict, old_first.missed) == ("hurts", 1)
    assert (new_first.verdict, new_first.missed) == ("helps", 0)


MEASURED = {"followed": 100.0, "effect": 50.0}


@pytest.mark.parametrize(
    ("item", "min_score", "advice"),
    [
        (Item("rule", "r", MEASURED, verdict="helps"), None, ("keep", "measured, and nothing against it")),
        (
            Item("rule", "r", MEASURED, verdict="helps", context_chars=900),
            60,
            ("keep", "measured, and nothing against it"),
        ),
        (Item("rule", "r", MEASURED, verdict="hurts"), None, ("remove", "the runs without it did better")),
        (
            Item("rule", "r", MEASURED, ("error x",), "hurts", 2, 900),
            90,
            ("remove", "the runs without it did better; it costs 900 chars in every session"),
        ),
        (
            Item("rule", "r", MEASURED, verdict="hurts", context_chars=0),
            None,
            ("remove", "the runs without it did better"),
        ),
        (Item("agent", "a", {"reached": 50.0}, missed=1), None, ("improve", "1 prompt about it failed")),
        (Item("agent", "a", {"reached": 50.0}, missed=2), None, ("improve", "2 prompts about it failed")),
        (Item("rule", "r", {"lint": 0.0}, ("error x", "warning y")), None, ("improve", "lint: error x, warning y")),
        (Item("rule", "r", MEASURED), 75.1, ("improve", "score 75 is under 75")),
        (Item("rule", "r", MEASURED), 75.0, ("keep", "measured, and nothing against it")),
        (
            Item("rule", "r", {"reached": 10.0, "lint": 50.0}, ("warning y",), "no clear difference", 1),
            40,
            ("improve", "score 30 is under 40; 1 prompt about it failed; lint: warning y"),
        ),
        (
            Item("rule", "r", MEASURED, verdict="no clear difference"),
            None,
            ("retest", "no difference found with it or without it"),
        ),
        (
            Item("rule", "r", MEASURED, verdict="no clear difference", context_chars=12),
            None,
            ("retest", "no difference found with it or without it; it costs 12 chars in every session"),
        ),
        (
            Item("rule", "r", MEASURED, verdict="no clear difference", context_chars=12, unclear="what was seen"),
            None,
            ("retest", "what was seen; it costs 12 chars in every session"),
        ),
        (Item("skill", "s", {}), 60, ("measure", "no eval covers it")),
        (
            Item("rule", "r", {"lint": 100.0}, context_chars=4321),
            None,
            ("measure", "no eval covers it"),
        ),
        (Item("skill", "s", {}, verdict="not measured"), None, ("measure", "no eval covers it")),
    ],
)
def test_the_action_is_the_first_rule_that_applies(
    item: Item, min_score: float | None, advice: tuple[str, str]
) -> None:
    assert advise(item, min_score) == advice


ADVISED = [
    Item("memory", "CLAUDE.md", MEASURED, verdict="helps"),
    Item("rule", "a", {"lint": 100.0}),
    Item("rule", "b", MEASURED, verdict="hurts"),
    Item("agent", "helper", {"reached": 50.0}, missed=1),
    Item("skill", "demo", MEASURED, verdict="no clear difference"),
    Item("skill", "other", {}),
]


def test_the_actions_are_counted_in_the_order_to_act_on_them() -> None:
    assert ACTIONS == ("remove", "improve", "retest", "measure", "keep")
    assert action_counts(ADVISED) == [("remove", 1), ("improve", 1), ("retest", 1), ("measure", 2), ("keep", 1)]
    assert action_counts(ADVISED[:2]) == [("measure", 1), ("keep", 1)]
    assert action_counts(ADVISED[:1], 90) == [("improve", 1)]


def test_the_lines_of_actions_name_only_what_there_is_to_do_now() -> None:
    assert action_lines(ADVISED) == [
        "actions: 1 remove, 1 improve, 1 retest, 2 measure, 1 keep",
        "  remove   rule   b  the runs without it did better",
        "  improve  agent  helper  1 prompt about it failed",
        "  retest   skill  demo  no difference found with it or without it",
    ]
    assert action_lines(ADVISED[:1], 90) == [
        "actions: 1 improve",
        "  improve  memory CLAUDE.md  score 75 is under 90",
    ]
    assert action_lines([]) == []


def test_an_issue_about_a_file_that_is_no_item_of_the_configuration_changes_nothing(tmp_path: Path) -> None:
    config = load_agent_config(write(tmp_path, {"CLAUDE.md": "Memory.\n"}))
    stray = LintIssue("error", "stray", "about a file the configuration does not have", ("docs/notes.md",))

    assert build_scorecard([], config, [stray]) == [Item("memory", "CLAUDE.md", {"lint": 100.0}, context_chars=8)]


def test_a_file_under_agents_that_defines_no_subagent_is_skipped_and_the_next_one_is_read(tmp_path: Path) -> None:
    config = load_agent_config(
        write(
            tmp_path,
            {
                ".claude/agents/a-broken.md": "---\nname: [unclosed\n",
                ".claude/agents/b-reviewer.md": agent_file("reviewer"),
                ".claude/rules/c-rule.md": "---\nname: not-an-agent\n---\nRule.\n",
                "CLAUDE.md": "Memory.\n",
            },
        )
    )

    assert config.agents() == [("reviewer", ".claude/agents/b-reviewer.md")]


# --- why there is no verdict -------------------------------------------------------------------------


def unclear_obey(verdict: str = "no clear difference", **difference: Any) -> Any:
    artifact = {
        "artifact": "CLAUDE.md",
        "with_artifact": arm(0.5),
        "without_artifact": arm(0.5),
        "difference": {"value": 0.0, "ci95_low": -0.2, "ci95_high": 0.6, **difference},
        "verdict": verdict,
    }
    return suite("obey", artifacts=[artifact])


@pytest.mark.parametrize(
    ("difference", "reason"),
    [
        ({"paired_cases": 3}, "the same pass rate with it and without it in 3 cases"),
        ({"paired_cases": 1}, "the same pass rate with it and without it in 1 case"),
        (
            {"value": 0.444, "paired_cases": 3, "cases_needed": 12},
            "a difference of +44% is not clear with 3 cases; about 12 would settle it",
        ),
        ({"value": -0.2, "paired_cases": 1, "cases_needed": None}, "a difference of -20% is not clear with 1 case"),
        (
            {"value": 0.33, "ci95_low": 0.06, "paired_cases": 6, "p_value_holm": 0.098},
            (
                "a difference of +33% in 6 cases is clear alone and does not survive the adjustment for the other "
                "files of the run"
            ),
        ),
        (
            {"value": -0.33, "ci95_low": -0.6, "ci95_high": -0.06, "paired_cases": 1, "p_value_holm": 0.098},
            (
                "a difference of -33% in 1 case is clear alone and does not survive the adjustment for the other "
                "files of the run"
            ),
        ),
        # Judged by the exact test: an interval above zero is not a verdict taken back.
        (
            {
                "value": 1.0,
                "ci95_low": 1.0,
                "ci95_high": 1.0,
                "paired_cases": 5,
                "test": "exact paired sign-flip over cases",
                "p_value": 0.0625,
                "p_value_holm": 0.125,
                "cases_needed": 6,
            },
            "a difference of +100% is not clear with 5 cases; about 6 would settle it",
        ),
        (
            {
                "value": 1.0,
                "ci95_low": 1.0,
                "paired_cases": 6,
                "test": "exact paired sign-flip over cases",
                "p_value": 0.03125,
                "p_value_holm": 0.09375,
            },
            (
                "a difference of +100% in 6 cases is clear alone and does not survive the adjustment for the other "
                "files of the run"
            ),
        ),
        (
            {"value": 0.33, "ci95_low": 0.06, "paired_cases": 6, "p_value_holm": None, "cases_needed": 9},
            "a difference of +33% is not clear with 6 cases; about 9 would settle it",
        ),
        (
            {"value": 0.2, "paired_cases": 6, "p_value_holm": 0.4, "cases_needed": 9},
            "a difference of +20% is not clear with 6 cases; about 9 would settle it",
        ),
        # A p-value on the threshold is a clear result, as it is for the verdict.
        (
            {
                "value": 1.0,
                "paired_cases": 6,
                "test": "exact paired sign-flip over cases",
                "p_value": 0.05,
                "p_value_holm": 0.1,
            },
            (
                "a difference of +100% in 6 cases is clear alone and does not survive the adjustment for the other "
                "files of the run"
            ),
        ),
        # An interval that touches zero is not clear, on either side.
        (
            {"value": 0.33, "ci95_low": 0.0, "paired_cases": 6, "p_value_holm": 0.098, "cases_needed": 9},
            "a difference of +33% is not clear with 6 cases; about 9 would settle it",
        ),
        (
            {"value": -0.33, "ci95_low": -0.6, "ci95_high": 0.0, "paired_cases": 6, "p_value_holm": 0.098},
            "a difference of -33% is not clear with 6 cases",
        ),
        ({"value": 0.3}, "no difference found with it or without it"),
        ({"value": 0.3, "paired_cases": 0}, "no difference found with it or without it"),
    ],
)
def test_a_retest_says_what_the_runs_showed_and_what_would_settle_it(difference: dict[str, Any], reason: str) -> None:
    (item,) = build_scorecard([unclear_obey(**difference)])

    assert advise(item) == ("retest", reason)


def test_a_report_with_a_verdict_carries_no_reason_for_a_retest() -> None:
    (item,) = build_scorecard([unclear_obey("helps", value=0.4, paired_cases=3, cases_needed=9)])

    assert item.unclear == "" and advise(item)[0] == "keep"


# --- against a baseline ------------------------------------------------------------------------------


def measured(name: str, followed: float, verdict: str = "helps", **more: Any) -> Item:
    return Item("rule", name, {"followed": followed, "effect": followed}, verdict=verdict, **more)


def test_each_item_is_set_next_to_what_the_baseline_said_about_it() -> None:
    before = [measured("a", 80.0), measured("b", 90.0), measured("gone", 50.0)]
    after = [measured("a", 40.0, "hurts"), measured("b", 90.0), Item("rule", "c", {})]

    assert compare_scorecards(before, after) == [
        Change("rule", "a", 80.0, 40.0, "keep", "remove"),
        Change("rule", "b", 90.0, 90.0, "keep", "keep"),
        Change("rule", "c", None, None, None, "measure"),
    ]


def test_an_item_of_another_kind_with_the_same_name_is_not_its_baseline() -> None:
    (change,) = compare_scorecards([Item("skill", "a", {"followed": 10.0})], [measured("a", 80.0)])

    assert (change.new, change.action_before, change.score_before) == (True, None, None)


def test_the_line_of_the_score_is_applied_to_both_sides() -> None:
    (change,) = compare_scorecards([measured("a", 80.0)], [measured("a", 60.0)], min_score=70)

    assert (change.action_before, change.action_after, change.regressed) == ("keep", "improve", True)


def test_an_item_already_under_the_line_in_the_baseline_did_not_regress() -> None:
    (change,) = compare_scorecards([measured("a", 60.0)], [measured("a", 60.0)], min_score=70)

    assert (change.action_before, change.action_after, change.regressed) == ("improve", "improve", False)


@pytest.mark.parametrize(
    ("before", "after", "regressed", "changed"),
    [
        ("keep", "improve", True, True),
        ("keep", "remove", True, True),
        ("keep", "retest", False, True),
        ("keep", "keep", False, False),
        ("improve", "remove", False, True),
        ("retest", "improve", False, True),
        ("measure", "improve", False, True),
        ("improve", "keep", False, True),
        (None, "improve", False, False),
        (None, "remove", False, False),
    ],
)
def test_only_an_item_that_was_fine_and_no_longer_is_regressed(
    before: str | None, after: str, regressed: bool, changed: bool
) -> None:
    change = Change("rule", "a", 70.0, 70.0, before, after)

    assert (change.regressed, change.changed, change.new) == (regressed, changed, before is None)


def test_a_score_that_prints_the_same_is_no_change() -> None:
    assert not Change("rule", "a", 70.2, 70.4, "keep", "keep").changed
    assert Change("rule", "a", 70.4, 70.6, "keep", "keep").changed
    assert Change("rule", "a", None, 70.0, "measure", "measure").changed


def test_the_lines_count_each_kind_of_change_and_name_the_items_that_moved() -> None:
    changes = [
        Change("rule", "a", 80.0, 40.0, "keep", "remove"),
        Change("memory", "CLAUDE.md", None, 74.4, "measure", "keep"),
        Change("rule", "b", 90.0, 90.0, "keep", "keep"),
        Change("rule", "c", 50.0, 50.0, "retest", "retest"),
        Change("skill", "new", None, None, None, "measure"),
    ]

    assert change_lines(changes) == [
        "baseline: 1 regressed, 1 changed, 2 the same, 1 new",
        "  REGRESSED  rule   a  score 80 -> 40  keep -> remove",
        "  changed    memory CLAUDE.md  score - -> 74  measure -> keep",
    ]


def test_the_lines_leave_out_the_kinds_of_change_nobody_had() -> None:
    assert change_lines([Change("rule", "b", 90.0, 90.0, "keep", "keep")]) == ["baseline: 1 the same"]
    assert change_lines([]) == ["baseline: no items"]
