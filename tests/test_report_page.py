"""The page of `report --html`: what it shows for each kind of check and item, and that it stands alone."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from agent_config_evals import __version__
from agent_config_evals.report import Suite, read_report
from agent_config_evals.report_page import _SCRIPT, _STYLE, MAX_DOTS, to_html
from agent_config_evals.scorecard import Change, Item

FIXTURES = Path(__file__).parent / "fixtures"
META = {"claude_cli": "2.1.325 (Claude Code)", "models": ["haiku"], "n": 3, "created_at": "2026-12-05T10:00:08+00:00"}


def prompt(text: str, expected: bool, hits: int, runs: int, **extra: Any) -> dict[str, Any]:
    return {
        "prompt": text,
        "kind": "agent",
        "target": "helper",
        "expected": expected,
        "hits": hits,
        "runs": runs,
        **extra,
    }


def route(*prompts: dict[str, Any], source: str = "runs/a/route.json", **extra: Any) -> Suite:
    data = {
        "meta": {"command": "route", **META},
        "config": "cfg",
        "precision": 1.0,
        "recall": 0.5,
        "errors": 0,
        "cost_usd": 0.03,
        "prompts": list(prompts),
        **extra,
    }
    return read_report(data, source, 0.6)


def arm(rate: float | None, decided: int = 4) -> dict[str, Any]:
    return {"operational_pass_rate": rate, "admitted": 4, "decided": decided}


def compare(verdict: str, with_rate: float | None, without: dict[str, Any] | None, **extra: Any) -> Suite:
    difference = None
    if verdict in ("helps", "hurts", "no clear difference"):
        difference = {"value": -0.25 if verdict == "hurts" else 0.75, "ci95_low": -0.5, "ci95_high": 1.0}
    data = {
        "meta": {"command": "compare", "models": ["haiku", "opus"], "created_at": "2026-12-06T09:30:00+00:00"},
        "skill": "demo",
        "with_skill": arm(with_rate),
        "without_skill": without,
        "difference": difference,
        "verdict": verdict,
        "cost_usd": 1.25,
        **extra,
    }
    return read_report(data, "runs/b/compare.json", 0.6)


def triggers() -> Suite:
    data = {
        "meta": {"command": "triggers"},
        "skill": "<demo>",
        "precision": 1.0,
        "recall": None,
        "prompts": [{"prompt": "show <b>the</b> demo & more", "should_trigger": True, "fired": 20, "runs": 30}],
    }
    return read_report(data, "runs/c/triggers.json", 0.6)


def every_kind_of_check() -> list[Suite]:
    return [
        route(
            prompt("ask the helper", True, 3, 3),
            prompt("write a poem", False, 2, 3),
            prompt("broken run", True, 0, 0, errors=2, error_reasons={"timeout": 2}),
        ),
        compare("helps", 1.0, arm(0.25)),
        compare("hurts", 0.25, arm(0.5)),
        compare("not measured", 0.5, None),
        compare("not measured", None, None),
        compare("not measured", 0.0, arm(0.0, decided=0)),
        triggers(),
    ]


ITEMS = [
    Item("memory", "CLAUDE.md", {"followed": 100.0, "effect": 80.0, "lint": 100.0}),
    Item("rule", ".claude/rules/<git>.md", {"lint": 0.0}, ("error rule-frontmatter", "warning rule-paths-unmatched")),
    Item("agent", "helper", {"reached": 49.6}),
    Item("skill", "demo", {}),
]


def comparable(page: str) -> str:
    """The page without what the stored pages need not repeat: the style, the script and the version."""
    assert page.count(_STYLE) == 1 and page.count(_SCRIPT) == 1
    page = page.replace(_STYLE, "STYLE\n").replace(_SCRIPT, "SCRIPT\n")
    return page.replace(f"agent-config-evals {__version__} from", "agent-config-evals VERSION from")


def assert_matches(page: str, name: str) -> None:
    """Compare with the stored page. Run with UPDATE_PAGES=1 to store a new one, then read the diff."""
    path = FIXTURES / name
    if os.environ.get("UPDATE_PAGES"):
        path.write_text(comparable(page), encoding="utf-8")
    assert comparable(page) == path.read_text(encoding="utf-8")


def test_the_page_with_every_kind_of_check_and_item() -> None:
    page = to_html(every_kind_of_check(), ITEMS, 60, ["mixed <configs>"], 0.6)

    assert_matches(page, "report_page_full.html")


def test_the_page_of_one_passing_report_without_items() -> None:
    page = to_html([route(prompt("ask the helper", True, 3, 3))])

    assert_matches(page, "report_page_minimal.html")


def test_the_page_of_items_without_a_line() -> None:
    page = to_html([route(source="runs/z/route.json")], ITEMS[:1])

    assert_matches(page, "report_page_no_line.html")


# --- what the page leads with ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("suites", "items", "min_score", "word", "headline"),
    [
        ([route(prompt("p", True, 3, 3))], [], None, "passed", "Every check passed."),
        ([route(prompt("p", True, 0, 3))], [], None, "failed", "1 of 1 checks did not pass."),
        ([route(prompt("p", True, 0, 0, errors=1))], [], None, "failed", "1 of 1 checks did not pass."),
        ([route(prompt("p", True, 3, 3))], ITEMS, 60, "failed", "1 item is under 60."),
        (
            [route(prompt("p", True, 3, 3))],
            [*ITEMS, Item("rule", "r", {"reached": 0.0})],
            60,
            "failed",
            "2 items are under 60.",
        ),
        (
            [route(prompt("p", True, 0, 3), prompt("q", True, 0, 0, errors=1))],
            ITEMS,
            60,
            "failed",
            "2 of 2 checks did not pass and 1 item is under 60.",
        ),
        ([route(prompt("p", True, 3, 3))], ITEMS, None, "passed", "Every check passed."),
        ([route()], [], None, "skipped", "No check was run yet."),
        ([], ITEMS[3:], 60, "skipped", "No check was run yet."),
    ],
)
def test_the_page_opens_with_the_result_as_a_runner_prints_it(
    suites: list[Suite], items: list[Item], min_score: float | None, word: str, headline: str
) -> None:
    label = {"passed": "PASS", "failed": "FAIL", "skipped": "NO CHECKS"}[word]

    page = to_html(suites, items, min_score)

    assert f'<h1><span class="st {word}">{label}</span><span>{headline}</span></h1>' in page


def test_an_item_that_regressed_fails_a_page_whose_checks_all_passed() -> None:
    passing = route(prompt("review this", True, 3, 3))
    regressed = [Change("memory", "CLAUDE.md", 93.3, 93.3, "keep", "improve")]
    steady = [Change("memory", "CLAUDE.md", 93.3, 93.3, "keep", "keep")]

    failing, fine = (to_html([passing], ITEMS[:1], changes=changes) for changes in (regressed, steady))

    headline = "<span>1 item regressed against the baseline.</span></h1>"
    assert f'<h1><span class="st failed">FAIL</span>{headline}' in failing
    assert '<h1><span class="st passed">PASS</span><span>Every check passed.</span></h1>' in fine


def fact(page: str, label: str) -> str | None:
    """The cell of one row of the table of facts, or None when the row is not there."""
    start = f'<tr><th scope="row">{label}</th><td>'
    if start not in page:
        return None
    return page.split(start)[1].split("</td></tr>")[0]


def test_the_checks_are_counted_by_status_with_one_bar() -> None:
    page = to_html([route(prompt("p", True, 3, 3), prompt("q", True, 0, 3), prompt("r", True, 3, 3))])

    assert fact(page, "checks") == (
        '<b>3</b> <span class="st passed">2 passed</span><span class="st failed">1 failed</span>'
        '<span class="seg" role="img" aria-label="2 passed, 1 failed, 0 error, 0 skipped">'
        '<span class="part passed" style="flex-grow:2" title="2 passed (67%)"></span>'
        '<span class="part failed" style="flex-grow:1" title="1 failed (33%)"></span></span>'
    )


def test_no_check_at_all_draws_no_bar_of_checks() -> None:
    page = to_html([route()])

    assert fact(page, "checks") == '<b>0</b> <span class="dimmed">none run</span>'
    assert '<span class="seg"' not in page
    assert fact(page, "reports") == '<b>1</b> <span class="dimmed">1 route</span>'


def test_the_average_score_turns_red_only_under_the_line() -> None:
    suites = [route(prompt("p", True, 3, 3))]

    above, under, no_line = (fact(to_html(suites, ITEMS, line), "score") for line in (71.4, 71.6, None))

    assert above == (
        '<span><b>71</b><span class="of">/100</span><span class="track wide" title="average score 71 of 100">'
        '<span class="fill" style="width:71.5%"></span><span class="tick" style="left:71.4%"></span></span></span> '
        '<span class="dimmed">mean of 2 measured items, line at 71</span>'
    )
    assert under is not None and under.startswith('<span class="below"><b>71</b>')
    assert no_line is not None and no_line.startswith("<span><b>71</b>") and "tick" not in no_line
    assert no_line.endswith('<span class="dimmed">mean of 2 measured items</span>')


def test_one_measured_item_is_not_called_items() -> None:
    assert '<span class="dimmed">mean of 1 measured item</span>' in to_html([], ITEMS[:1])


def test_without_a_measured_item_there_is_no_score() -> None:
    page = to_html([route(prompt("p", True, 3, 3))], ITEMS[3:])

    assert fact(page, "score") is None
    assert fact(page, "items") == (
        '<b>0</b><span class="of">/1</span> measured<span class="track wide" title="0 of 1 items measured">'
        '<span class="fill" style="width:0.0%"></span></span>'
    )


def test_the_items_measured_are_counted_over_every_item() -> None:
    cell = fact(to_html([], ITEMS), "items")

    assert cell is not None and cell.startswith('<b>2</b><span class="of">/4</span> measured')
    assert 'title="2 of 4 items measured"><span class="fill" style="width:50.0%">' in cell
    assert "write a suite" not in cell


def test_with_no_check_and_no_measured_item_the_page_says_what_to_do_next() -> None:
    hint = '<span class="dimmed">write a suite for obey or route, run it, and read the result here</span>'
    nothing, checks_only = to_html([], ITEMS[3:]), to_html([route(prompt("p", True, 3, 3))], ITEMS[3:])

    assert str(fact(nothing, "items")).endswith(f"</span> {hint}")
    assert "write a suite" not in checks_only
    assert fact(nothing, "reports") == "<b>0</b>"
    assert fact(nothing, "cost") is None
    assert '<p class="empty">no stored report was read</p>' in nothing
    assert "no stored report was read" not in checks_only


def test_a_page_without_items_has_no_table_and_no_link_to_it() -> None:
    page = to_html([route()])

    assert fact(page, "items") is None
    assert 'id="items"' not in page and 'href="#items"' not in page
    assert '<a href="#items">items</a>' in to_html([route()], ITEMS)


# --- one row per check -------------------------------------------------------------------------------


def test_a_rate_check_is_one_dot_per_run_filled_when_the_run_did_what_was_expected() -> None:
    page = to_html([route(prompt("stay away", False, 1, 4))], min_rate=0.6)

    hit, miss = '<span class="dot hit"></span>', '<span class="dot"></span>'
    assert (
        '<div class="viz"><div class="dots" role="img" aria-label="3 of 4 runs did what was expected" '
        f'title="3 of 4 runs did what was expected">{hit * 3}{miss}</div>'
        '<p class="rate"><b>75%</b>as expected, needs 60%</p></div>'
    ) in page


def test_past_the_most_dots_a_rate_check_is_a_bar_with_the_line_on_it() -> None:
    at_most = to_html([route(prompt("p", True, MAX_DOTS, MAX_DOTS))])
    past = to_html([route(prompt("p", True, 13, MAX_DOTS + 1))], min_rate=0.6)

    assert at_most.count('<span class="dot hit"></span>') == MAX_DOTS
    assert '<span class="dot' not in past
    assert (
        '<div class="viz"><span class="track" title="13 of 25 runs did what was expected">'
        '<span class="fill" style="width:52.0%"></span><span class="tick" style="left:60.0%"></span></span>'
    ) in past


def test_a_verdict_check_is_two_bars_and_the_difference() -> None:
    page = to_html([compare("hurts", 0.25, arm(0.5))])

    assert (
        '<div class="viz">'
        '<div class="pair"><span>With</span><span class="track" title="with it: 25% of runs passed">'
        '<span class="fill" style="width:25.0%"></span></span><b>25%</b></div>'
        '<div class="pair"><span>Without</span><span class="track idle" title="without it: 50% of runs passed">'
        '<span class="fill" style="width:50.0%"></span></span><b>50%</b></div>'
        '<p class="delta"><b>-25%</b>95% interval -50% to +100%</p></div>'
    ) in page


def test_a_check_with_nothing_to_draw_has_an_empty_cell() -> None:
    errored = to_html([compare("not measured", 0.0, arm(0.0, decided=0))])
    no_rate = to_html([compare("not measured", None, None)])
    no_baseline = to_html([compare("not measured", 0.5, None)])

    assert '<p class="msg">an arm had no run that could be graded</p></div><div class="viz"></div></li>' in errored
    assert '<p class="msg">no baseline: with n/a</p></div><div class="viz"></div></li>' in no_rate
    assert (
        '<div class="viz"><div class="pair"><span>With</span><span class="track" title="with it: 50% of runs passed">'
        '<span class="fill" style="width:50.0%"></span></span><b>50%</b></div></div></li>'
    ) in no_baseline
    no_difference = compare("not measured", 0.5, arm(0.25))
    no_difference.checks[0].properties.pop("difference", None)
    assert "<b>25%</b></div></div></li>" in to_html([no_difference])


def test_a_report_with_a_failure_or_an_error_starts_open_and_a_clean_one_folded() -> None:
    clean, failing, errored, skipped = (
        to_html([suite])
        for suite in (
            route(prompt("p", True, 3, 3)),
            route(prompt("p", True, 0, 3)),
            route(prompt("p", True, 0, 0, errors=1)),
            compare("not measured", 0.5, None),
        )
    )

    assert '<details class="report">\n' in clean and '<details class="report">\n' in skipped
    assert '<details class="report" open>\n' in failing and '<details class="report" open>\n' in errored


@pytest.mark.parametrize(
    ("stamp", "shown"),
    [
        ("2026-12-05T14:37", "2026-12-05 14:37"),
        ("2026-12-05T14:3", "2026-12-05T14:3"),
        ("yesterdayT10:00:00", "yesterdayT10:00:00"),
        ("2026-12-05T10:00:00T", "2026-12-05 10:00"),
    ],
)
def test_only_a_stamp_with_a_date_and_a_time_is_shortened(stamp: str, shown: str) -> None:
    page = to_html([route(meta={"command": "route", "created_at": stamp})])

    assert fact(page, "measured") == shown


def test_two_versions_and_two_warnings_are_each_shown_whole() -> None:
    old = route(meta={"command": "route", "claude_cli": "2.1.0"})
    new = route(meta={"command": "route", "claude_cli": "2.2.0"})

    page = to_html([old, new, old], ITEMS, warnings=["first", "second"])

    assert fact(page, "claude code") == "2.1.0, 2.2.0"
    assert '<p class="notice">warning: first</p>\n<p class="notice">warning: second</p>\n<div class="scroll">' in page


def test_a_share_past_the_whole_fills_the_track_and_no_more() -> None:
    page = to_html([compare("helps", 1.5, arm(0.0))])

    assert 'title="with it: 150% of runs passed"><span class="fill" style="width:100.0%"></span>' in page


def test_an_average_on_the_line_is_not_under_it() -> None:
    cell = fact(to_html([], ITEMS[:1], 280 / 3), "score")

    assert cell is not None and cell.startswith("<span><b>93</b>")


def test_without_a_report_the_page_says_so_once_and_cleanly() -> None:
    page = to_html([], ITEMS)

    assert '</h2>\n<p class="empty">no stored report was read</p>\n\n</section>' in page


def test_the_dates_are_shortened_and_a_range_is_shown_only_when_there_is_one() -> None:
    one = to_html([route(), route()])
    two = to_html([compare("helps", 1.0, arm(0.0)), route()])
    odd = to_html([route(meta={"command": "route", "created_at": "yesterday"})])
    none = to_html([route(meta={"command": "route"})])

    assert fact(one, "measured") == "2026-12-05 10:00"
    assert fact(two, "measured") == "2026-12-05 10:00 to 2026-12-06 09:30"
    assert fact(two, "models") == "haiku, opus"
    assert fact(one, "claude code") == "2.1.325 (Claude Code)"
    assert fact(one, "cost") == "$0.0600"
    assert fact(odd, "measured") == "yesterday"
    assert fact(none, "measured") is None and fact(none, "models") is None
    assert '<p class="meta">runs/a/route.json</p>' in none


def test_a_report_is_one_line_of_counts_then_its_numbers() -> None:
    page = to_html([route(prompt("p", True, 3, 3), prompt("q", True, 0, 3))])

    assert (
        '<summary><span class="cmd">route</span><span class="subject">cfg</span>'
        '<span class="counts"><span class="st passed">1 passed</span><span class="st failed">1 failed</span></span>'
        "</summary>"
    ) in page
    assert '<ul class="numbers"><li>precision <b>100%</b></li><li>recall <b>50%</b></li>' in page
    assert '<li class="check failed"><div><span class="st failed">FAIL</span></div>' in page
    assert '<li class="check passed"><div><span class="st passed">PASS</span></div>' in page


def test_an_error_and_a_skipped_check_are_named_as_a_runner_names_them() -> None:
    errored = to_html([route(prompt("p", True, 0, 0, errors=1))])
    skipped = to_html([compare("not measured", 0.5, None)])

    assert '<span class="st error">ERROR</span>' in errored and '<span class="st error">1 error</span>' in errored
    assert '<span class="st skipped">SKIP</span>' in skipped and '<span class="st skipped">1 skipped</span>' in skipped


# --- one row per item --------------------------------------------------------------------------------


def rows(page: str) -> list[str]:
    body = page.split('<tbody id="item-list">\n')[1].split("\n</tbody>")[0]
    return body.split("\n")


def test_an_item_is_one_row_with_its_score_and_every_dimension() -> None:
    memory, rule, agent, skill = rows(to_html([], ITEMS, 60))

    assert memory == (
        '<tr class="measured" data-index="0" data-state="measured" data-name="claude.md" '
        'data-search="memory claude.md keep" data-score="93.3" data-followed="100.0" data-effect="80.0" '
        'data-reached="" data-lint="100.0" data-context="" data-action="4">'
        '<td class="kind">memory</td><td class="name">CLAUDE.md</td>'
        '<td class="num score"><b>93</b><span class="track" title="score 93 of 100">'
        '<span class="fill" style="width:93.3%"></span><span class="tick" style="left:60.0%"></span></span></td>'
        '<td class="num">100<span class="track" title="followed 100 of 100">'
        '<span class="fill" style="width:100.0%"></span></span></td>'
        '<td class="num">80<span class="track" title="effect 80 of 100">'
        '<span class="fill" style="width:80.0%"></span></span></td>'
        '<td class="num none">-</td>'
        '<td class="num">100<span class="track" title="lint 100 of 100">'
        '<span class="fill" style="width:100.0%"></span></span></td>'
        '<td class="num none">-</td><td><span class="act keep">keep</span></td>'
        '<td class="why">measured, and nothing against it</td></tr>'
    )
    assert '<tr class="below" data-index="2" data-state="below" data-name="helper"' in agent
    assert '<span class="flag">under 60</span></td>' in agent
    assert '<tr class="unmeasured" data-index="1" data-state="unmeasured"' in rule
    assert '<td class="num score none">-</td>' in rule and 'data-score=""' in rule
    assert (
        '<td><span class="act improve">improve</span></td>'
        '<td class="why">lint: error rule-frontmatter, warning rule-paths-unmatched</td></tr>'
    ) in rule
    assert 'data-action="1"' in rule and 'data-action="3"' in skill
    assert '<td class="why">score 50 is under 60</td>' in agent
    assert skill.count('<td class="num none">-</td>') == 5 and 'data-index="3"' in skill


def test_an_item_above_the_line_or_without_one_carries_no_flag() -> None:
    above, no_line = to_html([], ITEMS, 49), to_html([], ITEMS)

    assert 'class="flag"' not in above and 'class="flag"' not in no_line
    assert 'class="below"' not in above and 'class="tick"' not in no_line


def test_every_column_of_the_items_can_be_ordered_and_says_what_it_is() -> None:
    page = to_html([], ITEMS)

    for key, label in (("index", "kind"), ("name", "item")):
        assert f'<th scope="col" data-key="{key}"><button type="button">{label}</button></th>' in page
    assert (
        '<th scope="col" data-key="score" class="num" title="The plain mean of the dimensions the item has">'
        '<button type="button">score</button></th>'
    ) in page
    for name, note in (
        ("followed", "How often the checks pass with the item installed"),
        ("effect", "How much of that is lost when the item is removed"),
        ("reached", "F1 of the prompts that should and should not reach it"),
        ("lint", "100 clean, 50 with a warning, 0 with an error"),
    ):
        head = f'<th scope="col" data-key="{name}" class="num" title="{note}"><button type="button">{name}</button>'
        assert head in page, name
        assert f"<dt>{name}</dt><dd>{note}.</dd>" in page, name


def test_the_context_of_an_item_is_shown_and_can_be_ordered() -> None:
    known, zero = rows(to_html([], [Item("rule", "a", {}, context_chars=4321), Item("rule", "b", {}, context_chars=0)]))

    assert 'data-context="4321"' in known and '<td class="num">4321</td><td><span class="act measure">' in known
    assert '<td class="why">no eval covers it</td>' in known
    assert 'data-context="0"' in zero and '<td class="num">0</td>' in zero


def test_the_context_of_every_item_is_summed_when_a_configuration_gave_it() -> None:
    known = [Item("rule", "a", {}, context_chars=4321), Item("rule", "b", {}, context_chars=0), Item("rule", "c", {})]

    assert fact(to_html([], known), "context") == (
        '<b>4321</b> <span class="dimmed">chars loaded in every session</span>'
    )
    assert (
        fact(to_html([], known[1:2]), "context") == '<b>0</b> <span class="dimmed">chars loaded in every session</span>'
    )
    assert fact(to_html([], known[2:]), "context") is None


def test_the_actions_are_counted_at_the_top_and_explained_at_the_bottom() -> None:
    page = to_html([], ITEMS, 60)

    assert fact(page, "actions") == (
        '<span class="act improve">2 improve</span><span class="act measure">1 measure</span>'
        '<span class="act keep">1 keep</span>'
    )
    assert fact(to_html([route()]), "actions") is None
    for action in ("remove", "improve", "retest", "measure", "keep"):
        assert f"<dt>{action}</dt><dd>" in page, action
    assert "<dt>remove</dt>" not in to_html([route()])
    for key, label in (("context", "context"), ("action", "action")):
        assert f'data-key="{key}"' in page and f'<button type="button">{label}</button></th>' in page
    assert '<th scope="col">why</th>' in page


def test_the_filters_count_the_items_and_the_line_adds_one() -> None:
    with_line, without = to_html([route()], ITEMS, 60), to_html([route()], ITEMS)

    for label in ("all 4", "measured 2", "under the line 1", "not measured 2"):
        assert f">{label}</button>" in with_line, label
    assert ">under the line" not in without
    assert ">measured 2</button>" in without
    assert 'data-filter="all" aria-pressed="true"' in with_line
    assert 'data-filter="measured" aria-pressed="false"' in with_line


def test_the_page_escapes_what_a_report_and_an_item_say() -> None:
    page = to_html([triggers()], ITEMS, 60, ["mixed <configs>"])

    assert "<b>the</b>" not in page and "<demo>" not in page and "<git>" not in page and "<configs>" not in page
    for text in (
        '<p class="text">show &lt;b&gt;the&lt;/b&gt; demo &amp; more</p>',
        '<span class="subject">&lt;demo&gt;</span>',
        '<td class="name">.claude/rules/&lt;git&gt;.md</td>',
        'data-name=".claude/rules/&lt;git&gt;.md"',
        'data-search="rule .claude/rules/&lt;git&gt;.md improve"',
        '<p class="notice">warning: mixed &lt;configs&gt;</p>',
    ):
        assert text in page, text


def test_the_page_is_one_file_that_fetches_nothing_and_is_the_same_every_time() -> None:
    page = to_html(every_kind_of_check(), ITEMS, 60)

    for fetched in ("http://", "https://", "src=", "@import", "url("):
        assert fetched not in page, fetched
    assert page.count("<script>") == 1 and page.count("<style>") == 1
    assert f"<footer>Generated by agent-config-evals {__version__} from stored reports.</footer>" in page
    assert page == to_html(every_kind_of_check(), ITEMS, 60)
