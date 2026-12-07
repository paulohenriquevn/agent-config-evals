"""The page of `report --html`: one self-contained file a person opens from a build artifact.

It reads like the output of a test runner and not like a web page: one result line, a table of facts, the
scorecard as one dense table with a row per item, and each stored report as a list of checks. The type is
monospaced and nothing is decorated. The style and the script are inline and nothing is fetched, so the file
works offline and from a CI artifact store. Without the script the page still shows everything; the script
only adds the theme switch and the filter, search and order of the items.

Status never rides on colour alone: every status is a word. The score uses the accent colour whatever its
value, because this tool has no measured line between a good and a bad score; red appears only under the
line the caller set with `--min-score`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from html import escape

from . import __version__
from .report import DEFAULT_MIN_RATE, STATUSES, Check, Suite, total_counts
from .scorecard import ACTIONS, DIMENSIONS, Change, Item, action_counts, advise, average_score, below, number

# More runs than this and a row of dots stops being countable at a glance, so the row becomes a bar.
MAX_DOTS = 24

_STATUS_WORDS = {"passed": "PASS", "failed": "FAIL", "error": "ERROR", "skipped": "SKIP"}
_DIMENSION_NOTES = {
    "followed": "How often the checks pass with the item installed",
    "effect": "How much of that is lost when the item is removed",
    "reached": "F1 of the prompts that should and should not reach it",
    "lint": "100 clean, 50 with a warning, 0 with an error",
}

_ACTION_RULES = {
    "remove": "The runs without it did better, and the 95% interval of the difference stays under zero",
    "improve": "It has a lint finding, a prompt about it failed its check, or its score is under the line",
    "retest": "No difference was found with it or without it: more runs either show one or it can go",
    "measure": "No eval covers it",
    "keep": "It was measured and none of the rules above applies",
}

_STYLE = """\
:root {
  --page: #ffffff; --sunken: #f6f6f4; --line: #e1e0d9; --line-strong: #c3c2b7;
  --ink: #0b0b0b; --ink-2: #52514e; --muted: #7a7872;
  --accent: #2a78d6; --accent-track: #dbe9fb;
  --good: #0ca30c; --good-ink: #006300;
  --bad: #d03b3b; --bad-ink: #b02a2a; --bad-wash: #fbe7e7;
  --warn: #fab219; --warn-ink: #7a5200; --warn-wash: #fdf1d3;
  --idle: #898781; --idle-ink: #52514e; --idle-wash: #eeede8;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --page: #0d0d0d; --sunken: #161615; --line: #2c2c2a; --line-strong: #40403c;
    --ink: #e8e7e3; --ink-2: #c3c2b7; --muted: #98968f;
    --accent: #3987e5; --accent-track: #1b3350;
    --good: #0ca30c; --good-ink: #5fd35f;
    --bad: #d03b3b; --bad-ink: #f08a8a; --bad-wash: #2b1414;
    --warn: #fab219; --warn-ink: #fbc95a; --warn-wash: #2e2408;
    --idle: #898781; --idle-ink: #c3c2b7; --idle-wash: #262624;
  }
}
:root[data-theme="dark"] {
  --page: #0d0d0d; --sunken: #161615; --line: #2c2c2a; --line-strong: #40403c;
  --ink: #e8e7e3; --ink-2: #c3c2b7; --muted: #98968f;
  --accent: #3987e5; --accent-track: #1b3350;
  --good: #0ca30c; --good-ink: #5fd35f;
  --bad: #d03b3b; --bad-ink: #f08a8a; --bad-wash: #2b1414;
  --warn: #fab219; --warn-ink: #fbc95a; --warn-wash: #2e2408;
  --idle: #898781; --idle-ink: #c3c2b7; --idle-wash: #262624;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--page); color: var(--ink);
  font: 13px/1.5 ui-monospace, SFMono-Regular, "JetBrains Mono", Menlo, Consolas, "Liberation Mono", monospace;
  font-variant-numeric: tabular-nums;
}
h1, h2, p, ul, ol, dl, dd { margin: 0; padding: 0; }
ul, ol { list-style: none; }
a { color: inherit; }
button, input { font: inherit; color: inherit; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
main, footer { max-width: 1240px; margin: 0 auto; padding: 0 16px; }
.top { display: flex; align-items: baseline; gap: 16px; padding: 14px 0 10px; border-bottom: 1px solid var(--line); }
.top b { font-weight: 700; }
.top nav { display: flex; gap: 14px; margin-left: auto; color: var(--ink-2); }
.top nav a { text-decoration: none; }
.top nav a:hover { color: var(--ink); text-decoration: underline; }
.plain { border: 1px solid var(--line-strong); background: transparent; padding: 1px 8px; cursor: pointer; }
.plain:hover { border-color: var(--ink-2); }
.plain[aria-pressed="true"] { background: var(--ink); color: var(--page); border-color: var(--ink); }
h1 { font-size: 15px; font-weight: 600; margin: 16px 0 12px; display: flex; gap: 10px; align-items: baseline; }
.st { font-weight: 700; white-space: nowrap; }
.st.passed { color: var(--good-ink); }
.st.failed { color: var(--bad-ink); }
.st.error { color: var(--warn-ink); }
.st.skipped { color: var(--idle-ink); }
h1 .st, h1 .st.passed, h1 .st.failed, h1 .st.skipped { padding: 0 8px; color: #ffffff; }
h1 .st.passed { background: var(--good-ink); }
h1 .st.failed { background: var(--bad); }
h1 .st.skipped { background: var(--idle); }
:root[data-theme="dark"] h1 .st.passed { background: var(--good); }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) h1 .st.passed { background: var(--good); } }
table { border-collapse: collapse; width: 100%; }
th, td { text-align: left; vertical-align: baseline; padding: 3px 10px; }
.kv { width: auto; }
.kv th { font-weight: 400; color: var(--muted); padding-left: 0; white-space: nowrap; }
.kv td { overflow-wrap: anywhere; }
.kv b { font-weight: 700; }
.kv .of, .dimmed { color: var(--muted); }
.kv .below b { color: var(--bad-ink); }
.kv .st { margin-right: 10px; }
.track {
  position: relative; display: inline-block; width: 72px; height: 6px; margin-left: 8px; vertical-align: middle;
  background: var(--accent-track);
}
.fill { display: block; height: 100%; background: var(--accent); }
.track.wide { width: 160px; }
.track.idle { background: var(--idle-wash); }
.track.idle .fill { background: var(--idle); }
.kv .below .track, .grid tr.below .score .track { background: var(--page); }
.kv .below .fill, .grid tr.below .score .fill { background: var(--bad); }
.tick { position: absolute; top: -3px; bottom: -3px; width: 2px; background: var(--ink); }
.seg { display: inline-flex; gap: 2px; width: 160px; height: 6px; margin-left: 8px; vertical-align: middle; }
.part { flex-basis: 0; min-width: 2px; }
.part.passed { background: var(--good); }
.part.failed { background: var(--bad); }
.part.error { background: var(--warn); }
.part.skipped { background: var(--idle); }
section { margin-top: 28px; }
h2 {
  font-size: 13px; font-weight: 700; padding-bottom: 6px; margin-bottom: 8px; border-bottom: 1px solid var(--line);
  display: flex; gap: 12px; align-items: baseline; flex-wrap: wrap;
}
h2 span { font-weight: 400; color: var(--muted); }
.tools { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 8px; }
.tools input {
  flex: 0 1 340px; min-width: 0; border: 1px solid var(--line-strong); background: transparent; padding: 1px 8px;
}
.tools[hidden], .empty[hidden], tr[hidden] { display: none; }
.scroll { overflow-x: auto; }
.grid th {
  position: sticky; top: 0; background: var(--page); color: var(--muted); font-weight: 400;
  border-bottom: 1px solid var(--line-strong); white-space: nowrap;
}
.grid th button { border: 0; background: none; padding: 0; cursor: pointer; color: inherit; }
.grid th button:hover { color: var(--ink); }
.grid th[aria-sort="ascending"] button::after { content: " ↑"; }
.grid th[aria-sort="descending"] button::after { content: " ↓"; }
.grid th[aria-sort] { color: var(--ink); }
.grid td { border-bottom: 1px solid var(--line); }
.grid tbody tr:hover { background: var(--sunken); }
.grid .num { text-align: right; white-space: nowrap; }
.grid .none, .grid tr.unmeasured .kind { color: var(--muted); }
.grid .name { white-space: nowrap; }
.grid tr.below { background: var(--bad-wash); }
.grid tr.below .score b { color: var(--bad-ink); }
.flag { color: var(--bad-ink); margin-left: 8px; }
.act { font-weight: 700; white-space: nowrap; }
.act.remove { color: var(--bad-ink); }
.act.improve { color: var(--warn-ink); }
.act.keep { color: var(--good-ink); }
.act.retest, .act.measure { color: var(--ink-2); }
.kv .act { margin-right: 10px; }
.why { color: var(--ink-2); min-width: 24ch; }
.before { color: var(--ink-2); white-space: nowrap; }
.empty { color: var(--muted); padding: 8px 0; }
.notice {
  margin-bottom: 8px; padding: 4px 10px; border-left: 3px solid var(--warn); background: var(--warn-wash);
  color: var(--warn-ink); overflow-wrap: anywhere;
}
.report { border: 1px solid var(--line); margin-bottom: 8px; }
.report summary {
  display: flex; gap: 12px; flex-wrap: wrap; padding: 5px 10px; cursor: pointer; background: var(--sunken);
}
.cmd { font-weight: 700; }
.subject { overflow-wrap: anywhere; }
.counts { display: flex; gap: 12px; margin-left: auto; }
.meta, .numbers { color: var(--muted); padding: 6px 10px 0; overflow-wrap: anywhere; }
.numbers { display: flex; flex-wrap: wrap; gap: 0 20px; padding-bottom: 6px; }
.numbers b { color: var(--ink); font-weight: 400; }
.check {
  display: grid; grid-template-columns: 6ch minmax(0, 1fr) 300px; gap: 12px; align-items: start;
  padding: 5px 10px; border-top: 1px solid var(--line);
}
.check.failed, .check.error { background: var(--bad-wash); }
.tags { display: inline; }
.tag { color: var(--muted); margin-right: 8px; }
.tag::before { content: "["; }
.tag::after { content: "]"; }
.text { display: inline; overflow-wrap: anywhere; }
.msg { color: var(--ink-2); }
.viz { color: var(--ink-2); }
.dots { display: inline-flex; flex-wrap: wrap; gap: 2px; vertical-align: middle; margin-right: 10px; }
.dot { width: 8px; height: 12px; border: 1px solid var(--line-strong); }
.dot.hit { background: var(--accent); border-color: var(--accent); }
.viz .track { margin-left: 0; margin-right: 10px; }
.viz .rate { display: inline; }
.viz b { color: var(--ink); margin-right: 6px; }
.pair { display: grid; grid-template-columns: 8ch 82px 5ch; align-items: center; }
.pair b { text-align: right; margin: 0; }
.method { color: var(--ink-2); max-width: 100ch; }
.method dl { display: grid; grid-template-columns: max-content 1fr; gap: 2px 20px; margin-top: 8px; }
.method dt { color: var(--ink); }
.method p + p { margin-top: 8px; }
footer { margin-top: 28px; padding-bottom: 32px; color: var(--muted); }
@media (max-width: 860px) {
  .check { grid-template-columns: 6ch minmax(0, 1fr); }
  .check .viz { grid-column: 2; }
  .top nav { display: none; }
  .top .plain { margin-left: auto; }
}
@media print {
  .tools, .top nav, .top .plain { display: none; }
  .grid th { position: static; }
}
"""

_SCRIPT = """\
(function () {
  var root = document.documentElement, button = document.getElementById("theme");
  var order = ["auto", "light", "dark"];
  function apply(theme) {
    if (theme === "auto") { root.removeAttribute("data-theme"); } else { root.setAttribute("data-theme", theme); }
    if (button) { button.textContent = "theme: " + theme; }
  }
  var saved = "auto";
  try { saved = localStorage.getItem("agent-config-evals-theme") || "auto"; } catch (error) { saved = "auto"; }
  if (order.indexOf(saved) < 0) { saved = "auto"; }
  apply(saved);
  if (button) {
    button.hidden = false;
    button.addEventListener("click", function () {
      saved = order[(order.indexOf(saved) + 1) % order.length];
      apply(saved);
      try { localStorage.setItem("agent-config-evals-theme", saved); } catch (error) { return; }
    });
  }
  var list = document.getElementById("item-list");
  if (!list) { return; }
  var tools = document.getElementById("item-tools"), query = document.getElementById("item-query");
  var empty = document.getElementById("item-empty");
  var chips = Array.prototype.slice.call(document.querySelectorAll("[data-filter]"));
  var heads = Array.prototype.slice.call(document.querySelectorAll("th[data-key]"));
  var rows = Array.prototype.slice.call(list.children), filter = "all";
  tools.hidden = false;
  function show() {
    var text = query.value.trim().toLowerCase(), shown = 0;
    rows.forEach(function (row) {
      var matches = row.getAttribute("data-search").indexOf(text) >= 0;
      var state = row.getAttribute("data-state");
      var kept = filter === "all" || state === filter || (filter === "measured" && state === "below");
      row.hidden = !(matches && kept);
      if (!row.hidden) { shown += 1; }
    });
    empty.hidden = shown > 0;
  }
  function reorder(key, down) {
    rows.slice().sort(function (a, b) {
      var x = a.getAttribute("data-" + key), y = b.getAttribute("data-" + key);
      if (x === "" || y === "") { return (x === "") - (y === ""); }
      var by = key === "name" ? x.localeCompare(y) : Number(x) - Number(y);
      if (by === 0) { by = Number(a.getAttribute("data-index")) - Number(b.getAttribute("data-index")); }
      return down ? -by : by;
    }).forEach(function (row) { list.appendChild(row); });
  }
  heads.forEach(function (head) {
    head.querySelector("button").addEventListener("click", function () {
      var down = head.getAttribute("aria-sort") === "ascending";
      heads.forEach(function (other) { other.removeAttribute("aria-sort"); });
      head.setAttribute("aria-sort", down ? "descending" : "ascending");
      reorder(head.getAttribute("data-key"), down);
    });
  });
  chips.forEach(function (chip) {
    chip.addEventListener("click", function () {
      filter = chip.getAttribute("data-filter");
      chips.forEach(function (other) { other.setAttribute("aria-pressed", String(other === chip)); });
      show();
    });
  });
  query.addEventListener("input", show);
  document.addEventListener("keydown", function (event) {
    if (event.key === "/" && document.activeElement !== query) { event.preventDefault(); query.focus(); }
  });
})();
"""


def _percent(value: float) -> str:
    return f"{value:.0%}"


def _track(share: float, title: str, extra: str = "", tick: float | None = None) -> str:
    """A meter: a fill over a lighter track of the same colour, with an optional line at `tick`."""
    classes = f"track {extra}".strip()
    mark = "" if tick is None else f'<span class="tick" style="left:{tick:.1f}%"></span>'
    width = 100 * min(1.0, max(0.0, share))
    fill = f'<span class="fill" style="width:{width:.1f}%"></span>'
    return f'<span class="{classes}" title="{escape(title)}">{fill}{mark}</span>'


def _status(status: str, count: int | None = None) -> str:
    """The status as a word, the way a test runner prints it; with `count`, as `3 passed`."""
    label = _STATUS_WORDS[status] if count is None else f"{count} {status}"
    return f'<span class="st {status}">{label}</span>'


def _result(
    counts: Counter[str], items: Sequence[Item], min_score: float | None, changes: Sequence[Change] = ()
) -> str:
    """The word in front of the headline. It says FAIL exactly when `report` exits with 1."""
    regressed = any(change.regressed for change in changes)
    if counts["failed"] or counts["error"] or regressed or any(below(item, min_score) for item in items):
        return _status("failed")
    return _status("passed") if sum(counts.values()) else '<span class="st skipped">NO CHECKS</span>'


def _headline(
    counts: Counter[str], items: Sequence[Item], min_score: float | None, changes: Sequence[Change] = ()
) -> str:
    total = sum(counts.values())
    regressed = sum(change.regressed for change in changes)
    not_passed = counts["failed"] + counts["error"]
    under = sum(below(item, min_score) for item in items)
    parts = []
    if not_passed:
        parts.append(f"{not_passed} of {total} checks did not pass")
    if under:
        parts.append(f"{under} {'item is' if under == 1 else 'items are'} under {number(min_score)}")
    if regressed:
        parts.append(f"{regressed} {'item' if regressed == 1 else 'items'} regressed against the baseline")
    if parts:
        return " and ".join(parts) + "."
    return "Every check passed." if total else "No check was run yet."


def _when(stamp: str) -> str:
    """`2026-12-05T14:37:08+00:00` as `2026-12-05 14:37`. A stamp of another shape is shown as it is."""
    date, _, time = stamp.partition("T")
    return f"{date} {time[:5]}" if len(time) >= 5 and len(date) == 10 else stamp


def _unique(suites: Sequence[Suite], key: str) -> list[str]:
    seen: dict[str, None] = {}
    for suite in suites:
        value = suite.meta.get(key)
        for entry in value if isinstance(value, list) else [value]:
            if entry is not None:
                shown = str(entry)
                seen[shown] = None  # pragma: no mutate (only the keys are read: a set that keeps the order)
    return list(seen)


def _checks_row(counts: Counter[str]) -> str:
    total = sum(counts.values())
    if not total:
        return '<b>0</b> <span class="dimmed">none run</span>'
    words = "".join(_status(status, counts[status]) for status in STATUSES if counts[status])
    parts = "".join(
        f'<span class="part {status}" style="flex-grow:{counts[status]}" '
        f'title="{counts[status]} {status} ({_percent(counts[status] / total)})"></span>'
        for status in STATUSES
        if counts[status]
    )
    spoken = ", ".join(f"{counts[status]} {status}" for status in STATUSES)
    return f'<b>{total}</b> {words}<span class="seg" role="img" aria-label="{spoken}">{parts}</span>'


def _score_row(items: Sequence[Item], average: float, min_score: float | None) -> str:
    measured = sum(item.measured for item in items)
    line = "" if min_score is None else f", line at {number(min_score)}"
    under = ' class="below"' if min_score is not None and average < min_score else ""
    return (
        f'<span{under}><b>{number(average)}</b><span class="of">/100</span>'
        f"{_track(average / 100, f'average score {number(average)} of 100', 'wide', min_score)}</span> "
        f'<span class="dimmed">mean of {measured} measured item{"" if measured == 1 else "s"}{line}</span>'
    )


def _items_row(items: Sequence[Item], nothing_ran: bool) -> str:
    measured = sum(item.measured for item in items)
    hint = ""
    if nothing_ran and not measured:
        hint = ' <span class="dimmed">write a suite for obey or route, run it, and read the result here</span>'
    return (
        f'<b>{measured}</b><span class="of">/{len(items)}</span> measured'
        f"{_track(measured / len(items), f'{measured} of {len(items)} items measured', 'wide')}{hint}"
    )


def _reports_row(suites: Sequence[Suite]) -> str:
    if not suites:
        return "<b>0</b>"
    commands = Counter(suite.command for suite in suites)
    listed = ", ".join(f"{count} {command}" for command, count in sorted(commands.items()))
    return f'<b>{len(suites)}</b> <span class="dimmed">{listed}</span>'


def _facts(suites: Sequence[Suite], counts: Counter[str], items: Sequence[Item], min_score: float | None) -> str:
    """What a runner prints at the end, as one table: the counts first, then where the numbers came from."""
    average = average_score(items)
    rows = [("checks", _checks_row(counts))]
    if average is not None:
        rows.append(("score", _score_row(items, average, min_score)))
    if items:
        rows.append(("items", _items_row(items, not sum(counts.values()))))
        actions = "".join(
            f'<span class="act {action}">{count} {action}</span>' for action, count in action_counts(items, min_score)
        )
        rows.append(("actions", actions))
        costs = [item.context_chars for item in items if item.context_chars is not None]
        if costs:
            rows.append(("context", f'<b>{sum(costs)}</b> <span class="dimmed">chars loaded in every session</span>'))
    rows.append(("reports", _reports_row(suites)))
    stamps = sorted(_unique(suites, "created_at"))
    when = ""  # pragma: no mutate (a row without a value is left out, whatever the empty value is)
    if stamps:
        first, last = _when(stamps[0]), _when(stamps[-1])
        when = first if first == last else f"{first} to {last}"
    plain = [
        ("claude code", ", ".join(_unique(suites, "claude_cli"))),
        ("models", ", ".join(_unique(suites, "models"))),
        ("measured", when),
        ("cost", f"${sum(suite.cost_usd for suite in suites):.4f}" if suites else ""),
    ]
    rows += [(label, escape(value)) for label, value in plain if value]
    body = "\n".join(f'<tr><th scope="row">{label}</th><td>{value}</td></tr>' for label, value in rows)
    return f'<table class="kv">\n{body}\n</table>'


def _item_state(item: Item, min_score: float | None) -> str:
    if not item.measured:
        return "unmeasured"
    return "below" if below(item, min_score) else "measured"


def _sortable(value: float | None) -> str:
    return "" if value is None else f"{value:.1f}"


def _dimension_cell(item: Item, name: str) -> str:
    value = item.dimensions.get(name)
    if value is None:
        return '<td class="num none">-</td>'
    title = f"{name} {number(value)} of 100"
    return f'<td class="num">{number(value)}{_track(value / 100, title)}</td>'


def _before_cell(change: Change) -> str:
    """What the baseline said about the item: its score and its action then, marked when the item regressed."""
    if change.new:
        return '<td class="before none">new</td>'
    mark = '<span class="flag">regressed</span>' if change.regressed else ""
    return f'<td class="before">{number(change.score_before)} {change.action_before}{mark}</td>'


def _item_row(index: int, item: Item, min_score: float | None, change: Change | None = None) -> str:
    state = _item_state(item, min_score)
    before = "" if change is None else _before_cell(change)
    if item.score is None:
        score = '<td class="num score none">-</td>'
    else:
        flag = f'<span class="flag">under {number(min_score)}</span>' if state == "below" else ""
        score = (
            f'<td class="num score"><b>{number(item.score)}</b>'
            f"{_track(item.score / 100, f'score {number(item.score)} of 100', '', min_score)}{flag}</td>"
        )
    cells = "".join(_dimension_cell(item, name) for name in DIMENSIONS)
    context = (
        '<td class="num none">-</td>' if item.context_chars is None else f'<td class="num">{item.context_chars}</td>'
    )
    action, reason = advise(item, min_score)
    sortable = "".join(f' data-{name}="{_sortable(item.dimensions.get(name))}"' for name in DIMENSIONS)
    chars = "" if item.context_chars is None else str(item.context_chars)
    name = escape(item.name)
    return (
        f'<tr class="{state}" data-index="{index}" data-state="{state}" data-name="{name.lower()}" '
        f'data-search="{escape(f"{item.kind} {item.name} {action}".lower())}" data-score="{_sortable(item.score)}"'
        f'{sortable} data-context="{chars}" data-action="{ACTIONS.index(action)}">'
        f'<td class="kind">{item.kind}</td><td class="name">{name}</td>'
        f'{score}{cells}{context}{before}<td><span class="act {action}">{action}</span></td>'
        f'<td class="why">{escape(reason)}</td></tr>'
    )


def _column(key: str, label: str, note: str = "", numeric: bool = False) -> str:
    title = f' title="{note}"' if note else ""
    kind = ' class="num"' if numeric else ""
    return f'<th scope="col" data-key="{key}"{kind}{title}><button type="button">{label}</button></th>'


def _items_block(
    items: Sequence[Item], min_score: float | None, warnings: Sequence[str], changes: Sequence[Change] = ()
) -> str:
    against = {(change.kind, change.name): change for change in changes}
    states = Counter(_item_state(item, min_score) for item in items)
    filters = [("all", f"all {len(items)}"), ("measured", f"measured {states['measured'] + states['below']}")]
    if min_score is not None:
        filters.append(("below", f"under the line {states['below']}"))
    filters.append(("unmeasured", f"not measured {states['unmeasured']}"))
    chips = "".join(
        f'<button class="plain" type="button" data-filter="{name}" aria-pressed="{str(name == "all").lower()}">'
        f"{label}</button>"
        for name, label in filters
    )
    columns = (
        _column("index", "kind")
        + _column("name", "item")
        + _column("score", "score", "The plain mean of the dimensions the item has", True)
        + "".join(_column(name, name, _DIMENSION_NOTES[name], True) for name in DIMENSIONS)
        + _column("context", "context", "Characters it puts in the context of every session", True)
        + ('<th scope="col" title="Its score and action in the baseline">before</th>' if changes else "")
        + _column("action", "action", "What the numbers of the row say to do with the item")
        + '<th scope="col">why</th>'
    )
    rows = "\n".join(
        _item_row(
            index,
            item,
            min_score,
            against.get((item.kind, item.name)) if changes else None,  # pragma: no mutate (empty without changes)
        )
        for index, item in enumerate(items)
    )
    notices = "".join(f'<p class="notice">warning: {escape(text)}</p>\n' for text in warnings)
    return (
        '<section id="items">\n'
        "<h2>items <span>one row per memory file, rule, subagent and skill</span></h2>\n"
        '<div class="tools" id="item-tools" hidden>'
        '<input id="item-query" type="search" placeholder="filter by name, kind or action  ( / )" '
        'aria-label="Filter items">'
        f"{chips}</div>\n"
        f"{notices}"
        '<div class="scroll"><table class="grid">\n'
        f"<thead><tr>{columns}</tr></thead>\n"
        f'<tbody id="item-list">\n{rows}\n</tbody>\n'
        "</table></div>\n"
        '<p class="empty" id="item-empty" hidden>no item matches</p>\n'
        "</section>"
    )


def _rate_viz(check: Check, min_rate: float) -> str:
    """One dot per run, filled when the run did what was expected. Past MAX_DOTS runs, a bar."""
    runs, hits = int(check.properties["runs"]), int(check.properties["hits"])
    right = hits if check.properties["expected"] == "true" else runs - hits
    title = f"{right} of {runs} runs did what was expected"
    if runs > MAX_DOTS:
        marks = _track(right / runs, title, "", 100 * min_rate)
    else:
        dots = "".join(f'<span class="dot{" hit" if index < right else ""}"></span>' for index in range(runs))
        marks = f'<div class="dots" role="img" aria-label="{title}" title="{title}">{dots}</div>'
    return (
        f'<div class="viz">{marks}'
        f'<p class="rate"><b>{_percent(right / runs)}</b>as expected, needs {_percent(min_rate)}</p></div>'
    )


def _verdict_viz(check: Check) -> str:
    """The pass rate with the item and without it as two bars, and the difference with its interval."""
    rows = ""
    for label, key, extra in (("With", "with_rate", ""), ("Without", "without_rate", "idle")):
        if key in check.properties:
            value = float(check.properties[key])
            title = f"{label.lower()} it: {_percent(value)} of runs passed"
            rows += f'<div class="pair"><span>{label}</span>{_track(value, title, extra)}<b>{_percent(value)}</b></div>'
    delta = ""
    if "difference" in check.properties:
        value, low, high = (float(check.properties[key]) for key in ("difference", "ci95_low", "ci95_high"))
        delta = f'<p class="delta"><b>{value:+.0%}</b>95% interval {low:+.0%} to {high:+.0%}</p>'
    return f'<div class="viz">{rows}{delta}</div>'


def _viz(check: Check, min_rate: float) -> str:
    if check.kind == "rate" and "runs" in check.properties:
        return _rate_viz(check, min_rate)
    if check.kind == "verdict" and "with_rate" in check.properties:
        return _verdict_viz(check)
    if check.rate is not None:
        title = f"with it: {_percent(check.rate)} of runs passed"
        bar = _track(check.rate, title)
        return f'<div class="viz"><div class="pair"><span>With</span>{bar}<b>{_percent(check.rate)}</b></div></div>'
    return '<div class="viz"></div>'


def _check_row(check: Check, min_rate: float) -> str:
    tags = "".join(f'<span class="tag">{escape(tag)}</span>' for tag in check.tags)
    tags = f'<p class="tags">{tags}</p>' if tags else ""
    return (
        f'<li class="check {check.status}">'
        f"<div>{_status(check.status)}</div>"
        f'<div>{tags}<p class="text">{escape(check.text or check.name)}</p>'
        f'<p class="msg">{escape(check.message)}</p></div>'
        f"{_viz(check, min_rate)}"
        "</li>"
    )


def _meta_line(suite: Suite) -> str:
    meta = suite.meta
    parts = [suite.source]
    if meta.get("created_at"):
        parts.append(_when(str(meta["created_at"])))
    if meta.get("claude_cli"):
        parts.append(str(meta["claude_cli"]))
    if meta.get("models"):
        parts.append(", ".join(str(model) for model in meta["models"]))
    if meta.get("n") is not None:
        parts.append(f"{meta['n']} runs each")
    return " · ".join(escape(part) for part in parts)


def _report(suite: Suite, min_rate: float) -> str:
    counts = suite.counts()
    words = "".join(_status(status, counts[status]) for status in STATUSES if counts[status])
    numbers = "".join(
        f"<li>{escape(key.replace('_', ' '))} <b>{escape(value)}</b></li>" for key, value in suite.summary.items()
    )
    rows = "\n".join(_check_row(check, min_rate) for check in suite.checks)
    # A report with nothing wrong starts folded, so the eye lands on the ones that need reading.
    state = " open" if counts["failed"] or counts["error"] else ""
    return (
        f'<details class="report"{state}>\n'
        f'<summary><span class="cmd">{suite.command}</span><span class="subject">{escape(suite.subject)}</span>'
        f'<span class="counts">{words}</span></summary>\n'
        f'<p class="meta">{_meta_line(suite)}</p>\n'
        f'<ul class="numbers">{numbers}</ul>\n'
        f'<ol class="checks">\n{rows}\n</ol>\n'
        "</details>"
    )


def _method(min_rate: float, min_score: float | None, has_items: bool) -> str:
    line = (
        "No line was set for the score, so no item fails on it."
        if min_score is None
        else f"A measured item under {number(min_score)} fails the report."
    )
    score = ""
    if has_items:
        actions = "".join(f"<dt>{action}</dt><dd>{rule}.</dd>" for action, rule in _ACTION_RULES.items())
        dimensions = "".join(f"<dt>{name}</dt><dd>{note}.</dd>" for name, note in _DIMENSION_NOTES.items())
        score = (
            "<p>The score of an item is the plain mean of the dimensions it has, each from 0 to 100. "
            "The equal weights are a convention of this tool and nobody measured them, "
            f"so read the dimensions before the score. {line}</p>\n"
            f"<dl>{dimensions}</dl>\n"
            "<p>The action of an item is the first of these rules that applies to it. "
            "The context is the number of characters the item puts in every session.</p>\n"
            f"<dl>{actions}</dl>\n"
        )
    return (
        '<section class="method" id="method">\n'
        "<h2>how to read this</h2>\n"
        f"<p>A prompt of <code>triggers</code> or <code>route</code> passes when at least {_percent(min_rate)} "
        "of its runs did what was expected. A skill or a file of <code>compare</code> or <code>obey</code> passes "
        "when the runs with it beat the runs without it and the 95% interval of the difference stays above zero. "
        "With one or two runs per case the verdict is from an exact sign-flip test over the cases, and the "
        "interval shown can be above zero while the file fails. "
        "When one <code>obey</code> run judged several files, the difference also has to survive Holm's "
        "adjustment across them, so a file can fail with an interval that is above zero. "
        "An error means no run could be graded, and a skipped check had no baseline to compare with.</p>\n"
        f"{score}"
        "</section>"
    )


def to_html(
    suites: Sequence[Suite],
    items: Sequence[Item] = (),
    min_score: float | None = None,
    warnings: Sequence[str] = (),
    min_rate: float = DEFAULT_MIN_RATE,
    changes: Sequence[Change] = (),
) -> str:
    """The page: the result in one line, the facts, the scorecard of `items` as a table, then every report.

    With `changes`, each row also says what the baseline said about the item.

    One file with its style and script inline and nothing fetched, so it opens from a build artifact.
    """
    counts = total_counts(suites)
    items_block = f"{_items_block(items, min_score, warnings, changes)}\n" if items else ""
    items_link = '<a href="#items">items</a>' if items else ""
    reports = "\n".join(_report(suite, min_rate) for suite in suites)
    none = '<p class="empty">no stored report was read</p>\n' if not suites else ""
    return (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta name="color-scheme" content="light dark">\n'
        "<title>Agent configuration evals</title>\n"
        f"<style>\n{_STYLE}</style>\n</head>\n<body>\n"
        '<main id="top">\n'
        '<header class="top"><b>agent-config-evals</b><span class="dimmed">report</span>'
        f'<nav>{items_link}<a href="#reports">reports</a><a href="#method">how to read this</a></nav>'
        '<button class="plain" id="theme" type="button" hidden>theme: auto</button>'
        "</header>\n"
        f"<h1>{_result(counts, items, min_score, changes)}"
        f"<span>{_headline(counts, items, min_score, changes)}</span></h1>\n"
        f"{_facts(suites, counts, items, min_score)}\n"
        f"{items_block}"
        '<section id="reports">\n'
        "<h2>reports <span>every check of every stored report</span></h2>\n"
        f"{none}{reports}\n"
        "</section>\n"
        f"{_method(min_rate, min_score, bool(items))}\n"
        "</main>\n"
        f"<footer>Generated by agent-config-evals {__version__} from stored reports.</footer>\n"
        f"<script>\n{_SCRIPT}</script>\n"
        "</body>\n</html>\n"
    )
