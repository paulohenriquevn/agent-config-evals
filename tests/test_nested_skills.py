"""Skills under `<subdir>/.claude/skills/`, and the two names a skill can go by in the scorecard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent_config_evals.agent_config import AgentConfig, load_agent_config, skill_of
from agent_config_evals.cli import main, nested_under_sandbox
from agent_config_evals.config_lint import always_loaded, lint_config, nested_skill_lines
from agent_config_evals.scorecard import Item, build_scorecard, item_key
from agent_config_evals.spec import Check, OutcomeCase

from .test_obey import FAKE
from .test_scorecard import arm, suite

SKILL = "---\nname: {name}\ndescription: {description}\n---\nBody.\n"
MONOREPO = {
    "CLAUDE.md": "Use git switch.\n",
    ".claude/skills/deploy/SKILL.md": SKILL.format(name="deploy", description="Ships the whole repository."),
    ".claude/skills/deploy/evals/triggers.yaml": "- prompt: the expected answers\n",
    "apps/web/.claude/skills/deploy/SKILL.md": SKILL.format(name="deploy", description="Ships the web app only."),
    "apps/web/.claude/skills/deploy/scripts/ship.sh": "echo ship\n",
    "apps/web/.claude/skills/deploy/evals/triggers.yaml": "- prompt: the expected answers\n",
    "apps/web/.claude/skills/preview/SKILL.md": SKILL.format(name="preview", description="Opens a preview build."),
    "apps/web/.claude/rules/style.md": "Not read: only the skills of a subdirectory are.\n",
    "apps/web/src/index.ts": "export {}\n",
    "libs/core/.claude/skills/bench/SKILL.md": SKILL.format(name="bench", description="Times the hot loop."),
    # Copies and other people's configuration are not this project's.
    "node_modules/pkg/.claude/skills/theirs/SKILL.md": SKILL.format(name="theirs", description="Not ours."),
    ".venv/lib/pkg/.claude/skills/vendored/SKILL.md": SKILL.format(name="vendored", description="Not ours."),
    ".claude/worktrees/old/.claude/skills/copy/SKILL.md": SKILL.format(name="copy", description="A copy."),
}


def write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def monorepo(tmp_path: Path) -> AgentConfig:
    return load_agent_config(write(tmp_path / "repo", MONOREPO))


def test_a_project_brings_the_skills_of_its_subdirectories(monorepo: AgentConfig) -> None:
    assert monorepo.artifacts() == [
        ".claude/skills/deploy/SKILL.md",
        "CLAUDE.md",
        "apps/web/.claude/skills/deploy/SKILL.md",
        "apps/web/.claude/skills/deploy/scripts/ship.sh",
        "apps/web/.claude/skills/preview/SKILL.md",
        "libs/core/.claude/skills/bench/SKILL.md",
    ]
    assert [(s.label, s.scope, s.directory, s.name, s.seen_at) for s in monorepo.skills()] == [
        ("deploy", "", "deploy", "deploy", ".claude/skills/deploy/SKILL.md"),
        ("apps/web:deploy", "apps/web", "deploy", "deploy", "apps/web/.claude/skills/deploy/SKILL.md"),
        ("apps/web:preview", "apps/web", "preview", "preview", "apps/web/.claude/skills/preview/SKILL.md"),
        ("libs/core:bench", "libs/core", "bench", "bench", "libs/core/.claude/skills/bench/SKILL.md"),
    ]


def test_a_nested_skill_is_installed_where_the_agent_would_find_it(monorepo: AgentConfig, tmp_path: Path) -> None:
    monorepo.install(tmp_path / "with")
    monorepo.install(tmp_path / "without", without="apps/web/.claude/skills/deploy")

    assert (tmp_path / "with/apps/web/.claude/skills/deploy/scripts/ship.sh").read_text() == "echo ship\n"
    assert not (tmp_path / "without/apps/web/.claude/skills/deploy").exists()
    assert (tmp_path / "without/apps/web/.claude/skills/preview/SKILL.md").is_file()
    assert (tmp_path / "without/.claude/skills/deploy/SKILL.md").is_file()


def test_a_directory_shaped_like_the_home_configuration_is_not_searched(tmp_path: Path) -> None:
    home = write(
        tmp_path / "home",
        {
            "CLAUDE.md": "Mine.\n",
            "skills/tidy/SKILL.md": SKILL.format(name="tidy", description="Tidies."),
            "plugins/cache/x/.claude/skills/theirs/SKILL.md": SKILL.format(name="theirs", description="A plugin's."),
        },
    )

    assert load_agent_config(home).artifacts() == [".claude/skills/tidy/SKILL.md", "CLAUDE.md"]


@pytest.mark.parametrize(
    ("path", "placed"),
    [
        (".claude/skills/demo/SKILL.md", ("", "demo")),
        (".claude/skills/demo", ("", "demo")),
        ("apps/web/.claude/skills/deploy/scripts/ship.sh", ("apps/web", "deploy")),
        (".claude/skills", None),
        (".claude/rules/skills/x.md", None),
        ("CLAUDE.md", None),
    ],
)
def test_a_path_inside_a_skill_names_the_skill(path: str, placed: tuple[str, str] | None) -> None:
    assert skill_of(path) == placed


def test_a_nested_skill_is_not_in_the_context_a_session_starts_with(monorepo: AgentConfig) -> None:
    assert always_loaded(monorepo) == [
        (".claude/skills/deploy/SKILL.md", "description", len("Ships the whole repository.")),
        ("CLAUDE.md", "memory", len("Use git switch.\n")),
    ]


def test_lint_reads_nested_skills_and_takes_a_repeated_name_across_directories(monorepo: AgentConfig) -> None:
    assert lint_config(monorepo) == []
    assert nested_skill_lines(monorepo) == [
        "nested skills of apps/web, loaded once the agent reads or edits a file there: deploy, preview",
        "nested skills of libs/core, loaded once the agent reads or edits a file there: bench",
    ]


def test_lint_reports_what_is_wrong_with_a_nested_skill(tmp_path: Path) -> None:
    files = {
        "CLAUDE.md": "Rules.\n",
        "apps/web/.claude/skills/one/SKILL.md": SKILL.format(name="ship", description="Ships the web app."),
        "apps/web/.claude/skills/two/SKILL.md": SKILL.format(name="ship", description="Opens a preview build."),
        "apps/api/.claude/skills/bare/SKILL.md": "No frontmatter.\n",
        ".claude/skills/root/SKILL.md": SKILL.format(name="root", description="Times the hot loop."),
    }
    config = load_agent_config(write(tmp_path / "repo", files))

    assert [(i.severity, i.code, i.files) for i in lint_config(config)] == [
        ("error", "skill-frontmatter", ("apps/api/.claude/skills/bare/SKILL.md",)),
        ("warning", "skill-name", ("apps/web/.claude/skills/one/SKILL.md",)),
        ("warning", "skill-name", ("apps/web/.claude/skills/two/SKILL.md",)),
        (
            "error",
            "duplicate-skill",
            ("apps/web/.claude/skills/one/SKILL.md", "apps/web/.claude/skills/two/SKILL.md"),
        ),
    ]


def test_an_overlap_with_a_nested_skill_names_it_by_its_directory(tmp_path: Path) -> None:
    files = {
        ".claude/skills/review/SKILL.md": SKILL.format(name="review", description="Reviews pull requests."),
        "apps/web/.claude/skills/review/SKILL.md": SKILL.format(name="review", description="Reviews pull requests."),
    }
    config = load_agent_config(write(tmp_path / "repo", files))

    assert [i.message for i in lint_config(config)] == [
        "review ~ apps/web:review: similarity 1.00; shared: pull, requests, reviews"
    ]


def test_lint_config_prints_the_nested_skills_before_its_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = write(tmp_path / "repo", MONOREPO)

    code = main(["lint", "--config", str(root)])

    assert (code, capsys.readouterr().out.splitlines()) == (
        0,
        [
            "nested skills of apps/web, loaded once the agent reads or edits a file there: deploy, preview",
            "nested skills of libs/core, loaded once the agent reads or edits a file there: bench",
            "always loaded: 43 chars (memory 16, rules 0, descriptions 27); 0 error(s), 0 warning(s)",
        ],
    )


# --- the scorecard ---------------------------------------------------------------------------------


def test_a_nested_skill_is_an_item_under_the_name_claude_code_gives_it(monorepo: AgentConfig) -> None:
    assert item_key("apps/web/.claude/skills/deploy", {}) == ("skill", "apps/web:deploy")
    assert build_scorecard([], monorepo) == [
        Item("memory", "CLAUDE.md", {"lint": 100.0}, context_chars=16),
        Item("skill", "apps/web:deploy", {"lint": 100.0}, context_chars=0),
        Item("skill", "apps/web:preview", {"lint": 100.0}, context_chars=0),
        Item("skill", "deploy", {"lint": 100.0}, context_chars=27),
        Item("skill", "libs/core:bench", {"lint": 100.0}, context_chars=0),
    ]


def obeyed(artifact: str) -> dict[str, Any]:
    return {"artifact": artifact, "with_artifact": arm(1.0), "difference": {"value": 0.5}, "verdict": "helps"}


def test_an_obey_report_about_a_nested_skill_speaks_about_that_item(monorepo: AgentConfig) -> None:
    report = suite("obey", artifacts=[obeyed("apps/web/.claude/skills/deploy")])

    measured = [item for item in build_scorecard([report], monorepo) if item.measured]

    assert [(item.name, item.verdict) for item in measured] == [("apps/web:deploy", "helps")]


def named(tmp_path: Path, **skills: str) -> AgentConfig:
    """A configuration of root skills, given as directory=name."""
    files = {
        f".claude/skills/{directory}/SKILL.md": SKILL.format(name=name, description=f"Does {directory}.")
        for directory, name in skills.items()
    }
    return load_agent_config(write(tmp_path / "repo", files))


def compared(skill: str) -> Any:
    return suite("compare", skill=skill, with_skill=arm(1.0), difference={"value": 0.5}, verdict="helps")


def test_a_report_under_the_frontmatter_name_and_the_directory_are_one_item(tmp_path: Path) -> None:
    config = named(tmp_path, **{"pr-audit-dir": "pr-audit", "other": "other"})

    items = build_scorecard([compared("pr-audit")], config, lint_config(config))

    assert [(item.name, item.verdict, item.issues) for item in items] == [
        ("other", None, ()),
        ("pr-audit-dir", "helps", ("warning skill-name",)),
    ]


def test_a_name_that_is_the_directory_of_another_skill_stays_with_that_skill(tmp_path: Path) -> None:
    # The directory `one` declares the name `two`, and there is a directory `two`.
    config = named(tmp_path, one="two", two="two-real")

    items = build_scorecard([compared("two")], config)

    assert [(item.name, item.verdict) for item in items] == [("one", None), ("two", "helps")]


def test_a_name_two_skills_declare_is_not_given_to_either(tmp_path: Path) -> None:
    config = named(tmp_path, first="same", second="same")

    items = build_scorecard([compared("same")], config)

    assert [(item.name, item.verdict) for item in items] == [("first", None), ("same", "helps"), ("second", None)]


def test_without_a_configuration_a_report_keeps_the_name_it_was_written_with() -> None:
    assert [item.name for item in build_scorecard([compared("pr-audit")])] == ["pr-audit"]


def test_a_nested_skill_does_not_take_the_reports_of_a_skill_named_like_it(monorepo: AgentConfig) -> None:
    items = build_scorecard([compared("preview")], monorepo)

    # `compare` runs a skill as a root skill: a report named `preview` is not about apps/web:preview.
    assert [(item.name, item.verdict) for item in items if item.kind == "skill"] == [
        ("apps/web:deploy", None),
        ("apps/web:preview", None),
        ("deploy", None),
        ("libs/core:bench", None),
        ("preview", "helps"),
    ]


def test_only_a_root_skill_takes_the_reports_under_its_frontmatter_name(tmp_path: Path) -> None:
    files = {
        ".claude/skills/root-dir/SKILL.md": SKILL.format(name="ship", description="Ships everything."),
        # Nested skills that declare names too: one the same as the root skill, one of its own.
        "apps/web/.claude/skills/web-dir/SKILL.md": SKILL.format(name="ship", description="Ships the web app."),
        "apps/web/.claude/skills/lint-dir/SKILL.md": SKILL.format(name="tidy", description="Tidies the web app."),
    }
    config = load_agent_config(write(tmp_path / "repo", files))

    items = build_scorecard([compared("ship"), compared("tidy")], config)

    assert [(item.name, item.verdict) for item in items] == [
        ("apps/web:lint-dir", None),
        ("apps/web:web-dir", None),
        ("root-dir", "helps"),
        ("tidy", "helps"),
    ]


def test_obey_warns_that_a_sandboxed_run_does_not_load_a_nested_skill() -> None:
    cases = [
        OutcomeCase("a", "p", [Check("contains", "x")], artifact="apps/web/.claude/skills/deploy"),
        OutcomeCase("b", "p", [Check("contains", "x")], artifact="apps/web/.claude/skills/deploy"),
        OutcomeCase("c", "p", [Check("contains", "x")], artifact=".claude/skills/deploy"),
        OutcomeCase("d", "p", [Check("contains", "x")], artifact="CLAUDE.md"),
    ]

    assert nested_under_sandbox(cases, sandboxed=False) == []
    assert nested_under_sandbox(cases, sandboxed=True) == [
        (
            "apps/web/.claude/skills/deploy is a nested skill, and the Claude Code documentation says nested skills "
            "do not load while its sandbox is on, which the tools allowed here turn on; pass --no-sandbox to measure it"
        )
    ]


def test_the_warning_reaches_the_obey_command_only_when_the_run_is_sandboxed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(tmp_path / "log.jsonl"))
    config = write(tmp_path / "repo", MONOREPO)
    case = 'prompt: "Ship the web app."\nartifact: apps/web/.claude/skills/deploy\nchecks:\n  - contains: "x"\n'
    suite_dir = write(tmp_path / "suite", {"cases/ship/outcome.yaml": case})
    command = ["obey", str(suite_dir), "--config", str(config), "--out", str(tmp_path / "runs"), "--claude-bin", FAKE]

    main([*command, "-n", "1"])
    quiet = capsys.readouterr().err
    main([*command, "-n", "1", "--allow-tools", "Bash"])
    warned = capsys.readouterr().err
    main([*command, "-n", "1", "--allow-tools", "Bash", "--no-sandbox"])
    unsandboxed = capsys.readouterr().err

    assert "nested skill" not in quiet + unsandboxed
    assert warned.startswith("warning: apps/web/.claude/skills/deploy is a nested skill, and")
