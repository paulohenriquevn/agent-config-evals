"""`lint --config`: what an agent configuration costs in every session, and the files that never take effect."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_config_evals.agent_config import load_agent_config
from agent_config_evals.cli import main
from agent_config_evals.config_lint import always_loaded, glob_matches, lint_config, rule_paths
from agent_config_evals.lint import LintIssue
from agent_config_evals.scorecard import build_scorecard

AGENT = "---\nname: {name}\ndescription: {description}\n---\nBody that is not loaded up front.\n"
SCOPED = '---\npaths:\n  - "src/**/*.py"\n---\nUse type hints.\n'


def write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def issues(tmp_path: Path, files: dict[str, str], **options: object) -> list[tuple[str, str, str]]:
    config = load_agent_config(write(tmp_path / "config", files))
    return [(i.severity, i.code, i.message) for i in lint_config(config, **options)]  # type: ignore[arg-type]


def test_config_lint_counts_always_loaded_chars(tmp_path: Path) -> None:
    files = {
        "CLAUDE.md": "a" * 100,
        ".claude/CLAUDE.md": "b" * 30,
        ".claude/rules/always.md": "c" * 40,
        ".claude/rules/titled.md": "---\ntitle: Git\n---\n" + "d" * 10,
        ".claude/rules/scoped.md": SCOPED,
        ".claude/agents/reviewer.md": AGENT.format(name="reviewer", description="e" * 20),
        ".claude/skills/demo/SKILL.md": "---\nname: demo\ndescription: " + "f" * 15 + "\n---\n" + "g" * 500,
        ".claude/skills/demo/references/notes.md": "h" * 900,
    }
    config = load_agent_config(write(tmp_path / "config", files))

    assert always_loaded(config) == [
        (".claude/CLAUDE.md", "memory", 30),
        (".claude/agents/reviewer.md", "description", 20),
        (".claude/rules/always.md", "rule", 40),
        (".claude/rules/titled.md", "rule", 29),
        (".claude/skills/demo/SKILL.md", "description", 15),
        ("CLAUDE.md", "memory", 100),
    ]


def test_agents_md_counts_only_without_a_claude_md(tmp_path: Path) -> None:
    alone = load_agent_config(write(tmp_path / "alone", {"AGENTS.md": "a" * 7}))
    beside = load_agent_config(write(tmp_path / "beside", {"AGENTS.md": "a" * 7, "CLAUDE.md": "b" * 3}))

    assert always_loaded(alone) == [("AGENTS.md", "memory", 7)]
    assert always_loaded(beside) == [("CLAUDE.md", "memory", 3)]


def test_config_lint_accepts_a_clean_configuration(tmp_path: Path) -> None:
    files = {
        "CLAUDE.md": "Be brief.\n",
        ".claude/rules/python.md": SCOPED,
        ".claude/agents/reviewer.md": AGENT.format(name="reviewer", description="Reviews pull requests for bugs."),
        ".claude/agents/writer.md": AGENT.format(name="writer", description="Drafts release notes from commits."),
    }

    assert issues(tmp_path, files, budget=1000) == []


def test_config_lint_reports_always_loaded_over_budget(tmp_path: Path) -> None:
    files = {"CLAUDE.md": "a" * 60, ".claude/rules/always.md": "b" * 41}

    assert issues(tmp_path, files, budget=100) == [
        ("error", "always-loaded-budget", "101 chars load in every session, over the budget of 100")
    ]
    assert issues(tmp_path, files, budget=101) == []
    assert issues(tmp_path, files) == []


def test_config_lint_reports_agents_md_next_to_claude_md(tmp_path: Path) -> None:
    assert issues(tmp_path, {"CLAUDE.md": "a\n", "AGENTS.md": "b\n"}) == [
        (
            "error",
            "agents-md-ignored",
            "AGENTS.md: Claude Code does not read it while CLAUDE.md exists; merge it into CLAUDE.md",
        )
    ]


def test_config_lint_reports_invalid_rule_frontmatter(tmp_path: Path) -> None:
    files = {
        "CLAUDE.md": "a\n",
        ".claude/rules/broken-scope.md": "---\npaths: [src/**/*.py\n---\nText.\n",
        ".claude/rules/broken-title.md": "---\ntitle: a: b: c\n---\nText.\n",
    }

    found = issues(tmp_path, files)

    assert [(severity, code) for severity, code, _ in found] == [
        ("error", "rule-frontmatter"),
        ("warning", "rule-frontmatter"),
    ]
    assert found[0][2].startswith(".claude/rules/broken-scope.md: frontmatter is not valid YAML: ")
    assert found[0][2].endswith("; Claude Code did not load a rule like this at all")
    assert found[1][2].startswith(".claude/rules/broken-title.md: frontmatter is not valid YAML: ")
    assert found[1][2].endswith("; Claude Code loads it in every session and ignores the frontmatter")


def test_a_rule_with_broken_frontmatter_and_no_paths_counts_as_always_loaded(tmp_path: Path) -> None:
    text = "---\ntitle: a: b: c\n---\nText.\n"
    config = load_agent_config(write(tmp_path / "c", {".claude/rules/broken.md": text}))

    assert always_loaded(config) == [(".claude/rules/broken.md", "rule", len(text))]


def test_config_lint_reports_rule_paths_that_match_nothing(tmp_path: Path) -> None:
    repo = write(tmp_path / "repo", {"lib/app.py": "x", "docs/guide.md": "y", ".git/src/hook.py": "z"})
    files = {
        ".claude/rules/python.md": SCOPED,
        ".claude/rules/docs.md": '---\npaths: "docs/**/*.md, *.rst"\n---\nText.\n',
        ".claude/rules/always.md": "Text.\n",
    }

    assert issues(tmp_path, files, repo=repo) == [
        ("warning", "rule-paths-unmatched", f".claude/rules/python.md: paths src/**/*.py match no file under {repo}")
    ]
    assert issues(tmp_path, files) == []


@pytest.mark.parametrize(
    ("pattern", "path", "expected"),
    [
        ("src/**/*.py", "src/app.py", True),
        ("src/**/*.py", "src/a/b/app.py", True),
        ("src/**/*.py", "lib/app.py", False),
        ("src/**/*.py", "src/app.pyc", False),
        ("*.md", "README.md", True),
        ("*.md", "docs/guide.md", False),
        ("**/*.md", "docs/guide.md", True),
        ("**/*.md", "README.md", True),
        ("src/**", "src/a/b.py", True),
        ("src/**", "srcs/a.py", False),
        ("src/*.{ts,tsx}", "src/a.tsx", True),
        ("src/*.{ts,tsx}", "src/a.js", False),
        ("src/?.py", "src/a.py", True),
        ("src/?.py", "src/ab.py", False),
        ("src/a+b.py", "src/a+b.py", True),
        ("src/a+b.py", "src/aab.py", False),
    ],
)
def test_glob_matches(pattern: str, path: str, expected: bool) -> None:
    assert glob_matches(pattern, path) is expected


def test_config_lint_reports_agent_without_name_or_description(tmp_path: Path) -> None:
    files = {
        "CLAUDE.md": "a\n",
        ".claude/agents/a.md": "---\ndescription: Reviews code.\n---\n",
        ".claude/agents/b.md": "---\nname: writer\n---\n",
        ".claude/agents/c.md": "Just text.\n",
        ".claude/agents/d.md": '---\nname: "  "\ndescription: 7\n---\n',
    }

    assert issues(tmp_path, files) == [
        ("error", "agent-frontmatter", ".claude/agents/a.md: missing name"),
        ("error", "agent-frontmatter", ".claude/agents/b.md: missing description"),
        ("error", "agent-frontmatter", ".claude/agents/c.md: missing frontmatter (the file must start with '---')"),
        ("error", "agent-frontmatter", ".claude/agents/d.md: missing name, description"),
    ]


def test_config_lint_reports_duplicate_agent_name(tmp_path: Path) -> None:
    files = {
        ".claude/agents/one.md": AGENT.format(name="reviewer", description="Reviews pull requests for bugs."),
        ".claude/agents/two.md": AGENT.format(name="reviewer", description="Drafts release notes from commits."),
    }

    assert issues(tmp_path, files) == [
        ("error", "duplicate-agent", "reviewer: defined in .claude/agents/one.md and .claude/agents/two.md")
    ]


def test_config_lint_reports_overlapping_agent_descriptions(tmp_path: Path) -> None:
    files = {
        ".claude/agents/one.md": AGENT.format(name="reviewer", description="Reviews pull requests for security bugs."),
        ".claude/agents/two.md": AGENT.format(name="auditor", description="Reviews pull requests for security flaws."),
        ".claude/agents/three.md": AGENT.format(name="writer", description="Drafts release notes from commits."),
    }

    found = issues(tmp_path, files)

    assert [(severity, code) for severity, code, _ in found] == [("warning", "agent-overlap")]
    assert found[0][2].startswith("reviewer ~ auditor: similarity 0.")
    assert found[0][2].endswith("; shared: pull, requests, reviews, security")
    assert issues(tmp_path, files, overlap=0.99) == []


# --- the command -----------------------------------------------------------------------------------


def test_lint_config_prints_the_issues_and_the_total(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = write(tmp_path / "config", {"CLAUDE.md": "a" * 60, "AGENTS.md": "b", ".claude/rules/r.md": "c" * 40})

    code = main(["lint", "--config", str(config)])

    out = capsys.readouterr().out
    assert code == 1
    assert out.splitlines() == [
        (
            "error   agents-md-ignored    AGENTS.md: Claude Code does not read it while CLAUDE.md exists; "
            "merge it into CLAUDE.md"
        ),
        "always loaded: 100 chars (memory 60, rules 40, descriptions 0); 1 error(s), 0 warning(s)",
    ]


def test_lint_config_with_a_budget_shows_it(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = write(tmp_path / "config", {"CLAUDE.md": "a" * 60})

    code = main(["lint", "--config", str(config), "--budget", "80"])

    assert (code, capsys.readouterr().out) == (
        0,
        "always loaded: 60 / 80 chars (memory 60, rules 0, descriptions 0); 0 error(s), 0 warning(s)\n",
    )


def test_lint_config_strict_fails_on_a_warning(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = write(tmp_path / "config", {".claude/rules/python.md": SCOPED})
    repo = write(tmp_path / "repo", {"README.md": "x"})
    args = ["lint", "--config", str(config), "--repo", str(repo)]

    assert main(args) == 0
    assert main([*args, "--strict"]) == 1
    assert "rule-paths-unmatched" in capsys.readouterr().out


def test_lint_needs_directories_or_a_configuration_and_not_both(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write(tmp_path / "config", {"CLAUDE.md": "a"})

    assert main(["lint"]) == 2
    assert main(["lint", str(tmp_path), "--config", str(config)]) == 2
    assert capsys.readouterr().err == "error: give skill directories or --config, one of the two\n" * 2


def test_lint_repo_without_config_is_a_usage_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["lint", str(tmp_path), "--repo", str(tmp_path)]) == 2
    assert capsys.readouterr().err == "error: --repo needs --config\n"


def test_lint_config_on_a_directory_without_configuration(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["lint", "--config", str(tmp_path)])

    assert code == 1
    assert capsys.readouterr().err == f"error: {tmp_path}: no CLAUDE.md, AGENTS.md, rules, agents or skills found\n"


# --- edges the mutation run found unguarded ---------------------------------------------------------


def test_rule_paths_reads_a_list_and_a_comma_separated_string(tmp_path: Path) -> None:
    rules = write(
        tmp_path,
        {
            "list.md": '---\npaths:\n  - "src/**/*.py"\n  - lib/**\n---\n',
            "string.md": "---\npaths: \"docs/**/*.md, '*.rst', \"\n---\n",
            "quoted.md": '---\npaths: \'"a/*.py", "X/*.pyX"\'\n---\n',
            "none.md": "---\ntitle: x\n---\n",
            "number.md": "---\npaths: 7\n---\n",
            "plain.md": "Text.\n",
        },
    )

    assert rule_paths(rules / "list.md") == ["src/**/*.py", "lib/**"]
    assert rule_paths(rules / "string.md") == ["docs/**/*.md", "*.rst"]
    assert rule_paths(rules / "quoted.md") == ["a/*.py", "X/*.pyX"]
    assert [rule_paths(rules / name) for name in ("none.md", "number.md", "plain.md")] == [[], [], []]


def test_a_rule_scoped_by_a_string_is_not_always_loaded(tmp_path: Path) -> None:
    files = {".claude/rules/docs.md": '---\npaths: "docs/**/*.md"\n---\nText.\n', "CLAUDE.md": "abc"}

    assert always_loaded(load_agent_config(write(tmp_path / "c", files))) == [("CLAUDE.md", "memory", 3)]


def test_only_a_skill_definition_adds_a_description(tmp_path: Path) -> None:
    described = "---\nname: x\ndescription: twelve chars\n---\n"
    files = {
        ".claude/skills/demo/SKILL.md": described,
        ".claude/skills/demo/other.md": described,
        ".claude/skills/demo/references/SKILL.md": described,
        ".claude/skills/demo/references/deep/SKILL.md": described,
    }

    assert always_loaded(load_agent_config(write(tmp_path / "c", files))) == [
        (".claude/skills/demo/SKILL.md", "description", 12)
    ]


@pytest.mark.parametrize(
    ("pattern", "path", "expected"),
    [
        ("**.py", "a/b.py", True),
        ("**.py", "a/bpy", False),
        ("*.md", "READMEmd", False),
        ("src/*.{ts,tsx}", "src/a.ts", True),
        ("src/{a,b}/*.{ts,js}", "src/a/x.js", True),
        ("src/{a,b}/*.{ts,js}", "src/c/x.js", False),
        ("{a,b}.py", "a.py", True),
        ("{a,b}.py", "apy", False),
        ("x}{a,b}", "x}a", True),
        ("x{a", "x{a", True),
    ],
)
def test_glob_matches_at_the_edges(pattern: str, path: str, expected: bool) -> None:
    assert glob_matches(pattern, path) is expected


def test_the_git_directory_is_not_part_of_the_project(tmp_path: Path) -> None:
    repo = write(tmp_path / "repo", {".git/hooks/hook.py": "x", "README.md": "y"})
    files = {".claude/rules/hooks.md": '---\npaths:\n  - "**/hook.py"\n  - "*.rst"\n---\nText.\n'}

    assert issues(tmp_path, files, repo=repo) == [
        (
            "warning",
            "rule-paths-unmatched",
            f".claude/rules/hooks.md: paths **/hook.py, *.rst match no file under {repo}",
        )
    ]


def test_only_rule_files_are_checked_as_rules(tmp_path: Path) -> None:
    broken = "---\npaths: [src/**/*.py\n---\nText.\n"
    files = {
        ".claude/CLAUDE.md": "memory\n",
        ".claude/agents/reviewer.md": "---\nname: reviewer\ndescription: Reviews: pull requests\n---\n",
        ".claude/rules/notes.txt": broken,
        ".claude/rules/z.md": broken,
        ".claude/skills/demo/SKILL.md": "---\nname: demo\ndescription: Demo: skill\n---\n",
    }

    assert [(code, message.split(":")[0]) for _, code, message in issues(tmp_path, files)] == [
        ("rule-frontmatter", ".claude/rules/z.md"),
        ("skill-frontmatter-yaml", ".claude/skills/demo/SKILL.md"),
    ]


def test_every_agent_is_checked_after_one_with_a_problem(tmp_path: Path) -> None:
    files = {
        ".claude/CLAUDE.md": "memory\n",
        ".claude/agents/a.md": AGENT.format(name="reviewer", description="Reviews pull requests for bugs."),
        ".claude/agents/b.md": AGENT.format(name="reviewer", description="Drafts release notes from commits."),
        ".claude/agents/c.md": "Just text.\n",
        ".claude/agents/d.md": "---\nname: writer\n---\n",
    }

    assert [(code, message) for _, code, message in issues(tmp_path, files)] == [
        ("duplicate-agent", "reviewer: defined in .claude/agents/a.md and .claude/agents/b.md"),
        ("agent-frontmatter", ".claude/agents/c.md: missing frontmatter (the file must start with '---')"),
        ("agent-frontmatter", ".claude/agents/d.md: missing description"),
    ]


def test_neighbouring_agents_are_compared_and_the_threshold_is_inclusive(tmp_path: Path) -> None:
    from agent_config_evals.lint import similarity

    first, second = "Reviews pull requests for security bugs.", "Reviews pull requests for security flaws."
    files = {
        ".claude/agents/a.md": AGENT.format(name="reviewer", description=first),
        ".claude/agents/b.md": AGENT.format(name="auditor", description=second),
    }

    assert [code for _, code, _ in issues(tmp_path, files, overlap=similarity(first, second))] == ["agent-overlap"]


def test_lint_config_passes_the_budget_and_the_overlap(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    files = {
        "CLAUDE.md": "a" * 60,
        ".claude/agents/a.md": AGENT.format(name="reviewer", description="Reviews pull requests for security bugs."),
        ".claude/agents/b.md": AGENT.format(name="auditor", description="Drafts release notes from commits."),
    }
    config = str(write(tmp_path / "config", files))

    assert main(["lint", "--config", config, "--budget", "50"]) == 1
    assert "always-loaded-budget" in capsys.readouterr().out
    assert main(["lint", "--config", config, "--overlap", "0", "--strict"]) == 1
    assert "agent-overlap" in capsys.readouterr().out
    assert main(["lint", "--config", config, "--strict"]) == 0


# --- skills ----------------------------------------------------------------------------------------

SKILL = "---\nname: {name}\ndescription: {description}\n---\nBody that loads when the skill fires.\n"


def skill_issues(tmp_path: Path, files: dict[str, str], **options: object) -> list[LintIssue]:
    return lint_config(load_agent_config(write(tmp_path / "config", files)), **options)  # type: ignore[arg-type]


def test_config_lint_reports_a_skill_without_name_or_description(tmp_path: Path) -> None:
    files = {
        ".claude/skills/a/SKILL.md": "---\ndescription: Reviews code.\n---\n",
        ".claude/skills/b/SKILL.md": "---\nname: writer\n---\n",
        ".claude/skills/c/SKILL.md": "Just text.\n",
        ".claude/skills/d/SKILL.md": '---\nname: "  "\ndescription: 7\n---\n',
        ".claude/skills/e/SKILL.md": SKILL.format(name="e", description="Drafts release notes."),
    }

    assert [(i.severity, i.code, i.message, i.files) for i in skill_issues(tmp_path, files)] == [
        ("error", "skill-frontmatter", ".claude/skills/a/SKILL.md: missing name", (".claude/skills/a/SKILL.md",)),
        (
            "error",
            "skill-frontmatter",
            ".claude/skills/b/SKILL.md: missing description",
            (".claude/skills/b/SKILL.md",),
        ),
        (
            "error",
            "skill-frontmatter",
            ".claude/skills/c/SKILL.md: missing frontmatter (the file must start with '---')",
            (".claude/skills/c/SKILL.md",),
        ),
        (
            "error",
            "skill-frontmatter",
            ".claude/skills/d/SKILL.md: missing name, description",
            (".claude/skills/d/SKILL.md",),
        ),
    ]


def test_config_lint_warns_about_a_skill_only_claude_code_can_read(tmp_path: Path) -> None:
    files = {".claude/skills/demo/SKILL.md": SKILL.format(name="demo", description="Use when: asked for a demo")}

    (issue,) = skill_issues(tmp_path, files)

    assert (issue.severity, issue.code, issue.files) == (
        "warning",
        "skill-frontmatter-yaml",
        (".claude/skills/demo/SKILL.md",),
    )
    assert issue.message.startswith(".claude/skills/demo/SKILL.md: Claude Code reads it, strict YAML parsers do not (")
    assert issue.message.endswith("); quote the value")


def test_config_lint_reports_a_skill_description_over_the_limit(tmp_path: Path) -> None:
    at_the_limit, over = "a" * 1024, "b" * 1025
    files = {
        ".claude/skills/fits/SKILL.md": SKILL.format(name="fits", description=at_the_limit),
        ".claude/skills/long/SKILL.md": SKILL.format(name="long", description=over),
    }

    assert [(i.severity, i.code, i.message, i.files) for i in skill_issues(tmp_path, files)] == [
        ("error", "skill-description-length", "long: 1025 chars, limit 1024", (".claude/skills/long/SKILL.md",))
    ]


def test_config_lint_reports_a_duplicate_skill_name_and_goes_on(tmp_path: Path) -> None:
    files = {
        ".claude/skills/reviewer/SKILL.md": SKILL.format(
            name="reviewer", description="Reviews pull requests for bugs."
        ),
        ".claude/skills/two/SKILL.md": SKILL.format(name="reviewer", description="Reviews pull requests for bugs."),
        ".claude/skills/zed/SKILL.md": SKILL.format(name="zed", description="Reviews pull requests for bugs."),
    }

    found = skill_issues(tmp_path, files)

    # Two directories cannot both carry the name, so the second one is reported for that as well.
    assert [(i.severity, i.code, i.files) for i in found] == [
        ("warning", "skill-name", (".claude/skills/two/SKILL.md",)),
        ("error", "duplicate-skill", (".claude/skills/reviewer/SKILL.md", ".claude/skills/two/SKILL.md")),
        ("warning", "skill-overlap", (".claude/skills/reviewer/SKILL.md", ".claude/skills/zed/SKILL.md")),
    ]
    assert found[1].message == "reviewer: defined in .claude/skills/reviewer/SKILL.md and .claude/skills/two/SKILL.md"


def test_config_lint_reports_overlapping_skill_descriptions(tmp_path: Path) -> None:
    files = {
        ".claude/skills/reviewer/SKILL.md": SKILL.format(
            name="reviewer", description="Reviews pull requests for security bugs."
        ),
        ".claude/skills/auditor/SKILL.md": SKILL.format(
            name="auditor", description="Reviews pull requests for security flaws."
        ),
        ".claude/skills/writer/SKILL.md": SKILL.format(name="writer", description="Drafts release notes from commits."),
        ".claude/agents/four.md": AGENT.format(name="helper", description="Reviews pull requests for security bugs."),
    }

    found = skill_issues(tmp_path, files)

    assert [(i.severity, i.code) for i in found] == [("warning", "skill-overlap")]
    assert found[0].message.startswith("auditor ~ reviewer: similarity 0.")
    assert found[0].message.endswith("; shared: pull, requests, reviews, security")
    assert found[0].files == (".claude/skills/auditor/SKILL.md", ".claude/skills/reviewer/SKILL.md")
    assert skill_issues(tmp_path, files, overlap=0.99) == []


def test_the_overlap_threshold_of_skills_is_inclusive(tmp_path: Path) -> None:
    from agent_config_evals.lint import similarity

    first, second = "Reviews pull requests for security bugs.", "Reviews pull requests for security flaws."
    files = {
        ".claude/skills/one/SKILL.md": SKILL.format(name="one", description=first),
        ".claude/skills/two/SKILL.md": SKILL.format(name="two", description=second),
    }

    # The threshold is the similarity itself: the same text twice scores a hair over 1.0 and proves nothing here.
    found = skill_issues(tmp_path, files, overlap=similarity(first, second))

    assert [i.code for i in found] == ["skill-overlap"]


def test_a_file_under_a_skill_or_a_skill_file_deeper_down_is_not_a_skill(tmp_path: Path) -> None:
    files = {
        ".claude/skills/demo/SKILL.md": SKILL.format(name="demo", description="Shows a demo."),
        ".claude/skills/demo/references/notes.md": "Just text.\n",
        ".claude/skills/demo/nested/SKILL.md": "Just text.\n",
    }

    assert skill_issues(tmp_path, files) == []


def test_a_skill_finding_reaches_the_scorecard_as_its_lint(tmp_path: Path) -> None:
    files = {
        ".claude/skills/one/SKILL.md": SKILL.format(name="one", description="Reviews pull requests."),
        ".claude/skills/two/SKILL.md": SKILL.format(name="two", description="Reviews pull requests."),
        ".claude/skills/three/SKILL.md": SKILL.format(name="three", description="Drafts release notes from commits."),
    }
    config = load_agent_config(write(tmp_path / "config", files))

    items = {item.name: item for item in build_scorecard([], config, lint_config(config))}

    assert {name: item.dimensions["lint"] for name, item in items.items()} == {"one": 50.0, "two": 50.0, "three": 100.0}
    assert items["one"].issues == ("warning skill-overlap",)


def test_config_lint_reports_a_skill_named_differently_from_its_directory(tmp_path: Path) -> None:
    files = {
        ".claude/skills/pr-audit-dir/SKILL.md": SKILL.format(name="pr-audit", description="Audits a pull request."),
        ".claude/skills/same/SKILL.md": SKILL.format(name="same", description="Drafts release notes from commits."),
    }

    assert [(i.severity, i.code, i.message, i.files) for i in skill_issues(tmp_path, files)] == [
        (
            "warning",
            "skill-name",
            (
                ".claude/skills/pr-audit-dir/SKILL.md: name pr-audit is not the name of its directory pr-audit-dir; "
                "Claude Code accepts both, and a report can show the skill under either"
            ),
            (".claude/skills/pr-audit-dir/SKILL.md",),
        )
    ]
