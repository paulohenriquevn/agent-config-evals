"""The agent configuration under test: which files it holds, and how a run with and without one of them is set up."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_config_evals.agent_config import AgentConfig, load_agent_config
from agent_config_evals.spec import SpecError


def write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def tree(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): p.read_text(encoding="utf-8") for p in sorted(root.rglob("*")) if p.is_file()
    }


PROJECT = {
    "CLAUDE.md": "Use git switch.\n",
    "AGENTS.md": "Agents notes.\n",
    ".claude/CLAUDE.md": "Nested memory.\n",
    ".claude/rules/git.md": "Never force push.\n",
    ".claude/rules/python/style.md": "Use ruff.\n",
    ".claude/agents/reviewer.md": "---\nname: reviewer\ndescription: Reviews.\n---\nReview.\n",
    ".claude/skills/demo/SKILL.md": "---\nname: demo\ndescription: Demo.\n---\n",
    ".claude/skills/demo/evals/triggers.yaml": "- prompt: the expected answers\n",
    ".claude/settings.json": '{"hooks": {}}',
    ".claude/settings.local.json": "{}",
    ".claude/projects/session.jsonl": "private transcript",
    "src/app.py": "print('not configuration')\n",
    "README.md": "Not configuration.\n",
}
PROJECT_ARTIFACTS = [
    ".claude/CLAUDE.md",
    ".claude/agents/reviewer.md",
    ".claude/rules/git.md",
    ".claude/rules/python/style.md",
    ".claude/skills/demo/SKILL.md",
    "AGENTS.md",
    "CLAUDE.md",
]


@pytest.fixture
def project(tmp_path: Path) -> AgentConfig:
    return load_agent_config(write(tmp_path / "repo", PROJECT))


def test_a_project_root_holds_memory_rules_agents_and_skills_only(project: AgentConfig) -> None:
    assert project.artifacts() == PROJECT_ARTIFACTS


def test_a_home_style_directory_is_installed_as_project_configuration(tmp_path: Path) -> None:
    """The shape of ~/.claude: rules, agents and skills at the root, next to things that are not configuration."""
    home = write(
        tmp_path / "dot-claude",
        {
            "CLAUDE.md": "Global memory.\n",
            "rules/git.md": "Never force push.\n",
            "agents/reviewer.md": "Review.\n",
            "skills/demo/SKILL.md": "Demo.\n",
            "skills/demo/evals/cases/c/outcome.yaml": "prompt: the expected answers\n",
            "settings.json": "{}",
            ".credentials.json": '{"token": "secret"}',
            "projects/p/session.jsonl": "private transcript",
        },
    )
    workdir = tmp_path / "work"
    workdir.mkdir()

    load_agent_config(home).install(workdir)

    assert tree(workdir) == {
        "CLAUDE.md": "Global memory.\n",
        ".claude/rules/git.md": "Never force push.\n",
        ".claude/agents/reviewer.md": "Review.\n",
        ".claude/skills/demo/SKILL.md": "Demo.\n",
    }


def test_install_copies_every_artifact(project: AgentConfig, tmp_path: Path) -> None:
    workdir = tmp_path / "work"
    workdir.mkdir()

    project.install(workdir)

    assert tree(workdir) == {rel: PROJECT[rel] for rel in PROJECT_ARTIFACTS}


@pytest.mark.parametrize(
    ("without", "missing"),
    [
        ("CLAUDE.md", ["CLAUDE.md"]),
        (".claude/rules/git.md", [".claude/rules/git.md"]),
        (".claude/rules", [".claude/rules/git.md", ".claude/rules/python/style.md"]),
        (".claude/rules/", [".claude/rules/git.md", ".claude/rules/python/style.md"]),
        (".claude/skills/demo", [".claude/skills/demo/SKILL.md"]),
    ],
)
def test_install_without_an_artifact_leaves_out_only_that_one(
    project: AgentConfig, tmp_path: Path, without: str, missing: list[str]
) -> None:
    workdir = tmp_path / "work"
    workdir.mkdir()

    project.install(workdir, without=without)

    assert sorted(tree(workdir)) == sorted(rel for rel in PROJECT_ARTIFACTS if rel not in missing)


def test_a_path_that_only_starts_like_an_artifact_is_not_one(project: AgentConfig) -> None:
    # ".claude/rules/g" is a prefix of ".claude/rules/git.md" as text, and not a directory that holds it.
    assert project.has(".claude/rules/git.md") is True
    assert project.has(".claude/rules") is True
    assert project.has(".claude/rules/g") is False
    assert project.has("CLAUDE") is False
    assert project.has("README.md") is False


def test_install_without_an_unknown_artifact_fails(project: AgentConfig, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"README.md is not in the configuration"):
        project.install(tmp_path, without="README.md")


def test_a_linked_skill_directory_is_followed(tmp_path: Path) -> None:
    kit = write(tmp_path / "kit" / "demo", {"SKILL.md": "Demo.\n"})
    home = write(tmp_path / "dot-claude", {"CLAUDE.md": "Memory.\n"})
    (home / "skills").mkdir()
    (home / "skills" / "demo").symlink_to(kit, target_is_directory=True)

    assert load_agent_config(home).artifacts() == [".claude/skills/demo/SKILL.md", "CLAUDE.md"]


def test_the_hash_changes_with_content_and_with_paths(tmp_path: Path) -> None:
    def digest(files: dict[str, str], name: str) -> str:
        return load_agent_config(write(tmp_path / name, files)).sha256()

    base = digest({"CLAUDE.md": "a\n", ".claude/rules/git.md": "b\n"}, "one")

    assert base == digest({"CLAUDE.md": "a\n", ".claude/rules/git.md": "b\n", "src/app.py": "x"}, "same")
    assert base != digest({"CLAUDE.md": "a!\n", ".claude/rules/git.md": "b\n"}, "content")
    assert base != digest({"CLAUDE.md": "a\n", ".claude/rules/other.md": "b\n"}, "path")
    assert len(base) == 64


def test_a_missing_directory_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(SpecError, match=r"nowhere: not a directory"):
        load_agent_config(tmp_path / "nowhere")


def test_a_directory_with_no_configuration_is_an_error(tmp_path: Path) -> None:
    write(tmp_path / "repo", {"README.md": "x", "src/app.py": "y"})

    with pytest.raises(SpecError, match=r"repo: no CLAUDE.md, AGENTS.md, rules, agents or skills found"):
        load_agent_config(tmp_path / "repo")


def test_only_the_evals_of_a_skill_are_left_out(tmp_path: Path) -> None:
    home = write(
        tmp_path / "dot-claude",
        {
            "skills/alpha/SKILL.md": "a",
            "skills/alpha/evals/triggers.yaml": "answers",
            "skills/alpha/references/evals/notes.md": "how to write evals",
            "skills/zeta/SKILL.md": "z",
            "skills/zeta/evals/cases/c/outcome.yaml": "answers",
            "skills/zeta/scripts/run.py": "print()",
        },
    )

    assert load_agent_config(home).artifacts() == [
        ".claude/skills/alpha/SKILL.md",
        ".claude/skills/alpha/references/evals/notes.md",
        ".claude/skills/zeta/SKILL.md",
        ".claude/skills/zeta/scripts/run.py",
    ]


def test_the_hash_is_over_each_path_and_content_with_a_separator(tmp_path: Path) -> None:
    import hashlib

    config = load_agent_config(write(tmp_path / "repo", {"CLAUDE.md": "a\n", ".claude/rules/git.md": "b\n"}))

    expected = hashlib.sha256(b".claude/rules/git.md\0b\n\0CLAUDE.md\0a\n\0").hexdigest()
    assert config.sha256() == expected
