"""`draft`: a first suite for a configuration, where nothing the proposer wrote is kept without validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from agent_config_evals.agent_config import AgentConfig, load_agent_config
from agent_config_evals.cli import main
from agent_config_evals.draft import (
    DEFAULT_CASES,
    DRAFT_CHECK_TYPES,
    MAX_ITEM_CHARS,
    DraftError,
    ItemDraft,
    Target,
    build_prompt,
    covered,
    draft_lines,
    failed,
    routed,
    run_draft,
    slug,
    targets,
)
from agent_config_evals.optimize import ProposerError
from agent_config_evals.spec import validate_routing, validate_suite

FAKE_CLAUDE = Path(__file__).parent / "fake_claude.py"
AGENT = "---\nname: zebra-reporter\ndescription: Reports zebra codes.\n---\nAnswer with the code.\n"
SKILL = "---\nname: demo\ndescription: Demo.\n---\nSay ZEBRA.\n"
CONFIG = {
    "CLAUDE.md": "Use git switch to create branches.\n",
    ".claude/rules/git.md": "Never force push.\n",
    ".claude/agents/reporter.md": AGENT,
    ".claude/skills/demo/SKILL.md": SKILL,
    ".claude/skills/demo/scripts/run.py": "print()\n",
}


def config_at(root: Path, files: dict[str, str] | None = None) -> AgentConfig:
    for rel, text in (CONFIG if files is None else files).items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return load_agent_config(root)


def case(name: str = "branch", prompt: str = "Create a branch called feature-login.", **changes: Any) -> dict[str, Any]:
    proposed = {
        "name": name,
        "prompt": prompt,
        "checks": [{"command": "git switch"}, {"contains": "feature-login"}],
        "known_good": "The branch is feature-login.",
        "known_bad": ["I could not do it."],
    }
    return {**proposed, **changes}


class Replies:
    """A proposer that answers each call with the next reply and keeps the prompts it was given."""

    def __init__(self, *replies: Any, cost: float = 0.01) -> None:
        self.replies, self.cost, self.prompts = list(replies), cost, []

    def __call__(self, prompt: str) -> tuple[str, float]:
        self.prompts.append(prompt)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return (reply if isinstance(reply, str) else json.dumps(reply)), self.cost


def read(path: Path) -> Any:
    return yaml.safe_load(path.read_text())


# --- what there is to draft for ----------------------------------------------------------------------


def test_every_item_is_a_target_and_a_skill_is_named_by_its_directory(tmp_path: Path) -> None:
    config = config_at(tmp_path)

    found = targets(config)

    assert [(t.artifact, t.kind, t.name) for t in found] == [
        ("CLAUDE.md", "memory", "CLAUDE.md"),
        (".claude/rules/git.md", "rule", ".claude/rules/git.md"),
        (".claude/agents/reporter.md", "agent", "zebra-reporter"),
        (".claude/skills/demo", "skill", "demo"),
    ]
    assert found[3].source == tmp_path / ".claude/skills/demo/SKILL.md"
    assert all(config.has(target.artifact) for target in found)


def test_a_directory_of_skills_without_its_own_skill_file_is_no_target(tmp_path: Path) -> None:
    config = config_at(tmp_path, {".claude/skills/.trash/old/SKILL.md": SKILL, "CLAUDE.md": "Memory.\n"})

    assert [target.artifact for target in targets(config)] == ["CLAUDE.md"]


def test_the_prompt_carries_the_file_and_asks_for_routing_only_for_a_subagent(tmp_path: Path) -> None:
    memory = Target("CLAUDE.md", "memory", "CLAUDE.md", tmp_path)
    agent = Target(".claude/agents/reporter.md", "agent", "zebra-reporter", tmp_path)

    for_memory, for_agent = build_prompt(memory, "Use git switch.", 2), build_prompt(agent, AGENT, 4)

    assert for_memory.startswith("You write evals for one file of a coding agent's configuration.")
    assert "The file is `CLAUDE.md`, a memory file." in for_memory and "Write 2 cases." in for_memory
    assert "<file>\nUse git switch.\n</file>" in for_memory
    assert ", ".join(DRAFT_CHECK_TYPES) in for_memory
    assert "routing" not in for_memory
    assert "a subagent definition." in for_agent and "Write 4 cases." in for_agent
    assert "This file defines the subagent `zebra-reporter`." in for_agent
    assert '"routing": [{"prompt": "...", "expected": true}]}' in for_agent
    assert '"known_bad": ["..."]}]}' in for_memory
    assert "rubric" not in DRAFT_CHECK_TYPES and "file_regex" not in DRAFT_CHECK_TYPES
    assert "a rule." in build_prompt(Target("r", "rule", "r", tmp_path), "x", 1)
    assert "a skill." in build_prompt(Target("s", "skill", "s", tmp_path), "x", 1)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Branch with Switch!", "branch-with-switch"),
        ("--a__b--", "a-b"),
        ("x" * 60, "x" * 48),
        ("!" + "x" * 60, "x" * 48),
        ("ab " + "c" * 44 + " d", "ab-" + "c" * 44),
    ],
)
def test_slug(text: str, expected: str) -> None:
    assert slug(text) == expected


# --- what is written ---------------------------------------------------------------------------------


def test_a_valid_case_is_written_and_the_suite_validates(tmp_path: Path) -> None:
    config, suite = config_at(tmp_path / "cfg", {"CLAUDE.md": "Use git switch.\n"}), tmp_path / "suite"
    proposer = Replies({"cases": [case("Branch with switch")]}, cost=0.02)

    (draft,) = run_draft(config, suite, proposer)

    assert draft == ItemDraft("CLAUDE.md", "memory", ["cases/claude-branch-with-switch/outcome.yaml"], cost_usd=0.02)
    assert read(suite / "cases/claude-branch-with-switch/outcome.yaml") == {
        "prompt": "Create a branch called feature-login.",
        "artifact": "CLAUDE.md",
        "checks": [{"command": "git switch"}, {"contains": "feature-login"}],
        "known_good": "The branch is feature-login.",
        "known_bad": ["I could not do it."],
    }
    assert validate_suite(suite, config) == []
    assert f"Write {DEFAULT_CASES} cases." in proposer.prompts[0]
    assert (draft.drafted, failed([draft])) == (True, False)


def test_each_item_gets_one_call_and_its_own_cases(tmp_path: Path) -> None:
    config, suite = config_at(tmp_path / "cfg"), tmp_path / "suite"
    replies = [{"cases": [case(prompt=f"Task {i}.")]} for i in range(4)]
    proposer = Replies(*replies)

    drafts = run_draft(config, suite, proposer, cases=1)

    assert [d.written for d in drafts] == [
        ["cases/claude-branch/outcome.yaml"],
        ["cases/git-branch/outcome.yaml"],
        ["cases/zebra-reporter-branch/outcome.yaml"],
        ["cases/demo-branch/outcome.yaml"],
    ]
    assert [read(suite / d.written[0])["artifact"] for d in drafts] == [
        "CLAUDE.md",
        ".claude/rules/git.md",
        ".claude/agents/reporter.md",
        ".claude/skills/demo",
    ]
    assert len(proposer.prompts) == 4 and "Say ZEBRA." in proposer.prompts[3]
    assert validate_suite(suite, config) == []


@pytest.mark.parametrize(
    ("proposed", "reason"),
    [
        (case(checks=[{"contains": "nowhere"}]), "case 1 (branch): known_good: fails checks[0] (contains: 'nowhere')"),
        (
            case(checks=[{"contains": "I"}], known_good="I did it."),
            "case 1 (branch): known_bad[0]: passes every check, so the case cannot fail this answer",
        ),
        (case(checks=[{"rubric": "is polite"}]), "case 1 (branch): check type 'rubric' is not one a draft may use"),
        (case(checks=[{"regex": "("}]), "case 1 (branch): checks[0].regex: invalid regex"),
        (case(known_good=None), "case 1 (branch): known_good is missing"),
        (case(known_bad=[]), "case 1 (branch): known_bad is missing; known_bad: must be a non-empty list of answers"),
        (case(prompt=""), "case 1 (branch): prompt: missing"),
        (case(checks=[]), "case 1 (branch): checks: needs at least one check"),
        (case(checks="none"), "case 1 (branch): checks: needs at least one check"),
        (case(checks=None), "case 1 (branch): checks: needs at least one check"),
        # A check that is no mapping has no type to refuse: the validation says what it must be.
        (case(checks=["contains"]), "case 1 (branch): checks[0]: must be a single-key mapping, one of "),
        (case(checks=[7]), "case 1 (branch): checks[0]: must be a single-key mapping, one of "),
        ("not a case", "case 1: not a mapping"),
    ],
)
def test_a_case_that_fails_validation_is_rejected_with_the_reason(tmp_path: Path, proposed: Any, reason: str) -> None:
    config, suite = config_at(tmp_path / "cfg", {"CLAUDE.md": "Use git switch.\n"}), tmp_path / "suite"

    (draft,) = run_draft(config, suite, Replies({"cases": [proposed, case("kept", "Another task.")]}))

    assert len(draft.rejected) == 1 and draft.rejected[0].startswith(reason), draft.rejected
    assert draft.written == ["cases/claude-kept/outcome.yaml"]
    assert validate_suite(suite, config) == []


def test_a_case_without_a_name_is_numbered_and_two_with_one_name_do_not_collide(tmp_path: Path) -> None:
    config, suite = config_at(tmp_path / "cfg", {"CLAUDE.md": "Use git switch.\n"}), tmp_path / "suite"
    proposed = [case("same", "Two."), case(name=None, prompt="One."), case("same", "Three."), case("same", "Four.")]

    (draft,) = run_draft(config, suite, Replies({"cases": proposed}))

    assert draft.written == [
        "cases/claude-same/outcome.yaml",
        "cases/claude-case-2/outcome.yaml",
        "cases/claude-same-2/outcome.yaml",
        "cases/claude-same-3/outcome.yaml",
    ]


def test_a_prompt_the_suite_already_has_is_rejected(tmp_path: Path) -> None:
    config, suite = config_at(tmp_path / "cfg", {"CLAUDE.md": "Use git switch.\n"}), tmp_path / "suite"
    proposed = [case("a", "Do the  thing."), case("b", "do the thing.")]

    (draft,) = run_draft(config, suite, Replies({"cases": proposed}))
    (again,) = run_draft(config, suite, Replies({"cases": [case("c", "Do the thing.")]}), ["CLAUDE.md"])

    assert draft.written == ["cases/claude-a/outcome.yaml"]
    assert draft.rejected == ["case 2 (b): prompt: the suite already has a case with this prompt"]
    assert again.rejected == ["case 1 (c): prompt: the suite already has a case with this prompt"]
    assert (again.drafted, failed([again])) == (False, True)


def test_a_written_case_keeps_the_order_of_its_fields_its_accents_and_its_long_lines(tmp_path: Path) -> None:
    config, suite = config_at(tmp_path / "cfg", {"CLAUDE.md": "Use git switch.\n"}), tmp_path / "suite"
    prompt = "Crie a ação que troca de branch e explique em uma frase curta o que o comando faz no repositório."

    run_draft(config, suite, Replies({"cases": [case("a", prompt)]}))

    text = (suite / "cases" / "claude-a" / "outcome.yaml").read_text(encoding="utf-8")
    assert list(read(suite / "cases" / "claude-a" / "outcome.yaml")) == [
        "prompt",
        "artifact",
        "checks",
        "known_good",
        "known_bad",
    ]
    assert f"prompt: {prompt}\n" in text


def test_a_line_of_a_written_case_is_folded_only_past_100_columns(tmp_path: Path) -> None:
    config, suite = config_at(tmp_path / "cfg", {"CLAUDE.md": "Use git switch.\n"}), tmp_path / "suite"
    fits, too_long = "x" * 92, "y" * 93  # after `prompt: ` the first ends at column 100 and the second at 101

    run_draft(config, suite, Replies({"cases": [case("fits", f"{fits} tail"), case("long", f"{too_long} tail")]}))

    assert (suite / "cases" / "claude-fits" / "outcome.yaml").read_text().startswith(f"prompt: {fits} tail\n")
    assert (suite / "cases" / "claude-long" / "outcome.yaml").read_text().startswith(f"prompt: {too_long}\n  tail\n")


def test_a_case_file_that_cannot_be_read_does_not_hide_the_prompts_after_it(tmp_path: Path) -> None:
    config, suite = config_at(tmp_path / "cfg", {"CLAUDE.md": "Use git switch.\n"}), tmp_path / "suite"
    for name, text in (("a-bad", "{"), ("b-no-prompt", "artifact: x\n"), ("c-ok", "prompt: Do it.\n")):
        (suite / "cases" / name).mkdir(parents=True)
        (suite / "cases" / name / "outcome.yaml").write_text(text)
    proposed = [case("a", "do it."), case("b", "None"), case("c", "XXXX")]

    (draft,) = run_draft(config, suite, Replies({"cases": proposed}), ["CLAUDE.md"])

    assert draft.rejected == ["case 1 (a): prompt: the suite already has a case with this prompt"]
    assert len(draft.written) == 2


def test_a_check_that_is_an_empty_mapping_rejects_the_case(tmp_path: Path) -> None:
    config = config_at(tmp_path / "cfg", {"CLAUDE.md": "Use git switch.\n"})

    (draft,) = run_draft(config, tmp_path / "suite", Replies({"cases": [case(checks=[{}])]}))

    assert (draft.written, len(draft.rejected)) == ([], 1)


# --- routing for a subagent --------------------------------------------------------------------------

ROUTING = [{"prompt": " What is zebra-77? ", "expected": True}, {"prompt": "What is HTTP 404?", "expected": False}]


def agent_config(root: Path) -> AgentConfig:
    return config_at(root, {".claude/agents/reporter.md": AGENT, "CLAUDE.md": "Memory.\n"})


def test_routing_prompts_of_a_subagent_are_added_to_the_ones_already_there(tmp_path: Path) -> None:
    config, suite = agent_config(tmp_path / "cfg"), tmp_path / "suite"
    suite.mkdir()
    kept = {"prompt": "Earlier prompt.", "agent": "zebra-reporter", "expected": True}
    (suite / "routing.yaml").write_text(yaml.safe_dump([kept]))

    (draft,) = run_draft(config, suite, Replies({"cases": [], "routing": ROUTING}), [".claude/agents/reporter.md"])

    assert (draft.routing, draft.written, draft.rejected, draft.drafted) == (2, [], [], True)
    assert read(suite / "routing.yaml") == [
        kept,
        {"prompt": "What is zebra-77?", "agent": "zebra-reporter", "expected": True},
        {"prompt": "What is HTTP 404?", "agent": "zebra-reporter", "expected": False},
    ]
    assert validate_routing(suite, config) == []


@pytest.mark.parametrize(
    ("routing", "reason"),
    [
        ([ROUTING[0]], "routing: needs a prompt expected to reach the subagent and one expected not to"),
        ([ROUTING[1]], "routing: needs a prompt expected to reach the subagent and one expected not to"),
        ([*ROUTING, "text"], "routing prompt 3: needs a prompt and expected true or false"),
        (["text", *ROUTING], "routing prompt 1: needs a prompt and expected true or false"),
        ([*ROUTING, {"prompt": "x", "expected": "yes"}], "routing prompt 3: needs a prompt and expected true or false"),
        ([*ROUTING, {"prompt": " ", "expected": True}], "routing prompt 3: needs a prompt and expected true or false"),
        ([*ROUTING, {"prompt": 7, "expected": True}], "routing prompt 3: needs a prompt and expected true or false"),
    ],
)
def test_routing_that_cannot_be_used_is_rejected(tmp_path: Path, routing: list[Any], reason: str) -> None:
    config, suite = agent_config(tmp_path / "cfg"), tmp_path / "suite"

    (draft,) = run_draft(
        config, suite, Replies({"cases": [case()], "routing": routing}), [".claude/agents/reporter.md"]
    )

    assert draft.rejected == [reason]
    assert draft.routing == (2 if len(routing) == 3 else 0)
    assert (suite / "routing.yaml").exists() == (len(routing) == 3)


def test_a_routing_prompt_the_file_already_has_is_not_added_twice(tmp_path: Path) -> None:
    config, suite = agent_config(tmp_path / "cfg"), tmp_path / "suite"
    named = [".claude/agents/reporter.md"]
    run_draft(config, suite, Replies({"routing": ROUTING}), named)
    more = [
        {"prompt": "what is  ZEBRA-77?", "expected": True},
        {"prompt": "New one?", "expected": False},
        {"prompt": "new one?", "expected": True},
    ]

    (same,) = run_draft(config, suite, Replies({"routing": ROUTING}), named)
    (mixed,) = run_draft(config, suite, Replies({"routing": [*more, {"prompt": "Reach it.", "expected": True}]}), named)

    assert same.routing == 0 and same.rejected == [
        "routing prompt 1: routing.yaml already has this prompt",
        "routing prompt 2: routing.yaml already has this prompt",
    ]
    assert mixed.routing == 2 and mixed.rejected == [
        "routing prompt 1: routing.yaml already has this prompt",
        "routing prompt 3: routing.yaml already has this prompt",
    ]
    assert [entry["prompt"] for entry in read(suite / "routing.yaml")][2:] == ["New one?", "Reach it."]


def test_routing_is_written_readable_into_a_suite_that_does_not_exist_yet(tmp_path: Path) -> None:
    config, suite = agent_config(tmp_path / "cfg"), tmp_path / "not" / "there" / "suite"
    prompt = "Qual é a situação do pedido zebra-77 e quando ele foi atualizado pela última vez?"
    routing = [{"prompt": prompt, "expected": True}, ROUTING[1]]

    (draft,) = run_draft(config, suite, Replies({"routing": routing}), [".claude/agents/reporter.md"])

    text = (suite / "routing.yaml").read_text(encoding="utf-8")
    assert draft.routing == 2 and text.startswith(f"- prompt: {prompt}\n  agent: zebra-reporter\n  expected: true\n")


def test_a_line_of_the_written_routing_is_folded_only_past_100_columns(tmp_path: Path) -> None:
    config, suite = agent_config(tmp_path / "cfg"), tmp_path / "suite"
    fits, too_long = "x" * 90, "y" * 91  # after `- prompt: ` the first ends at column 100 and the second at 101
    routing = [{"prompt": f"{fits} tail", "expected": True}, {"prompt": f"{too_long} tail", "expected": False}]

    run_draft(config, suite, Replies({"routing": routing}), [".claude/agents/reporter.md"])

    text = (suite / "routing.yaml").read_text()
    assert f"- prompt: {fits} tail\n" in text and f"- prompt: {too_long}\n    tail\n" in text


def test_an_entry_without_a_prompt_in_the_routing_file_is_not_the_prompt_none(tmp_path: Path) -> None:
    config, suite = agent_config(tmp_path / "cfg"), tmp_path / "suite"
    suite.mkdir()
    (suite / "routing.yaml").write_text(yaml.safe_dump([{"agent": "zebra-reporter", "expected": True}]))
    routing = [{"prompt": "None", "expected": True}, {"prompt": "What is HTTP 404?", "expected": False}]

    (draft,) = run_draft(config, suite, Replies({"routing": routing}), [".claude/agents/reporter.md"])

    assert draft.rejected == ["routing: [0].prompt: missing"]


def test_the_problems_of_a_routing_file_are_listed_in_the_order_of_its_keys(tmp_path: Path) -> None:
    config, suite = agent_config(tmp_path / "cfg"), tmp_path / "suite"
    suite.mkdir()
    kept = "- prompt: Earlier prompt.\n  zeta: 1\n  agent: zebra-reporter\n  alpha: 2\n  expected: true\n"
    (suite / "routing.yaml").write_text(kept)

    (draft,) = run_draft(config, suite, Replies({"routing": ROUTING}), [".claude/agents/reporter.md"])

    (reason,) = draft.rejected
    assert reason.startswith("routing: [0].zeta: unknown key, ") and "; [0].alpha: unknown key, " in reason
    assert (suite / "routing.yaml").read_text() == kept


@pytest.mark.parametrize("text", ["prompt: p\nagent: zebra-reporter\n", "- [unclosed\n", "just text\n"])
def test_a_routing_file_that_is_no_list_stops_the_draft_before_any_call(tmp_path: Path, text: str) -> None:
    config, suite, proposer = agent_config(tmp_path / "cfg"), tmp_path / "suite", Replies({"routing": ROUTING})
    suite.mkdir()
    (suite / "routing.yaml").write_text(text)

    with pytest.raises(DraftError, match=r"routing.yaml is not a list of prompts; fix it or remove it$"):
        run_draft(config, suite, proposer)

    assert proposer.prompts == [] and (suite / "routing.yaml").read_text() == text


def test_routing_entries_that_name_no_subagent_cover_none(tmp_path: Path) -> None:
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "routing.yaml").write_text(yaml.safe_dump(["text", {"prompt": "p"}, {"prompt": "q", "agent": "x"}]))

    assert routed(suite) == {"x"}
    assert routed(tmp_path / "missing") == set()


def test_a_subagent_with_routing_prompts_and_no_case_counts_as_covered(tmp_path: Path) -> None:
    config, suite = agent_config(tmp_path / "cfg"), tmp_path / "suite"
    run_draft(config, suite, Replies({"routing": ROUTING}), [".claude/agents/reporter.md"])
    proposer = Replies({"cases": [case()]})

    memory, agent = run_draft(config, suite, proposer)

    assert agent.skipped == "the suite already has a case for it" and memory.written and len(proposer.prompts) == 1


def test_routing_is_not_asked_of_and_not_taken_from_a_file_that_is_no_subagent(tmp_path: Path) -> None:
    config, suite = agent_config(tmp_path / "cfg"), tmp_path / "suite"

    (draft,) = run_draft(config, suite, Replies({"cases": [case()], "routing": ROUTING}), ["CLAUDE.md"])

    assert draft.routing == 0 and not (suite / "routing.yaml").exists()


def test_a_routing_file_that_would_not_validate_is_left_as_it_was(tmp_path: Path) -> None:
    config, suite = agent_config(tmp_path / "cfg"), tmp_path / "suite"
    suite.mkdir()
    broken = [{"prompt": "p", "agent": "nobody", "expected": True}]
    (suite / "routing.yaml").write_text(yaml.safe_dump(broken))

    (draft,) = run_draft(config, suite, Replies({"routing": ROUTING}), [".claude/agents/reporter.md"])

    assert draft.routing == 0 and read(suite / "routing.yaml") == broken
    assert draft.rejected[0].startswith("routing: [0].agent: nobody is not a subagent of the configuration")


# --- what is skipped and what fails ------------------------------------------------------------------


def test_an_item_the_suite_covers_is_skipped_unless_it_is_named(tmp_path: Path) -> None:
    config, suite = (
        config_at(tmp_path / "cfg", {"CLAUDE.md": "Use git switch.\n", ".claude/rules/git.md": "R.\n"}),
        tmp_path / "suite",
    )
    run_draft(config, suite, Replies({"cases": [case("first", "First task.")]}), ["CLAUDE.md"])
    proposer = Replies({"cases": [case("second", "Second task.")]})

    memory, rule = run_draft(config, suite, proposer)
    (named,) = run_draft(config, suite, Replies({"cases": [case("third", "Third task.")]}), ["CLAUDE.md", "CLAUDE.md"])

    assert covered(suite) == {"CLAUDE.md", ".claude/rules/git.md"}
    assert (memory.skipped, memory.written) == ("the suite already has a case for it", [])
    assert rule.written == ["cases/git-second/outcome.yaml"] and len(proposer.prompts) == 1
    assert named.written == ["cases/claude-third/outcome.yaml"]
    assert failed([memory, rule]) is False


def test_an_empty_file_is_skipped_without_a_call_and_the_next_item_goes_on(tmp_path: Path) -> None:
    files = {"CLAUDE.md": " \n", ".claude/rules/git.md": "Use git switch.\n"}
    config, proposer = config_at(tmp_path / "cfg", files), Replies({"cases": [case()]})

    draft, rule = run_draft(config, tmp_path / "suite", proposer)

    assert (draft.skipped, len(proposer.prompts), failed([draft])) == ("the file is empty", 1, False)
    assert rule.written == ["cases/git-branch/outcome.yaml"]


def test_a_long_file_is_cut_and_the_draft_says_so(tmp_path: Path) -> None:
    exact, over = "a" * MAX_ITEM_CHARS, "a" * MAX_ITEM_CHARS + "TAIL"
    fits = config_at(tmp_path / "fits", {"CLAUDE.md": exact})
    long = config_at(tmp_path / "long", {"CLAUDE.md": over})
    proposer = Replies({"cases": [case()]})

    (whole,) = run_draft(fits, tmp_path / "a", proposer)
    (cut,) = run_draft(long, tmp_path / "b", proposer)

    assert (whole.truncated, cut.truncated) == (False, True)
    assert f"<file>\n{exact}\n</file>" in proposer.prompts[1] and "TAIL" not in proposer.prompts[1]
    assert f"drafted  CLAUDE.md: 1 case(s) (read only its first {MAX_ITEM_CHARS} chars)" in draft_lines([cut])
    assert "drafted  CLAUDE.md: 1 case(s)" in draft_lines([whole])


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (ProposerError("proposer run failed: timeout"), "proposer run failed: timeout"),
        ("no json here", "the reply is not a JSON object: "),
        ({"cases": []}, "the reply has no case"),
        ({"notes": "nothing"}, "the reply has no case"),
        ({"cases": "three"}, "the reply has no case"),
    ],
)
def test_an_item_the_proposer_gives_nothing_for_fails_and_the_next_one_goes_on(
    tmp_path: Path, reply: Any, error: str
) -> None:
    config = config_at(tmp_path / "cfg", {"CLAUDE.md": "Use git switch.\n", ".claude/rules/git.md": "R.\n"})

    memory, rule = run_draft(config, tmp_path / "suite", Replies(reply, {"cases": [case()]}))

    assert memory.error is not None and memory.error.startswith(error)
    assert (memory.drafted, rule.written) == (False, ["cases/git-branch/outcome.yaml"])
    assert failed([memory, rule]) is True and failed([rule]) is False


def test_an_item_whose_every_case_is_rejected_has_no_error_but_fails(tmp_path: Path) -> None:
    config = config_at(tmp_path / "cfg", {"CLAUDE.md": "Use git switch.\n"})

    (draft,) = run_draft(config, tmp_path / "suite", Replies({"cases": [case(prompt="")]}))

    assert (draft.error, len(draft.rejected), failed([draft])) == (None, 1, True)


def test_an_artifact_that_is_not_in_the_configuration_or_a_suite_that_is_a_file_stops_the_draft(tmp_path: Path) -> None:
    config = config_at(tmp_path / "cfg", {"CLAUDE.md": "M.\n", ".claude/rules/git.md": "R.\n"})
    (tmp_path / "file").write_text("x")

    with pytest.raises(
        DraftError,
        match=r"^AGENTS.md, x.md is not an item of the configuration; it has CLAUDE.md, .claude/rules/git.md$",
    ):
        run_draft(config, tmp_path / "suite", Replies({}), ["AGENTS.md", "CLAUDE.md", "x.md"])
    with pytest.raises(DraftError, match=r"file is not a directory$"):
        run_draft(config, tmp_path / "file", Replies({}))


def test_a_case_file_of_the_suite_that_cannot_be_read_is_not_counted(tmp_path: Path) -> None:
    suite = tmp_path / "suite"
    for name, text in (
        ("bad", "{"),
        ("list", "- a\n"),
        ("no-artifact", "prompt: p\n"),
        ("ok", "artifact: CLAUDE.md\nprompt: p\n"),
    ):
        (suite / "cases" / name).mkdir(parents=True)
        (suite / "cases" / name / "outcome.yaml").write_text(text)

    assert covered(suite) == {"CLAUDE.md"}
    assert covered(tmp_path / "missing") == set()


# --- what the terminal says --------------------------------------------------------------------------


def test_the_lines_say_what_was_written_rejected_skipped_and_what_it_cost() -> None:
    drafts = [
        ItemDraft(
            "CLAUDE.md", "memory", ["cases/a/outcome.yaml"], rejected=["case 2 (b): prompt: missing"], cost_usd=0.012
        ),
        ItemDraft(
            ".claude/agents/r.md", "agent", ["cases/b/outcome.yaml", "cases/c/outcome.yaml"], routing=4, cost_usd=0.02
        ),
        ItemDraft(".claude/rules/a.md", "rule", skipped="the file is empty"),
        ItemDraft(".claude/rules/b.md", "rule", error="proposer run failed: timeout"),
        ItemDraft(".claude/rules/c.md", "rule", rejected=["case 1 (x): checks: needs at least one check"]),
    ]

    assert draft_lines(drafts) == [
        "drafted  CLAUDE.md: 1 case(s), 1 rejected",
        "    wrote cases/a/outcome.yaml",
        "    rejected case 2 (b): prompt: missing",
        "drafted  .claude/agents/r.md: 2 case(s), 4 routing prompt(s)",
        "    wrote cases/b/outcome.yaml",
        "    wrote cases/c/outcome.yaml",
        "skipped  .claude/rules/a.md: the file is empty",
        "FAILED   .claude/rules/b.md: proposer run failed: timeout",
        "FAILED   .claude/rules/c.md: 0 case(s), 1 rejected",
        "    rejected case 1 (x): checks: needs at least one check",
        "3 case(s) and 4 routing prompt(s) written, proposer cost $0.0320",
    ]


# --- the command -------------------------------------------------------------------------------------


@pytest.fixture
def fake_claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    launcher = tmp_path / "claude"
    launcher.write_text(f'#!/bin/sh\nexec {sys.executable} {FAKE_CLAUDE} "$@"\n')
    launcher.chmod(0o755)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    return launcher


def test_draft_writes_a_suite_the_other_commands_accept(
    tmp_path: Path, fake_claude: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, suite = tmp_path / "cfg", tmp_path / "suite"
    config_at(root, {"CLAUDE.md": "Use git switch.\n", ".claude/agents/reporter.md": AGENT})
    common = ["--config", str(root), "--claude-bin", str(fake_claude)]

    code = main(["draft", str(suite), *common])
    out, err = capsys.readouterr()
    validated = main(["validate", str(suite), "--config", str(root)])
    again = main(["draft", str(suite), *common])
    second, _ = capsys.readouterr()

    assert (code, err, validated, again) == (0, "", 0, 0)
    next_step = (
        "next: read the drafted cases, since each one says what a model read in the file, then run "
        f"`agent-config-evals validate {suite} --config {root}` and `obey`"
    )
    assumed = (
        "assumed: without the file the agent passes 50% of the runs, and a gain counts as shown when 80% of the "
        "experiments would end in a verdict"
    )
    assert out.splitlines() == [
        "drafted  CLAUDE.md: 1 case(s)",
        "    wrote cases/claude-branch-with-switch/outcome.yaml",
        "drafted  .claude/agents/reporter.md: 0 case(s), 2 routing prompt(s), 1 rejected",
        "    rejected case 1 (branch with switch): prompt: the suite already has a case with this prompt",
        "1 case(s) and 2 routing prompt(s) written, proposer cost $0.0200",
        "what `obey -n 3` could show with the dev cases the suite has now:",
        "  CLAUDE.md  1 case(s) x 3 run(s): too few to show any gain",
        "    a gain of 30% needs about 20 cases",
        assumed,
        next_step,
    ]
    assert second.splitlines()[-3:] == [
        "skipped  CLAUDE.md: the suite already has a case for it",
        "skipped  .claude/agents/reporter.md: the suite already has a case for it",
        "0 case(s) and 0 routing prompt(s) written, proposer cost $0.0000",
    ]
    calls = [json.loads(line)["argv"] for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert sum("You write evals for one file" in " ".join(argv) for argv in calls) == 2
    assert all("--disallowedTools" in argv or "--tools" in argv for argv in calls), calls[0]


def test_draft_exits_1_when_an_item_got_nothing_and_2_on_a_bad_request(
    tmp_path: Path, fake_claude: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cfg"
    config_at(root, {"CLAUDE.md": "Use git switch.\n"})
    common = ["--config", str(root), "--claude-bin", str(fake_claude)]
    monkeypatch.setenv("FAKE_CLAUDE_DRAFT", "no json")

    nothing = main(["draft", str(tmp_path / "a"), *common])
    out, _ = capsys.readouterr()
    unknown = main(["draft", str(tmp_path / "b"), *common, "--artifact", "nope.md"])
    _, unknown_err = capsys.readouterr()
    no_cases = main(["draft", str(tmp_path / "c"), *common, "--cases", "0"])
    _, cases_err = capsys.readouterr()
    no_config = main(["draft", str(tmp_path / "d"), "--config", str(tmp_path / "missing")])
    monkeypatch.delenv("FAKE_CLAUDE_DRAFT")
    one_case = main(["draft", str(tmp_path / "e"), *common, "--cases", "1"])
    calls = [json.loads(line)["argv"] for line in (tmp_path / "calls.jsonl").read_text().splitlines()]

    assert (nothing, unknown, no_cases, no_config) == (1, 2, 2, 1)
    assert out.startswith("FAILED   CLAUDE.md: the reply is not a JSON object: ") and "next:" not in out
    assert unknown_err == "error: nope.md is not an item of the configuration; it has CLAUDE.md\n"
    assert cases_err == "error: --cases must be at least 1\n"
    assert one_case == 0 and "Write 1 cases." in " ".join(calls[-1])


def test_draft_that_writes_only_routing_prompts_says_nothing_about_cases(
    tmp_path: Path, fake_claude: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, suite = tmp_path / "cfg", tmp_path / "suite"
    config_at(root, {".claude/agents/reporter.md": AGENT})
    monkeypatch.setenv("FAKE_CLAUDE_DRAFT", json.dumps({"cases": [], "routing": ROUTING}))

    code = main(["draft", str(suite), "--config", str(root), "--claude-bin", str(fake_claude)])

    out = capsys.readouterr().out
    assert code == 0 and "could show" not in out and out.splitlines()[-1].startswith("next: ")


def test_the_closing_hint_counts_only_the_cases_obey_runs_by_default(
    tmp_path: Path, fake_claude: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, suite = tmp_path / "cfg", tmp_path / "suite"
    config_at(root, {"CLAUDE.md": "Use git switch.\n"})
    held_out = {**case(prompt="Create a branch called held-out."), "artifact": "CLAUDE.md", "split": "test"}
    held_out.pop("name")
    (suite / "cases" / "held-out").mkdir(parents=True)
    (suite / "cases" / "held-out" / "outcome.yaml").write_text(yaml.safe_dump(held_out))

    code = main(
        ["draft", str(suite), "--config", str(root), "--claude-bin", str(fake_claude), "--artifact", "CLAUDE.md"]
    )

    out = capsys.readouterr().out
    assert code == 0 and "  CLAUDE.md  1 case(s) x 3 run(s): too few to show any gain\n" in out


def test_a_case_that_was_there_and_does_not_validate_costs_the_hint_and_nothing_else(
    tmp_path: Path, fake_claude: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, suite = tmp_path / "cfg", tmp_path / "suite"
    config_at(root, {"CLAUDE.md": "Use git switch.\n"})
    (suite / "cases" / "old").mkdir(parents=True)
    (suite / "cases" / "old" / "outcome.yaml").write_text("prompt: An old case with no checks.\n")

    code = main(["draft", str(suite), "--config", str(root), "--claude-bin", str(fake_claude)])

    lines = capsys.readouterr().out.splitlines()
    assert code == 0 and lines[0] == "drafted  CLAUDE.md: 1 case(s)"
    assert lines[-2] == f"a case of the suite does not validate; run `agent-config-evals validate {suite}`"
    assert lines[-1].startswith("next: ") and not any("could show" in line for line in lines)
