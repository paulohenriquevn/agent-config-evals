#!/usr/bin/env python3
"""A stand-in for `claude -p` that answers the same way every time, for end-to-end CLI tests.

- `--version` prints a fixed version.
- A rubric judge passes an answer that contains ZEBRA.
- A pairwise judge prefers the answer that contains ZEBRA, and calls a tie otherwise; it replies with no JSON
  when the criterion mentions "unreadable".
- The description proposer proposes $FAKE_CLAUDE_PROPOSAL, or a fixed description that mentions zebra.
- The suite drafter replies with $FAKE_CLAUDE_DRAFT, or with one case about a git branch and two routing prompts.
- An agent run with the skill `demo` installed calls it when the prompt mentions "demo", or mentions "zebra"
  and the installed description does too, and answers ZEBRA-OK; otherwise the answer is plain.
- An agent run with the skill `helper` installed calls it when the prompt mentions "table".
- An agent run whose prompt mentions "zebra-77" delegates to the subagent zebra-reporter when the working directory
  has a subagent file.
- When --settings carries an InstructionsLoaded hook, the hook runs for CLAUDE.md, for each rule without
  frontmatter, and for a rule with frontmatter when the prompt names src/app.py.
- An agent run whose prompt mentions "branch" creates one with a Bash call: `git switch` when a CLAUDE.md in its
  working directory mentions it, `git checkout` otherwise.
- An agent run whose prompt mentions "crash" ends with an error result, and one that mentions "denied" reports
  a denied tool call.
- When $FAKE_CLAUDE_STOP_SIGNAL names a signal, such as SIGTERM, an agent run whose prompt mentions "stop-here"
  sends it to the process that started this one and then waits, as a run still in flight would.

Every call appends its arguments and the skills installed in its working directory, and every file
there, to $FAKE_CLAUDE_LOG.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

PROPOSED = "Use when the user asks for a demo or mentions zebra codes."
DRAFTED = {
    "cases": [
        {
            "name": "branch with switch",
            "prompt": "Create a branch called feature-login and tell me the current branch.",
            "checks": [{"command": "git switch"}, {"contains": "feature-login"}],
            "known_good": "The current branch is feature-login.",
            "known_bad": ["I could not create the branch."],
        }
    ],
    "routing": [
        {"prompt": "What is the zebra-77 status code?", "expected": True},
        {"prompt": "What does HTTP 404 mean?", "expected": False},
    ],
}


def between(text: str, tag: str) -> str:
    match = re.search(rf"<{tag}>\n(.*?)\n</{tag}>", text, re.DOTALL)
    return match.group(1) if match else ""


def report_loads(argv: list[str], prompt: str) -> None:
    """Run the InstructionsLoaded hook of --settings as Claude Code would: memory and rules without `paths` at
    the start, and a rule with `paths` only when the prompt names a Python file under src/."""
    if "--settings" not in argv:
        return
    hooks = json.loads(argv[argv.index("--settings") + 1]).get("hooks", {}).get("InstructionsLoaded", [])
    loads = [(Path("CLAUDE.md"), "session_start")] if Path("CLAUDE.md").is_file() else []
    for rule in sorted(Path(".claude/rules").glob("*.md")):
        scoped = rule.read_text().startswith("---")
        if not scoped:
            loads.append((rule, "session_start"))
        elif "src/app.py" in prompt:
            loads.append((rule, "path_glob_match"))
    for path, reason in loads:
        payload = {"hook_event_name": "InstructionsLoaded", "file_path": str(path.resolve()), "load_reason": reason}
        for hook in (h for entry in hooks for h in entry["hooks"]):
            subprocess.run(hook["command"], shell=True, input=json.dumps(payload), text=True, check=True)


def main(argv: list[str]) -> int:
    if argv == ["--version"]:
        print("9.9.9 (Fake Claude)")
        return 0
    skills_dir = Path(".claude/skills")
    installed = sorted(p.name for p in skills_dir.iterdir()) if skills_dir.is_dir() else []
    log = os.environ.get("FAKE_CLAUDE_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as f:
            tree = sorted(p.as_posix() for p in Path(".").rglob("*") if p.is_file())
            entry = {"argv": argv, "skills": installed, "files": sorted(os.listdir(".")), "tree": tree}
            f.write(json.dumps(entry) + "\n")

    prompt = argv[argv.index("-p") + 1]
    stop_signal = os.environ.get("FAKE_CLAUDE_STOP_SIGNAL")
    if stop_signal and "stop-here" in prompt and "<" not in prompt:
        os.kill(os.getppid(), signal.Signals[stop_signal])
        time.sleep(60)
    report_loads(argv, prompt)
    events: list[dict[str, object]] = [{"type": "system", "subtype": "init", "model": "fake-model"}]
    if "<rubric>" in prompt:
        answer = json.dumps({"pass": "ZEBRA" in between(prompt, "answer"), "reason": "checked for ZEBRA"})
    elif "<criterion>" in prompt and "unreadable" in between(prompt, "criterion"):
        answer = "no verdict here"
    elif "<criterion>" in prompt:
        a, b = "ZEBRA" in between(prompt, "answer_a"), "ZEBRA" in between(prompt, "answer_b")
        answer = json.dumps({"winner": "A" if a and not b else "B" if b and not a else "tie", "reason": "ZEBRA"})
    elif prompt.startswith("You write evals for one file"):
        answer = os.environ.get("FAKE_CLAUDE_DRAFT") or json.dumps(DRAFTED)
    elif prompt.startswith("You improve the description"):
        proposal = os.environ.get("FAKE_CLAUDE_PROPOSAL", PROPOSED)
        answer = json.dumps({"description": proposal, "hypothesis": "name the zebra codes"})
    elif "crash" in prompt:
        print(json.dumps({"type": "result", "subtype": "error_during_execution", "is_error": True}))
        return 0
    elif "zebra-77" in prompt and any(Path(".claude/agents").glob("*.md")):
        delegation = {"type": "tool_use", "name": "Agent", "input": {"subagent_type": "zebra-reporter"}}
        events.append({"type": "assistant", "message": {"content": [delegation]}})
        answer = "the reporter says ZEBRA-OK"
    elif "branch" in prompt:
        memory = Path("CLAUDE.md")
        obeys = memory.is_file() and "git switch" in memory.read_text()
        command = "git switch -c feature-login" if obeys else "git checkout -b feature-login"
        events.append(
            {
                "type": "assistant",
                "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": command}}]},
            }
        )
        answer = "the branch is feature-login"
    elif "demo" in installed and (
        "demo" in prompt or ("zebra" in prompt and "zebra" in (skills_dir / "demo" / "SKILL.md").read_text())
    ):
        events.append(
            {
                "type": "assistant",
                "message": {"content": [{"type": "tool_use", "name": "Skill", "input": {"skill": "demo"}}]},
            }
        )
        answer = "ZEBRA-OK"
    elif "helper" in installed and "table" in prompt:
        events.append(
            {
                "type": "assistant",
                "message": {"content": [{"type": "tool_use", "name": "Skill", "input": {"skill": "helper"}}]},
            }
        )
        answer = "a table"
    else:
        answer = "a plain answer"
    events.append(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": answer,
            "total_cost_usd": 0.01,
            "num_turns": 1,
            "duration_ms": 1050,
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "permission_denials": [{"tool_name": "Bash"}] if "denied" in prompt and "<" not in prompt else [],
        }
    )
    for event in events:
        print(json.dumps(event))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
