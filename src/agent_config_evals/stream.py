"""Parse the `claude -p --output-format stream-json --verbose` event stream."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RunRecord:
    """What one `claude -p` run did, reduced to what the evals need."""

    skill_fired: bool = False
    skills_invoked: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    # Every tool call in order, as {"name": ..., "input": {...}}: what the agent did, not only what it said.
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    # Files read from the working directory after the run, by relative path; None for one that is not there.
    captured_files: dict[str, str | None] = field(default_factory=dict)
    # What each file_command grader said, as {"path", "run", "passed", "detail"}; passed is None if it never started.
    file_command_results: list[dict[str, Any]] = field(default_factory=list)
    # Memory files and rules that entered the context, as {"path": ..., "reason": ...}, when the run recorded them.
    instructions_loaded: list[dict[str, str]] = field(default_factory=list)
    final_text: str = ""
    cost_usd: float = 0.0
    num_turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    duration_ms: int = 0
    model: str = ""
    permission_denials: list[str] = field(default_factory=list)
    is_error: bool = False
    error: str = ""

    def fired(self, skill_name: str) -> bool:
        return skill_name in self.skills_invoked

    def agents_invoked(self) -> list[str]:
        """The subagent of every delegation, in order. `Task` is the older name of the `Agent` tool."""
        return [
            call["input"]["subagent_type"]
            for call in self.tool_calls
            if call["name"] in ("Agent", "Task") and isinstance(call["input"].get("subagent_type"), str)
        ]

    def commands(self) -> list[str]:
        """The shell command of every Bash call, in order."""
        return [
            call["input"]["command"]
            for call in self.tool_calls
            if call["name"] == "Bash" and isinstance(call["input"].get("command"), str)
        ]


def parse_stream(lines: Iterable[str]) -> RunRecord:
    record = RunRecord()
    saw_result = False  # pragma: no mutate (None is just as falsy)
    last_text = ""
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue  # the CLI may print a non-JSON warning line; it carries no eval data
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            record.model = str(event.get("model") or "")
        elif kind == "assistant":
            for block in event.get("message", {}).get("content", []):
                if block.get("type") == "tool_use":
                    name = block.get("name", "")
                    record.tools_used.append(name)
                    tool_input = block.get("input")
                    record.tool_calls.append(
                        {"name": name, "input": tool_input if isinstance(tool_input, dict) else {}}
                    )
                    if name == "Skill":
                        skill = str(block.get("input", {}).get("skill", ""))
                        record.skills_invoked.append(skill)
                elif block.get("type") == "text" and block.get("text", "").strip():
                    last_text = block["text"]
        elif kind == "result":
            saw_result = True
            record.cost_usd = float(event.get("total_cost_usd") or 0.0)
            record.num_turns = int(event.get("num_turns") or 0)
            record.duration_ms = int(event.get("duration_ms") or 0)
            usage = event.get("usage") or {}
            # Cached input counts as input: it is still context the skill put in front of the model.
            record.input_tokens = sum(
                int(usage.get(key) or 0)
                for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
            )
            record.output_tokens = int(usage.get("output_tokens") or 0)
            record.permission_denials = [
                str(d.get("tool_name", "")) for d in event.get("permission_denials") or [] if isinstance(d, dict)
            ]
            record.final_text = str(event.get("result") or last_text)
            if event.get("is_error") or event.get("subtype") != "success":
                record.is_error = True
                record.error = str(event.get("subtype") or "error")
    record.skill_fired = bool(record.skills_invoked)
    if not saw_result:
        record.is_error = True
        record.error = record.error or "no result event in stream"
        record.final_text = record.final_text or last_text
    return record
