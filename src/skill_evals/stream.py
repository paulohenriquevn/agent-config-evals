"""Parse the `claude -p --output-format stream-json --verbose` event stream."""
from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field


@dataclass
class RunRecord:
    """What one `claude -p` run did, reduced to what the evals need."""

    skill_fired: bool = False
    skills_invoked: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    final_text: str = ""
    cost_usd: float = 0.0
    num_turns: int = 0
    is_error: bool = False
    error: str = ""

    def fired(self, skill_name: str) -> bool:
        return skill_name in self.skills_invoked


def parse_stream(lines: Iterable[str]) -> RunRecord:
    record = RunRecord()
    saw_result = False
    last_text = ""
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            continue  # the CLI may print a non-JSON warning line; it carries no eval data
        kind = event.get("type")
        if kind == "assistant":
            for block in event.get("message", {}).get("content", []):
                if block.get("type") == "tool_use":
                    name = block.get("name", "")
                    record.tools_used.append(name)
                    if name == "Skill":
                        skill = str(block.get("input", {}).get("skill", ""))
                        record.skills_invoked.append(skill)
                elif block.get("type") == "text" and block.get("text", "").strip():
                    last_text = block["text"]
        elif kind == "result":
            saw_result = True
            record.cost_usd = float(event.get("total_cost_usd") or 0.0)
            record.num_turns = int(event.get("num_turns") or 0)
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
