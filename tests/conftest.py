from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from agent_config_evals.scaffold import new_skill
from agent_config_evals.spec import Skill, load_skill
from agent_config_evals.stream import RunRecord

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def skill_dir(tmp_path: Path) -> Path:
    return new_skill(tmp_path, "demo", "Use when the user asks for a demo.")


@pytest.fixture
def skill(skill_dir: Path) -> Skill:
    return load_skill(skill_dir)


class FakeRunner:
    """Answers from a function of (prompt, skill), and records every call."""

    def __init__(self, answer: Callable[[str, Skill | None], RunRecord]) -> None:
        self.answer = answer
        self.calls: list[tuple[str, str | None]] = []
        self.files: list[Path | None] = []

    def __call__(self, prompt: str, skill: Skill | None, files: Path | None = None) -> RunRecord:
        self.calls.append((prompt, skill.name if skill else None))
        self.files.append(files)
        return self.answer(prompt, skill)
