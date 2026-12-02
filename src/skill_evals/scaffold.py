"""Create a new skill directory that ships with evals from the first file."""

from __future__ import annotations

import json
from pathlib import Path

from .spec import CASE_FILE, SKILL_NAME_MAX_LENGTH, is_valid_skill_name

SKILL_TEMPLATE = """---
name: {name}
description: {description}
---

# {title}

Write what the skill does, step by step. Keep it short: every line here is loaded
into the model's context each time the skill fires.
"""

TRIGGERS_TEMPLATE = """# Prompts that should fire the skill, and close neighbours that should not.
# Add real requests you have seen; a skill is only as good as these cases.
- prompt: "TODO: a request this skill is for"
  should_trigger: true
- prompt: "TODO: a similar request this skill must ignore"
  should_trigger: false
"""

CASE_TEMPLATE = """# One task and the checks its final answer must pass.
prompt: "TODO: a realistic task for the skill"
checks:
  - not_contains: "TODO"
  - rubric: "TODO: what a good answer does, in one or two sentences a reviewer can judge"
# Answers you know, so `validate` can test the checks without a model:
# known_good: "a correct answer; it must pass every check above except rubrics"
# known_bad:
#   - "a plausible wrong answer; a check must reject it"
# split: test   # hold this case back from development; run it with `compare --split test`
"""


class ScaffoldError(Exception):
    """The skill could not be created."""


def new_skill(root: Path, name: str, description: str) -> Path:
    if not is_valid_skill_name(name):
        raise ScaffoldError(
            f"invalid skill name '{name}': use kebab-case (lowercase letters, digits and single hyphens), "
            f"at most {SKILL_NAME_MAX_LENGTH} characters"
        )
    if not description.strip():
        raise ScaffoldError("the description cannot be empty: it is what makes the skill trigger")
    skill_dir = root / name
    if skill_dir.exists():
        raise ScaffoldError(f"{skill_dir} already exists")

    case_dir = skill_dir / "evals" / "cases" / "example"
    case_dir.mkdir(parents=True)
    title = name.replace("-", " ").capitalize()
    # A JSON string is a valid YAML double-quoted scalar, with backslashes and line breaks escaped.
    quoted = json.dumps(description, ensure_ascii=False)  # pragma: no mutate (None is just as falsy)
    (skill_dir / "SKILL.md").write_text(
        SKILL_TEMPLATE.format(name=name, description=quoted, title=title),
        encoding="utf-8",  # pragma: no mutate (the default is UTF-8 on the hosts we test)
    )
    (skill_dir / "evals" / "triggers.yaml").write_text(TRIGGERS_TEMPLATE, encoding="utf-8")  # pragma: no mutate (ASCII)
    (case_dir / CASE_FILE).write_text(CASE_TEMPLATE, encoding="utf-8")  # pragma: no mutate (ASCII)
    return skill_dir
