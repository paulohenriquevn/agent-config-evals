"""Offline checks on a set of installed skills. No model calls.

Claude Code shows every skill's description to the model up front, so the set has two failure
modes that no single skill reveals: descriptions that together outgrow the space the CLI gives
them, and descriptions so alike that the model cannot tell which skill a prompt is for.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .spec import Skill, SpecError, read_frontmatter_lenient, read_skill_definition

# Limit from the Agent Skills specification for the description field.
DESCRIPTION_MAX_CHARS = 1024
# Reported by skill-trigger-bench as the approximate space Claude Code gives all descriptions
# together; not measured by this project. Override with --budget.
DEFAULT_BUDGET_CHARS = 15_000
DEFAULT_OVERLAP = 0.5

_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "use",
        "used",
        "user",
        "users",
        "when",
        "with",
        "will",
        "you",
        "your",
        "asks",
        "ask",
        "any",
        "about",
        "into",
        "than",
        "then",
        "them",
        "they",
        "what",
        "which",
        "who",
        "o",
        "a",
        "os",
        "as",
        "de",
        "do",
        "da",
        "dos",
        "das",
        "e",
        "em",
        "um",
        "uma",
        "para",
        "por",
        "com",
        "que",
        "quando",
        "se",
        "no",
        "na",
        "nos",
        "nas",
        "ao",
        "use",
        "usar",
    ]
)


@dataclass(frozen=True)
class LintIssue:
    severity: str  # "error" or "warning"
    code: str
    message: str

    def __str__(self) -> str:
        return f"{self.severity:<7} {self.code:<20} {self.message}"


def find_skills(roots: list[Path]) -> tuple[list[Skill], list[LintIssue]]:
    """Each root is a skill directory or a directory of skill directories."""
    skills, issues = [], []
    for root in roots:
        dirs = [root] if (root / "SKILL.md").is_file() else sorted(p.parent for p in root.glob("*/SKILL.md"))
        for d in dirs:
            try:
                skills.append(read_skill_definition(d))
                _, strict_error = read_frontmatter_lenient(d / "SKILL.md")
            except SpecError as exc:
                issues.append(LintIssue("error", "frontmatter", str(exc)))
                continue
            if strict_error:
                issues.append(
                    LintIssue(
                        "warning",
                        "frontmatter-yaml",
                        f"{d / 'SKILL.md'}: Claude Code reads it, strict YAML parsers do not ({strict_error}); "
                        "quote the value",
                    )
                )
    return skills, issues


def _terms(text: str) -> Counter[str]:
    words = re.findall(r"[a-zà-ÿ0-9]+", text.lower())
    return Counter(w for w in words if len(w) > 2 and w not in _STOPWORDS)


def similarity(a: str, b: str) -> float:
    """Cosine similarity of the descriptions' content words."""
    ta, tb = _terms(a), _terms(b)
    common = ta.keys() & tb.keys()  # pragma: no mutate (a Counter gives 0 for a missing term)
    dot = sum(ta[w] * tb[w] for w in common)
    norm = math.sqrt(sum(v * v for v in ta.values())) * math.sqrt(sum(v * v for v in tb.values()))
    return dot / norm if norm else 0.0


def lint(skills: list[Skill], budget: int = DEFAULT_BUDGET_CHARS, overlap: float = DEFAULT_OVERLAP) -> list[LintIssue]:
    issues = []
    seen: dict[str, Path] = {}
    for s in skills:
        if s.name in seen:
            issues.append(LintIssue("error", "duplicate-name", f"{s.name}: defined in {seen[s.name]} and {s.path}"))
        seen.setdefault(s.name, s.path)
        if len(s.description) > DESCRIPTION_MAX_CHARS:
            issues.append(
                LintIssue(
                    "error",
                    "description-length",
                    f"{s.name}: {len(s.description)} chars, limit {DESCRIPTION_MAX_CHARS}",
                )
            )
    total = sum(len(s.description) for s in skills)
    if total > budget:
        issues.append(
            LintIssue(
                "error",
                "description-budget",
                f"{len(skills)} descriptions total {total} chars, over the budget of {budget}; "
                "some may never reach the model",
            )
        )
    for i, a in enumerate(skills):
        for b in skills[i + 1 :]:
            score = similarity(a.description, b.description)
            if score >= overlap:
                shared = sorted(_terms(a.description).keys() & _terms(b.description).keys())[:8]
                issues.append(
                    LintIssue(
                        "warning",
                        "trigger-overlap",
                        f"{a.name} ~ {b.name}: similarity {score:.2f}; shared: {', '.join(shared)}",
                    )
                )
    return issues


def budget_summary(skills: list[Skill], budget: int) -> str:
    total = sum(len(s.description) for s in skills)
    return f"{len(skills)} skills, descriptions {total} / {budget} chars"
