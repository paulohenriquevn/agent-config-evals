"""Search for a description that fires on the right prompts, without fitting it to the test set.

The proposer and the selection see only the `dev` trigger prompts. The `test` prompts run once, at the
end, on the original description and the winner, so the reported difference comes from prompts the
search never looked at.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .checks import JudgeError, parse_json_object
from .evals import TriggerReport, TriggerResult, run_triggers
from .lint import DESCRIPTION_MAX_CHARS
from .runner import Runner
from .spec import Skill, TriggerCase, _frontmatter_block, normalized_prompt, read_frontmatter_lenient
from .stats import needs_exact_test, paired_bootstrap, paired_bootstrap_diff_ci, paired_judgement

Proposer = Callable[[str], tuple[str, float]]  # prompt -> (reply text, cost in USD)

SKILL_BODY_MAX_CHARS = 8_000

PROPOSER_PROMPT = """You improve the description of a Claude Code skill. Claude reads only the name and the \
description of every installed skill to decide whether to load one, so the description decides when the skill fires.

Skill name: {name}

Current description:
{description}

What the skill does (its SKILL.md body, possibly truncated):
<skill_body>
{body}
</skill_body>

How the current description did on the development prompts ({runs} runs each):
{failures}

Descriptions tried so far, with the number of correct fire decisions out of {total}:
{history}

Write one new description that fires on the requests this skill is for and stays quiet on the others.
- Say when to use the skill, in the words a user would use; do not describe its steps.
- Generalize from the misses above. Do not copy any prompt from them into the description.
- At most {max_chars} characters. Shorter is better when it loses nothing.
- Keep what already works; change what the misses point at.

Reply with JSON only: {{"description": "...", "hypothesis": "one sentence on what you changed and why"}}"""


class ProposerError(Exception):
    """The proposer gave no usable reply."""


class ClaudeProposer:
    """Asks Claude, with no skill and no tools, for the next description."""

    def __init__(self, runner: Runner) -> None:
        self.runner = runner

    def __call__(self, prompt: str) -> tuple[str, float]:
        record = self.runner(prompt, None)
        if record.is_error:
            raise ProposerError(f"proposer run failed: {record.error}")
        return record.final_text, record.cost_usd


@dataclass
class Candidate:
    index: int
    parent: int | None
    description: str
    hypothesis: str = ""
    proposer_cost_usd: float = 0.0
    rejected: str | None = None  # why it was never measured
    dev: TriggerReport | None = None

    @property
    def dev_correct(self) -> int:
        return 0 if self.dev is None else sum(correct_runs(r).count(True) for r in self.dev.results)

    @property
    def dev_total(self) -> int:
        return 0 if self.dev is None else sum(len(correct_runs(r)) for r in self.dev.results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "parent": self.parent,
            "description": self.description,
            "chars": len(self.description),
            "hypothesis": self.hypothesis,
            "rejected": self.rejected,
            "dev_correct": self.dev_correct if self.dev else None,
            "dev_total": self.dev_total if self.dev else None,
            "proposer_cost_usd": self.proposer_cost_usd,
            "dev": None if self.dev is None else self.dev.to_dict(),
        }


def correct_runs(result: TriggerResult) -> list[bool]:
    """One entry per run, True when the fire decision was right. An errored run counts as wrong."""
    right = result.fired if result.should_trigger else result.runs - result.fired
    return [True] * right + [False] * (result.runs - right + result.errors)


@dataclass
class OptimizeResult:
    candidates: list[Candidate]
    winner: Candidate
    stop_reason: str
    spent_usd: float
    test_original: TriggerReport | None = None
    test_winner: TriggerReport | None = None
    seed: int = 0
    n: int = 0

    def _pairs(self) -> list[tuple[list[bool], list[bool]]] | None:
        if self.test_original is None or self.test_winner is None:
            return None
        return [
            (correct_runs(w), correct_runs(o))
            for w, o in zip(
                self.test_winner.results,
                self.test_original.results,
                strict=True,  # pragma: no mutate (both reports are of the same test prompts)
            )
        ]

    def interval(self) -> tuple[float, float, float] | None:
        pairs = self._pairs()
        return None if pairs is None else paired_bootstrap_diff_ci(pairs, seed=self.seed)

    def judged(self) -> tuple[str, float] | None:
        """(verdict, p-value): from the interval, or from the exact test when a prompt has fewer than three runs."""
        pairs = self._pairs()
        if pairs is None:
            return None
        observed, replicates = paired_bootstrap(pairs, seed=self.seed)
        return paired_judgement(pairs, observed, replicates)

    @property
    def verdict(self) -> str | None:
        judged = self.judged()
        return None if judged is None else judged[0]

    @property
    def exact_test(self) -> bool:
        return needs_exact_test(self._pairs() or [])

    @property
    def pairs(self) -> int:
        return len(self._pairs() or [])

    @property
    def dev_all_errored(self) -> bool:
        baseline = self.candidates[0].dev
        return baseline is not None and all(r.runs == 0 for r in baseline.results)

    def to_dict(self) -> dict[str, Any]:
        interval = self.interval()

        def test_dict(report: TriggerReport | None) -> dict[str, Any] | None:
            if report is None:
                return None
            runs = [c for r in report.results for c in correct_runs(r)]
            return {"correct": sum(runs), "total": len(runs), "report": report.to_dict()}

        return {
            "skill": self.winner.dev.skill if self.winner.dev else None,  # pragma: no mutate (winners are measured)
            "n": self.n,
            "seed": self.seed,
            "stop_reason": self.stop_reason,
            "spent_usd": self.spent_usd,
            "winner": {"index": self.winner.index, "description": self.winner.description},
            "candidates": [c.to_dict() for c in self.candidates],
            "test": None
            if interval is None
            else {
                "original": test_dict(self.test_original),
                "winner": test_dict(self.test_winner),
                "difference": {
                    "value": interval[0],
                    "ci95_low": interval[1],
                    "ci95_high": interval[2],
                    "method": "percentile bootstrap over test prompts, paired, runs resampled inside each prompt",
                    "test": "exact paired sign-flip over prompts" if self.exact_test else "bootstrap interval",
                    "p_value": (self.judged() or ("", None))[1],
                },
                "verdict": self.verdict,
            },
        }


def _after_frontmatter(text: str, block: str) -> str:
    """The text after the closing '---': the opening line, the block's lines and the closing line come first."""
    return text.split("\n", block.count("\n") + 3)[-1]


def with_description(skill_dir: Path, description: str, dest: Path) -> Path:
    """Copy a skill without its evals and set a new description, keeping every other key and the body."""
    shutil.copytree(skill_dir, dest, ignore=shutil.ignore_patterns("evals"))
    skill_md = dest / "SKILL.md"
    text = skill_md.read_text(encoding="utf-8")  # pragma: no mutate (same on a UTF-8 host)
    block = _frontmatter_block(skill_md)
    meta, _ = read_frontmatter_lenient(skill_md)
    meta["description"] = description
    body = _after_frontmatter(text, block)
    # One line per key whatever the length; the test pins key order and unicode.
    dumped = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=1_000_000)  # pragma: no mutate
    content = f"---\n{dumped}---\n{body}"
    skill_md.write_text(content, encoding="utf-8")  # pragma: no mutate (UTF-8 host)
    return dest


def _failures(report: TriggerReport) -> str:
    """Every dev prompt the incumbent got wrong at least once. Errored runs count as wrong, so they are named."""
    lines = []
    for r in report.results:
        total = r.runs + r.errors
        if r.should_trigger and r.fired < total:
            lines.append(f"- missed: fired {r.fired} of {total} runs: {r.prompt!r}")
        elif not r.should_trigger and r.fired:
            owner = f" (this prompt belongs to the skill {r.owner!r})" if r.owner else ""
            lines.append(f"- fired when it should not: {r.fired} of {total} runs: {r.prompt!r}{owner}")
        if r.errors:
            lines.append(f"- errored in {r.errors} of {total} runs, counted as wrong: {r.prompt!r}")
    return "\n".join(lines) or "- none"


def _history(candidates: Sequence[Candidate]) -> str:
    lines = []
    for c in candidates:
        score = f"rejected ({c.rejected})" if c.rejected else f"{c.dev_correct}/{c.dev_total}"
        lines.append(f"- [{score}] {c.description!r}")
    return "\n".join(lines)


def _skill_body(skill: Skill) -> str:
    skill_md = skill.path / "SKILL.md"
    text = skill_md.read_text(encoding="utf-8")  # pragma: no mutate (same on a UTF-8 host)
    body = _after_frontmatter(text, _frontmatter_block(skill_md)).strip()
    return body[:SKILL_BODY_MAX_CHARS]


def _rejection(description: str, tried: Sequence[Candidate], dev: Sequence[TriggerCase]) -> str | None:
    if not description.strip():
        return "empty description"
    if len(description) > DESCRIPTION_MAX_CHARS:
        return f"{len(description)} characters, over the {DESCRIPTION_MAX_CHARS} limit"
    if any(c.description.strip() == description.strip() for c in tried):
        return "already tried"
    text = normalized_prompt(description)
    quoted = [t.prompt for t in dev if normalized_prompt(t.prompt) in text]
    if quoted:
        return f"quotes a dev prompt verbatim ({quoted[0]!r})"
    return None


def _parse(reply_text: str) -> tuple[str, str]:
    try:
        data = parse_json_object(reply_text)
    except JudgeError as exc:
        raise ProposerError(f"reply is not a JSON object: {exc}") from exc
    description = data.get("description")
    if not isinstance(description, str):
        raise ProposerError("reply has no description string")
    hypothesis = data.get("hypothesis")
    return description.strip(), hypothesis.strip() if isinstance(hypothesis, str) else ""


def _measure(
    skill: Skill, description: str, cases: Sequence[TriggerCase], runner: Runner, n: int, workers: int
) -> TriggerReport:
    with tempfile.TemporaryDirectory(prefix="agent-config-evals-optimize-") as tmp:  # pragma: no mutate
        path = with_description(skill.path, description, Path(tmp) / skill.name)
        measured = Skill(skill.name, description, path)
        return run_triggers(
            measured,
            list(cases),
            runner,
            n,
            workers=workers,  # pragma: no mutate (parallelism)
        )


def run_optimize(
    skill: Skill,
    dev: Sequence[TriggerCase],
    test: Sequence[TriggerCase],
    runner: Runner,
    proposer: Proposer,
    n: int,
    iterations: int,
    patience: int,
    max_cost_usd: float,
    workers: int = 1,  # pragma: no mutate (parallelism does not change the result)
    seed: int = 0,  # pragma: no mutate (at 10,000 iterations the interval barely moves with the seed)
) -> OptimizeResult:
    """Propose descriptions from dev misses, keep one only when it is right more often on dev, test once."""
    if not dev or not test:
        raise ValueError("optimize needs dev and test trigger prompts")
    if any(t.split != "dev" for t in dev) or any(t.split != "test" for t in test):
        raise ValueError("dev and test prompts must come from their own splits")

    original = Candidate(0, None, skill.description)
    original.dev = _measure(skill, skill.description, dev, runner, n, workers)
    candidates, incumbent = [original], original
    spent = original.dev.cost_usd
    runs = max(1, len(dev) * n)  # pragma: no mutate (dev is never empty and n >= 1)
    per_run = spent / runs
    test_reserve = 2 * len(test) * n * per_run  # the final run on the original and the winner
    proposal_costs: list[float] = []
    without_gain = 0
    stop = f"{iterations} iteration(s)"

    if all(r.runs == 0 for r in original.dev.results):
        stop = "every dev run errored"
    else:
        for _ in range(iterations):
            if incumbent.dev_correct == incumbent.dev_total:
                stop = "dev all correct"
                break
            expected_proposal = sum(proposal_costs) / len(proposal_costs) if proposal_costs else 0.0
            if spent + expected_proposal + per_run * len(dev) * n + test_reserve > max_cost_usd:
                stop = (
                    f"cost cap: ${spent:.4f} spent, the next candidate and the final test run "
                    f"would cross ${max_cost_usd}"
                )
                break
            assert incumbent.dev is not None, "only measured candidates become the incumbent"
            prompt = PROPOSER_PROMPT.format(
                name=skill.name,
                description=incumbent.description,
                body=_skill_body(skill),
                runs=n,
                failures=_failures(incumbent.dev),
                total=incumbent.dev_total,
                history=_history(candidates),
                max_chars=DESCRIPTION_MAX_CHARS,
            )
            candidate = Candidate(len(candidates), incumbent.index, "")
            candidates.append(candidate)
            try:
                reply_text, cost = proposer(prompt)
            except ProposerError as exc:
                candidate.rejected = str(exc)
                continue
            candidate.proposer_cost_usd = cost
            proposal_costs.append(cost)
            spent += cost
            try:
                candidate.description, candidate.hypothesis = _parse(reply_text)
            except ProposerError as exc:
                candidate.rejected = str(exc)
                continue
            candidate.rejected = _rejection(candidate.description, candidates[:-1], dev)
            if candidate.rejected:
                continue
            candidate.dev = _measure(skill, candidate.description, dev, runner, n, workers)
            spent += candidate.dev.cost_usd
            if candidate.dev_correct > incumbent.dev_correct:
                incumbent, without_gain = candidate, 0
            else:
                without_gain += 1
                if without_gain >= patience:
                    stop = f"no gain in {without_gain} candidate(s)"
                    break
        else:
            if incumbent.dev_correct == incumbent.dev_total:
                stop = "dev all correct"

    result = OptimizeResult(candidates, incumbent, stop, spent, seed=seed, n=n)
    if incumbent is not original:
        result.test_original = _measure(skill, original.description, test, runner, n, workers)
        result.test_winner = _measure(skill, incumbent.description, test, runner, n, workers)
        result.spent_usd += result.test_original.cost_usd + result.test_winner.cost_usd
    return result
