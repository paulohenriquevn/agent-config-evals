"""The JSON report format is a public contract: `diff`, `regrade` and anyone's scripts read these keys.

A renamed or dropped key fails here, and the change then belongs in the changelog.
"""

from __future__ import annotations

from typing import Any

from agent_config_evals.evals import LabeledAnswer, run_calibration, run_compare, run_triggers
from agent_config_evals.spec import Check, OutcomeCase, Skill, TriggerCase
from agent_config_evals.stream import RunRecord

from .conftest import FakeRunner

RUN_KEYS = {
    "captured_files", "case", "checks", "checks[].detail", "checks[].passed", "checks[].type", "cost_usd",
    "duration_ms", "error", "file_command_results", "final_text", "input_tokens", "is_error", "model", "num_turns",
    "output_tokens", "passed", "permission_denials", "run_is_error", "skill_fired", "skills_invoked", "tool_calls",
    "tools_used",
}  # fmt: skip
ARM_KEYS = {
    "admitted", "cases", "cases.c", "cases.c.decided", "cases.c.pass_at_1", "cases.c.pass_hat_1", "cases.c.passed",
    "cost_usd", "decided", "errors", "mean_duration_ms", "mean_input_tokens", "mean_output_tokens", "mean_turns",
    "name", "operational_pass_rate", "operational_pass_rate_ci95", "operational_pass_rate_ci95.high",
    "operational_pass_rate_ci95.low", "pass_rate", "pass_rate_ci95", "pass_rate_ci95.high", "pass_rate_ci95.low",
    "runs", "runs_with_permission_denials",
} | {f"runs[].{key}" for key in RUN_KEYS}  # fmt: skip
COMPARE_KEYS = (
    {
        "cases", "cases.c", "cases.c.files_sha256", "cases.c.prompt_sha256", "cost_usd", "difference",
        "difference.cases_needed", "difference.ci95_high", "difference.ci95_low",
        "difference.counts_errors_as_failures", "difference.method", "difference.p_value",
        "difference.p_value_holm", "difference.paired_cases", "difference.test",
        "difference.value", "n", "pairwise", "pairwise[].case", "pairwise[].cost_usd", "pairwise[].criterion",
        "pairwise[].errors", "pairwise[].losses", "pairwise[].reasons", "pairwise[].ties", "pairwise[].win_rate",
        "pairwise[].wins", "seed", "skill", "stopped_at_cost_cap", "stopped_by_signal", "verdict", "with_skill",
        "without_skill",
    }
    | {f"with_skill.{key}" for key in ARM_KEYS}
    | {f"without_skill.{key}" for key in ARM_KEYS}
)  # fmt: skip
TRIGGER_KEYS = {
    "cost_usd", "errors", "precision", "prompts", "prompts[].cost_usd", "prompts[].errors", "prompts[].fire_rate",
    "prompts[].error_reasons", "prompts[].fire_rate_ci95", "prompts[].fire_rate_ci95.high",
    "prompts[].fire_rate_ci95.low", "prompts[].fired",
    "prompts[].owner", "prompts[].owner_fired", "prompts[].prompt", "prompts[].runs", "prompts[].should_trigger",
    "prompts[].skills_seen", "prompts[].skills_seen.demo", "recall", "routing", "skill", "stopped_at_cost_cap",
    "stopped_by_signal",
}  # fmt: skip
CALIBRATION_KEYS = {
    "agreement", "confusion", "confusion.both_fail", "confusion.both_pass", "confusion.judge_fail_human_pass",
    "confusion.judge_pass_human_fail", "cost_usd", "disagreements", "disagreements[].answer", "disagreements[].human",
    "disagreements[].judge", "disagreements[].reason", "disagreements[].rubric", "errors", "items", "kappa",
}  # fmt: skip


def key_paths(value: Any, prefix: str = "") -> set[str]:
    """Every key path in a JSON value; a list contributes the paths of its first item under `name[]`."""
    paths: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else key
            paths |= {path} | key_paths(item, path)
    elif isinstance(value, list) and value:
        paths |= key_paths(value[0], f"{prefix}[]")
    return paths


def _fired(prompt: str, skill: Skill | None) -> RunRecord:
    return RunRecord(final_text="GOOD", skills_invoked=["demo"], skill_fired=True)


def test_compare_report_keys(skill: Skill) -> None:
    case = OutcomeCase("c", "p", [Check("contains", "GOOD")], preference="Prefer GOOD.")
    report = run_compare(skill, [case], FakeRunner(_fired), None, 1, pair_judge=lambda c, a, b: ("A", "r", 0.0))
    assert key_paths(report.to_dict()) == COMPARE_KEYS


def test_trigger_report_keys(skill: Skill) -> None:
    report = run_triggers(skill, [TriggerCase("p", True)], FakeRunner(_fired), 1)
    assert key_paths(report.to_dict()) == TRIGGER_KEYS


def test_calibration_report_keys() -> None:
    report = run_calibration([LabeledAnswer("r", "a", False)], lambda rubric, answer: (True, "why", 0.0))
    assert key_paths(report.to_dict()) == CALIBRATION_KEYS
