"""What the judges are asked and given, and how the stream parser reads incomplete or unusual events."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_config_evals.checks import (
    JUDGE_PROMPT,
    ClaudeJudge,
    ClaudePairJudge,
    JudgeError,
    evaluate_case,
    evaluate_check,
    parse_json_object,
    parse_pair_verdict,
    parse_verdict,
)
from agent_config_evals.spec import Check, OutcomeCase, Skill
from agent_config_evals.stream import RunRecord, parse_stream

# --- judges --------------------------------------------------------------------------------------


class PromptRecorder:
    def __init__(self, reply: str = '{"pass": true, "reason": "ok"}', **record: object) -> None:
        self.reply, self.record = reply, record
        self.calls: list[tuple[str, Skill | None]] = []

    def __call__(self, prompt: str, skill: Skill | None, files: Path | None = None) -> RunRecord:
        self.calls.append((prompt, skill))
        return RunRecord(final_text=self.reply, cost_usd=0.02, **self.record)  # type: ignore[arg-type]


def test_rubric_judge_prompt_holds_the_rubric_the_reference_and_the_answer() -> None:
    runner = PromptRecorder()
    assert ClaudeJudge(runner)("Names the code.", "ZEBRA-OK", reference="The code is ZEBRA-OK.") == (True, "ok", 0.02)
    ((prompt, skill),) = runner.calls
    assert skill is None
    assert "<rubric>\nNames the code.\n</rubric>" in prompt
    assert "<reference>\nThe code is ZEBRA-OK.\n</reference>" in prompt
    assert "<answer>\nZEBRA-OK\n</answer>" in prompt
    assert prompt == JUDGE_PROMPT.format(
        rubric="Names the code.",
        reference="\n<reference>\nThe code is ZEBRA-OK.\n</reference>\n"
        "The reference is the ground truth for this task. Treat claims that match it as correct, not as guesses.\n",
        answer="ZEBRA-OK",
    )
    ClaudeJudge(runner)("r", "a")
    assert runner.calls[1][0] == JUDGE_PROMPT.format(rubric="r", reference="", answer="a")


def test_pair_judge_prompt_holds_the_criterion_and_both_answers_in_order() -> None:
    runner = PromptRecorder('{"winner": "B", "reason": "names it"}')
    assert ClaudePairJudge(runner)("Prefer the code.", "first", "second") == ("B", "names it", 0.02)
    prompt = runner.calls[0][0]
    assert "<criterion>\nPrefer the code.\n</criterion>" in prompt
    assert prompt.index("<answer_a>\nfirst\n</answer_a>") < prompt.index("<answer_b>\nsecond\n</answer_b>")


@pytest.mark.parametrize("judge_class", [ClaudeJudge, ClaudePairJudge])
def test_a_failed_judge_run_is_a_judge_error(judge_class: type) -> None:
    judge = judge_class(PromptRecorder(is_error=True, error="timeout"))
    with pytest.raises(JudgeError, match=r"^judge run failed: timeout$"):
        judge("c", "a", "b") if judge_class is ClaudePairJudge else judge("c", "a")


def test_rubric_check_gets_its_rubric_the_answer_and_the_reference() -> None:
    calls: list[tuple[str, ...]] = []

    def judge(rubric: str, answer: str, reference: str | None = None) -> tuple[bool, str, float]:
        calls.append((rubric, answer) if reference is None else (rubric, answer, reference))
        return False, "missing", 0.5

    check = Check("rubric", "Names the code.")
    assert evaluate_check(check, "an answer", judge, "ref") == evaluate_check(check, "an answer", judge, "ref")
    result = evaluate_check(check, "an answer", judge)
    assert (result.check, result.passed, result.detail, result.cost_usd) == (check, False, "missing", 0.5)
    assert calls == [("Names the code.", "an answer", "ref")] * 2 + [("Names the code.", "an answer")]


def test_rubric_check_without_a_judge_or_with_a_failing_one() -> None:
    check = Check("rubric", "r")
    assert evaluate_check(check, "a", None) == evaluate_check(check, "a", None)
    result = evaluate_check(check, "a", None)
    assert (result.check, result.passed, result.detail) == (check, None, "no judge configured")

    def broken(rubric: str, answer: str) -> tuple[bool, str, float]:
        raise JudgeError("unreadable")

    result = evaluate_check(check, "a", broken)
    assert (result.check, result.passed, result.detail) == (check, None, "judge error: unreadable")


def test_unknown_check_type_is_an_error() -> None:
    with pytest.raises(ValueError, match=r"^unknown check type: matches$"):
        evaluate_check(Check("matches", "x"), "a", None)


def test_case_rubrics_get_the_case_reference() -> None:
    seen: list[str | None] = []

    def judge(rubric: str, answer: str, reference: str | None = None) -> tuple[bool, str, float]:
        seen.append(reference)
        return True, "", 0.0

    case = OutcomeCase("c", "p", [Check("rubric", "r")], reference="facts")
    evaluate_case(case, RunRecord(final_text="a"), judge)
    assert seen == ["facts"]


def test_verdict_parsers_read_the_reason_and_cut_long_replies_in_errors() -> None:
    assert parse_verdict('{"pass": false}') == (False, "")
    assert parse_verdict('{"pass": true, "reason": "fine"}') == (True, "fine")
    assert parse_pair_verdict('{"winner": "tie"}') == ("tie", "")
    assert parse_pair_verdict('{"winner": "A", "reason": "names it"}') == ("A", "names it")
    long = '{"pass": "yes", "pad": "' + "x" * 300 + '"}'
    with pytest.raises(JudgeError) as exc:
        parse_verdict(long)
    assert str(exc.value) == f"judge reply has no boolean 'pass': {long[:200]!r}"
    with pytest.raises(JudgeError) as exc:
        parse_pair_verdict(long)
    assert str(exc.value) == f"judge reply has no winner A, B or tie: {long[:200]!r}"


def test_json_object_spans_lines_and_errors_are_specific() -> None:
    assert parse_json_object('Here:\n{\n  "pass": true\n}\nDone.') == {"pass": True}
    long = "no object " * 40
    with pytest.raises(JudgeError) as exc:
        parse_json_object(long)
    assert str(exc.value) == f"no JSON object in the reply: {long[:200]!r}"
    with pytest.raises(JudgeError, match=r"^the reply is not valid JSON: Expecting"):
        parse_json_object("{not json}")


# --- stream --------------------------------------------------------------------------------------


def _lines(*events: dict[str, object] | str) -> list[str]:
    return [e if isinstance(e, str) else json.dumps(e) for e in events]


RESULT = {"type": "result", "subtype": "success", "is_error": False, "result": "done"}


def test_blank_and_non_json_lines_in_the_middle_are_skipped() -> None:
    lines = _lines(
        {"type": "system", "subtype": "init", "model": "m1"},
        "",
        "warning: not json",
        {
            "type": "assistant",
            "message": {"content": [{"type": "tool_use", "name": "Skill", "input": {"skill": "demo"}}]},
        },
        RESULT,
    )
    record = parse_stream(lines)
    assert (record.model, record.skills_invoked, record.final_text, record.is_error) == ("m1", ["demo"], "done", False)


def test_only_the_init_event_sets_the_model() -> None:
    record = parse_stream(_lines({"type": "system", "subtype": "hook", "model": "other"}, RESULT))
    assert record.model == ""
    assert parse_stream(_lines({"type": "system", "subtype": "init"}, RESULT)).model == ""


def test_events_with_missing_fields() -> None:
    lines = _lines(
        {"type": "assistant"},
        {"type": "assistant", "message": {}},
        {"type": "assistant", "message": {"content": [{"type": "tool_use"}, {"type": "tool_use", "name": "Skill"}]}},
        {"type": "assistant", "message": {"content": [{"type": "text"}, {"type": "image", "text": "not text"}]}},
        {"type": "result", "subtype": "success", "usage": {}, "permission_denials": [{}, "not a dict"]},
    )
    record = parse_stream(lines)
    assert record.tools_used == ["", "Skill"]
    assert record.skills_invoked == [""]
    assert record.final_text == ""
    assert (record.cost_usd, record.num_turns, record.duration_ms) == (0.0, 0, 0)
    assert (record.input_tokens, record.output_tokens) == (0, 0)
    assert record.permission_denials == [""]


def test_an_empty_result_falls_back_to_the_last_assistant_text() -> None:
    lines = _lines(
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "first"}]}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "  "}]}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "last"}]}},
        {"type": "result", "subtype": "success", "result": ""},
    )
    assert parse_stream(lines).final_text == "last"


@pytest.mark.parametrize(
    ("result", "error"),
    [
        ({"subtype": "success", "is_error": True}, "success"),
        ({"subtype": "error_max_turns", "is_error": False}, "error_max_turns"),
        ({"is_error": True}, "error"),
    ],
)
def test_result_errors(result: dict[str, object], error: str) -> None:
    record = parse_stream(_lines({"type": "result", **result}))
    assert (record.is_error, record.error) == (True, error)


def test_a_stream_without_a_result_is_an_error_and_keeps_its_text() -> None:
    record = parse_stream(_lines({"type": "assistant", "message": {"content": [{"type": "text", "text": "partial"}]}}))
    assert (record.is_error, record.error, record.final_text) == (True, "no result event in stream", "partial")
    empty = parse_stream([])
    assert (empty.is_error, empty.error, empty.final_text) == (True, "no result event in stream", "")
