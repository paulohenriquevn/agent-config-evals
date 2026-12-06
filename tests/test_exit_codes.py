from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from agent_config_evals.cli import EXIT_INCONCLUSIVE, EXIT_INFRASTRUCTURE, EXIT_OK, EXIT_WORSE, compare_exit_code, main
from agent_config_evals.evals import run_compare
from agent_config_evals.receipt import build_meta
from agent_config_evals.spec import Skill, load_cases, load_skill
from agent_config_evals.stream import RunRecord

from .conftest import FakeRunner


def _report(skill: Skill, with_text: str, without_text: str, n: int = 10, **kwargs: object):
    runner = FakeRunner(lambda p, s: RunRecord(final_text=with_text if s else without_text))
    return run_compare(skill, load_cases(skill.path), runner, None, n=n, **kwargs)


@pytest.fixture
def zebra(skill_dir: Path) -> Skill:
    case = {"prompt": "What is the zebra-77 code?", "checks": [{"contains": "ZEBRA-OK-4419"}]}
    (skill_dir / "evals" / "cases" / "example" / "outcome.yaml").write_text(yaml.safe_dump(case))
    return load_skill(skill_dir)


def test_exit_code_follows_the_verdict(zebra: Skill) -> None:
    assert compare_exit_code(_report(zebra, "ZEBRA-OK-4419", "no")) == EXIT_OK
    assert compare_exit_code(_report(zebra, "no", "ZEBRA-OK-4419")) == EXIT_WORSE
    assert compare_exit_code(_report(zebra, "ZEBRA-OK-4419", "ZEBRA-OK-4419")) == EXIT_INCONCLUSIVE


def test_exit_code_without_a_baseline_is_ok(zebra: Skill) -> None:
    # No comparison was asked for, so there is no verdict to gate on.
    assert compare_exit_code(_report(zebra, "no", "no", baseline=False)) == EXIT_OK


def test_exit_code_reports_an_arm_where_every_run_errored(zebra: Skill) -> None:
    runner = FakeRunner(
        lambda p, s: RunRecord(is_error=True, error="spawn failed") if s else RunRecord(final_text="no")
    )
    report = run_compare(zebra, load_cases(zebra.path), runner, None, n=3)
    assert compare_exit_code(report) == EXIT_INFRASTRUCTURE


def test_compare_exits_5_when_claude_cannot_start(zebra: Skill, tmp_path: Path) -> None:
    args = [
        "compare",
        str(zebra.path),
        "-n",
        "1",
        "--claude-bin",
        str(tmp_path / "no-claude"),
        "--out",
        str(tmp_path / "runs"),
    ]
    assert main(args) == EXIT_INFRASTRUCTURE


@pytest.mark.parametrize(
    ("with_text", "without_text", "expected"),
    [("ZEBRA-OK-4419", "no", EXIT_OK), ("no", "ZEBRA-OK-4419", EXIT_WORSE), ("no", "no", EXIT_INCONCLUSIVE)],
)
def test_regrade_exits_with_the_same_codes(
    zebra: Skill, tmp_path: Path, with_text: str, without_text: str, expected: int
) -> None:
    report = _report(zebra, with_text, without_text)
    data = report.to_dict()
    data["meta"] = build_meta("compare", zebra.path, report.records, "test", 10)
    source = tmp_path / "compare.json"
    source.write_text(json.dumps(data))
    args = [
        "regrade",
        str(source),
        str(zebra.path),
        "--claude-bin",
        str(tmp_path / "no-claude"),
        "--out",
        str(tmp_path / "runs"),
    ]
    assert main(args) == expected


def test_diff_of_a_report_that_is_not_a_json_object_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "list.json"
    report.write_text("[]")
    assert main(["diff", str(report), str(report)]) == 2
    assert "not a JSON object" in capsys.readouterr().err


def test_compare_refuses_no_baseline_together_with_a_baseline_version(skill_dir: Path, tmp_path: Path) -> None:
    # Without this check the run went ahead and crashed with an AttributeError on the missing arm.
    old = tmp_path / "old" / "demo"
    shutil.copytree(skill_dir, old)
    with pytest.raises(SystemExit) as exc:
        main(["compare", str(skill_dir), "--no-baseline", "--baseline", str(old), "--claude-bin", "x"])
    assert exc.value.code == 2
