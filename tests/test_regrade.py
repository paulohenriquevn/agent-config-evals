from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from agent_config_evals.cli import main
from agent_config_evals.evals import RegradeError, run_compare, run_regrade
from agent_config_evals.receipt import build_meta
from agent_config_evals.scaffold import new_skill
from agent_config_evals.spec import Skill, load_cases, load_skill
from agent_config_evals.stream import RunRecord

from .conftest import FakeRunner


def _set_case(skill_dir: Path, **fields: object) -> None:
    case = {"prompt": "What is the zebra-77 code?", "checks": [{"contains": "ZEBRA-OK-4419"}]}
    case.update(fields)
    (skill_dir / "evals" / "cases" / "example" / "outcome.yaml").write_text(yaml.safe_dump(case))


def _source_report(skill_dir: Path, tmp_path: Path, answers: dict[str | None, RunRecord]) -> Path:
    """A compare report written the way `compare` writes it, from a fake agent."""
    skill = load_skill(skill_dir)
    runner = FakeRunner(lambda prompt, s: answers[s.name if s else None])
    report = run_compare(skill, load_cases(skill_dir), runner, None, n=3)
    data = report.to_dict()
    data["meta"] = build_meta("compare", skill_dir, report.records, "test-cli", 3, seed=0)
    path = tmp_path / "source" / "compare.json"
    path.parent.mkdir()
    path.write_text(json.dumps(data))
    return path


def _regraded(out: Path) -> dict:
    (report,) = out.glob("*-regrade/compare.json")
    return json.loads(report.read_text())


def _no_claude(tmp_path: Path) -> list[str]:
    # A missing binary proves that no agent and no judge was started.
    return ["--claude-bin", str(tmp_path / "no-claude"), "--out", str(tmp_path / "runs")]


def test_regrade_applies_new_checks_to_stored_answers_without_running_the_agent(
    skill_dir: Path, tmp_path: Path
) -> None:
    _set_case(skill_dir)
    source = _source_report(
        skill_dir,
        tmp_path,
        {
            "demo": RunRecord(final_text="ZEBRA-OK-4419, healthy", cost_usd=0.5),
            None: RunRecord(final_text="no idea", cost_usd=0.5),
        },
    )
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    # The new check also asks for the meaning, which the stored answer with the skill gives.
    _set_case(skill_dir, checks=[{"contains": "ZEBRA-OK-4419"}, {"contains": "healthy"}])

    assert main(["regrade", str(source), str(skill_dir), *_no_claude(tmp_path)]) == 0

    data = _regraded(tmp_path / "runs")
    assert data["with_skill"]["operational_pass_rate"] == 1.0
    assert data["without_skill"]["operational_pass_rate"] == 0.0
    assert [len(r["checks"]) for r in data["with_skill"]["runs"]] == [2, 2, 2]
    assert data["cost_usd"] == 0.0  # judges only, and there was no rubric
    assert data["meta"]["regrade_of"]["report_sha256"] == before
    assert data["meta"]["regrade_of"]["agent_cost_usd"] == pytest.approx(3.0)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before


def test_regrade_refuses_a_case_whose_prompt_changed(
    skill_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _set_case(skill_dir)
    source = _source_report(skill_dir, tmp_path, {"demo": RunRecord(final_text="x"), None: RunRecord(final_text="x")})
    _set_case(skill_dir, prompt="What is the zebra-78 code?")

    assert main(["regrade", str(source), str(skill_dir), *_no_claude(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "example" in err and "prompt" in err
    assert not (tmp_path / "runs").exists()


def test_regrade_refuses_a_case_whose_files_changed(
    skill_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _set_case(skill_dir)
    files = skill_dir / "evals" / "cases" / "example" / "files"
    files.mkdir()
    (files / "data.txt").write_text("v1")
    source = _source_report(skill_dir, tmp_path, {"demo": RunRecord(final_text="x"), None: RunRecord(final_text="x")})
    (files / "data.txt").write_text("v2")

    assert main(["regrade", str(source), str(skill_dir), *_no_claude(tmp_path)]) == 2
    assert "files" in capsys.readouterr().err


def test_regrade_refuses_a_report_of_another_skill(
    skill_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _set_case(skill_dir)
    source = _source_report(skill_dir, tmp_path, {"demo": RunRecord(final_text="x"), None: RunRecord(final_text="x")})
    data = json.loads(source.read_text())
    data["skill"] = "other"
    source.write_text(json.dumps(data))

    assert main(["regrade", str(source), str(skill_dir), *_no_claude(tmp_path)]) == 2
    assert "other" in capsys.readouterr().err


def test_regrade_keeps_an_errored_run_as_an_error(skill: Skill, skill_dir: Path, tmp_path: Path) -> None:
    _set_case(skill_dir)
    source = _source_report(
        skill_dir,
        tmp_path,
        {"demo": RunRecord(is_error=True, error="timeout"), None: RunRecord(final_text="ZEBRA-OK-4419")},
    )
    report = run_regrade(json.loads(source.read_text()), load_cases(skill_dir), judge=None)

    assert report.with_skill.errors == 3
    assert [r.run.error for r in report.with_skill.results] == ["timeout", "timeout", "timeout"]
    assert report.without_skill is not None and report.without_skill.operational_pass_rate == 1.0


def test_regrade_runs_the_new_judge_on_rubrics_and_pairs(skill_dir: Path, tmp_path: Path) -> None:
    _set_case(skill_dir, checks=[{"rubric": "Gives the code."}], preference="Prefer the documented code.")
    source = _source_report(
        skill_dir, tmp_path, {"demo": RunRecord(final_text="ZEBRA-OK-4419"), None: RunRecord(final_text="no idea")}
    )
    graded: list[str] = []

    def judge(rubric: str, answer: str, reference: str | None = None) -> tuple[bool, str, float]:
        graded.append(answer)
        return "ZEBRA" in answer, "ok", 0.01

    def pair_judge(criterion: str, a: str, b: str, reference: str | None = None) -> tuple[str, str, float]:
        return ("A" if "ZEBRA" in a else "B"), "ok", 0.01

    report = run_regrade(json.loads(source.read_text()), load_cases(skill_dir), judge=judge, pair_judge=pair_judge)

    assert sorted(graded) == ["ZEBRA-OK-4419"] * 3 + ["no idea"] * 3
    assert (report.with_skill.operational_pass_rate, report.without_skill.operational_pass_rate) == (1.0, 0.0)
    assert (report.pairwise[0].wins, report.pairwise[0].losses) == (3, 0)
    assert report.cost_usd == pytest.approx(0.06 + 0.06)


def test_regrade_of_a_report_without_case_fingerprints_needs_the_same_evals(
    skill_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Reports written before fingerprints existed can only be regraded when the evals did not change at all.
    _set_case(skill_dir)
    source = _source_report(
        skill_dir, tmp_path, {"demo": RunRecord(final_text="ZEBRA-OK-4419"), None: RunRecord(final_text="x")}
    )
    data = json.loads(source.read_text())
    del data["cases"]
    source.write_text(json.dumps(data))

    assert main(["regrade", str(source), str(skill_dir), *_no_claude(tmp_path)]) == 0
    _set_case(skill_dir, checks=[{"contains": "ZEBRA"}])
    assert main(["regrade", str(source), str(skill_dir), *_no_claude(tmp_path)]) == 2
    assert "fingerprint" in capsys.readouterr().err


def test_regrade_report_can_be_diffed_against_its_source(
    skill_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _set_case(skill_dir)
    source = _source_report(
        skill_dir, tmp_path, {"demo": RunRecord(final_text="ZEBRA-OK-4419"), None: RunRecord(final_text="x")}
    )
    _set_case(skill_dir, checks=[{"contains": "ZEBRA-OK-4419"}, {"contains": "healthy"}])
    assert (
        main(["regrade", str(source), str(skill_dir), *_no_claude(tmp_path)]) == 3
    )  # both arms fail the new check: inconclusive
    (new,) = (tmp_path / "runs").glob("*-regrade/compare.json")
    capsys.readouterr()

    assert main(["diff", str(source), str(new)]) == 0
    out = capsys.readouterr().out
    assert "evals_sha256" in out and "100% -> 0%" in out


def test_regrade_rejects_a_case_missing_from_the_suite(skill_dir: Path, tmp_path: Path) -> None:
    _set_case(skill_dir)
    source = _source_report(skill_dir, tmp_path, {"demo": RunRecord(final_text="x"), None: RunRecord(final_text="x")})
    with pytest.raises(RegradeError, match="example"):
        run_regrade(json.loads(source.read_text()), [], judge=None)


def test_regrade_of_a_regrade_keeps_the_original_agent_cost(skill_dir: Path, tmp_path: Path) -> None:
    _set_case(skill_dir)
    source = _source_report(
        skill_dir,
        tmp_path,
        {"demo": RunRecord(final_text="x", cost_usd=0.25), None: RunRecord(final_text="x", cost_usd=0.25)},
    )
    assert main(["regrade", str(source), str(skill_dir), *_no_claude(tmp_path)]) == 3  # both arms fail: inconclusive
    (first,) = (tmp_path / "runs").glob("*-regrade/compare.json")
    out = tmp_path / "second"
    assert (
        main(["regrade", str(first), str(skill_dir), "--claude-bin", str(tmp_path / "no-claude"), "--out", str(out)])
        == 3
    )
    assert _regraded(out)["meta"]["regrade_of"]["agent_cost_usd"] == pytest.approx(1.5)


def test_regrade_refuses_arms_with_different_runs_per_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from .test_cli_end_to_end import CASE, FAKE, report

    monkeypatch.delenv("FAKE_CLAUDE_LOG", raising=False)
    skill = new_skill(tmp_path, "demo", "Use when the user asks for a demo.")
    (skill / "evals" / "cases" / "example" / "outcome.yaml").write_text(CASE)
    out = tmp_path / "runs"
    assert main(["compare", str(skill), "-n", "3", "--claude-bin", FAKE, "--out", str(out)]) == 0
    source, data = report(out, "compare")
    data["without_skill"]["runs"] = data["without_skill"]["runs"][:1]
    source.write_text(json.dumps(data))
    capsys.readouterr()

    code = main(["regrade", str(source), str(skill), "--claude-bin", FAKE, "--out", str(out)])

    assert code == 2
    assert capsys.readouterr().err == (
        f"error: cannot regrade {source}: the arms have a different number of runs for: example (3 against 1); "
        "the report is incomplete\n"
    )
