"""Run cells of SWE-Skills-Bench with our own runner.

The benchmark's orchestrator talks to the Docker daemon from the host, so it is
not run here. This script follows the protocol read from it (prompt prefix,
/skill-id in `one` mode, skill under ~/.claude/skills, tests copied in after the
agent, pass rate = passed / total of the pytest summary) and keeps every piece of
third-party content inside a container with no host mount.

The credential reaches only the agent's `docker exec`, from an env file this script
never reads. A ledger caps what all cells together may spend.
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import re
import subprocess
import sys
import tarfile
import time

PREFIX = (
    "INTERNAL_INSTRUCTION: DO_NOT_ASK_OR_PLAN\n"
    "You MUST directly modify files in the repository under the workspace to implement the task.\n"
    "Do NOT output a design plan or ask clarifying questions.\n"
    "Write/update the necessary files (provide full file paths and contents).\n"
    "Only output a concise summary of files changed and the final status.\n"
    "EndInstruction\n\n"
)
SUMMARY = re.compile(r"^=.*\b\d+\s+(?:passed|failed|error|skipped).*\bin\s+[\d.]+s\b.*=*\s*$", re.M)
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def docker(*args: str, stdin: bytes | None = None, timeout: int = 120) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["docker", *args], input=stdin, capture_output=True, timeout=timeout, check=False)


def tar_of(paths: list[tuple[pathlib.Path, str]]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for source, name in paths:
            archive.add(source, arcname=name)
    return buffer.getvalue()


def put(container: str, target: str, paths: list[tuple[pathlib.Path, str]]) -> None:
    done = docker(
        "exec", "-i", "-u", "dev", container, "sh", "-c",
        f"mkdir -p '{target}' && tar -x --no-same-owner -C '{target}'",
        stdin=tar_of(paths),
    )
    if done.returncode != 0:
        raise RuntimeError(f"copy into {target} failed: {done.stderr.decode()[-500:]}")


def pass_rate(output: str) -> dict[str, object]:
    clean = ANSI.sub("", output)
    lines = SUMMARY.findall(clean)
    counts = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
    if lines:
        line = lines[-1]
        for key, pattern in (
            ("passed", r"(\d+)\s+passed"), ("failed", r"(\d+)\s+failed"),
            ("skipped", r"(\d+)\s+skipped"), ("errors", r"(\d+)\s+errors?"),
        ):
            found = re.search(pattern, line)
            if found:
                counts[key] = int(found.group(1))
    total = sum(counts.values())
    return {**counts, "total": total, "pass_rate": counts["passed"] / total if total else None,
            "summary_line": lines[-1].strip() if lines else None}


def spent(ledger: pathlib.Path) -> float:
    if not ledger.exists():
        return 0.0
    return sum(json.loads(line)["cost_usd"] for line in ledger.read_text().splitlines() if line.strip())


def run_cell(args: argparse.Namespace, batch: str, mode: str) -> dict[str, object]:
    bench = pathlib.Path(args.bench)
    skill = args.skill
    under = skill.replace("-", "_")
    out = pathlib.Path(args.out) / skill / batch / mode
    out.mkdir(parents=True, exist_ok=True)
    result_file = out / "cell.json"
    if result_file.exists():
        return json.loads(result_file.read_text())

    task = (bench / "tasks" / batch / f"{skill}.md").read_text(encoding="utf-8")
    prompt = PREFIX + task
    if mode == "one":
        prompt = f"/{skill}\n\n" + prompt

    created = docker(
        "create", "--cpus", "4", "--memory", "8g", "--pids-limit", "2048",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--label", "ssb-cell=1", args.image, "sleep", "infinity",
    )
    if created.returncode != 0:
        raise RuntimeError(created.stderr.decode()[-500:])
    container = created.stdout.decode().strip()
    repo = f"/workspace/{args.repo_name or skill}"
    agent_dir = repo if args.agent_in_repo else "/workspace"
    cell: dict[str, object] = {"skill": skill, "batch": batch, "mode": mode, "model": args.model}
    try:
        docker("start", container)
        if mode == "one":
            source = bench / "skills" / skill
            put(container, f"/home/dev/.claude/skills/{skill}",
                [(p, str(p.relative_to(source))) for p in sorted(source.rglob("*")) if p.is_file()])
        docker("exec", "-i", "-u", "dev", container, "sh", "-c", "cat > /tmp/task.md", stdin=prompt.encode())

        command = (
            'CI=true claude "$(cat /tmp/task.md)" -p --output-format json '
            f"--dangerously-skip-permissions --model {args.model} --max-budget-usd {args.run_budget} "
            "< /dev/null > /tmp/claude.json 2> /tmp/claude.err"
        )
        started = time.monotonic()
        try:
            agent = docker("exec", "-u", "dev", "-w", agent_dir, "--env-file", args.key_file,
                           container, "bash", "-c", command, timeout=args.agent_timeout)
            cell["agent_exit"] = agent.returncode
        except subprocess.TimeoutExpired:
            cell["agent_exit"] = "timeout"
            docker("exec", "-u", "dev", container, "pkill", "-f", "claude")
        cell["agent_seconds"] = round(time.monotonic() - started)

        raw = docker("exec", "-u", "dev", container, "cat", "/tmp/claude.json").stdout.decode(errors="replace")
        (out / "claude.json").write_text(raw)
        (out / "claude.err").write_text(
            docker("exec", "-u", "dev", container, "tail", "-c", "20000", "/tmp/claude.err").stdout.decode(errors="replace"))
        cost = None
        try:
            answer = json.loads(raw)
            cost = answer.get("total_cost_usd")
            cell.update(turns=answer.get("num_turns"), is_error=answer.get("is_error"),
                        subtype=answer.get("subtype"), result_tail=str(answer.get("result"))[-600:])
        except json.JSONDecodeError:
            cell["is_error"] = True
            cell["subtype"] = "no json output"
        cell["cost_usd"] = cost
        # Evidence that the skill was read: lines of the session transcript that name its file or the Skill tool.
        seen = docker("exec", "-u", "dev", container, "sh", "-c",
                      f"cat /home/dev/.claude/projects/*/*.jsonl 2>/dev/null | grep -c -e '.claude/skills/{skill}' -e '\"name\":\"Skill\"'")
        cell["skill_lines_in_transcript"] = seen.stdout.decode().strip()

        diff = docker("exec", "-u", "dev", "-w", repo, container, "sh", "-c",
                      "git add -A -N . >/dev/null 2>&1; git status --short; git diff --stat | tail -n 3")
        (out / "changes.txt").write_text(diff.stdout.decode(errors="replace"))

        tests = bench / "tests" / batch
        put(container, "/workspace/tests", [
            (tests / f"test_{under}.py", f"test_{under}.py"),
            (tests / "_dependency_utils.py", "_dependency_utils.py"),
        ])
        try:
            tested = docker(
                "exec", "-u", "dev", "-w", repo, "-e", f"SWE_REPO_DIR={repo}", container,
                "python3", "-m", "pytest", f"/workspace/tests/test_{under}.py", "-v", "--tb=short", "-rs",
                timeout=args.test_timeout,
            )
            output = tested.stdout.decode(errors="replace") + "\n" + tested.stderr.decode(errors="replace")
        except subprocess.TimeoutExpired:
            output = "TEST TIMEOUT"
        (out / "pytest.txt").write_text(output)
        cell.update(pass_rate(output))
    finally:
        docker("rm", "-f", container)

    # A cell with no reported cost is charged the per-run budget, so the cap errs on the safe side.
    charged = cell["cost_usd"] if isinstance(cell["cost_usd"], (int, float)) else args.run_budget
    with pathlib.Path(args.ledger).open("a") as ledger:
        ledger.write(json.dumps({"cell": f"{skill}/{batch}/{mode}", "cost_usd": charged}) + "\n")
    result_file.write_text(json.dumps(cell, indent=2))
    return cell


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", required=True)
    parser.add_argument("--skill", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--key-file", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--batches", nargs="+", required=True)
    parser.add_argument("--modes", nargs="+", default=["none", "one"])
    parser.add_argument("--model", default="claude-haiku-4-5")
    parser.add_argument("--run-budget", type=float, default=1.0)
    parser.add_argument("--total-budget", type=float, default=10.0)
    parser.add_argument("--agent-timeout", type=int, default=2400)
    parser.add_argument("--test-timeout", type=int, default=900)
    parser.add_argument("--repo-name", help="directory of the clone under /workspace; the skill id when absent")
    parser.add_argument("--agent-in-repo", action="store_true", help="start the agent inside the clone, as the benchmark does")
    args = parser.parse_args()

    ledger = pathlib.Path(args.ledger)
    for batch in args.batches:
        # Both arms of a batch or neither: a batch starts only with room for two runs.
        pending = [m for m in args.modes
                   if not (pathlib.Path(args.out) / args.skill / batch / m / "cell.json").exists()]
        if pending and spent(ledger) + len(pending) * args.run_budget > args.total_budget:
            print(f"STOP before {batch}: spent ${spent(ledger):.2f} of ${args.total_budget:.2f}")
            return 3
        for mode in args.modes:
            cell = run_cell(args, batch, mode)
            print(f"{args.skill} {batch} {mode}: pass {cell.get('passed')}/{cell.get('total')} "
                  f"cost {cell.get('cost_usd')} turns {cell.get('turns')} exit {cell.get('agent_exit')} "
                  f"{cell.get('subtype')} | spent ${spent(ledger):.2f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
