"""What a measuring command has finished so far, kept on disk as it goes, and the request to stop it.

A long `compare` can run for hours. Each run is appended to `runs.jsonl` in the run directory as soon as it
ends, so a command stopped halfway keeps the runs it paid for and `--resume` runs only the rest.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from .stream import RunRecord

RUNS_FILE = "runs.jsonl"
META_FILE = "meta.json"
# Bumped when a line of the runs file changes shape, so a resume never reads lines it would misunderstand.
RUNS_FORMAT = 1


class ResumeError(Exception):
    """A runs file that does not belong to the run being resumed."""


def encode_record(record: RunRecord) -> dict[str, Any]:
    return asdict(record)


def decode_record(data: dict[str, Any]) -> RunRecord:
    known = {f.name for f in fields(RunRecord)}
    return RunRecord(**{key: value for key, value in data.items() if key in known})


class Progress:
    """The runs file of one command, and whether the command was asked to stop.

    Without a path it keeps nothing and only carries the stop request. Lines are written one at a time
    under a lock and flushed to disk before the next run starts, so `-j N` never mixes two lines.
    """

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.signal: str | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._runs: dict[tuple[int, int], dict[str, Any]] = {}
        self._judged: dict[str, dict[str, Any]] = {}
        if path is not None and path.exists():
            self._load(path)

    def _load(self, path: Path) -> None:
        text = path.read_text(encoding="utf-8")  # pragma: no mutate (UTF-8 hosts)
        if text and not text.endswith("\n"):
            # The process died while writing its last line: drop the piece, so the next line starts clean.
            text = text[: text.rfind("\n") + 1]
            path.write_text(text, encoding="utf-8")  # pragma: no mutate (UTF-8 hosts)
        for line in text.splitlines():
            entry = json.loads(line)
            if entry["type"] == "run":
                self._runs[(entry["unit_index"], entry["job"])] = entry
            else:
                self._judged[entry["case"]] = entry["result"]

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def stop(self, reason: str) -> None:
        """Start no new run. The first reason given is the one the report names."""
        if self.signal is None:
            self.signal = reason
        self._stop.set()

    @property
    def recorded_runs(self) -> int:
        return len(self._runs)

    def recorded_run(self, unit_index: int, unit: str, job: int, unit_key: str) -> dict[str, Any] | None:
        """The stored result of job `job` of unit number `unit_index`, or None when it never finished."""
        entry = self._runs.get((unit_index, job))
        if entry is None:
            return None
        if entry[unit_key] != unit:
            raise ResumeError(
                f"{RUNS_FILE} has runs of {unit_key} {entry[unit_key]!r} where the suite now has {unit!r}"
            )
        result: dict[str, Any] = entry["result"]
        return result

    def record_run(self, unit_index: int, job: int, label: dict[str, Any], result: dict[str, Any]) -> None:
        entry = {"type": "run", "unit_index": unit_index, "job": job, **label, "result": result}
        with self._lock:
            self._runs[(unit_index, job)] = entry
            self._append(entry)

    def recorded_judgement(self, case: str) -> dict[str, Any] | None:
        return self._judged.get(case)

    def record_judgement(self, case: str, result: dict[str, Any]) -> None:
        with self._lock:
            self._judged[case] = result
            self._append({"type": "pairwise", "case": case, "result": result})

    def _append(self, entry: dict[str, Any]) -> None:
        """One whole line, on disk before this returns. The caller holds the lock."""
        if self.path is None:
            return
        line = json.dumps(entry, ensure_ascii=False) + "\n"  # pragma: no mutate (None is just as falsy)
        with self.path.open("a", encoding="utf-8") as stream:  # pragma: no mutate (UTF-8 hosts)
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
