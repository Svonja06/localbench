"""localbench SQLite persistence."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from localbench.errors import StorageError

SCHEMA_VERSION = 1

SCHEMA = """\
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL CHECK (status IN ('running', 'finished', 'failed')),
    models TEXT NOT NULL,
    task_ids TEXT NOT NULL,
    settings TEXT NOT NULL,
    host TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    task_id TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 1,
    passed INTEGER NOT NULL,
    timed_out INTEGER NOT NULL DEFAULT 0,
    error TEXT NOT NULL DEFAULT '',
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    tokens_per_second REAL NOT NULL DEFAULT 0,
    gen_seconds REAL NOT NULL DEFAULT 0,
    test_seconds REAL NOT NULL DEFAULT 0,
    gpu_mem_mb INTEGER,
    code TEXT NOT NULL DEFAULT '',
    output TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_results_run ON results(run_id);
"""


@dataclass(frozen=True)
class RunRecord:
    id: int
    started_at: str
    finished_at: str | None
    status: str
    models: list[str]
    task_ids: list[str]
    settings: dict
    host: str
    notes: str


@dataclass(frozen=True)
class ResultRecord:
    id: int
    run_id: int
    model: str
    task_id: str
    attempt: int
    passed: bool
    timed_out: bool
    error: str
    completion_tokens: int
    prompt_tokens: int
    tokens_per_second: float
    gen_seconds: float
    test_seconds: float
    gpu_mem_mb: int | None
    code: str
    output: str
    created_at: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)
        self._conn.execute("PRAGMA user_version = 1")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def schema_version(self) -> int:
        return self._conn.execute("PRAGMA user_version").fetchone()[0]

    def create_run(self, models: list[str], task_ids: list[str], settings: dict, host: str = "", notes: str = "") -> int:
        now = utc_now()
        cur = self._conn.execute(
            "INSERT INTO runs (started_at, status, models, task_ids, settings, host, notes) VALUES (?, 'running', ?, ?, ?, ?, ?)",
            (now, json.dumps(models), json.dumps(task_ids), json.dumps(settings), host, notes),
        )
        self._conn.commit()
        return cur.lastrowid

    def finish_run(self, run_id: int, status: str = "finished") -> None:
        if status not in ("finished", "failed"):
            raise StorageError(f"invalid status '{status}'")
        cur = self._conn.execute("SELECT id FROM runs WHERE id = ?", (run_id,))
        if cur.fetchone() is None:
            raise StorageError(f"run {run_id} not found")
        now = utc_now()
        self._conn.execute(
            "UPDATE runs SET status = ?, finished_at = ? WHERE id = ?",
            (status, now, run_id),
        )
        self._conn.commit()

    def add_result(
        self,
        run_id: int,
        *,
        model: str,
        task_id: str,
        passed: bool,
        attempt: int = 1,
        timed_out: bool = False,
        error: str = "",
        completion_tokens: int = 0,
        prompt_tokens: int = 0,
        tokens_per_second: float = 0.0,
        gen_seconds: float = 0.0,
        test_seconds: float = 0.0,
        gpu_mem_mb: int | None = None,
        code: str = "",
        output: str = "",
    ) -> int:
        cur = self._conn.execute("SELECT id FROM runs WHERE id = ?", (run_id,))
        if cur.fetchone() is None:
            raise StorageError(f"run {run_id} not found")
        now = utc_now()
        cur = self._conn.execute(
            "INSERT INTO results (run_id, model, task_id, attempt, passed, timed_out, error, "
            "completion_tokens, prompt_tokens, tokens_per_second, gen_seconds, test_seconds, "
            "gpu_mem_mb, code, output, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                model,
                task_id,
                attempt,
                int(passed),
                int(timed_out),
                error,
                completion_tokens,
                prompt_tokens,
                tokens_per_second,
                gen_seconds,
                test_seconds,
                gpu_mem_mb,
                code,
                output,
                now,
            ),
        )
        self._conn.commit()
        return cur.lastrowid

    def get_run(self, run_id: int) -> RunRecord | None:
        cur = self._conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_run(row)

    def list_runs(self, limit: int = 20) -> list[RunRecord]:
        cur = self._conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,))
        return [self._row_to_run(row) for row in cur]

    def get_results(self, run_id: int, model: str | None = None) -> list[ResultRecord]:
        if model is not None:
            cur = self._conn.execute(
                "SELECT * FROM results WHERE run_id = ? AND model = ? ORDER BY id ASC",
                (run_id, model),
            )
        else:
            cur = self._conn.execute(
                "SELECT * FROM results WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            )
        return [self._row_to_result(row) for row in cur]

    def delete_run(self, run_id: int) -> bool:
        cur = self._conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def _row_to_run(self, row: sqlite3.Row) -> RunRecord:
        return RunRecord(
            id=row["id"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            status=row["status"],
            models=json.loads(row["models"]),
            task_ids=json.loads(row["task_ids"]),
            settings=json.loads(row["settings"]),
            host=row["host"],
            notes=row["notes"],
        )

    def _row_to_result(self, row: sqlite3.Row) -> ResultRecord:
        return ResultRecord(
            id=row["id"],
            run_id=row["run_id"],
            model=row["model"],
            task_id=row["task_id"],
            attempt=row["attempt"],
            passed=bool(row["passed"]),
            timed_out=bool(row["timed_out"]),
            error=row["error"],
            completion_tokens=row["completion_tokens"],
            prompt_tokens=row["prompt_tokens"],
            tokens_per_second=row["tokens_per_second"],
            gen_seconds=row["gen_seconds"],
            test_seconds=row["test_seconds"],
            gpu_mem_mb=row["gpu_mem_mb"],
            code=row["code"],
            output=row["output"],
            created_at=row["created_at"],
        )
