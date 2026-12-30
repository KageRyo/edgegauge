"""SQLite storage. The database is also the job queue, so it is the only shared state."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from edgegauge.errors import EdgeGaugeError, not_found
from edgegauge.schemas import ModelRecord, RunConfig, RunRecord, RunStatus

SCHEMA_VERSION = 2
SCHEMA = """
CREATE TABLE models (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    info TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (name, version)
);
CREATE TABLE runs (
    id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL REFERENCES models (id),
    status TEXT NOT NULL
        CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
    config TEXT NOT NULL,
    environment TEXT,
    input_digest TEXT,
    summary TEXT,
    timeline TEXT,
    progress TEXT,
    error_code TEXT,
    error_message TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    rerun_of TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX runs_by_status ON runs (status, created_at);
CREATE INDEX runs_by_model ON runs (model_id, created_at);
CREATE TABLE samples (
    run_id TEXT NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
    stage TEXT NOT NULL CHECK (stage IN ('inference', 'end_to_end')),
    round INTEGER NOT NULL,
    seq INTEGER NOT NULL,
    client INTEGER NOT NULL,
    start_ns INTEGER NOT NULL,
    duration_ns INTEGER NOT NULL,
    ok INTEGER NOT NULL,
    PRIMARY KEY (run_id, stage, round, seq)
) WITHOUT ROWID;
"""

SAMPLE_COLUMNS = ("stage", "round", "seq", "client", "start_ns", "duration_ns", "ok")
SampleRow = tuple[str, int, int, int, int, int, int]

_RUN_QUERY = """
SELECT r.*, m.name AS model_name, m.version AS model_version, m.sha256 AS model_sha256
FROM runs r JOIN models m ON m.id = r.model_id
"""
_MODEL_COLUMNS = ("id", "name", "version", "sha256", "size_bytes", "created_at")


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def new_id() -> str:
    return uuid.uuid4().hex[:12]


class Store:
    def __init__(self, path: Path) -> None:
        self._path = path
        with self._connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                for statement in SCHEMA.split(";"):
                    db.execute(statement)
                db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            elif version != SCHEMA_VERSION:
                raise EdgeGaugeError(
                    "database_version",
                    f"{path} was written by another EdgeGauge version "
                    f"(schema {version}, expected {SCHEMA_VERSION}). Use that version to export "
                    "its runs, or choose another data directory.",
                    status=500,
                )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """One short transaction per call. Commits on success and rolls back on error."""
        db = sqlite3.connect(self._path, timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys = ON")
            yield db
            if db.in_transaction:
                db.commit()
        finally:
            db.close()

    # Models

    def add_model(self, model: ModelRecord) -> None:
        info = model.model_dump(mode="json", exclude=set(_MODEL_COLUMNS))
        with self._connect() as db:
            try:
                db.execute(
                    "INSERT INTO models VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        model.id,
                        model.name,
                        model.version,
                        model.sha256,
                        model.size_bytes,
                        json.dumps(info),
                        model.created_at,
                    ),
                )
            except sqlite3.IntegrityError as error:
                raise version_taken(model.name, model.version) from error

    def list_models(self) -> list[ModelRecord]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM models ORDER BY name, created_at").fetchall()
        return [_model(row) for row in rows]

    def get_model(self, ref: str) -> ModelRecord:
        """Find a model by id, by "name:version", or by name alone (the newest version)."""
        name, _, version = ref.partition(":")
        with self._connect() as db:
            row = db.execute(
                """SELECT * FROM models
                   WHERE id = :ref OR (name = :name AND (version = :version OR :version = ''))
                   ORDER BY id = :ref DESC, created_at DESC, rowid DESC LIMIT 1""",
                {"ref": ref, "name": name, "version": version},
            ).fetchone()
        if row is None:
            raise not_found("model", ref)
        return _model(row)

    def delete_model(self, model_id: str) -> bool:
        """Delete a model and its runs. Returns True if no other version uses the same file."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT sha256 FROM models WHERE id = ?", (model_id,)).fetchone()
            if row is None:
                raise not_found("model", model_id)
            active = db.execute(
                "SELECT COUNT(*) FROM runs WHERE model_id = ? AND status IN ('queued', 'running')",
                (model_id,),
            ).fetchone()[0]
            if active:
                raise EdgeGaugeError(
                    "model_in_use",
                    f"{active} run(s) of this model are waiting or running. Cancel them first.",
                    status=409,
                )
            db.execute("DELETE FROM runs WHERE model_id = ?", (model_id,))
            db.execute("DELETE FROM models WHERE id = ?", (model_id,))
            left = db.execute(
                "SELECT COUNT(*) FROM models WHERE sha256 = ?", (row["sha256"],)
            ).fetchone()[0]
            return bool(left == 0)

    # Runs

    def add_run(
        self,
        model_id: str,
        config: RunConfig,
        *,
        max_queued: int,
        rerun_of: str | None = None,
    ) -> RunRecord:
        run_id, text = new_id(), config.model_dump_json()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            same = db.execute(
                """SELECT id FROM runs WHERE model_id = ? AND config = ?
                   AND status IN ('queued', 'running')""",
                (model_id, text),
            ).fetchone()
            if same:
                raise EdgeGaugeError(
                    "duplicate_run",
                    "The same benchmark is already waiting or running.",
                    status=409,
                    details={"run_id": same["id"]},
                )
            waiting = db.execute("SELECT COUNT(*) FROM runs WHERE status = 'queued'").fetchone()[0]
            if waiting >= max_queued:
                raise EdgeGaugeError(
                    "queue_full", f"The queue already holds {waiting} runs.", status=429
                )
            db.execute(
                """INSERT INTO runs (id, model_id, status, config, rerun_of, created_at)
                   VALUES (?, ?, 'queued', ?, ?, ?)""",
                (run_id, model_id, text, rerun_of, now()),
            )
        return self.get_run(run_id)

    def get_run(self, run_id: str) -> RunRecord:
        with self._connect() as db:
            row = db.execute(_RUN_QUERY + " WHERE r.id = ?", (run_id,)).fetchone()
        if row is None:
            raise not_found("run", run_id)
        return _run(row)

    def list_runs(
        self,
        *,
        model_id: str | None = None,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[RunRecord], int]:
        where = (
            "WHERE (:model IS NULL OR r.model_id = :model) "
            "AND (:status IS NULL OR r.status = :status)"
        )
        values = {"model": model_id, "status": status, "limit": limit, "offset": offset}
        with self._connect() as db:
            rows = db.execute(
                f"{_RUN_QUERY} {where} ORDER BY r.created_at DESC, r.rowid DESC "
                "LIMIT :limit OFFSET :offset",
                values,
            ).fetchall()
            total = db.execute(f"SELECT COUNT(*) FROM runs r {where}", values).fetchone()[0]  # noqa: S608
        return [_run(row) for row in rows], total

    def claim(self, run_id: str | None = None) -> RunRecord | None:
        """Move one queued run to running. Safe when several processes try at once."""
        with self._connect() as db:
            rows = db.execute(
                """UPDATE runs SET status = 'running', started_at = :now
                   WHERE id = (SELECT id FROM runs
                               WHERE status = 'queued' AND (:id IS NULL OR id = :id)
                               ORDER BY created_at, rowid LIMIT 1)
                   RETURNING id""",
                {"now": now(), "id": run_id},
            ).fetchall()
        return self.get_run(rows[0]["id"]) if rows else None

    def has_queued(self) -> bool:
        with self._connect() as db:
            return bool(
                db.execute("SELECT EXISTS (SELECT 1 FROM runs WHERE status = 'queued')").fetchone()[
                    0
                ]
            )

    def set_environment(self, run_id: str, environment: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE runs SET environment = ? WHERE id = ?", (json.dumps(environment), run_id)
            )

    def set_progress(self, run_id: str, progress: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE runs SET progress = ? WHERE id = ? AND status = 'running'",
                (json.dumps(progress), run_id),
            )

    def complete_run(
        self,
        run_id: str,
        *,
        input_digest: str,
        summary: dict[str, Any],
        timeline: list[dict[str, Any]],
        samples: Iterator[SampleRow],
    ) -> None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            updated = db.execute(
                """UPDATE runs SET status = 'completed', input_digest = ?, summary = ?,
                   timeline = ?, progress = NULL, finished_at = ?
                   WHERE id = ? AND status = 'running'""",
                (input_digest, json.dumps(summary), json.dumps(timeline), now(), run_id),
            ).rowcount
            if updated:
                db.executemany(
                    "INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    ((run_id, *row) for row in samples),
                )

    def end_run(self, run_id: str, status: RunStatus, code: str, message: str) -> None:
        """Finish a running run without a result."""
        with self._connect() as db:
            db.execute(
                """UPDATE runs SET status = ?, error_code = ?, error_message = ?,
                   progress = NULL, finished_at = ? WHERE id = ? AND status = 'running'""",
                (status, code, message, now(), run_id),
            )

    def has_running(self) -> bool:
        with self._connect() as db:
            query = "SELECT EXISTS (SELECT 1 FROM runs WHERE status = 'running')"
            return bool(db.execute(query).fetchone()[0])

    def fail_stale_runs(self) -> int:
        """Close runs left behind by a process that died.

        Only call this while holding the execution lock: then nothing can really be running.
        """
        with self._connect() as db:
            return db.execute(
                """UPDATE runs SET status = 'failed', error_code = 'interrupted',
                   error_message = 'EdgeGauge stopped while this run was in progress.',
                   progress = NULL, finished_at = ? WHERE status = 'running'""",
                (now(),),
            ).rowcount

    def request_cancel(self, run_id: str) -> RunRecord:
        with self._connect() as db:
            db.execute(
                """UPDATE runs SET
                     cancel_requested = 1,
                     finished_at = CASE status WHEN 'queued' THEN ? END,
                     status = CASE status WHEN 'queued' THEN 'cancelled' ELSE status END
                   WHERE id = ? AND status IN ('queued', 'running')""",
                (now(), run_id),
            )
        run = self.get_run(run_id)
        if not run.cancel_requested:
            raise EdgeGaugeError(
                "already_finished", f"This run has already {_past(run.status)}.", status=409
            )
        return run

    def cancel_requested(self, run_id: str) -> bool:
        with self._connect() as db:
            row = db.execute("SELECT cancel_requested FROM runs WHERE id = ?", (run_id,)).fetchone()
        return bool(row and row[0])

    def delete_run(self, run_id: str) -> None:
        run = self.get_run(run_id)
        with self._connect() as db:
            deleted = db.execute(
                """DELETE FROM runs WHERE id = ?
                   AND status IN ('completed', 'failed', 'cancelled')""",
                (run.id,),
            ).rowcount
        if not deleted:
            raise EdgeGaugeError(
                "run_active", "This run is waiting or running. Cancel it first.", status=409
            )

    def timeline(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as db:
            row = db.execute("SELECT timeline FROM runs WHERE id = ?", (run_id,)).fetchone()
        return json.loads(row[0]) if row and row[0] else []

    def samples(self, run_id: str) -> list[SampleRow]:
        with self._connect() as db:
            return [
                tuple(row)
                for row in db.execute(
                    f"SELECT {', '.join(SAMPLE_COLUMNS)} FROM samples "  # noqa: S608
                    "WHERE run_id = ? ORDER BY stage DESC, round, seq",
                    (run_id,),
                )
            ]


def version_taken(name: str, version: str) -> EdgeGaugeError:
    return EdgeGaugeError(
        "version_exists",
        f"{name}:{version} is already registered with a different file. Use a new version name.",
        status=409,
    )


def _past(status: RunStatus) -> str:
    return "been cancelled" if status is RunStatus.CANCELLED else str(status)


def _model(row: sqlite3.Row) -> ModelRecord:
    return ModelRecord(**{k: row[k] for k in _MODEL_COLUMNS}, **json.loads(row["info"]))


def _run(row: sqlite3.Row) -> RunRecord:
    values = {k: row[k] for k in row.keys() if k in RunRecord.model_fields}  # noqa: SIM118
    for key in ("config", "environment", "summary", "progress"):
        values[key] = json.loads(values[key]) if values[key] else None
    return RunRecord(**values)
