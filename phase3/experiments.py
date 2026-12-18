from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class HoldoutAlreadyConsumed(RuntimeError):
    pass


class ExperimentStore:
    """Durable trial checkpoints and an atomic single-use holdout latch."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, timeout=30)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.executescript(
            "CREATE TABLE IF NOT EXISTS trials ("
            "trial_key TEXT PRIMARY KEY, model_family TEXT NOT NULL, params_json TEXT NOT NULL, "
            "fold_month TEXT NOT NULL, status TEXT NOT NULL, metrics_json TEXT, artifact_path TEXT, "
            "started_at_utc TEXT NOT NULL, finished_at_utc TEXT);"
            "CREATE TABLE IF NOT EXISTS holdout_access ("
            "singleton INTEGER PRIMARY KEY CHECK(singleton=1), candidate_sha256 TEXT NOT NULL, "
            "status TEXT NOT NULL, consumed_at_utc TEXT NOT NULL, finished_at_utc TEXT, metrics_json TEXT);"
        )
        self.connection.commit()

    def trial(self, trial_key: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT trial_key,model_family,params_json,fold_month,status,metrics_json,artifact_path,started_at_utc,finished_at_utc "
            "FROM trials WHERE trial_key=?", (trial_key,),
        ).fetchone()
        if row is None:
            return None
        return {
            "trial_key": row[0], "model_family": row[1], "params": json.loads(row[2]),
            "fold_month": row[3], "status": row[4],
            "metrics": json.loads(row[5]) if row[5] else None,
            "artifact_path": row[6], "started_at_utc": row[7], "finished_at_utc": row[8],
        }

    def start_trial(self, trial_key: str, model_family: str, params: dict[str, Any], fold_month: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self.connection.execute(
            "INSERT INTO trials(trial_key,model_family,params_json,fold_month,status,started_at_utc) "
            "VALUES(?,?,?,?,?,?) ON CONFLICT(trial_key) DO UPDATE SET status='running', started_at_utc=excluded.started_at_utc, finished_at_utc=NULL, metrics_json=NULL, artifact_path=NULL",
            (trial_key, model_family, json.dumps(params, sort_keys=True), fold_month, "running", now),
        )
        self.connection.commit()

    def finish_trial(self, trial_key: str, metrics: dict[str, Any], artifact_path: str | None = None) -> None:
        self.connection.execute(
            "UPDATE trials SET status='complete',metrics_json=?,artifact_path=?,finished_at_utc=? WHERE trial_key=?",
            (json.dumps(metrics, sort_keys=True, default=str), artifact_path, datetime.now(timezone.utc).isoformat(), trial_key),
        )
        self.connection.commit()

    def fail_trial(self, trial_key: str, error: str) -> None:
        self.connection.execute(
            "UPDATE trials SET status='failed',metrics_json=?,finished_at_utc=? WHERE trial_key=?",
            (json.dumps({"error": error}), datetime.now(timezone.utc).isoformat(), trial_key),
        )
        self.connection.commit()

    def trials(self, *, status: str | None = None) -> list[dict[str, Any]]:
        if status is None:
            keys = self.connection.execute("SELECT trial_key FROM trials ORDER BY started_at_utc,trial_key").fetchall()
        else:
            keys = self.connection.execute("SELECT trial_key FROM trials WHERE status=? ORDER BY started_at_utc,trial_key", (status,)).fetchall()
        return [self.trial(row[0]) for row in keys]

    def consume_holdout_once(self, candidate_bytes: bytes) -> str:
        digest = hashlib.sha256(candidate_bytes).hexdigest()
        now = datetime.now(timezone.utc).isoformat()
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            existing = self.connection.execute("SELECT candidate_sha256,status FROM holdout_access WHERE singleton=1").fetchone()
            if existing:
                self.connection.rollback()
                raise HoldoutAlreadyConsumed(f"November holdout is already marked {existing[1]} for candidate {existing[0]}")
            self.connection.execute(
                "INSERT INTO holdout_access(singleton,candidate_sha256,status,consumed_at_utc) VALUES(1,?,'consuming',?)",
                (digest, now),
            )
            self.connection.commit()
        except sqlite3.Error:
            self.connection.rollback()
            raise
        return digest

    def finish_holdout(self, *, status: str, metrics: dict[str, Any]) -> None:
        if status not in {"complete", "failed"}:
            raise ValueError("Holdout status must be complete or failed")
        self.connection.execute(
            "UPDATE holdout_access SET status=?,finished_at_utc=?,metrics_json=? WHERE singleton=1",
            (status, datetime.now(timezone.utc).isoformat(), json.dumps(metrics, sort_keys=True, default=str)),
        )
        self.connection.commit()

    def holdout_state(self) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT candidate_sha256,status,consumed_at_utc,finished_at_utc,metrics_json FROM holdout_access WHERE singleton=1"
        ).fetchone()
        if row is None:
            return None
        return {
            "candidate_sha256": row[0], "status": row[1], "consumed_at_utc": row[2],
            "finished_at_utc": row[3], "metrics": json.loads(row[4]) if row[4] else None,
        }

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "ExperimentStore":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
