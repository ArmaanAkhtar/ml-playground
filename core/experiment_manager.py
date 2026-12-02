"""SQLite-backed persistence for experiment results.

Each experiment stores its full metric set as JSON plus one *primary metric*
(e.g. F1 for classification, R² for regression) used to rank experiments of
the same problem type. A save is only reported as successful after the
transaction commits.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.model_factory import PROBLEM_TYPES
from utils.validation import validate_experiment_name, validate_metrics

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    name                  TEXT    NOT NULL,
    created_at            TEXT    NOT NULL,
    problem_type          TEXT    NOT NULL,
    algorithm             TEXT    NOT NULL,
    dataset_name          TEXT    NOT NULL,
    dataset_details       TEXT    NOT NULL,
    hyperparameters       TEXT    NOT NULL,
    metrics               TEXT    NOT NULL,
    primary_metric        TEXT    NOT NULL,
    primary_metric_value  REAL    NOT NULL,
    higher_is_better      INTEGER NOT NULL,
    training_duration     REAL    NOT NULL
);
"""


@dataclass
class ExperimentRecord:
    name: str
    problem_type: str
    algorithm: str
    dataset_name: str
    metrics: dict[str, float]
    primary_metric: str
    higher_is_better: bool
    training_duration: float
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    dataset_details: dict[str, Any] = field(default_factory=dict)
    id: int | None = None
    created_at: str | None = None

    @property
    def primary_metric_value(self) -> float:
        return self.metrics[self.primary_metric]


class ExperimentManager:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    # ---------- writes ----------
    def save(self, record: ExperimentRecord) -> int:
        """Persist an experiment and return its id. Raises on any failure."""
        name = validate_experiment_name(record.name)
        if record.problem_type not in PROBLEM_TYPES:
            raise ValueError(f"Unknown problem type '{record.problem_type}'.")
        metrics = validate_metrics(record.metrics)
        if record.primary_metric not in metrics:
            raise ValueError(f"Primary metric '{record.primary_metric}' is missing from metrics.")
        if record.training_duration < 0:
            raise ValueError("Training duration cannot be negative.")

        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with closing(self._connect()) as conn, conn:  # `with conn` commits or rolls back
            cursor = conn.execute(
                """INSERT INTO experiments (name, created_at, problem_type, algorithm, dataset_name,
                       dataset_details, hyperparameters, metrics, primary_metric,
                       primary_metric_value, higher_is_better, training_duration)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    name, created_at, record.problem_type, record.algorithm, record.dataset_name,
                    json.dumps(record.dataset_details, default=str),
                    json.dumps(record.hyperparameters, default=str),
                    json.dumps(metrics),
                    record.primary_metric, metrics[record.primary_metric],
                    int(record.higher_is_better), float(record.training_duration),
                ),
            )
            return int(cursor.lastrowid)

    def delete(self, experiment_id: int) -> bool:
        """Delete one experiment. Returns True only if a row was removed."""
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))
            return cursor.rowcount == 1

    # ---------- reads ----------
    def count(self) -> int:
        with closing(self._connect()) as conn:
            return conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]

    def list_recent(self, limit: int = 10) -> list[ExperimentRecord]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM experiments ORDER BY created_at DESC, id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def list_all(self) -> list[ExperimentRecord]:
        """Every experiment, newest first."""
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM experiments ORDER BY created_at DESC, id DESC").fetchall()
        return [self._row_to_record(r) for r in rows]

    def get(self, experiment_id: int) -> ExperimentRecord | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def best_by_problem_type(self) -> dict[str, ExperimentRecord]:
        """Best experiment per problem type, ranked by that experiment's primary metric.

        Experiments are only compared with others sharing the same primary metric
        and direction; the most frequently used metric for a problem type wins.
        """
        best: dict[str, ExperimentRecord] = {}
        with closing(self._connect()) as conn:
            for problem_type in PROBLEM_TYPES:
                group = conn.execute(
                    """SELECT primary_metric, higher_is_better, COUNT(*) AS n FROM experiments
                       WHERE problem_type = ? GROUP BY primary_metric, higher_is_better
                       ORDER BY n DESC LIMIT 1""",
                    (problem_type,),
                ).fetchone()
                if group is None:
                    continue
                order = "DESC" if group["higher_is_better"] else "ASC"
                row = conn.execute(
                    f"""SELECT * FROM experiments
                        WHERE problem_type = ? AND primary_metric = ? AND higher_is_better = ?
                        ORDER BY primary_metric_value {order}, created_at DESC LIMIT 1""",
                    (problem_type, group["primary_metric"], group["higher_is_better"]),
                ).fetchone()
                best[problem_type] = self._row_to_record(row)
        return best

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> ExperimentRecord:
        return ExperimentRecord(
            id=row["id"],
            created_at=row["created_at"],
            name=row["name"],
            problem_type=row["problem_type"],
            algorithm=row["algorithm"],
            dataset_name=row["dataset_name"],
            dataset_details=json.loads(row["dataset_details"]),
            hyperparameters=json.loads(row["hyperparameters"]),
            metrics=json.loads(row["metrics"]),
            primary_metric=row["primary_metric"],
            higher_is_better=bool(row["higher_is_better"]),
            training_duration=row["training_duration"],
        )
