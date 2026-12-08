"""SQLite storage for candidate lineage and per-task search statistics."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field, fields
import json
from pathlib import Path
import sqlite3
from typing import Any


@dataclass
class Program:
    task_id: str
    task_name: str
    status_code: int
    payload: dict[str, Any]
    code: str
    score: float | None
    reward: float
    base_reward: float
    parent_id: int | None = None
    parent_code: str = ""
    generation_mode: str = "draft"
    raw_text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    id: int | None = None
    fitness: float = 0.0
    exploit_coefficient: float = 0.5
    explore_coefficient: float = 0.5
    cooling_coefficient: float = 1.0
    visit_count: int = 0
    child_base_reward_variance: float | None = None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS programs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT, task_name TEXT NOT NULL, status_code INTEGER NOT NULL,
    payload TEXT NOT NULL, code TEXT NOT NULL, score REAL,
    reward REAL NOT NULL, base_reward REAL NOT NULL, fitness REAL NOT NULL,
    exploit_coefficient REAL NOT NULL, explore_coefficient REAL NOT NULL,
    cooling_coefficient REAL NOT NULL, visit_count INTEGER NOT NULL,
    child_base_reward_variance REAL, parent_id INTEGER REFERENCES programs(id),
    parent_code TEXT, generation_mode TEXT, raw_text TEXT, metadata TEXT,
    hack INTEGER DEFAULT 0, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
"""


def _normalized(values: list[float | None]) -> list[float]:
    measured = [value for value in values if value is not None]
    if not measured:
        return [0.5] * len(values)
    low, high = min(measured), max(measured)
    if high - low < 1e-12:
        return [0.5] * len(values)
    return [0.5 if value is None else (value - low) / (high - low) for value in values]


class ProgramStore:
    def __init__(self, path: Path):
        self.path = path
        with closing(self.connect()) as db, db:
            db.execute(_SCHEMA)
            info = db.execute("PRAGMA table_info(programs)")
            self.nullable_variance = next(not row["notnull"] for row in info
                                          if row["name"] == "child_base_reward_variance")

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def get_all(self, task: str) -> list[Program]:
        with closing(self.connect()) as db:
            rows = db.execute("SELECT * FROM programs WHERE task_name=? ORDER BY id", (task,))
            programs = []
            for row in rows:
                values = {f.name: row[f.name] for f in fields(Program)}
                values["metadata"] = json.loads(values["metadata"] or "{}")
                values["payload"] = json.loads(values["payload"])
                programs.append(Program(**values))
            return programs

    def add(self, program: Program) -> int:
        values = {f.name: getattr(program, f.name) for f in fields(program) if f.name != "id"}
        values.update(payload=json.dumps(program.payload), metadata=json.dumps(program.metadata))
        columns = ", ".join(values)
        params = ", ".join(":" + key for key in values)
        with closing(self.connect()) as db, db:
            cursor = db.execute(f"INSERT INTO programs ({columns}) VALUES ({params})", values)
            self._refresh_statistics(db, program.task_name)
            return cursor.lastrowid

    def _refresh_statistics(self, db: sqlite3.Connection, task: str) -> None:
        rows = db.execute(
            "SELECT id, parent_id, metadata, reward, base_reward FROM programs "
            "WHERE task_name=? ORDER BY id", (task,)
        ).fetchall()
        visits = {row["id"]: 0 for row in rows}
        scores = {node: [] for node in visits}
        for row in rows:
            parents = {row["parent_id"]}
            secondary = json.loads(row["metadata"] or "{}").get("crossover_parent_ids")
            if isinstance(secondary, list):
                for source in secondary:
                    try:
                        parents.add(int(source))
                    except (TypeError, ValueError):
                        continue
            for parent in parents.intersection(visits):
                visits[parent] += 1
                if row["reward"] > 0:
                    scores[parent].append(row["base_reward"])
        variances = []
        for children in scores.values():
            variance = None
            if children:
                mean = sum(children) / len(children)
                variance = sum((score - mean) ** 2 for score in children) / len(children)
            variances.append(variance)
        most_visits = max(visits.values())
        cooling = [1 - n / most_visits if most_visits else 1.0 for n in visits.values()]
        utilization = _normalized([row["base_reward"] for row in rows])
        values = []
        for node, use, learn, cool, norm_cool, variance in zip(
            visits, utilization, _normalized(variances), cooling, _normalized(cooling), variances
        ):
            if variance is None and not self.nullable_variance:
                variance = 0.5
            values.append((use + learn + norm_cool, use, learn, cool, visits[node], variance, node))
        db.executemany(
            "UPDATE programs SET fitness=?, exploit_coefficient=?, explore_coefficient=?, "
            "cooling_coefficient=?, visit_count=?, child_base_reward_variance=? WHERE id=?", values
        )
