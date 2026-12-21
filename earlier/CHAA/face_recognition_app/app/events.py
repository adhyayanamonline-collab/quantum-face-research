import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from app.config import resolve_path


class EventStore:
    """SQLite logger for face recognition access events (modeled after Quantum-3.0.0)."""

    def __init__(self, cfg):
        self.db_path = resolve_path(cfg["paths"]["events_db_path"])
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _init_db(self):
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS access_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    person_name TEXT NOT NULL,
                    similarity REAL NOT NULL,
                    cnn_prob REAL NOT NULL,
                    vqc_prob REAL
                )
                """
            )
            conn.commit()

    def log(self, decision, person_name, similarity, cnn_prob, vqc_prob=None):
        ts = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(
                """
                INSERT INTO access_events (timestamp, decision, person_name, similarity, cnn_prob, vqc_prob)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ts, decision, person_name, float(similarity), float(cnn_prob), vqc_prob),
            )
            conn.commit()
