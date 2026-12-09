"""SQLite persistence for recruiter decisions."""
from __future__ import annotations
import sqlite3
from pathlib import Path

class ReviewStore:
    """Store one latest approve/reject decision per unordered candidate pair."""
    def __init__(self, db_path: str | Path = "data/reviews.sqlite3") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS reviews (
                left_id TEXT NOT NULL, right_id TEXT NOT NULL,
                decision TEXT NOT NULL CHECK(decision IN ('approved', 'rejected')),
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY(left_id, right_id))""")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    @staticmethod
    def _ordered(left_id: str, right_id: str) -> tuple[str, str]:
        if left_id == right_id:
            raise ValueError("A candidate cannot be reviewed against itself")
        return tuple(sorted((left_id, right_id)))

    def save(self, left_id: str, right_id: str, decision: str) -> None:
        if decision not in {"approved", "rejected"}:
            raise ValueError("decision must be 'approved' or 'rejected'")
        left_id, right_id = self._ordered(left_id, right_id)
        with self._connect() as conn:
            conn.execute("""INSERT INTO reviews(left_id,right_id,decision) VALUES(?,?,?)
                ON CONFLICT(left_id,right_id) DO UPDATE SET decision=excluded.decision,
                updated_at=CURRENT_TIMESTAMP""", (left_id, right_id, decision))

    def get_all(self) -> dict[tuple[str, str], dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT left_id,right_id,decision,updated_at FROM reviews").fetchall()
        return {(a, b): {"decision": decision, "updated_at": stamp} for a, b, decision, stamp in rows}
