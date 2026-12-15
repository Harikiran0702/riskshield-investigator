"""Append-only log of closed investigations: what the agent recommended and what the
analyst decided. Overrides are the most useful signal for improving the agent."""

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    investigation_id TEXT PRIMARY KEY,
    transaction_id TEXT NOT NULL,
    closed_at TEXT NOT NULL,
    agent_recommendation TEXT NOT NULL,
    recommendation TEXT NOT NULL,
    final_decision TEXT NOT NULL,
    overridden INTEGER NOT NULL,
    analyst TEXT NOT NULL,
    note TEXT NOT NULL,
    confidence REAL NOT NULL,
    tools_called TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL
)
"""


class DecisionLog:
    def __init__(self, path: Path | str = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute(SCHEMA)
            self._db.commit()

    def record(
        self,
        *,
        investigation_id: str,
        transaction_id: str,
        agent_recommendation: str,
        recommendation: str,
        final_decision: str,
        review: dict[str, Any],
        confidence: float,
        tools_called: list[str],
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        row = (
            investigation_id,
            transaction_id,
            datetime.now(UTC).isoformat(),
            agent_recommendation,
            recommendation,
            final_decision,
            int(review["action"] == "override"),
            review["analyst"],
            review.get("note", ""),
            confidence,
            json.dumps(tools_called),
            input_tokens,
            output_tokens,
        )
        with self._lock:
            # Replaying the same investigation (e.g. after a crash) must not duplicate it.
            self._db.execute(
                "INSERT OR REPLACE INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", row
            )
            self._db.commit()

    def all(self) -> list[dict[str, Any]]:
        with self._lock:
            cursor = self._db.execute("SELECT * FROM decisions ORDER BY closed_at")
            names = [c[0] for c in cursor.description]
            rows = cursor.fetchall()
        return [dict(zip(names, r, strict=True)) for r in rows]
