"""SQLite-backed access to the transaction snapshot.

Every query that looks at other transactions takes a cutoff time and returns only rows
strictly before it, so an investigation never sees the future.
"""

import re
import sqlite3
from pathlib import Path

import pandas as pd

TRANSACTION_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
SECONDS_PER_DAY = 86_400.0


def load_frame(path: Path | str, memos_path: Path | str | None = None) -> pd.DataFrame:
    """The transaction snapshot, with a `memo` column joined from `memos_path` if it exists."""
    frame = pd.read_csv(path)
    memos = (
        pd.read_csv(memos_path, dtype=str, keep_default_na=False)
        if memos_path and Path(memos_path).exists()
        else pd.DataFrame(columns=["transaction_id", "memo"])
    )
    frame = frame.merge(memos[["transaction_id", "memo"]], on="transaction_id", how="left")
    frame["memo"] = frame["memo"].fillna("")
    return frame


class UnknownTransactionError(LookupError):
    """Raised when a transaction ID is not in the store."""


class TransactionStore:
    def __init__(self, frame: pd.DataFrame):
        frame = frame.copy()
        frame["ts"] = (
            pd.to_datetime(frame["timestamp"], utc=True, format="ISO8601").astype("int64") / 1e9
        )
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        frame.to_sql("transactions", self._db, index=False)
        self._db.executescript(
            """
            CREATE UNIQUE INDEX ix_id ON transactions(transaction_id);
            CREATE INDEX ix_customer_ts ON transactions(customer_id, ts);
            CREATE INDEX ix_merchant_ts ON transactions(merchant_id, ts);
            CREATE INDEX ix_decision_ts ON transactions(decision, ts);
            """
        )

    @classmethod
    def from_csv(cls, path: Path | str, memos_path: Path | str | None = None) -> "TransactionStore":
        return cls(load_frame(path, memos_path))

    def _query(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        return pd.read_sql_query(sql, self._db, params=params)

    def get(self, transaction_id: str) -> pd.Series:
        if not TRANSACTION_ID.fullmatch(transaction_id or ""):
            raise ValueError("transaction_id must be 1-80 letters, digits, '_' or '-'")
        rows = self._query("SELECT * FROM transactions WHERE transaction_id = ?", (transaction_id,))
        if rows.empty:
            raise UnknownTransactionError(f"Unknown transaction_id: {transaction_id}")
        return rows.iloc[0]

    def customer_history(self, customer_id: str, before_ts: float, limit: int) -> pd.DataFrame:
        """The customer's most recent transactions strictly before `before_ts`, newest first."""
        return self._query(
            "SELECT * FROM transactions WHERE customer_id = ? AND ts < ? ORDER BY ts DESC LIMIT ?",
            (customer_id, before_ts, limit),
        )

    def customer_prior_count(self, customer_id: str, before_ts: float) -> int:
        rows = self._query(
            "SELECT COUNT(*) AS n FROM transactions WHERE customer_id = ? AND ts < ?",
            (customer_id, before_ts),
        )
        return int(rows.loc[0, "n"])

    def merchant_history(self, merchant_id: str, before_ts: float) -> pd.DataFrame:
        return self._query(
            "SELECT * FROM transactions WHERE merchant_id = ? AND ts < ?",
            (merchant_id, before_ts),
        )

    def flagged_before(self, before_ts: float) -> pd.DataFrame:
        """Transactions riskshield-ml sent to REVIEW or DECLINE before `before_ts`."""
        return self._query(
            "SELECT * FROM transactions WHERE decision IN ('REVIEW', 'DECLINE') AND ts < ?",
            (before_ts,),
        )

    def known_outcome_rate(self, before_ts: float) -> tuple[int, int]:
        """(confirmed fraud, transactions with a known outcome) across all merchants."""
        rows = self._query(
            "SELECT COALESCE(SUM(fraud_label), 0) AS fraud, COUNT(*) AS n "
            "FROM transactions WHERE ts < ?",
            (before_ts,),
        )
        return int(rows.loc[0, "fraud"]), int(rows.loc[0, "n"])
