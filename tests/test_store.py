import pytest

from investigator.store import UnknownTransactionError


def test_snapshot_loaded(store, frame):
    assert len(frame) == 30_000
    assert set(frame["decision"]) == {"APPROVE", "REVIEW", "DECLINE"}
    row = store.get(frame["transaction_id"].iloc[0])
    assert row["transaction_id"] == frame["transaction_id"].iloc[0]


def test_unknown_and_invalid_ids(store):
    with pytest.raises(UnknownTransactionError):
        store.get("TXN-DOES-NOT-EXIST")
    for bad in ["", "x" * 81, "TXN 1", "TXN';DROP TABLE transactions;--"]:
        with pytest.raises(ValueError):
            store.get(bad)


def test_history_is_strictly_before_and_newest_first(store, late_review_id):
    txn = store.get(late_review_id)
    history = store.customer_history(txn["customer_id"], txn["ts"], 30)
    assert len(history) <= 30
    assert (history["ts"] < txn["ts"]).all()
    assert (history["customer_id"] == txn["customer_id"]).all()
    assert history["ts"].is_monotonic_decreasing


def test_flagged_before_excludes_approved_and_future(store, late_review_id):
    txn = store.get(late_review_id)
    flagged = store.flagged_before(txn["ts"])
    assert set(flagged["decision"]) <= {"REVIEW", "DECLINE"}
    assert (flagged["ts"] < txn["ts"]).all()
