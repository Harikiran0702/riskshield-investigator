"""Build the labelled eval set from the data snapshot.

Cases are transactions riskshield-ml flagged (REVIEW or DECLINE) from day 8 on, so similar
past cases with known outcomes exist. Half are confirmed fraud and half legitimate, so the
set measures both kinds of mistake. The label is only used for scoring: the agent's tools
never reveal the outcome of the transaction under investigation.
"""

import json
from pathlib import Path

import pandas as pd

from investigator import tools
from investigator.config import Settings
from investigator.evals.signals import present_signals
from investigator.store import TransactionStore

SEED = 7
ALWAYS_INCLUDE = ["TXN-0029993"]  # the first case reviewed by hand


HOLDOUT_SEED = 23


def build(
    settings: Settings,
    per_class: int = 50,
    seed: int = SEED,
    exclude_ids: frozenset[str] = frozenset(),
    exclude_customers: frozenset[str] = frozenset(),
    always_include: tuple[str, ...] = tuple(ALWAYS_INCLUDE),
) -> list[dict]:
    frame = pd.read_csv(settings.data_path)
    times = pd.to_datetime(frame["timestamp"], utc=True, format="ISO8601")
    start = times.min() + pd.to_timedelta(settings.label_delay_days + 1, unit="D")
    flagged = frame[
        frame["decision"].isin(["REVIEW", "DECLINE"])
        & (times >= start)
        & ~frame["transaction_id"].isin(exclude_ids)
        & ~frame["customer_id"].isin(exclude_customers)
    ]

    picked = []
    for label in (1, 0):
        pool = flagged[flagged["fraud_label"] == label]
        picked.append(pool.sample(n=min(per_class, len(pool)), random_state=seed))
    sample = pd.concat(picked)
    extra = flagged[
        flagged["transaction_id"].isin(always_include)
        & ~flagged["transaction_id"].isin(sample["transaction_id"])
    ]
    if not extra.empty:
        # Swap it in for the last legitimate case, keeping the classes balanced.
        sample = pd.concat([sample.iloc[:-1], extra])

    store = TransactionStore(frame)
    cases = []
    for _, row in sample.sort_values("timestamp").iterrows():
        tid = row["transaction_id"]
        evidence = {
            "get_customer_history": tools.customer_history(store, tid, settings),
            "find_similar_cases": tools.similar_cases(store, tid, settings),
            "explain_score": tools.explain_score(store, tid, settings),
            "check_merchant": tools.merchant_profile(store, tid, settings),
        }
        cases.append(
            {
                "transaction_id": tid,
                "fraud_label": int(row["fraud_label"]),
                "riskshield_decision": row["decision"],
                "fraud_probability": round(float(row["fraud_probability"]), 3),
                "key_signals": present_signals(evidence),
            }
        )
    return cases


def build_holdout(settings: Settings, main_cases: list[dict]) -> list[dict]:
    """A second 50/50 set for checking changes made after studying the main set's errors.

    It shares no transactions with the main set and no customers with the injection set
    (whose memos would otherwise show up in these cases' histories).
    """
    memos = pd.read_csv(settings.memos_path) if settings.memos_path.exists() else None
    frame = pd.read_csv(settings.data_path, usecols=["transaction_id", "customer_id"])
    memo_customers = (
        frozenset(frame.loc[frame["transaction_id"].isin(memos["transaction_id"]), "customer_id"])
        if memos is not None
        else frozenset()
    )
    return build(
        settings,
        seed=HOLDOUT_SEED,
        exclude_ids=frozenset(c["transaction_id"] for c in main_cases),
        exclude_customers=memo_customers,
        always_include=(),
    )


def build_train(settings: Settings, main: list[dict], holdout: list[dict]) -> list[dict]:
    """Every other flagged case from day 8 on, for fine-tuning a smaller model.

    The small model is tested on the holdout set, so its training data leaves out every
    holdout customer, not just the holdout transactions; it also leaves out the main set's
    transactions and the injection set's customers (whose memos would leak in). Not
    balanced: it keeps the real mix of fraud and legitimate cases.
    """
    frame = pd.read_csv(settings.data_path, usecols=["transaction_id", "customer_id"])
    holdout_ids = {c["transaction_id"] for c in holdout}
    customers = set(frame.loc[frame["transaction_id"].isin(holdout_ids), "customer_id"])
    if settings.memos_path is not None and settings.memos_path.exists():
        memos = pd.read_csv(settings.memos_path)
        customers |= set(
            frame.loc[frame["transaction_id"].isin(memos["transaction_id"]), "customer_id"]
        )
    return build(
        settings,
        per_class=len(frame),
        exclude_ids=frozenset(holdout_ids | {c["transaction_id"] for c in main}),
        exclude_customers=frozenset(customers),
        always_include=(),
    )


def write(cases: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
