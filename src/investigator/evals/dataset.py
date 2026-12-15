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


def build(settings: Settings, per_class: int = 50, seed: int = SEED) -> list[dict]:
    frame = pd.read_csv(settings.data_path)
    times = pd.to_datetime(frame["timestamp"], utc=True, format="ISO8601")
    start = times.min() + pd.to_timedelta(settings.label_delay_days + 1, unit="D")
    flagged = frame[frame["decision"].isin(["REVIEW", "DECLINE"]) & (times >= start)]

    picked = []
    for label in (1, 0):
        pool = flagged[flagged["fraud_label"] == label]
        picked.append(pool.sample(n=min(per_class, len(pool)), random_state=seed))
    sample = pd.concat(picked)
    extra = flagged[
        flagged["transaction_id"].isin(ALWAYS_INCLUDE)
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


def write(cases: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
