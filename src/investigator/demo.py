"""Sample investigations for the demo on the home page.

These are real case files the agent wrote during the holdout eval run, saved so visitors can
try the analyst's side of the workflow without an API key or any model cost. Regenerate with:

    python -m investigator.demo
"""

import json
from pathlib import Path

from investigator.evals import results_path

DEMO_PATH = Path(__file__).parent / "demo_cases.json"
# Two correct blocks, a correct allow, two escalations and one mistake (a false block), so
# the demo shows why a person reviews every case.
DEMO_IDS = [
    "TXN-0029560",
    "TXN-0014350",
    "TXN-0011531",
    "TXN-0016108",
    "TXN-0013059",
    "TXN-0011549",
]


def demo_case(record: dict) -> dict:
    evidence = record["evidence"]
    txn = evidence["get_customer_history"]["transaction"]
    score = evidence["explain_score"]
    return {
        "transaction_id": record["transaction_id"],
        "amount": txn["amount"],
        "merchant_category": txn["merchant_category"],
        "channel": txn["payment_channel"],
        "country": txn["country"],
        "ip_country": txn["ip_country"],
        "time": txn["timestamp"][:16].replace("T", " ") + " UTC",
        "fraud_probability": score["fraud_probability"],
        "model_reasons": score["reasons"],
        "case_file": record["case_file"],
        "recommendation": record["recommendation"],
        "guardrails": record["guardrails"],
        "was_fraud": bool(record["fraud_label"]),
    }


def build(run: str = "holdout") -> list[dict]:
    rows = (json.loads(line) for line in results_path(run).read_text("utf-8").splitlines())
    by_id = {r["transaction_id"]: r for r in rows if r and not r.get("error")}
    return [demo_case(by_id[tid]) for tid in DEMO_IDS]


def load() -> list[dict]:
    return json.loads(DEMO_PATH.read_text("utf-8"))


if __name__ == "__main__":
    DEMO_PATH.write_text(json.dumps(build(), indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {len(DEMO_IDS)} demo cases to {DEMO_PATH}")
