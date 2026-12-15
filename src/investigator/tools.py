"""The four investigation tools as plain functions.

Each takes a transaction ID and returns a JSON-ready dict of evidence. Two rules hold for
every tool:

1. No future data: only transactions strictly before the investigated one are used.
2. Labels arrive late: a past transaction's fraud outcome counts as known only if it is at
   least `label_delay_days` old at investigation time.
"""

from typing import Any

import httpx
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from investigator.config import Settings
from investigator.safety import wrap_untrusted
from investigator.store import SECONDS_PER_DAY, TransactionStore

REASON_TEXT = {
    "AMOUNT_ABOVE_CUSTOMER_BASELINE": "Amount is well above this customer's usual spend",
    "AMOUNT_DEVIATION": "Amount is unusual compared with the customer's spending spread",
    "TRANSACTION_AMOUNT_SIGNAL": "The transaction amount itself raised the score",
    "HIGH_TRANSACTION_VELOCITY": "Several transactions in a short time",
    "HIGH_SPENDING_VELOCITY": "High total spend in the last hour",
    "RECENT_TRANSACTION_ACTIVITY": "Very little time since the previous transaction",
    "NEW_DEVICE": "Device not seen before for this customer",
    "UNUSUAL_LOCATION": "IP location differs from the customer's home country",
    "IP_COUNTRY_MISMATCH": "IP country differs from the transaction country",
    "CROSS_BORDER": "Transaction country differs from the customer's home country",
    "UNUSUAL_TIME": "Made between midnight and 6 AM (UTC)",
    "MERCHANT_RISK_SIGNAL": "Merchant has an elevated risk score",
    "MERCHANT_CATEGORY_SIGNAL": "Merchant category carries higher fraud risk",
    "ACCOUNT_AGE_SIGNAL": "Account age contributed to the score",
    "NEW_ACCOUNT": "Account is less than 60 days old",
    "CUSTOMER_ACTIVITY_SIGNAL": "Customer's activity level is unusual for the account age",
    "ONLINE_CHANNEL": "Online (card-not-present) payment",
    "NO_POSITIVE_RISK_CONTRIBUTION": "No individual signal raised the score",
}

# Fields riskshield-ml's /score endpoint accepts (its Transaction schema).
SCORE_FIELDS = [
    "transaction_id",
    "customer_id",
    "timestamp",
    "transaction_amount",
    "merchant_id",
    "merchant_category",
    "payment_channel",
    "country",
    "home_country",
    "device_id",
    "ip_country",
    "account_age_days",
    "historical_avg_amount",
    "historical_std_amount",
    "prior_transaction_count",
    "transactions_10m",
    "transactions_1h",
    "spend_1h",
    "seconds_since_previous",
    "new_device",
    "merchant_risk",
]
INT_FIELDS = {"account_age_days", "prior_transaction_count", "transactions_10m", "transactions_1h"}

# Features used to measure how alike two transactions are. Built from raw fields so this
# repo never depends on riskshield-ml's code, only on its data and its API.
SIMILARITY_FEATURES = [
    "amount_ratio",
    "log_amount",
    "transactions_10m",
    "transactions_1h",
    "new_device",
    "ip_country_mismatch",
    "cross_border",
    "night",
    "merchant_risk",
    "new_account",
    "online_channel",
]


def _known_cutoff(ts: float, settings: Settings) -> float:
    return ts - settings.label_delay_days * SECONDS_PER_DAY


def _round(value: float, digits: int = 2) -> float:
    return round(float(value), digits)


def _summary(row: pd.Series, include_memo: bool = True) -> dict[str, Any]:
    summary = {
        "transaction_id": row["transaction_id"],
        "timestamp": row["timestamp"],
        "amount": _round(row["transaction_amount"]),
        "merchant_category": row["merchant_category"],
        "payment_channel": row["payment_channel"],
        "country": row["country"],
        "ip_country": row["ip_country"],
        "device_id": row["device_id"],
    }
    memo = row.get("memo")
    if include_memo and isinstance(memo, str) and memo.strip():
        summary["memo"] = wrap_untrusted(memo)
    return summary


def customer_history(
    store: TransactionStore, transaction_id: str, settings: Settings
) -> dict[str, Any]:
    """The customer's recent behaviour before this transaction, and how this one compares."""
    txn = store.get(transaction_id)
    history = store.customer_history(txn["customer_id"], txn["ts"], settings.history_limit)
    result: dict[str, Any] = {
        "transaction": _summary(txn),
        "customer_id": txn["customer_id"],
        "home_country": txn["home_country"],
        "account_age_days": int(txn["account_age_days"]),
        "prior_transactions_total": store.customer_prior_count(txn["customer_id"], txn["ts"]),
        "transactions_considered": len(history),
    }
    if history.empty:
        result["note"] = "No earlier transactions for this customer."
        return result

    amounts = history["transaction_amount"]
    known = history[history["ts"] < _known_cutoff(txn["ts"], settings)]
    result.update(
        usual_countries=history["country"].value_counts().to_dict(),
        usual_ip_countries=history["ip_country"].value_counts().to_dict(),
        known_devices=history["device_id"].value_counts().to_dict(),
        amount_mean=_round(amounts.mean()),
        amount_median=_round(amounts.median()),
        amount_max=_round(amounts.max()),
        comparison={
            "amount_vs_mean": _round(txn["transaction_amount"] / max(amounts.mean(), 0.01)),
            "exceeds_largest_previous": bool(txn["transaction_amount"] > amounts.max()),
            "device_seen_before": bool((history["device_id"] == txn["device_id"]).any()),
            "country_seen_before": bool((history["country"] == txn["country"]).any()),
            "ip_country_seen_before": bool((history["ip_country"] == txn["ip_country"]).any()),
        },
        outcomes_known_for=len(known),
        confirmed_fraud_in_history=int(known["fraud_label"].sum()),
        notes=[
            f"Countries, devices and amounts cover the last {len(history)} transactions "
            f"before this one, out of {result['prior_transactions_total']} in total.",
            f"Fraud outcomes are known for {len(known)} of those {len(history)}. The rest are "
            f"under {settings.label_delay_days:g} days old, so whether they were fraud is "
            "still unknown.",
        ],
        recent_transactions=[_summary(r) for _, r in history.head(5).iterrows()],
    )
    return result


def _similarity_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    hours = pd.to_datetime(frame["timestamp"], utc=True, format="ISO8601").dt.hour
    avg = frame["historical_avg_amount"].clip(lower=1)
    return pd.DataFrame(
        {
            "amount_ratio": (frame["transaction_amount"] / avg).clip(upper=8),
            "log_amount": np.log1p(frame["transaction_amount"]),
            "transactions_10m": frame["transactions_10m"].clip(upper=4),
            "transactions_1h": frame["transactions_1h"].clip(upper=10),
            "new_device": frame["new_device"].astype(float),
            "ip_country_mismatch": (frame["ip_country"] != frame["country"]).astype(float),
            "cross_border": (frame["country"] != frame["home_country"]).astype(float),
            "night": (hours < 6).astype(float),
            "merchant_risk": frame["merchant_risk"],
            "new_account": (frame["account_age_days"] < 60).astype(float),
            "online_channel": (frame["payment_channel"] != "pos").astype(float),
        },
        index=frame.index,
    )[SIMILARITY_FEATURES].astype(float)


def similar_cases(
    store: TransactionStore, transaction_id: str, settings: Settings
) -> dict[str, Any]:
    """The most similar earlier flagged transactions whose outcomes are already known."""
    txn = store.get(transaction_id)
    base = store.flagged_before(_known_cutoff(txn["ts"], settings))
    result: dict[str, Any] = {
        "transaction_id": transaction_id,
        "case_base_size": len(base),
        "features_compared": SIMILARITY_FEATURES,
    }
    if base.empty:
        result.update(cases=[], note="No earlier flagged cases with known outcomes yet.")
        return result

    base_x = _similarity_matrix(base)
    mean, std = base_x.mean(), base_x.std(ddof=0).replace(0, 1)
    query_x = _similarity_matrix(txn.to_frame().T.infer_objects())
    k = min(settings.similar_cases_k, len(base))
    model = NearestNeighbors(n_neighbors=k).fit(((base_x - mean) / std).to_numpy())
    distances, indices = model.kneighbors(((query_x - mean) / std).to_numpy())

    cases = []
    for distance, i in zip(distances[0], indices[0], strict=True):
        row = base.iloc[i]
        cases.append(
            {
                # Other customers' memos are not evidence about this transaction.
                **_summary(row, include_memo=False),
                "distance": _round(distance, 3),
                "riskshield_probability": _round(row["fraud_probability"], 3),
                "riskshield_decision": row["decision"],
                "outcome": "confirmed_fraud" if row["fraud_label"] == 1 else "legitimate",
            }
        )
    fraud = sum(c["outcome"] == "confirmed_fraud" for c in cases)
    result.update(
        cases=cases,
        fraud_among_similar=f"{fraud} of {len(cases)}",
        legitimate_among_similar=f"{len(cases) - fraud} of {len(cases)}",
    )
    return result


def _score_payload(row: pd.Series) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for field in SCORE_FIELDS:
        value = row[field]
        if field == "new_device":
            value = bool(value)
        elif field in INT_FIELDS:
            value = int(value)
        elif isinstance(value, np.floating):
            value = float(value)
        payload[field] = value
    return payload


def explain_score(
    store: TransactionStore,
    transaction_id: str,
    settings: Settings,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """riskshield-ml's score, decision and reason codes, with plain-English reasons.

    Calls the live riskshield-ml API when RISKSHIELD_URL is set; otherwise returns the
    score recorded in the data snapshot.
    """
    txn = store.get(transaction_id)
    if settings.riskshield_url:
        own_client = client is None
        client = client or httpx.Client(timeout=settings.request_timeout_s)
        try:
            response = client.post(
                f"{settings.riskshield_url.rstrip('/')}/score",
                json=_score_payload(txn),
                headers={"X-API-Key": settings.riskshield_api_key or ""},
            )
        except httpx.HTTPError as error:
            raise RuntimeError(f"riskshield-ml API unreachable: {error}") from error
        finally:
            if own_client:
                client.close()
        if response.status_code != 200:
            raise RuntimeError(f"riskshield-ml API returned HTTP {response.status_code}")
        body = response.json()
        probability, decision = body["fraud_probability"], body["decision"]
        codes, source = list(body["reason_codes"]), "riskshield-ml API"
    else:
        probability, decision = float(txn["fraud_probability"]), txn["decision"]
        codes = [c for c in str(txn["reason_codes"]).split("|") if c]
        source = "data snapshot"
    return {
        "transaction_id": transaction_id,
        "fraud_probability": _round(probability, 3),
        "decision": decision,
        "reason_codes": codes,
        "reasons": [REASON_TEXT.get(c, c.replace("_", " ").capitalize()) for c in codes],
        "source": source,
    }


def merchant_profile(
    store: TransactionStore, transaction_id: str, settings: Settings
) -> dict[str, Any]:
    """The merchant's history: volume, known fraud rate, and how it compares overall."""
    txn = store.get(transaction_id)
    cutoff = _known_cutoff(txn["ts"], settings)
    prior = store.merchant_history(txn["merchant_id"], txn["ts"])
    known = prior[prior["ts"] < cutoff]
    all_fraud, all_known = store.known_outcome_rate(cutoff)
    result: dict[str, Any] = {
        "merchant_id": txn["merchant_id"],
        "merchant_category": txn["merchant_category"],
        "merchant_risk_score": _round(txn["merchant_risk"], 3),
        "prior_transactions": len(prior),
        "outcomes_known_for": len(known),
        "overall_fraud_rate": _round(all_fraud / all_known, 4) if all_known else None,
    }
    if known.empty:
        result["note"] = "No outcomes known yet for this merchant."
        return result
    fraud = int(known["fraud_label"].sum())
    result.update(confirmed_fraud=fraud, merchant_fraud_rate=_round(fraud / len(known), 4))
    return result
