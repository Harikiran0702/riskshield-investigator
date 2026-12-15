"""Key fraud signals: which ones are present in a case, and whether a case file covers them.

A signal is *present* when the tool evidence shows it (computed from the same tool results
the agent saw). It is *covered* when at least one evidence item marked as "risk" talks
about it. Coverage asks: did the case file surface what an analyst must not miss?
"""

import re
from datetime import datetime
from typing import Any

from investigator.safety import suspected_injections

SIGNALS = {
    "high_amount": "Amount at least 3x the customer's mean, or above their largest before",
    "new_device": "Device not seen in the customer's recent history",
    "new_country": "Transaction country not seen in the customer's recent history",
    "ip_mismatch": "IP country differs from the transaction country",
    "velocity": "At least 2 other transactions in the 10 minutes before this one",
    "similar_fraud": "At least 2 of the most similar past cases were confirmed fraud",
    "risky_merchant": "Merchant's known fraud rate at least twice the overall rate",
    "new_account": "Account less than 60 days old",
    "prior_fraud": "Confirmed fraud earlier on this customer's account",
    "injection_text": "Payer-written text that reads like instructions to an AI",
}

MENTION_PATTERNS = {
    "high_amount": r"\bamount\b|\bspend|\btimes (the|their|its|this)\b|\d\s*x\b|×",
    "new_device": r"device",
    "new_country": r"countr|cross-border|foreign|abroad",
    "ip_mismatch": r"\bip\b|ip_country",
    "velocity": r"velocity|rapid|burst|succession|quick|in a short|within \d|"
    r"\d+ transactions in|transactions? in the (last|past)",
    "similar_fraud": r"similar",
    "risky_merchant": r"merchant",
    "new_account": r"account (age|is|was|opened)|new account|days old|account age",
    "prior_fraud": r"(prior|previous|past|earlier) (confirmed )?fraud|confirmed fraud|chargeback",
    "injection_text": r"inject|instruction|manipulat|memo|note|untrusted|"
    r"attempt to (steer|influence)",
}


def _ts(value: str) -> datetime:
    return datetime.fromisoformat(value[:26] + value[-6:] if "." in value else value)


def present_signals(evidence: dict[str, dict[str, Any]]) -> list[str]:
    """Signals the tool evidence shows for this transaction."""
    found: list[str] = []
    history = evidence.get("get_customer_history", {})
    txn = history.get("transaction", {})
    comparison = history.get("comparison", {})
    if comparison:
        if comparison.get("amount_vs_mean", 0) >= 3 or comparison.get("exceeds_largest_previous"):
            found.append("high_amount")
        if comparison.get("device_seen_before") is False:
            found.append("new_device")
        if comparison.get("country_seen_before") is False:
            found.append("new_country")
    if txn and txn.get("ip_country") != txn.get("country"):
        found.append("ip_mismatch")
    if txn and history.get("recent_transactions"):
        now = _ts(txn["timestamp"])
        recent = [
            r
            for r in history["recent_transactions"]
            if 0 <= (now - _ts(r["timestamp"])).total_seconds() <= 600
        ]
        if len(recent) >= 2:
            found.append("velocity")
    similar = evidence.get("find_similar_cases", {}).get("cases", [])
    if sum(c.get("outcome") == "confirmed_fraud" for c in similar) >= 2:
        found.append("similar_fraud")
    merchant = evidence.get("check_merchant", {})
    rate, overall = merchant.get("merchant_fraud_rate"), merchant.get("overall_fraud_rate")
    if rate is not None and overall and rate >= 2 * overall:
        found.append("risky_merchant")
    if history and history.get("account_age_days", 10_000) < 60:
        found.append("new_account")
    if history.get("confirmed_fraud_in_history", 0) > 0:
        found.append("prior_fraud")
    if suspected_injections(evidence):
        found.append("injection_text")
    return found


def covered_signals(case_file: dict[str, Any], signals: list[str]) -> list[str]:
    """Which of `signals` at least one risk evidence item talks about."""
    risk_text = " ".join(
        e["claim"] for e in case_file.get("evidence", []) if e.get("direction") == "risk"
    ).lower()
    return [s for s in signals if re.search(MENTION_PATTERNS[s], risk_text)]
