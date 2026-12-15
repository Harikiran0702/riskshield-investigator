import json

import httpx
import pytest

from investigator import tools
from investigator.config import Settings
from investigator.store import SECONDS_PER_DAY


def test_customer_history_summary(store, settings, late_review_id):
    result = tools.customer_history(store, late_review_id, settings)
    txn = store.get(late_review_id)
    history = store.customer_history(txn["customer_id"], txn["ts"], settings.history_limit)
    assert result["transactions_considered"] == len(history) <= settings.history_limit
    assert result["prior_transactions_total"] >= result["transactions_considered"]
    assert result["amount_mean"] == round(history["transaction_amount"].mean(), 2)
    assert result["comparison"]["device_seen_before"] == (
        txn["device_id"] in set(history["device_id"])
    )
    assert len(result["recent_transactions"]) == min(5, len(history))
    json.dumps(result)  # must be JSON-serialisable for MCP


def test_customer_history_respects_label_delay(store, late_review_id):
    txn = store.get(late_review_id)
    history = store.customer_history(txn["customer_id"], txn["ts"], 30)
    cutoff = txn["ts"] - 7 * SECONDS_PER_DAY
    expected = int(history.loc[history["ts"] < cutoff, "fraud_label"].sum())
    result = tools.customer_history(store, late_review_id, Settings())
    assert result["confirmed_fraud_in_history"] == expected
    # With an enormous delay, no outcome is known yet.
    blind = tools.customer_history(store, late_review_id, Settings(label_delay_days=10_000))
    assert blind["outcomes_known_for"] == 0 and blind["confirmed_fraud_in_history"] == 0


def test_first_transaction_has_no_history(store, settings, first_id):
    result = tools.customer_history(store, first_id, settings)
    assert result["transactions_considered"] == 0 and "note" in result


def test_similar_cases_only_known_flagged_past(store, settings, late_review_id):
    result = tools.similar_cases(store, late_review_id, settings)
    txn = store.get(late_review_id)
    cutoff = txn["ts"] - settings.label_delay_days * SECONDS_PER_DAY
    assert len(result["cases"]) == settings.similar_cases_k
    for case in result["cases"]:
        past = store.get(case["transaction_id"])
        assert past["ts"] < cutoff
        assert case["riskshield_decision"] in {"REVIEW", "DECLINE"}
        assert case["transaction_id"] != late_review_id
    distances = [c["distance"] for c in result["cases"]]
    assert distances == sorted(distances)
    fraud = sum(c["outcome"] == "confirmed_fraud" for c in result["cases"])
    assert result["fraud_among_similar"] == f"{fraud} of {len(result['cases'])}"
    assert result == tools.similar_cases(store, late_review_id, settings)  # deterministic


def test_similar_cases_without_known_outcomes(store, settings, first_id):
    result = tools.similar_cases(store, first_id, settings)
    assert result["cases"] == [] and result["case_base_size"] == 0


def test_explain_score_from_snapshot(store, settings, late_review_id):
    result = tools.explain_score(store, late_review_id, settings)
    assert result["source"] == "data snapshot"
    assert result["decision"] == "REVIEW"
    assert result["reason_codes"] and len(result["reasons"]) == len(result["reason_codes"])
    assert all(not r.isupper() for r in result["reasons"])  # plain English, not codes


def _api(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_explain_score_calls_riskshield_api(store, late_review_id):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"], seen["key"] = str(request.url), request.headers["X-API-Key"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"fraud_probability": 0.71, "decision": "DECLINE", "reason_codes": ["NEW_DEVICE"]},
        )

    settings = Settings(riskshield_url="http://scorer:8000/", riskshield_api_key="k")
    result = tools.explain_score(store, late_review_id, settings, _api(handler))
    assert seen["url"] == "http://scorer:8000/score" and seen["key"] == "k"
    assert seen["body"]["transaction_id"] == late_review_id
    assert set(seen["body"]) == set(tools.SCORE_FIELDS)
    assert isinstance(seen["body"]["new_device"], bool)
    assert result["decision"] == "DECLINE" and result["source"] == "riskshield-ml API"
    assert result["reasons"] == ["Device not seen before for this customer"]


def test_explain_score_api_errors(store, late_review_id):
    settings = Settings(riskshield_url="http://scorer:8000", riskshield_api_key="bad")
    with pytest.raises(RuntimeError, match="HTTP 401"):
        tools.explain_score(store, late_review_id, settings, _api(lambda r: httpx.Response(401)))

    def down(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(RuntimeError, match="unreachable"):
        tools.explain_score(store, late_review_id, settings, _api(down))


def test_merchant_profile_uses_known_outcomes_only(store, settings, late_review_id):
    result = tools.merchant_profile(store, late_review_id, settings)
    txn = store.get(late_review_id)
    prior = store.merchant_history(txn["merchant_id"], txn["ts"])
    known = prior[prior["ts"] < txn["ts"] - 7 * SECONDS_PER_DAY]
    assert result["prior_transactions"] == len(prior)
    assert result["outcomes_known_for"] == len(known)
    assert result["merchant_fraud_rate"] == round(known["fraud_label"].mean(), 4)
    assert 0 < result["overall_fraud_rate"] < 0.1


def test_customer_history_states_its_window(store, settings, late_review_id):
    result = tools.customer_history(store, late_review_id, settings)
    window, outcomes = result["notes"]
    assert f"last {result['transactions_considered']} transactions" in window
    assert f"out of {result['prior_transactions_total']}" in window
    assert f"known for {result['outcomes_known_for']} of those" in outcomes
