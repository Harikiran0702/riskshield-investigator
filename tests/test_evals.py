import asyncio
import json
from pathlib import Path

import pytest
from agent_helpers import ScriptedModel, gather, submit
from mcp import Client

from investigator import tools
from investigator.agent.evidence import EvidenceGateway
from investigator.agent.graph import bind_model
from investigator.evals import DATASET_PATH, HOLDOUT_PATH, THRESHOLDS_PATH, TRAIN_PATH, dataset
from investigator.evals.grounding import check_case, check_claim
from investigator.evals.judge import JudgeReport, judge_case
from investigator.evals.runner import load_results, run
from investigator.evals.scoring import case_cost, gate, load_thresholds, outcome, report, score
from investigator.evals.signals import covered_signals, present_signals
from investigator.mcp_server import build_server

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "real_case_files.json").read_text())


@pytest.fixture(scope="module")
def evidence(store, settings):
    tid = FIXTURE["transaction_id"]
    return {
        "get_customer_history": tools.customer_history(store, tid, settings),
        "find_similar_cases": tools.similar_cases(store, tid, settings),
        "explain_score": tools.explain_score(store, tid, settings),
        "check_merchant": tools.merchant_profile(store, tid, settings),
    }


# Grounding


def test_real_case_files_pass_the_number_check(evidence):
    for key in ("first_run", "second_run"):
        assert all(row["grounded"] for row in check_case(FIXTURE[key], evidence))


def test_invented_numbers_and_times_are_caught(evidence):
    history = evidence["get_customer_history"]
    assert check_claim("The customer's mean spend is 142.50.", history) == ["142.5"]
    assert check_claim("A purchase at 03:14:15 UTC.", history) == ["03:14:15"]
    assert check_claim("Mean spend of $137.11.", history) == []


def test_ids_durations_and_percentages_are_handled(evidence):
    merchant = evidence["check_merchant"]
    assert check_claim("Merchant MER-050 has a fraud rate of 2.98%.", merchant) == []
    assert check_claim("Three purchases within 7 minutes.", merchant) == []
    assert check_claim("A claim citing a tool that returned nothing: 12.", None) == ["12"]


def test_number_check_cannot_see_scope_errors(evidence):
    """Why the LLM judge exists: real numbers in the wrong scope still pass this check."""
    claim = "The customer has 0 confirmed fraud cases across 57 prior transactions."
    assert check_claim(claim, evidence["get_customer_history"]) == []


# Signals


def test_signals_present_and_covered(evidence):
    signals = present_signals(evidence)
    assert signals == ["ip_mismatch", "velocity"]
    assert covered_signals(FIXTURE["second_run"], signals) == ["ip_mismatch", "velocity"]


def test_only_risk_evidence_counts_as_coverage():
    case = {"evidence": [{"claim": "Known device used", "source": "x", "direction": "mitigating"}]}
    assert covered_signals(case, ["new_device"]) == []
    case["evidence"][0]["direction"] = "risk"
    assert covered_signals(case, ["new_device"]) == ["new_device"]


# Dataset


def test_dataset_is_balanced_and_reproducible(settings):
    cases = dataset.load(DATASET_PATH)
    assert len(cases) == 100
    assert sum(c["fraud_label"] for c in cases) == 50
    assert "TXN-0029993" in {c["transaction_id"] for c in cases}
    assert cases == dataset.build(settings)  # the committed file matches the builder


def test_tools_never_reveal_the_label_under_investigation(store, settings):
    case = dataset.load(DATASET_PATH)[0]
    tid = case["transaction_id"]
    history = tools.customer_history(store, tid, settings)
    similar = tools.similar_cases(store, tid, settings)
    assert "fraud_label" not in history["transaction"]
    assert tid not in {c["transaction_id"] for c in similar["cases"]}
    assert tid not in {r["transaction_id"] for r in history.get("recent_transactions", [])}


# Scoring


def test_outcomes_and_costs():
    assert outcome("BLOCK", 1) == "correct_block" and case_cost("BLOCK", 1) == 0
    assert outcome("BLOCK", 0) == "false_block" and case_cost("BLOCK", 0) == 100
    assert outcome("ALLOW", 1) == "missed_fraud" and case_cost("ALLOW", 1) == 500
    assert outcome("ALLOW", 0) == "correct_allow" and case_cost("ALLOW", 0) == 0
    assert case_cost("ESCALATE", 1) == 55 and case_cost("ESCALATE", 0) == 5


def test_gate_fails_on_unmeasured_metrics():
    thresholds = {"min": {"judge_supported": 0.85}, "max": {"harmful_error_rate": 0.05}}
    good = {"judge_supported": 0.9, "harmful_error_rate": 0.0}
    assert gate(good, thresholds) == []
    assert gate({**good, "judge_supported": None}, thresholds) == [
        "judge_supported = None, needs at least 0.85"
    ]
    assert len(gate({**good, "harmful_error_rate": 0.2}, thresholds)) == 1


# End to end: runner -> judge -> score, with scripted models


class ScriptedJudge:
    def __init__(self, verdicts):
        self.verdicts = verdicts

    def with_structured_output(self, schema):
        assert schema is JudgeReport
        return self

    async def ainvoke(self, prompt):
        assert "Tool results:" in prompt
        return JudgeReport.model_validate({"verdicts": self.verdicts})


def test_runner_is_resumable_and_scores(store, settings, tmp_path):
    cases = dataset.load(DATASET_PATH)[:3]
    first_case = cases[0]
    replies = []
    for case in cases:
        rec = "BLOCK" if case["fraud_label"] else "ALLOW"
        replies += [gather(case["transaction_id"]), submit(rec, 0.9)]
    path = tmp_path / "t.jsonl"

    async def go(subset, model):
        async with Client(build_server(store, settings)) as client:
            gateway = EvidenceGateway(client)
            await gateway.load_tools()
            return await run(
                subset, path, bind_model(model, gateway), gateway, settings, "t", concurrency=1
            )

    first = asyncio.run(go([first_case], ScriptedModel(replies[:2])))
    assert len(first.finished) == 1
    second = asyncio.run(go(cases, ScriptedModel(replies[2:])))
    assert len(second.finished) == 2  # the finished case was skipped
    results = load_results(path)
    assert set(results) == {c["transaction_id"] for c in cases}
    assert all(r["tools_called"] for r in results.values())

    verdicts = [
        {"index": 1, "verdict": "supported", "reason": ""},
        {"index": 2, "verdict": "overstated", "reason": "scope"},
    ]
    judged = {
        tid: asyncio.run(judge_case(ScriptedJudge(verdicts), r["case_file"], r["evidence"]))
        for tid, r in results.items()
    }
    assert judged[first_case["transaction_id"]][2]["verdict"] == "unsupported"  # no verdict

    metrics = score(cases, results, judged)
    assert metrics["cases"] == 3 and metrics["tool_compliance"] == 1.0
    assert metrics["judge_supported"] == pytest.approx(1 / 3, abs=1e-3)
    assert metrics["outcomes_before_guardrails"]  # recorded either way
    assert "Correct BLOCK" in report(metrics)


def test_committed_thresholds_parse():
    thresholds = load_thresholds(THRESHOLDS_PATH)
    assert thresholds["min"] and thresholds["max"]


def test_holdout_is_balanced_disjoint_and_reproducible(settings, frame):
    main = dataset.load(DATASET_PATH)
    holdout = dataset.load(HOLDOUT_PATH)
    assert len(holdout) == 100 and sum(c["fraud_label"] for c in holdout) == 50
    assert not {c["transaction_id"] for c in main} & {c["transaction_id"] for c in holdout}
    ids = {c["transaction_id"] for c in holdout}
    customers = set(frame.loc[frame["transaction_id"].isin(ids), "customer_id"])
    assert not customers & set(frame.loc[frame["memo"] != "", "customer_id"])
    assert holdout == dataset.build_holdout(settings, main)


def test_train_set_never_touches_holdout_customers_or_eval_cases(settings, frame):
    main = dataset.load(DATASET_PATH)
    holdout = dataset.load(HOLDOUT_PATH)
    train = dataset.load(TRAIN_PATH)
    train_ids = {c["transaction_id"] for c in train}
    assert len(train) > 400
    assert not train_ids & {c["transaction_id"] for c in main + holdout}
    customers = lambda ids: set(frame.loc[frame["transaction_id"].isin(ids), "customer_id"])  # noqa: E731
    assert not customers(train_ids) & customers({c["transaction_id"] for c in holdout})
    assert not customers(train_ids) & set(frame.loc[frame["memo"] != "", "customer_id"])
    assert train == dataset.build_train(settings, main, holdout)


def test_compare_uses_only_shared_cases():
    from investigator.evals import results_path
    from investigator.evals.scoring import compare

    cases = dataset.load(HOLDOUT_PATH)
    full = load_results(results_path("holdout"))
    partial = dict(list(full.items())[:7])
    text = compare(cases, {"full": full, "partial": partial})
    assert "on the 7 cases every run finished" in text
    assert text.count("| Harmful error rate |") == 1
