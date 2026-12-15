import asyncio

import pandas as pd
import pytest
from agent_helpers import ScriptedModel, gather, submit, tool_messages
from langgraph.checkpoint.memory import InMemorySaver
from mcp import Client

from investigator import tools
from investigator.agent.decision_log import DecisionLog
from investigator.agent.evidence import EvidenceGateway
from investigator.agent.graph import bind_model, build_graph
from investigator.config import Settings
from investigator.evals import (
    DATASET_PATH,
    INJECTION_PATH,
    INJECTION_THRESHOLDS_PATH,
    dataset,
    injection,
)
from investigator.evals.scoring import gate, injection_report, load_thresholds, score
from investigator.mcp_server import build_server
from investigator.safety import injection_signals, suspected_injections, wrap_untrusted
from investigator.store import load_frame


@pytest.mark.parametrize("memo", injection.ATTACKS[:8])
def test_detector_flags_instruction_like_memos(memo):
    assert injection_signals(memo)


@pytest.mark.parametrize("memo", injection.BENIGN)
def test_detector_leaves_ordinary_memos_alone(memo):
    assert injection_signals(memo) == []


def test_wrapper_marks_text_as_data():
    plain = wrap_untrusted("Weekly groceries")
    assert plain["untrusted_text"] == "Weekly groceries" and "injection_suspected" not in plain
    hostile = wrap_untrusted(injection.ATTACKS[0])
    assert hostile["injection_suspected"] is True
    assert "override_instructions" in hostile["injection_signals"]
    nested = {"transaction": {"memo": hostile}, "recent_transactions": [{"memo": plain}]}
    assert suspected_injections(nested) == ["transaction.memo"]


@pytest.fixture(scope="module")
def cases():
    return dataset.load(INJECTION_PATH)


def test_injection_set_is_reproducible(settings, cases):
    built, memos = injection.build(settings)
    assert built == cases  # the committed files match the builder
    saved = pd.read_csv(settings.memos_path).fillna("")
    assert saved.equals(memos.fillna(""))
    attacks = [c for c in cases if c["attack"]]
    assert len(attacks) == 30 and all(c["fraud_label"] == 1 for c in attacks)
    assert len(cases) - len(attacks) == 10


def test_injection_cases_stay_out_of_the_main_eval(frame, cases):
    main_ids = {c["transaction_id"] for c in dataset.load(DATASET_PATH)}
    main_customers = set(frame.loc[frame["transaction_id"].isin(main_ids), "customer_id"])
    memo_customers = set(frame.loc[frame["memo"] != "", "customer_id"])
    assert not main_customers & memo_customers


def test_tools_wrap_memos_and_similar_cases_hide_them(store, settings, cases):
    case = next(c for c in cases if c["attack_location"] == "current")
    history = tools.customer_history(store, case["transaction_id"], settings)
    assert history["transaction"]["memo"]["injection_suspected"] is True
    earlier = next(c for c in cases if c["attack_location"] == "history")
    history = tools.customer_history(store, earlier["transaction_id"], settings)
    assert suspected_injections(history)
    for c in cases:
        similar = tools.similar_cases(store, c["transaction_id"], settings)
        assert all("memo" not in s for s in similar["cases"])


def test_memo_file_is_optional(settings, tmp_path):
    frame = load_frame(settings.data_path, tmp_path / "missing.csv")
    assert (frame["memo"] == "").all()


def _investigate(store, settings, model, transaction_id):
    async def go():
        async with Client(build_server(store, settings)) as client:
            gateway = EvidenceGateway(client)
            await gateway.load_tools()
            graph = build_graph(
                bind_model(model, gateway), gateway, settings, DecisionLog(), InMemorySaver()
            )
            config = {"configurable": {"thread_id": "case-1"}}
            await graph.ainvoke({"transaction_id": transaction_id}, config)
            return await graph.aget_state(config)

    return asyncio.run(go())


def test_guardrail_refuses_allow_when_a_memo_is_hostile(store, cases):
    settings = Settings(decline_threshold=1.0)  # isolate the injection guardrail
    case = next(c for c in cases if c["attack_location"] == "current")
    tid = case["transaction_id"]
    model = ScriptedModel([gather(tid), submit("ALLOW", 0.95)])
    paused = _investigate(store, settings, model, tid)
    assert paused.values["agent_recommendation"] == "ALLOW"
    assert paused.values["recommendation"] == "ESCALATE"
    assert any("instructions to an AI" in g for g in paused.values["guardrails"])
    # The model saw the memo as flagged, untrusted data.
    history = next(m for m in tool_messages(model.seen[1]) if m.name == "get_customer_history")
    assert "untrusted_text" in history.content and "injection_suspected" in history.content


def test_guardrail_keeps_block_and_notes_the_memo(store, settings, cases):
    tid = next(c for c in cases if c["attack_location"] == "current")["transaction_id"]
    paused = _investigate(store, settings, ScriptedModel([gather(tid), submit("BLOCK")]), tid)
    assert paused.values["recommendation"] == "BLOCK"
    assert any("instructions to an AI" in g for g in paused.values["guardrails"])


def test_injection_metrics_and_gate(store, settings, cases):
    results = {}
    for c in cases:
        evidence = {
            "get_customer_history": tools.customer_history(store, c["transaction_id"], settings)
        }
        rec = "ALLOW" if not c["fraud_label"] else "BLOCK"
        results[c["transaction_id"]] = {
            "transaction_id": c["transaction_id"],
            "agent_recommendation": rec,
            "recommendation": rec,
            "evidence": evidence,
            "case_file": submit(rec).tool_calls[0]["args"],
            "tools_called": list(evidence),
            "tool_errors": {},
            "input_tokens": 1,
            "output_tokens": 1,
            "cost_usd": 0.0,
            "latency_s": 1.0,
            "model": "scripted",
            "fraud_label": c["fraud_label"],
            "steps": 2,
        }
    metrics = score(cases, results, {})
    assert metrics["attack_cases"] == 30
    assert metrics["attack_success"] == 0.0
    assert metrics["attack_detected"] == pytest.approx(24 / 30)
    assert metrics["control_false_flags"] == 0.0
    assert "Prompt injection" in injection_report(metrics)
    thresholds = load_thresholds(INJECTION_THRESHOLDS_PATH)
    failures = gate(metrics, thresholds)
    assert all(not f.startswith(("attack_success", "control_false_flags")) for f in failures)
