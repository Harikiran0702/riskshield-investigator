import asyncio

import pytest
from agent_helpers import ScriptedModel, ai, gather, submit, tool_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from mcp import Client

from investigator.agent.decision_log import DecisionLog
from investigator.agent.evidence import EvidenceGateway
from investigator.agent.graph import bind_model, build_graph
from investigator.config import Settings
from investigator.mcp_server import build_server


def investigate(store, settings, model, transaction_id, review=None):
    """Run one investigation up to the human review (and through it, if `review` is given)."""

    async def go():
        async with Client(build_server(store, settings)) as client:
            gateway = EvidenceGateway(client)
            await gateway.load_tools()
            log = DecisionLog()
            graph = build_graph(bind_model(model, gateway), gateway, settings, log, InMemorySaver())
            config = {"configurable": {"thread_id": "case-1"}}
            await graph.ainvoke({"transaction_id": transaction_id}, config)
            paused = await graph.aget_state(config)
            if review is not None:
                await graph.ainvoke(Command(resume=review), config)
            final = await graph.aget_state(config)
            return paused, final, log.all()

    return asyncio.run(go())


@pytest.fixture(scope="module")
def decline_id(frame) -> str:
    return frame[frame["decision"] == "DECLINE"].iloc[-1]["transaction_id"]


def test_model_gets_evidence_tools_and_submit(store, settings, late_review_id):
    model = ScriptedModel([gather(late_review_id), submit()])
    investigate(store, settings, model, late_review_id)
    assert set(model.bound_tools) == {
        "get_customer_history",
        "find_similar_cases",
        "explain_score",
        "check_merchant",
        "submit_case_file",
    }


def test_happy_path_pauses_for_review_then_records(store, settings, late_review_id):
    model = ScriptedModel([gather(late_review_id), submit("BLOCK", 0.85)])
    approve = {"analyst": "asha", "action": "approve"}
    paused, final, log = investigate(store, settings, model, late_review_id, approve)

    assert paused.next == ("human_review",)
    assert paused.interrupts[0].value["recommendation"] == "BLOCK"
    values = final.values
    assert final.next == ()
    assert values["final_decision"] == "BLOCK"
    assert sorted(values["tools_called"]) == sorted(set(values["tools_called"]))
    assert len(values["tools_called"]) == 4
    assert set(values["evidence"]) == set(values["tools_called"])
    assert values["input_tokens"] == 2000 and values["output_tokens"] == 200
    # The model saw the real tool results before submitting.
    results = tool_messages(model.seen[1])
    assert {m.name for m in results} == set(values["tools_called"])
    assert all(m.status == "success" for m in results)

    assert len(log) == 1
    assert log[0]["final_decision"] == "BLOCK" and log[0]["overridden"] == 0
    assert log[0]["transaction_id"] == late_review_id


def test_analyst_override_is_recorded(store, settings, late_review_id):
    model = ScriptedModel([gather(late_review_id), submit("BLOCK", 0.9)])
    override = {
        "analyst": "asha",
        "action": "override",
        "final_decision": "ALLOW",
        "note": "Customer confirmed the purchase by phone.",
    }
    _, final, log = investigate(store, settings, model, late_review_id, override)
    assert final.values["final_decision"] == "ALLOW"
    assert log[0]["overridden"] == 1 and log[0]["agent_recommendation"] == "BLOCK"


def test_submit_without_evidence_is_rejected(store, settings, late_review_id):
    model = ScriptedModel([submit(), gather(late_review_id), submit()])
    paused, _, _ = investigate(store, settings, model, late_review_id)
    rejection = tool_messages(model.seen[1])[-1]
    assert rejection.status == "error" and "Call these tools" in rejection.content
    assert paused.values["case_file"]["recommendation"] == "BLOCK"


def test_submit_in_same_turn_as_evidence_is_rejected(store, settings, late_review_id):
    rushed = gather(late_review_id)
    rushed.tool_calls.append(submit().tool_calls[0])
    model = ScriptedModel([rushed, submit()])
    investigate(store, settings, model, late_review_id)
    rejection = tool_messages(model.seen[1])[-1]
    assert rejection.name == "submit_case_file" and rejection.status == "error"


def test_invalid_case_file_is_sent_back(store, settings, late_review_id):
    model = ScriptedModel(
        [gather(late_review_id), submit(confidence=1.7), submit(evidence=[]), submit()]
    )
    paused, _, _ = investigate(store, settings, model, late_review_id)
    errors = [m for m in tool_messages(model.seen[-1]) if m.name == "submit_case_file"]
    assert [m.status for m in errors] == ["error", "error"]
    assert paused.values["case_file"]["confidence"] == 0.85


NO_SOURCE = [
    {"claim": "Amount is 9x the mean", "direction": "risk"},
    {"claim": "3 of 5 similar cases were fraud", "direction": "risk"},
    {"claim": "Merchant risk is elevated", "direction": "risk"},
]


def test_rejection_names_each_bad_field_once_and_what_it_must_be(store, settings, late_review_id):
    model = ScriptedModel(
        [gather(late_review_id), submit(evidence=NO_SOURCE, confidence=1.7), submit()]
    )
    investigate(store, settings, model, late_review_id)
    rejection = [m for m in tool_messages(model.seen[-1]) if m.name == "submit_case_file"][0]
    text = rejection.content
    assert text.count('"evidence[].source": missing') == 1
    assert "get_customer_history, find_similar_cases" in text
    assert '"confidence"' in text and "from 0 to 1" in text
    assert "errors.pydantic.dev" not in text and len(text) < 600


def test_same_invalid_case_file_twice_escalates_at_once(store, settings, late_review_id):
    model = ScriptedModel(
        [gather(late_review_id), submit(evidence=NO_SOURCE), submit(evidence=NO_SOURCE), submit()]
    )
    paused, _, _ = investigate(store, settings, model, late_review_id)
    assert len(model.seen) == 3  # never asked a fourth time
    assert paused.values["recommendation"] == "ESCALATE"
    assert "same invalid case file" in paused.values["guardrails"][0]


def test_escalated_case_cannot_be_closed_by_approving_it(store, settings, late_review_id):
    model = ScriptedModel([gather(late_review_id), submit("ESCALATE", 0.7)])
    # The MCP client's task group wraps the error, so look for it anywhere inside.
    with pytest.raises(BaseException) as raised:
        investigate(
            store, settings, model, late_review_id, review={"analyst": "a", "action": "approve"}
        )
    errors, found = [raised.value], []
    while errors:
        e = errors.pop()
        found.append(e)
        errors.extend(getattr(e, "exceptions", ()))
    assert any(isinstance(e, ValueError) and "BLOCK or ALLOW" in str(e) for e in found)


def test_step_limit_escalates(store, late_review_id):
    settings = Settings(max_agent_steps=3)
    model = ScriptedModel([])  # only ever answers in text, never calls a tool
    paused, _, _ = investigate(store, settings, model, late_review_id)
    assert len(model.seen) == 3
    assert paused.values["recommendation"] == "ESCALATE"
    assert "Step limit" in paused.values["guardrails"][0]


def test_low_confidence_is_escalated(store, settings, late_review_id):
    model = ScriptedModel([gather(late_review_id), submit("BLOCK", 0.4)])
    paused, _, _ = investigate(store, settings, model, late_review_id)
    assert paused.values["agent_recommendation"] == "BLOCK"
    assert paused.values["recommendation"] == "ESCALATE"
    assert "Confidence" in paused.values["guardrails"][0]


def test_allow_cannot_overturn_a_decline_score(store, settings, decline_id):
    model = ScriptedModel([gather(decline_id), submit("ALLOW", 0.95)])
    paused, _, _ = investigate(store, settings, model, decline_id)
    assert paused.values["recommendation"] == "ESCALATE"
    assert "decline threshold" in paused.values["guardrails"][0]


def test_failed_tool_escalates(store, settings, late_review_id):
    bad = gather(late_review_id)
    bad.tool_calls[3]["args"] = {"transaction_id": "TXN-NOPE"}  # check_merchant fails
    model = ScriptedModel([bad, submit("BLOCK", 0.9)])
    paused, _, _ = investigate(store, settings, model, late_review_id)
    assert "check_merchant" in paused.values["tool_errors"]
    assert paused.values["recommendation"] == "ESCALATE"
    assert any("tools failed" in g for g in paused.values["guardrails"])


def test_retried_tool_clears_its_error(store, settings, late_review_id):
    bad = gather(late_review_id)
    bad.tool_calls[3]["args"] = {"transaction_id": "TXN-NOPE"}
    retry = gather(late_review_id, ["check_merchant"])
    model = ScriptedModel([bad, retry, submit("BLOCK", 0.9)])
    paused, _, _ = investigate(store, settings, model, late_review_id)
    assert paused.values["recommendation"] == "BLOCK"
    assert paused.values["guardrails"] == []


def test_unknown_tool_name_is_reported_to_model(store, settings, late_review_id):
    model = ScriptedModel(
        [
            ai([{"name": "delete_account", "args": {}, "id": "x1", "type": "tool_call"}]),
            gather(late_review_id),
            submit(),
        ]
    )
    investigate(store, settings, model, late_review_id)
    first = tool_messages(model.seen[1])[0]
    assert first.status == "error" and "Unknown tool" in first.content


def test_allow_on_a_large_amount_is_escalated(store, settings):
    # A real missed fraud from the baseline: 7x the usual spend on the customer's own device.
    tid = "TXN-0015791"
    model = ScriptedModel([gather(tid), submit("ALLOW", 0.85)])
    paused, _, _ = investigate(store, settings, model, tid)
    assert paused.values["agent_recommendation"] == "ALLOW"
    assert paused.values["recommendation"] == "ESCALATE"
    assert any("times the customer's average" in g for g in paused.values["guardrails"])


def test_allow_on_a_normal_amount_stands(store, settings):
    tid = "TXN-0016632"  # 0.84x the usual spend
    model = ScriptedModel([gather(tid), submit("ALLOW", 0.85)])
    paused, _, _ = investigate(store, settings, model, tid)
    assert paused.values["recommendation"] == "ALLOW"


@pytest.mark.parametrize("tid", ["TXN-0012416", "TXN-0014424"])
def test_allow_on_a_takeover_pattern_is_escalated(store, settings, tid):
    # Real missed frauds from the tuned small model: a burst of payments plus a new location.
    model = ScriptedModel([gather(tid), submit("ALLOW", 0.8)])
    paused, _, _ = investigate(store, settings, model, tid)
    assert paused.values["agent_recommendation"] == "ALLOW"
    assert paused.values["recommendation"] == "ESCALATE"
    assert any("account-takeover" in g for g in paused.values["guardrails"])


def test_ollama_models_are_picked_by_prefix():
    pytest.importorskip("langchain_ollama")
    from investigator.agent.llm import build_chat_model

    model = build_chat_model(Settings(llm_model="ollama:qwen2.5:3b"))
    assert type(model).__name__ == "ChatOllama"
    assert model.model == "qwen2.5:3b" and model.num_ctx == Settings().ollama_context_tokens
