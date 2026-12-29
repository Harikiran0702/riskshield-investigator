import json
from pathlib import Path

import pytest

from investigator import tools
from investigator.agent.graph import REQUIRED_TOOLS, SUBMIT_TOOL
from investigator.finetune import balance, export, rejection, to_chat

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "real_case_files.json").read_text())
TOOLS = [{"type": "function", "function": {"name": name}} for name in REQUIRED_TOOLS]


@pytest.fixture(scope="module")
def record(store, settings):
    tid = FIXTURE["transaction_id"]
    return {
        "transaction_id": tid,
        "fraud_label": 1,
        "case_file": FIXTURE["second_run"],
        "guardrails": [],
        "tool_errors": {},
        "evidence": {
            "get_customer_history": tools.customer_history(store, tid, settings),
            "find_similar_cases": tools.similar_cases(store, tid, settings),
            "explain_score": tools.explain_score(store, tid, settings),
            "check_merchant": tools.merchant_profile(store, tid, settings),
        },
    }


def test_good_result_becomes_a_chat_in_the_agents_shape(record):
    assert rejection(record) is None
    chat = to_chat(record, TOOLS)
    roles = [m["role"] for m in chat["messages"]]
    assert roles == ["system", "user", "assistant", *["tool"] * 4, "assistant"]
    gather = chat["messages"][2]["tool_calls"]
    assert [c["function"]["name"] for c in gather] == list(REQUIRED_TOOLS)
    for call, result in zip(gather, chat["messages"][3:7], strict=True):
        assert result["tool_call_id"] == call["id"]
        assert json.loads(result["content"]) == json.loads(
            json.dumps(record["evidence"][call["function"]["name"]], default=str)
        )
    submit = chat["messages"][-1]["tool_calls"][0]["function"]
    assert submit["name"] == SUBMIT_TOOL and submit["arguments"] == record["case_file"]


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda r: r["evidence"].pop("check_merchant"), "incomplete_evidence"),
        (lambda r: r.update(tool_errors={"explain_score": "timeout"}), "incomplete_evidence"),
        (lambda r: r.update(guardrails=["Confidence 0.40 is below 0.60."]), "guardrail_fired"),
        (  # a BLOCK on a legitimate customer
            lambda r: r.update(fraud_label=0) or r["case_file"].update(recommendation="BLOCK"),
            "harmful",
        ),
        (
            lambda r: r["case_file"]["evidence"][0].update(claim="The amount is 98765.43."),
            "ungrounded_claim",
        ),
    ],
)
def test_bad_results_are_left_out(record, change, reason):
    bad = json.loads(json.dumps(record, default=str))
    change(bad)
    assert rejection(bad) == reason


def test_export_writes_only_kept_examples(record, tmp_path):
    bad = {**record, "guardrails": ["x"]}
    kept, reasons = export([record, bad], TOOLS, tmp_path / "sft.jsonl")
    assert len(kept) == 1 and reasons == {"kept": 1, "guardrail_fired": 1}
    assert len((tmp_path / "sft.jsonl").read_text().splitlines()) == 1


def test_old_allow_on_a_takeover_pattern_is_left_out(record):
    allow = json.loads(json.dumps(record, default=str))
    allow["fraud_label"] = 0
    allow["case_file"]["recommendation"] = "ALLOW"
    allow["evidence"]["explain_score"]["reason_codes"] = ["IP_COUNTRY_MISMATCH", "NEW_DEVICE"]
    assert rejection(allow) == "guardrail_fired"


def _chat(tid: str, rec: str) -> dict:
    submit = {"function": {"name": SUBMIT_TOOL, "arguments": {"recommendation": rec}}}
    return {"transaction_id": tid, "messages": [{"role": "assistant", "tool_calls": [submit]}]}


def test_balance_caps_escalations_and_keeps_escalated_fraud_first():
    kept = [_chat(f"E{i}", "ESCALATE") for i in range(6)]
    kept += [_chat("A0", "ALLOW"), _chat("B0", "BLOCK")]
    fraud = {c["transaction_id"]: 0 for c in kept} | {"E5": 1}
    chosen = balance(kept, fraud, block_repeat=3)
    ids = [c["transaction_id"] for c in chosen]
    assert ids.count("B0") == 3 and ids.count("A0") == 1
    escalated = [i for i in ids if i.startswith("E")]
    assert len(escalated) == 2 and "E5" in escalated
    assert balance(kept, fraud, 3) == chosen


def test_export_skips_holdout_customers_and_non_blocks_from_block_runs(record, tmp_path):
    other = {**record, "transaction_id": "TXN-X"}
    kept, reasons = export(
        [record, other],
        TOOLS,
        tmp_path / "sft.jsonl",
        excluded=frozenset({record["transaction_id"]}),
        block_only=frozenset({"TXN-X"}),
    )
    assert kept == [] and reasons == {"holdout_overlap": 1, "not_a_block": 1}


def test_go_json_matches_gos_encoding_of_a_map():
    from investigator.finetune import go_json

    value = {"b": 1.0, "a": [{"z": "x & <y>", "c": 0.85}]}
    assert go_json(value) == '{"a":[{"c":0.85,"z":"x \\u0026 \\u003cy\\u003e"}],"b":1}'


def test_training_text_is_what_ollama_serves(record):
    from investigator.agent.prompts import SYSTEM_PROMPT
    from investigator.finetune import OLLAMA_SYSTEM_PATH, render_ollama

    system_turn = OLLAMA_SYSTEM_PATH.read_text(encoding="utf-8")
    # The saved system turn must still match the current prompt and tools; if this fails,
    # rerun finetune/make_ollama_system.py.
    assert system_turn.startswith("<|im_start|>system\n" + SYSTEM_PROMPT)
    assert "[summary evidence recommendation confidence rationale]" in system_turn
    text = render_ollama(to_chat(record, TOOLS), system_turn)
    assert text.startswith(system_turn)
    text = text[len(system_turn) :]
    assert text.count("<tool_call>") == 2  # one block for the four calls, one for submit
    assert text.count("<tool_response>") == 4 and text.count("<|im_start|>user") == 5
    gather = text.split("<tool_call>\n")[1].split("</tool_call>")[0].splitlines()
    assert [json.loads(line)["name"] for line in gather] == list(REQUIRED_TOOLS)
    submit = json.loads(text.split("<tool_call>\n")[2].split("\n</tool_call>")[0])
    assert list(submit["arguments"]) == sorted(submit["arguments"])
    assert submit["arguments"]["confidence"] == record["case_file"]["confidence"]
    assert text.endswith("</tool_call><|im_end|>")
