"""Turn a large model's eval runs into supervised fine-tuning data for a small model.

investigator-finetune export --runs train-flash --out finetune/data/sft.jsonl

Each kept result becomes one chat in the same shape the agent sees at run time:

    system prompt -> task -> 4 evidence tool calls -> 4 tool results -> submit_case_file

with the same tool definitions the MCP server lists. A result is kept only if the large
model did the job well, so the small model never learns from a bad example:

- all four evidence tools were called and none failed;
- every evidence claim is grounded (its numbers appear in the cited tool result);
- no guardrail had to step in, so the case file stands as the model wrote it;
- the recommendation is not a harmful error (a false block or a missed fraud).

The kept set is then balanced. A large model escalates most flagged cases, and a small model
trained on that mix learns to escalate everything. Escalations are capped at the number of
ALLOW and BLOCK examples (escalated fraud first, since that is the safe call), and runs given
with --block-runs add only their correct BLOCKs. No example may share a customer with the
holdout set the small model is tested on.
"""

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from investigator.agent.graph import (
    REQUIRED_TOOLS,
    SUBMIT_TOOL,
    submit_tool_spec,
    takeover_pattern,
)
from investigator.agent.prompts import SYSTEM_PROMPT, task_message
from investigator.config import REPO_ROOT, Settings
from investigator.evals import HOLDOUT_PATH, results_path
from investigator.evals.dataset import load as load_cases
from investigator.evals.grounding import check_case
from investigator.evals.runner import load_results
from investigator.evals.scoring import outcome

DEFAULT_OUT = REPO_ROOT / "finetune" / "data" / "sft.jsonl"
# The system turn (system prompt plus the tool list) exactly as Ollama renders it for
# qwen2.5 at serve time, captured with Ollama's own template code. Regenerate it whenever
# the system prompt or a tool definition changes.
OLLAMA_SYSTEM_PATH = REPO_ROOT / "finetune" / "ollama_system.txt"
HARMFUL = {"false_block", "missed_fraud"}


def rejection(record: dict) -> str | None:
    """Why a result is not fit to train on, or None if it is."""
    missing = [t for t in REQUIRED_TOOLS if t not in record.get("evidence", {})]
    if missing or record.get("tool_errors"):
        return "incomplete_evidence"
    if record.get("guardrails"):
        return "guardrail_fired"
    # Results recorded before a guardrail was added: judge them by today's rules.
    if record["case_file"]["recommendation"] == "ALLOW" and takeover_pattern(record["evidence"]):
        return "guardrail_fired"
    if not all(row["grounded"] for row in check_case(record["case_file"], record["evidence"])):
        return "ungrounded_claim"
    if outcome(record["case_file"]["recommendation"], record["fraud_label"]) in HARMFUL:
        return "harmful"
    return None


def _call(name: str, arguments: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def to_chat(record: dict, tools: list[dict[str, Any]]) -> dict[str, Any]:
    """One training example: OpenAI-style messages plus the tool definitions."""
    tid = record["transaction_id"]
    calls = [
        _call(name, {"transaction_id": tid}, f"call_{i}") for i, name in enumerate(REQUIRED_TOOLS)
    ]
    results = [
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "name": call["function"]["name"],
            # Exactly what the graph sends back to the model at run time.
            "content": json.dumps(record["evidence"][call["function"]["name"]], default=str),
        }
        for call in calls
    ]
    submit = _call(SUBMIT_TOOL, record["case_file"], f"call_{len(calls)}")
    return {
        "transaction_id": tid,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task_message(tid)},
            {"role": "assistant", "content": "", "tool_calls": calls},
            *results,
            {"role": "assistant", "content": "", "tool_calls": [submit]},
        ],
        "tools": tools,
    }


def go_json(value: Any) -> str:
    """JSON the way Go's encoding/json writes a map: sorted keys, no spaces, HTML-escaped."""

    def whole_floats_as_ints(v: Any) -> Any:
        if isinstance(v, float) and v.is_integer():
            return int(v)
        if isinstance(v, dict):
            return {k: whole_floats_as_ints(x) for k, x in v.items()}
        if isinstance(v, list):
            return [whole_floats_as_ints(x) for x in v]
        return v

    text = json.dumps(
        whole_floats_as_ints(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    for char, escaped in (
        ("<", "\\u003c"),
        (">", "\\u003e"),
        ("&", "\\u0026"),
        ("\u2028", "\\u2028"),
        ("\u2029", "\\u2029"),
    ):
        text = text.replace(char, escaped)
    return text


def render_ollama(chat: dict, system_turn: str) -> str:
    """The training text for one chat, identical to what Ollama's qwen2.5 template builds.

    The model is trained on exactly the text it will see at serve time. Rendering with the
    Hugging Face chat template instead taught the model a different tool list (Ollama sorts
    the case file's fields alphabetically and prints the rest as a Go struct), so it left out
    a required field when served.
    """
    messages = chat["messages"]
    assert messages[0]["role"] == "system" and messages[0]["content"] == SYSTEM_PROMPT
    parts = [system_turn]
    rest = messages[1:]
    for i, m in enumerate(rest):
        last = i == len(rest) - 1
        if m["role"] == "user":
            parts.append(f"<|im_start|>user\n{m['content']}<|im_end|>\n")
        elif m["role"] == "tool":
            parts.append(
                f"<|im_start|>user\n<tool_response>\n{m['content']}\n</tool_response><|im_end|>\n"
            )
        else:
            calls = "".join(
                f'{{"name": "{c["function"]["name"]}", "arguments": '
                f"{go_json(c['function']['arguments'])}}}\n"
                for c in m["tool_calls"]
            )
            # Ollama leaves the final assistant turn open for generation; training closes it
            # so the model learns to stop.
            parts.append(f"<|im_start|>assistant\n<tool_call>\n{calls}</tool_call><|im_end|>")
            parts.append("" if last else "\n")
    return "".join(parts)


async def tool_definitions(settings: Settings) -> list[dict[str, Any]]:
    """The evidence tools as the MCP server lists them, plus submit_case_file."""
    from mcp import Client

    from investigator.agent.evidence import EvidenceGateway
    from investigator.mcp_server import build_server
    from investigator.store import TransactionStore, load_frame

    store = TransactionStore(load_frame(settings.data_path, settings.memos_path))
    async with Client(build_server(store, settings)) as client:
        gateway = EvidenceGateway(client)
        specs = await gateway.load_tools()
    return [*specs, submit_tool_spec()]


def recommendation(chat: dict) -> str:
    return chat["messages"][-1]["tool_calls"][0]["function"]["arguments"]["recommendation"]


def balance(kept: list[dict], fraud: dict[str, int], block_repeat: int = 1) -> list[dict]:
    """Cap escalations at the ALLOW + BLOCK count and repeat each BLOCK `block_repeat` times.

    Escalated fraud is kept first; the rest is picked by a hash of the transaction ID, so the
    same inputs always give the same set.
    """
    decided = [c for c in kept if recommendation(c) != "ESCALATE"]
    escalated = sorted(
        (c for c in kept if recommendation(c) == "ESCALATE"),
        key=lambda c: (
            -fraud[c["transaction_id"]],
            hashlib.sha256(c["transaction_id"].encode()).hexdigest(),
        ),
    )
    blocks = [c for c in decided if recommendation(c) == "BLOCK"]
    chosen = decided + escalated[: len(decided)] + blocks * (block_repeat - 1)
    return sorted(chosen, key=lambda c: c["transaction_id"])


def export(
    records: list[dict],
    tools: list[dict[str, Any]],
    out: Path,
    system_turn: str | None = None,
    *,
    excluded: frozenset[str] = frozenset(),
    block_only: frozenset[str] = frozenset(),
    balanced: bool = False,
    block_repeat: int = 1,
) -> tuple[list[dict], Counter]:
    """Write the kept examples to `out`; return them and a count of every reason.

    `excluded` transaction IDs are never used. For IDs in `block_only`, only a correct BLOCK
    is used.
    """
    kept, reasons = [], Counter()
    for record in records:
        tid = record["transaction_id"]
        reason = "holdout_overlap" if tid in excluded else rejection(record)
        if reason is None and tid in block_only:
            if record["case_file"]["recommendation"] != "BLOCK":
                reason = "not_a_block"
        reasons[reason or "kept"] += 1
        if reason is None:
            chat = to_chat(record, tools)
            if system_turn is not None:
                chat["text"] = render_ollama(chat, system_turn)
            kept.append(chat)
    if balanced:
        fraud = {r["transaction_id"]: int(r["fraud_label"]) for r in records}
        before = len(kept)
        kept = balance(kept, fraud, block_repeat)
        reasons["escalation_capped"] = before - len({c["transaction_id"] for c in kept})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(e) + "\n" for e in kept), encoding="utf-8")
    return kept, reasons


def holdout_overlap(settings: Settings) -> frozenset[str]:
    """Every transaction of every customer in the holdout set."""
    from investigator.store import load_frame

    frame = load_frame(settings.data_path, settings.memos_path)
    holdout = {c["transaction_id"] for c in load_cases(HOLDOUT_PATH)}
    customers = set(frame.loc[frame["transaction_id"].isin(holdout), "customer_id"])
    return frozenset(frame.loc[frame["customer_id"].isin(customers), "transaction_id"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="investigator-finetune", description=__doc__.split("\n")[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("export", help="Write chat-format training data from eval results")
    p.add_argument("--runs", nargs="+", required=True, help="Results names under evals/results")
    p.add_argument(
        "--block-runs", nargs="*", default=[], help="Runs to take only correct BLOCKs from"
    )
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument(
        "--balance", action="store_true", help="Cap escalations at the ALLOW + BLOCK count"
    )
    p.add_argument("--block-repeat", type=int, default=1, help="Copies of each BLOCK example")
    p.add_argument(
        "--ollama-system",
        type=Path,
        default=OLLAMA_SYSTEM_PATH,
        help="System turn as Ollama renders it; adds a serve-identical 'text' field",
    )
    args = parser.parse_args(argv)

    records: dict[str, dict] = {}
    for name in args.block_runs:
        records.update(load_results(results_path(name)))
    block_only = frozenset(records)
    for name in args.runs:
        for tid, record in load_results(results_path(name)).items():
            records[tid] = record
            block_only -= {tid}
    settings = Settings()
    tools = asyncio.run(tool_definitions(settings))
    system_turn = args.ollama_system.read_text(encoding="utf-8")
    kept, reasons = export(
        list(records.values()),
        tools,
        args.out,
        system_turn,
        excluded=holdout_overlap(settings),
        block_only=block_only,
        balanced=args.balance,
        block_repeat=args.block_repeat,
    )
    labels = Counter(recommendation(e) for e in kept)
    print(f"Wrote {len(kept)} examples from {len(records)} results -> {args.out}")
    print("Reasons: " + ", ".join(f"{k} {v}" for k, v in reasons.most_common()))
    print("Recommendations kept: " + ", ".join(f"{k} {v}" for k, v in labels.most_common()))


if __name__ == "__main__":
    main()
