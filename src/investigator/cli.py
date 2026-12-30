"""Investigate one transaction from the terminal, acting as the analyst.

investigate TXN-000123
"""

import argparse
import asyncio
import json
import uuid

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from investigator.agent.decision_log import DecisionLog
from investigator.agent.evidence import EvidenceGateway, stdio_client
from investigator.agent.graph import bind_model, build_graph
from investigator.agent.llm import build_chat_model, cost_usd
from investigator.config import Settings

DECISIONS = {"b": "BLOCK", "l": "ALLOW"}


def _ask_review(recommendation: str) -> dict:
    """Ask the analyst for the final call. An escalated case must be decided, not approved."""
    if recommendation == "ESCALATE":
        prompt, choices = "Escalated. Decide: BLOCK [b] or ALLOW [l]: ", DECISIONS
    else:
        other = "l" if recommendation == "BLOCK" else "b"
        prompt = f"Approve {recommendation} [a], or override to {DECISIONS[other]} [{other}]: "
        choices = {"a": "approve", other: DECISIONS[other]}
    while (choice := input(prompt).strip().lower()) not in choices:
        pass
    if choice == "a":
        return {"analyst": "cli", "action": "approve"}
    note = ""
    while not note:
        note = input("Reason for the decision: ").strip()
    return {"analyst": "cli", "action": "override", "final_decision": choices[choice], "note": note}


async def run(transaction_id: str) -> None:
    settings = Settings.from_env()
    async with stdio_client() as client:
        gateway = EvidenceGateway(client)
        await gateway.load_tools()
        model = bind_model(build_chat_model(settings), gateway)
        log = DecisionLog(settings.runtime_dir / "decisions.sqlite")
        graph = build_graph(model, gateway, settings, log, InMemorySaver())
        config = {
            "configurable": {"thread_id": str(uuid.uuid4())},
            "run_name": "investigation",
            "metadata": {"transaction_id": transaction_id},
        }

        await graph.ainvoke({"transaction_id": transaction_id}, config)
        state = (await graph.aget_state(config)).values
        print(json.dumps(state["case_file"], indent=2))
        print(f"\nTools called: {', '.join(state['tools_called'])}")
        for note in state.get("guardrails", []):
            print(f"Guardrail: {note}")
        tokens = (state["input_tokens"], state["output_tokens"])
        cost = cost_usd(settings, *tokens)
        print(f"Tokens in/out: {tokens[0]}/{tokens[1]}" + (f", cost ${cost:.5f}" if cost else ""))
        print(f"\nRecommendation: {state['recommendation']}")

        await graph.ainvoke(Command(resume=_ask_review(state["recommendation"])), config)
        final = (await graph.aget_state(config)).values
        print(f"Final decision: {final['final_decision']} (saved to the decision log)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("transaction_id")
    asyncio.run(run(parser.parse_args().transaction_id))


if __name__ == "__main__":
    main()
