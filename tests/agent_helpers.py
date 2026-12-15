"""A scripted stand-in for the chat model, so agent tests run offline and deterministically."""

import itertools
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage

EVIDENCE_TOOLS = ["get_customer_history", "find_similar_cases", "explain_score", "check_merchant"]
_ids = itertools.count()


def call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "args": args, "id": f"call-{next(_ids)}", "type": "tool_call"}


def gather(transaction_id: str, tools: list[str] = EVIDENCE_TOOLS) -> AIMessage:
    return ai([call(t, {"transaction_id": transaction_id}) for t in tools])


def submit(recommendation: str = "BLOCK", confidence: float = 0.85, **overrides) -> AIMessage:
    case = {
        "summary": "Amount far above the customer's usual spend on an unseen device.",
        "evidence": [
            {
                "claim": "Amount is 9x the mean",
                "source": "get_customer_history",
                "direction": "risk",
            },
            {
                "claim": "3 of 5 similar cases were fraud",
                "source": "find_similar_cases",
                "direction": "risk",
            },
            {"claim": "Merchant risk is elevated", "source": "check_merchant", "direction": "risk"},
        ],
        "recommendation": recommendation,
        "confidence": confidence,
        "rationale": "Several independent fraud signals.",
    }
    case.update(overrides)
    return ai([call("submit_case_file", case)])


def ai(tool_calls: list[dict[str, Any]] | None = None, text: str = "") -> AIMessage:
    return AIMessage(
        content=text,
        tool_calls=tool_calls or [],
        usage_metadata={"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100},
    )


class ScriptedModel:
    """Returns the next scripted reply each call. A reply may be a function of the messages."""

    def __init__(self, replies: list[AIMessage | Callable[[list[AnyMessage]], AIMessage]]):
        self.replies = list(replies)
        self.seen: list[list[AnyMessage]] = []

    def bind_tools(self, tools, **kwargs) -> "ScriptedModel":
        self.bound_tools = [t["function"]["name"] for t in tools]
        return self

    async def ainvoke(self, messages: list[AnyMessage]) -> AIMessage:
        self.seen.append(list(messages))
        reply = self.replies.pop(0) if self.replies else ai(text="I have nothing more to add.")
        return reply(messages) if callable(reply) else reply


def tool_messages(messages: list[AnyMessage]) -> list[ToolMessage]:
    return [m for m in messages if isinstance(m, ToolMessage)]
