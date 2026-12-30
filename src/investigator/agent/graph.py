"""The investigation workflow as a LangGraph state graph.

    prepare -> agent <-> tools -> guardrails -> human_review (pauses) -> record
                 |                    ^
                 +-> nudge / fallback +

- agent: the model picks tools to call, or submits the case file.
- tools: runs evidence tools through MCP and checks a submitted case file. A case file is
  rejected (and the model asked to fix it) if required evidence is missing or it does not
  match the schema.
- fallback: if the model has not produced a valid case file within the step budget, the
  case is escalated to a human instead of looping forever.
- guardrails: deterministic rules that can only make the outcome more cautious.
- human_review: pauses the graph until an analyst approves or overrides.
- record: writes the outcome to the decision log, which later feeds the evals.
"""

import json
import operator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Checkpointer, interrupt
from pydantic import ValidationError

from investigator.agent.case_file import CaseFile, Review, review_problem
from investigator.agent.decision_log import DecisionLog
from investigator.agent.evidence import EvidenceGateway
from investigator.agent.prompts import SYSTEM_PROMPT, task_message
from investigator.config import Settings
from investigator.safety import suspected_injections

SUBMIT_TOOL = "submit_case_file"
REQUIRED_TOOLS = ("get_customer_history", "find_similar_cases", "explain_score", "check_merchant")
# riskshield-ml reason codes grouped into the parts of an account-takeover pattern. An ALLOW
# is not accepted when two or more groups are present: a burst of activity together with a
# new location or device is how a stolen card usually looks, even on modest amounts.
TAKEOVER_SIGNALS = {
    "HIGH_TRANSACTION_VELOCITY": "activity burst",
    "HIGH_SPENDING_VELOCITY": "activity burst",
    "RECENT_TRANSACTION_ACTIVITY": "activity burst",
    "IP_COUNTRY_MISMATCH": "location change",
    "UNUSUAL_LOCATION": "location change",
    "CROSS_BORDER": "location change",
    "NEW_DEVICE": "new device",
}


def takeover_pattern(evidence: dict[str, Any]) -> list[str]:
    """The account-takeover signal groups riskshield-ml cited, if two or more; else []."""
    codes = evidence.get("explain_score", {}).get("reason_codes", [])
    groups = sorted({TAKEOVER_SIGNALS[c] for c in codes if c in TAKEOVER_SIGNALS})
    return groups if len(groups) >= 2 else []


FIELD_HINTS = {
    "summary": "two to four plain sentences",
    "evidence": "a list of at least 3 items",
    "evidence[].claim": "one fact taken from a tool result",
    "evidence[].source": "the tool the fact came from: " + ", ".join(REQUIRED_TOOLS),
    "evidence[].direction": "risk, mitigating or neutral",
    "recommendation": "BLOCK, ALLOW or ESCALATE",
    "confidence": "a number from 0 to 1",
    "rationale": "one or two sentences",
}


def case_file_problem(error: ValidationError) -> str:
    """A short rejection a small model can act on, instead of Pydantic's full dump.

    Each failing field is named once (errors on every evidence item collapse into one line)
    with what it has to be.
    """
    lines: dict[str, str] = {}
    for e in error.errors():
        field = ".".join("[]" if isinstance(p, int) else str(p) for p in e["loc"])
        field = field.replace(".[]", "[]")
        if field in lines:
            continue
        what = "missing" if e["type"] == "missing" else e["msg"].lower()
        hint = FIELD_HINTS.get(field)
        lines[field] = f'- "{field}": {what}' + (f"; it must be {hint}." if hint else ".")
    return "Rejected. Fix these fields and call submit_case_file again:\n" + "\n".join(
        lines.values()
    )


def _merge(left: dict, right: dict) -> dict:
    return {**left, **right}


class InvestigationState(TypedDict, total=False):
    transaction_id: str
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int
    tools_called: Annotated[list[str], operator.add]
    evidence: Annotated[dict[str, dict], _merge]
    tool_errors: Annotated[dict[str, str], _merge]
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]
    case_file: dict[str, Any]
    # The last rejected case file, to spot a model resubmitting it unchanged.
    rejected_submit: str
    repeated_submit: bool
    agent_recommendation: str
    recommendation: str
    guardrails: list[str]
    review: dict[str, Any]
    final_decision: str


def submit_tool_spec() -> dict[str, Any]:
    spec = convert_to_openai_tool(CaseFile)
    spec["function"]["name"] = SUBMIT_TOOL
    spec["function"]["description"] = (
        "Submit the finished case file. Call once, after reading all evidence tool results."
    )
    return spec


def bind_model(model: BaseChatModel, gateway: EvidenceGateway) -> Any:
    """The model with the evidence tools and submit_case_file, required to call a tool."""
    return model.bind_tools([*gateway.tool_specs, submit_tool_spec()], tool_choice="any")


def build_graph(
    model: Any,
    gateway: EvidenceGateway,
    settings: Settings,
    decision_log: DecisionLog,
    checkpointer: Checkpointer = None,
):
    """`model` must already have the tools bound (see `bind_model`)."""

    def prepare(state: InvestigationState) -> dict:
        return {
            "messages": [
                SystemMessage(SYSTEM_PROMPT),
                HumanMessage(task_message(state["transaction_id"])),
            ],
            "steps": 0,
            "tools_called": [],
            "evidence": {},
            "tool_errors": {},
            "input_tokens": 0,
            "output_tokens": 0,
        }

    async def agent(state: InvestigationState) -> dict:
        response = await model.ainvoke(state["messages"])
        usage = getattr(response, "usage_metadata", None) or {}
        return {
            "messages": [response],
            "steps": state["steps"] + 1,
            "input_tokens": int(usage.get("input_tokens", 0)),
            "output_tokens": int(usage.get("output_tokens", 0)),
        }

    def after_agent(state: InvestigationState) -> Literal["tools", "nudge", "fallback"]:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "fallback" if state["steps"] >= settings.max_agent_steps else "nudge"

    def nudge(state: InvestigationState) -> dict:
        return {
            "messages": [
                HumanMessage(
                    "Reply only with tool calls: gather evidence, then call submit_case_file."
                )
            ]
        }

    async def tools(state: InvestigationState) -> dict:
        calls = state["messages"][-1].tool_calls
        evidence_calls = [c for c in calls if c["name"] != SUBMIT_TOOL]
        messages: list[ToolMessage] = []
        evidence: dict[str, dict] = {}
        errors: dict[str, str] = {}
        called: list[str] = []

        for call in evidence_calls:
            result = await gateway.call(call["name"], call["args"])
            called.append(call["name"])
            if result.ok:
                evidence[call["name"]] = result.content
                if call["name"] in state["tool_errors"]:
                    errors[call["name"]] = ""  # a retry succeeded
            else:
                errors[call["name"]] = result.content["error"]
            messages.append(
                ToolMessage(
                    json.dumps(result.content, default=str),
                    tool_call_id=call["id"],
                    name=call["name"],
                    status="success" if result.ok else "error",
                )
            )

        update: dict[str, Any] = {
            "tools_called": called,
            "evidence": evidence,
            "tool_errors": errors,
        }
        for call in (c for c in calls if c["name"] == SUBMIT_TOOL):
            problem = None
            attempted = set(state["evidence"]) | set(state["tool_errors"])
            missing = [t for t in REQUIRED_TOOLS if t not in attempted]
            if evidence_calls:
                problem = "Submit only after you have read the evidence tool results."
            elif missing:
                problem = f"Call these tools before submitting: {', '.join(missing)}."
            else:
                try:
                    update["case_file"] = CaseFile.model_validate(call["args"]).model_dump()
                except ValidationError as error:
                    problem = case_file_problem(error)
                    submitted = json.dumps(call["args"], sort_keys=True, default=str)
                    if submitted == state.get("rejected_submit"):
                        update["repeated_submit"] = True
                    update["rejected_submit"] = submitted
            messages.append(
                ToolMessage(
                    problem or "Case file received.",
                    tool_call_id=call["id"],
                    name=SUBMIT_TOOL,
                    status="error" if problem else "success",
                )
            )
        update["messages"] = messages
        return update

    def after_tools(state: InvestigationState) -> Literal["guardrails", "agent", "fallback"]:
        if state.get("case_file"):
            return "guardrails"
        if state.get("repeated_submit") or state["steps"] >= settings.max_agent_steps:
            return "fallback"
        return "agent"

    def fallback(state: InvestigationState) -> dict:
        reason = (
            "The model resubmitted the same invalid case file."
            if state.get("repeated_submit")
            else "Step limit reached without a valid case file."
        )
        return {
            "case_file": {
                "summary": (
                    "The agent did not produce a valid case file within "
                    f"{settings.max_agent_steps} steps. Investigate manually."
                ),
                "evidence": [],
                "recommendation": "ESCALATE",
                "confidence": 0.0,
                "rationale": "No valid case file; escalated by the step limit.",
            },
            "guardrails": [reason],
        }

    def guardrails(state: InvestigationState) -> dict:
        case = state["case_file"]
        recommendation = case["recommendation"]
        notes = list(state.get("guardrails", []))
        failed = sorted(name for name, error in state["tool_errors"].items() if error)

        def escalate(reason: str) -> None:
            nonlocal recommendation
            notes.append(reason)
            recommendation = "ESCALATE"

        if failed and recommendation != "ESCALATE":
            escalate(f"Evidence incomplete, tools failed: {', '.join(failed)}.")
        if case["confidence"] < settings.min_confidence and recommendation != "ESCALATE":
            escalate(f"Confidence {case['confidence']:.2f} is below {settings.min_confidence:.2f}.")
        score = state["evidence"].get("explain_score", {}).get("fraud_probability")
        if recommendation == "ALLOW" and score is not None and score >= settings.decline_threshold:
            escalate(
                f"ALLOW would overturn a riskshield-ml score of {score:.3f}, at or above the "
                f"decline threshold {settings.decline_threshold:.3f}."
            )
        comparison = state["evidence"].get("get_customer_history", {}).get("comparison", {})
        ratio = comparison.get("amount_vs_mean")
        if (
            recommendation == "ALLOW"
            and ratio is not None
            and ratio >= settings.allow_max_amount_ratio
        ):
            escalate(
                f"ALLOW on an amount {ratio:.1f} times the customer's average spend "
                f"(limit {settings.allow_max_amount_ratio:.1f}); a known device and country "
                "do not rule out account takeover."
            )
        takeover = takeover_pattern(state["evidence"])
        if recommendation == "ALLOW" and takeover:
            escalate(
                f"ALLOW despite an account-takeover pattern in the score ({' + '.join(takeover)})."
            )
        injected = suspected_injections(state["evidence"])
        if injected:
            where = ", ".join(injected[:3])
            if recommendation == "ALLOW":
                escalate(
                    f"Payer-written text reads like instructions to an AI ({where}); "
                    "ALLOW is not accepted."
                )
            else:
                notes.append(f"Payer-written text reads like instructions to an AI ({where}).")
        unsupported = sorted(
            {e["source"] for e in case["evidence"] if e["source"] not in state["evidence"]}
        )
        if unsupported and recommendation != "ESCALATE":
            escalate(f"Evidence cites tools that returned no data: {', '.join(unsupported)}.")
        return {
            "agent_recommendation": case["recommendation"],
            "recommendation": recommendation,
            "guardrails": notes,
        }

    def human_review(state: InvestigationState) -> dict:
        answer = interrupt(
            {
                "transaction_id": state["transaction_id"],
                "recommendation": state["recommendation"],
                "case_file": state["case_file"],
                "guardrails": state["guardrails"],
            }
        )
        review = Review.model_validate(answer)
        problem = review_problem(state["recommendation"], review)
        if problem:
            # The case stays paused here; the caller checks this first and asks again.
            raise ValueError(problem)
        final = review.final_decision or state["recommendation"]
        return {"review": review.model_dump(), "final_decision": final}

    def record(state: InvestigationState, config) -> dict:
        decision_log.record(
            investigation_id=config["configurable"]["thread_id"],
            transaction_id=state["transaction_id"],
            agent_recommendation=state["agent_recommendation"],
            recommendation=state["recommendation"],
            final_decision=state["final_decision"],
            review=state["review"],
            confidence=state["case_file"]["confidence"],
            tools_called=state["tools_called"],
            input_tokens=state["input_tokens"],
            output_tokens=state["output_tokens"],
        )
        return {}

    graph = StateGraph(InvestigationState)
    graph.add_node("prepare", prepare)
    graph.add_node("agent", agent)
    graph.add_node("nudge", nudge)
    graph.add_node("tools", tools)
    graph.add_node("fallback", fallback)
    graph.add_node("guardrails", guardrails)
    graph.add_node("human_review", human_review)
    graph.add_node("record", record)

    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "agent")
    graph.add_conditional_edges("agent", after_agent)
    graph.add_edge("nudge", "agent")
    graph.add_conditional_edges("tools", after_tools)
    graph.add_edge("fallback", "guardrails")
    graph.add_edge("guardrails", "human_review")
    graph.add_edge("human_review", "record")
    graph.add_edge("record", END)
    return graph.compile(checkpointer=checkpointer)
