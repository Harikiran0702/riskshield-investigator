"""Run the agent on every eval case and save what it produced.

Each case runs up to the human-review pause; nobody approves it. One JSON line per case is
appended as soon as it finishes, so an interrupted run (for example on a free-tier daily
quota) resumes where it stopped.
"""

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from investigator.agent.decision_log import DecisionLog
from investigator.agent.evidence import EvidenceGateway
from investigator.agent.graph import build_graph
from investigator.config import Settings
from investigator.evals.pacing import DailyQuotaExhausted


@dataclass
class RunReport:
    finished: list[dict] = field(default_factory=list)
    remaining: int = 0
    quota_exhausted: bool = False


def load_results(path: Path) -> dict[str, dict]:
    """Finished results by transaction ID. Cases that errored are dropped, so they rerun."""
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {r["transaction_id"]: r for r in rows if not r.get("error")}


async def run_case(graph: Any, case: dict, run_name: str, model_name: str) -> dict:
    config = {
        "configurable": {"thread_id": str(uuid.uuid4())},
        "run_name": "investigation",
        "tags": ["eval", run_name],
        "metadata": {"transaction_id": case["transaction_id"], "eval_run": run_name},
    }
    started = time.perf_counter()
    record: dict[str, Any] = {
        "transaction_id": case["transaction_id"],
        "fraud_label": case["fraud_label"],
        "model": model_name,
    }
    try:
        await graph.ainvoke({"transaction_id": case["transaction_id"]}, config)
        values = (await graph.aget_state(config)).values
    except DailyQuotaExhausted:
        raise
    except Exception as error:  # record and move on; the case reruns next time
        record.update(error=f"{type(error).__name__}: {error}"[:500])
        return record
    record.update(
        latency_s=round(time.perf_counter() - started, 2),
        recommendation=values["recommendation"],
        agent_recommendation=values["agent_recommendation"],
        guardrails=values.get("guardrails", []),
        case_file=values["case_file"],
        tools_called=values["tools_called"],
        tool_errors={k: v for k, v in values["tool_errors"].items() if v},
        evidence=values["evidence"],
        steps=values["steps"],
        input_tokens=values["input_tokens"],
        output_tokens=values["output_tokens"],
    )
    return record


async def run(
    cases: list[dict],
    path: Path,
    model: Any,
    gateway: EvidenceGateway,
    settings: Settings,
    run_name: str,
    concurrency: int = 2,
    on_result=None,
) -> RunReport:
    """Run every case not already in `path`. `model` must have the tools bound.

    If the model API's daily quota runs out, it stops starting new cases and reports
    `quota_exhausted`; every case that finished is saved, and running again resumes with
    the cases still missing."""
    done = load_results(path)
    todo = [c for c in cases if c["transaction_id"] not in done]
    graph = build_graph(model, gateway, settings, DecisionLog(), InMemorySaver())
    path.parent.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    finished: list[dict] = []
    quota_hit = asyncio.Event()

    async def one(case: dict) -> None:
        async with semaphore:
            if quota_hit.is_set():
                return
            try:
                record = await run_case(graph, case, run_name, settings.llm_model)
            except DailyQuotaExhausted:
                quota_hit.set()  # this case is not recorded, so it reruns on resume
                return
        async with lock:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, default=str) + "\n")
            finished.append(record)
            if on_result:
                on_result(record, len(finished), len(todo))

    await asyncio.gather(*(one(c) for c in todo))
    return RunReport(finished, len(todo) - len(finished), quota_hit.is_set())
