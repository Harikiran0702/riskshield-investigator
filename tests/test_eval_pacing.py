import asyncio
import json

import pytest
from agent_helpers import ScriptedModel, gather, submit
from mcp import Client

from investigator.agent.evidence import EvidenceGateway
from investigator.agent.graph import bind_model
from investigator.evals import DATASET_PATH, dataset
from investigator.evals.pacing import (
    DailyQuotaExhausted,
    PacedModel,
    RateLimiter,
    classify_rate_limit,
)
from investigator.evals.runner import load_results, run
from investigator.mcp_server import build_server

PER_MINUTE = (
    "Error calling model 'gemini-3.5-flash' (RESOURCE_EXHAUSTED): 429 RESOURCE_EXHAUSTED. "
    "Quota exceeded for metric: generativelanguage.googleapis.com/"
    "generate_content_free_tier_requests, limit: 5, model: gemini-3.5-flash "
    "quotaId: GenerateRequestsPerMinutePerProjectPerModel-FreeTier. Please retry in 34.2s."
)
PER_DAY = PER_MINUTE.replace("PerMinute", "PerDay")


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(round(seconds, 2))
        self.now += seconds


def test_classify_rate_limits():
    assert classify_rate_limit(RuntimeError(PER_MINUTE)) == ("rate", 34.2)
    assert classify_rate_limit(RuntimeError(PER_DAY)) == ("daily", 0.0)
    assert classify_rate_limit(RuntimeError("429 RESOURCE_EXHAUSTED")) == ("rate", 30.0)
    assert classify_rate_limit(RuntimeError("{'retryDelay': '12s'} 429")) == ("rate", 12.0)
    assert classify_rate_limit(ValueError("bad schema")) is None


def test_limiter_spaces_calls_evenly():
    clock = FakeClock()
    limiter = RateLimiter(6, clock=clock, sleep=clock.sleep)  # one call per 10 s

    async def go():
        for _ in range(3):
            await limiter.wait()

    asyncio.run(go())
    assert clock.slept == [10.0, 10.0]


class Flaky:
    def __init__(self, errors):
        self.errors, self.calls = list(errors), 0

    async def ainvoke(self, *args, **kwargs):
        self.calls += 1
        if self.errors:
            raise RuntimeError(self.errors.pop(0))
        return "ok"


def test_paced_model_waits_out_per_minute_limits():
    clock = FakeClock()
    waits = []
    model = PacedModel(
        Flaky([PER_MINUTE, PER_MINUTE]),
        RateLimiter(0, clock=clock, sleep=clock.sleep),
        on_wait=waits.append,
    )
    assert asyncio.run(model.ainvoke("hi")) == "ok"
    assert waits == [34.2, 34.2] and clock.slept == [35.2, 35.2]


def test_paced_model_stops_on_daily_quota_and_other_errors_pass_through():
    limiter = RateLimiter(0)
    with pytest.raises(DailyQuotaExhausted):
        asyncio.run(PacedModel(Flaky([PER_DAY]), limiter).ainvoke("hi"))
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(PacedModel(Flaky(["boom"]), limiter).ainvoke("hi"))


class QuotaAfter(ScriptedModel):
    """Scripted model whose calls fail with a daily-quota error once the script runs out."""

    async def ainvoke(self, messages):
        if not self.replies:
            raise RuntimeError(PER_DAY)
        return await super().ainvoke(messages)


def test_run_stops_cleanly_on_daily_quota_then_resumes(store, settings, tmp_path):
    cases = dataset.load(DATASET_PATH)[:3]
    script = []
    for case in cases:
        script += [gather(case["transaction_id"]), submit("ESCALATE", 0.5)]
    path = tmp_path / "r.jsonl"

    async def go(model):
        async with Client(build_server(store, settings)) as client:
            gateway = EvidenceGateway(client)
            await gateway.load_tools()
            paced = PacedModel(bind_model(model, gateway), RateLimiter(0))
            return await run(cases, path, paced, gateway, settings, "r", concurrency=1)

    first = asyncio.run(go(QuotaAfter(script[:2])))
    assert first.quota_exhausted and len(first.finished) == 1 and first.remaining == 2
    saved = path.read_text().splitlines()
    assert len(saved) == 1 and "error" not in json.loads(saved[0])  # quota failures unlogged

    second = asyncio.run(go(QuotaAfter(script[2:])))
    assert not second.quota_exhausted and len(second.finished) == 2
    assert set(load_results(path)) == {c["transaction_id"] for c in cases}
