"""Keep eval runs inside a model API's rate limits.

Free tiers limit requests per minute and per day. `PacedModel` spaces calls out to a set
rate, waits and retries when the API still says "too many requests" (using the delay the
API asks for), and raises `DailyQuotaExhausted` when the daily quota is used up, so a run
can stop cleanly and resume later instead of logging a failure for every remaining case.
"""

import asyncio
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

DEFAULT_WAIT_S = 30.0
RETRY_IN = re.compile(r"retry in ([\d.]+)\s*s", re.IGNORECASE)
RETRY_DELAY = re.compile(r"retryDelay\W+([\d.]+)s")


class DailyQuotaExhausted(RuntimeError):
    """The API's daily request quota is used up. Resume after it resets."""


def classify_rate_limit(error: BaseException) -> tuple[str, float] | None:
    """("daily", 0) or ("rate", seconds to wait) for a rate-limit error, else None."""
    text = str(error)
    if "429" not in text and "RESOURCE_EXHAUSTED" not in text:
        return None
    if "PerDay" in text:
        return ("daily", 0.0)
    match = RETRY_IN.search(text) or RETRY_DELAY.search(text)
    return ("rate", float(match.group(1)) if match else DEFAULT_WAIT_S)


class RateLimiter:
    """Allows at most `requests_per_minute` calls, evenly spaced."""

    def __init__(
        self,
        requests_per_minute: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.interval = 60.0 / requests_per_minute if requests_per_minute > 0 else 0.0
        self._clock, self._sleep = clock, sleep
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            now = self._clock()
            if self._next > now:
                await self._sleep(self._next - now)
                now = self._next
            self._next = now + self.interval


class PacedModel:
    """Wraps a chat model (or runnable): paces `ainvoke`, waits out rate limits, and turns
    a used-up daily quota into `DailyQuotaExhausted`."""

    def __init__(
        self,
        model: Any,
        limiter: RateLimiter,
        max_waits: int = 6,
        on_wait: Callable[[float], None] | None = None,
    ):
        self._model, self._limiter = model, limiter
        self._max_waits, self._on_wait = max_waits, on_wait

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "PacedModel":
        wrapped = self._model.with_structured_output(schema, **kwargs)
        return PacedModel(wrapped, self._limiter, self._max_waits, self._on_wait)

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        for attempt in range(self._max_waits + 1):
            await self._limiter.wait()
            try:
                return await self._model.ainvoke(*args, **kwargs)
            except Exception as error:
                kind = classify_rate_limit(error)
                if kind is None:
                    raise
                if kind[0] == "daily":
                    raise DailyQuotaExhausted(
                        "The model API's daily request quota is used up."
                    ) from error
                if attempt == self._max_waits:
                    raise
                if self._on_wait:
                    self._on_wait(kind[1])
                await self._limiter._sleep(kind[1] + 1)
        raise AssertionError("unreachable")
