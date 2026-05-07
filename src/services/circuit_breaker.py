"""
Proportional capacity signal for the outbound dialler.

What changed and why
--------------------
The old circuit breaker had a single binary state: open or closed.  At 90%
RPM usage it froze the dialler for 30 minutes.  Two problems:

  1. It measured requests/min, not tokens/min — a campaign with long transcripts
     would saturate the token limit long before the RPM counter tripped.

  2. Freezing is the worst possible response to capacity pressure.  The dialler
     makes no money while frozen.  What we actually want is fewer calls dispatched
     at a slower pace, not zero calls for 30 minutes.

New design
----------
check_capacity() returns a CapacitySignal with:
  - capacity_ratio: how full the global token bucket is (0.0 = idle, 1.0 = at limit)
  - recommended_dispatch_delay_ms: how long to wait before the NEXT call dispatch
  - is_healthy: False only if the LLM provider is actively returning 429s

The dialler uses recommended_dispatch_delay_ms as a sleep between dispatches.
At 70% usage the delay is 0 ms (full speed).  At 95% it is 5 000 ms (one call
per 5 s).  The dialler never completely freezes; it just slows down proportionally.

Per-customer visibility
-----------------------
The signal includes per-customer capacity so the dialler can prioritise customers
with headroom over customers who have exhausted their budget.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from src.config import settings
from src.services.rate_limiter import rate_limiter
from src.utils.redis_client import redis_client

logger = logging.getLogger(__name__)

_PROVIDER_429_KEY = "llm:provider:429_until"


@dataclass
class CapacitySignal:
    capacity_ratio: float             # 0.0–1.0, based on token consumption
    recommended_dispatch_delay_ms: int  # 0 = dispatch freely
    is_healthy: bool                  # False = provider is rate-limiting us right now
    customer_capacity_ratios: dict = field(default_factory=dict)


class CapacityMonitor:
    """
    Reads the token bucket state and translates it into a dispatch signal.
    Stateless — all persistent state lives in Redis.
    """

    async def check_capacity(self, customer_id: Optional[str] = None) -> CapacitySignal:
        """
        Return the current capacity signal.  The dialler calls this before each
        outbound call dispatch to decide whether (and how long) to wait.
        """
        ratio = await rate_limiter.get_global_capacity_ratio()
        delay = self._delay_for_ratio(ratio)
        healthy = await self._is_provider_healthy()

        if not healthy:
            # Provider is actively 429-ing; slow to a trickle.
            delay = max(delay, 10_000)

        signal = CapacitySignal(
            capacity_ratio=ratio,
            recommended_dispatch_delay_ms=delay,
            is_healthy=healthy,
        )

        if customer_id:
            signal.customer_capacity_ratios[customer_id] = await self._customer_ratio(customer_id)

        if ratio > settings.CAPACITY_HIGH_THRESHOLD:
            logger.warning(
                "capacity_high",
                extra={
                    "capacity_ratio": round(ratio, 3),
                    "recommended_delay_ms": delay,
                    "customer_id": customer_id,
                },
            )

        return signal

    def _delay_for_ratio(self, ratio: float) -> int:
        low = settings.CAPACITY_LOW_THRESHOLD
        high = settings.CAPACITY_HIGH_THRESHOLD

        if ratio <= low:
            return 0

        if ratio >= high:
            return 5_000

        # Linear interpolation between LOW (0 ms) and HIGH (5 000 ms).
        progress = (ratio - low) / (high - low)
        return int(progress * 5_000)

    async def _customer_ratio(self, customer_id: str) -> float:
        """Fraction of the customer's own budget that has been consumed."""
        data = await redis_client.hmget(f"llm:bucket:customer:{customer_id}", "tokens", "last_ms")
        if data[0] is None:
            return 0.0
        from src.services.rate_limiter import rate_limiter as rl
        cap = await rl._customer_capacity(customer_id)
        burst_cap = int(cap * settings.LLM_TOKEN_BUCKET_BURST_MULTIPLIER)
        remaining = float(data[0])
        return max(0.0, min(1.0, 1.0 - remaining / burst_cap))

    async def record_provider_429(self, retry_after_seconds: int = 60) -> None:
        """
        Called when the LLM provider returns HTTP 429.
        Sets a flag that check_capacity() reads to advise the dialler to slow down.
        """
        until = int(time.time()) + retry_after_seconds
        await redis_client.set(_PROVIDER_429_KEY, until, ex=retry_after_seconds + 10)
        logger.error(
            "llm_provider_429",
            extra={"retry_after_seconds": retry_after_seconds, "until": until},
        )

    async def _is_provider_healthy(self) -> bool:
        val = await redis_client.get(_PROVIDER_429_KEY)
        if val is None:
            return True
        until = int(val)
        return time.time() >= until


capacity_monitor = CapacityMonitor()

# Keep the old name so existing dialler code that imports circuit_breaker doesn't break.
circuit_breaker = capacity_monitor
