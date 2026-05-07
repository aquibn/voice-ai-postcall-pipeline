"""
LLM token-bucket rate limiter with per-customer budget isolation.

Architecture
------------
Two buckets per dimension:
  global  → enforces LLM_TOKENS_PER_MINUTE across all customers
  customer → enforces each customer's allocated share

Both buckets use the same Lua script (atomic acquire) stored in Redis.
Tokens refill continuously at `capacity / 60_000` tokens per millisecond.

Acquire-then-reconcile
----------------------
We can't know the exact token count before the LLM call.  We estimate using
LLM_AVG_TOKENS_PER_CALL, acquire that estimate upfront, then reconcile after
the real usage is known.  The reconciliation adjusts the bucket so that
customers who consistently use fewer tokens than average don't get penalised.

Proportional dispatch delay
---------------------------
acquire() returns a wait_ms field.  When the bucket is momentarily exhausted,
wait_ms tells the caller how long to sleep before the required tokens refill.
This is surfaced to the dialler as a recommended delay, not a binary freeze.

Customer budget allocation
--------------------------
Defaults to LLM_DEFAULT_CUSTOMER_TPM.  Customers with a pre-negotiated budget
(stored in customer_token_budgets) get that allocation instead.  Unallocated
global headroom can be consumed by any customer until another customer's fair
share needs it (best-effort overflow).
"""

import time
import logging
from dataclasses import dataclass
from typing import Optional

from src.config import settings
from src.utils.redis_client import redis_client

logger = logging.getLogger(__name__)

# Atomic token-bucket acquire implemented as a Lua script.
# Returns [allowed (0|1), wait_ms, remaining_tokens].
_ACQUIRE_SCRIPT = """
local key          = KEYS[1]
local capacity     = tonumber(ARGV[1])
local requested    = tonumber(ARGV[2])
local refill_per_ms = tonumber(ARGV[3])
local now_ms       = tonumber(ARGV[4])

local data    = redis.call('HMGET', key, 'tokens', 'last_ms')
local tokens  = tonumber(data[1])
local last_ms = tonumber(data[2])

if tokens == nil then
    tokens  = capacity
    last_ms = now_ms
end

local elapsed = math.max(0, now_ms - last_ms)
tokens = math.min(capacity, tokens + elapsed * refill_per_ms)

if tokens >= requested then
    tokens = tokens - requested
    redis.call('HMSET', key, 'tokens', tokens, 'last_ms', now_ms)
    redis.call('PEXPIRE', key, 120000)
    return {1, 0, math.floor(tokens)}
else
    local deficit  = requested - tokens
    local wait_ms  = math.ceil(deficit / refill_per_ms)
    return {0, wait_ms, math.floor(tokens)}
end
"""

# Reconcile adjusts the bucket when actual token use differs from the estimate.
# If actual < estimated we credit back the difference; if actual > estimated we
# deduct the overage (capped at zero so we never go negative).
_RECONCILE_SCRIPT = """
local key      = KEYS[1]
local capacity = tonumber(ARGV[1])
local delta    = tonumber(ARGV[2])   -- positive = credit back, negative = extra deduct
local now_ms   = tonumber(ARGV[3])

local data    = redis.call('HMGET', key, 'tokens', 'last_ms')
local tokens  = tonumber(data[1]) or capacity
local last_ms = tonumber(data[2]) or now_ms

-- Bring current before applying delta
local elapsed = math.max(0, now_ms - last_ms)
local refill_per_ms = tonumber(ARGV[4])
tokens = math.min(capacity, tokens + elapsed * refill_per_ms)

tokens = math.max(0, math.min(capacity, tokens + delta))
redis.call('HMSET', key, 'tokens', tokens, 'last_ms', now_ms)
redis.call('PEXPIRE', key, 120000)
return math.floor(tokens)
"""


@dataclass
class AcquireResult:
    allowed: bool
    wait_ms: int       # 0 when allowed=True; ms to wait when allowed=False
    remaining: int     # tokens remaining in the limiting bucket after this request


class TokenBucketRateLimiter:
    """
    Rate limiter that gates every LLM call against both the global budget
    and the per-customer budget.

    Usage (in PostCallProcessor):
        result = await rate_limiter.acquire(customer_id, estimated_tokens)
        if not result.allowed:
            raise RateLimitedError(wait_ms=result.wait_ms)
        try:
            response = await _call_llm(prompt)
        finally:
            await rate_limiter.reconcile(customer_id, estimated_tokens, response.tokens)
    """

    def __init__(self):
        self._acquire_sha: Optional[str] = None
        self._reconcile_sha: Optional[str] = None

    async def _load_scripts(self) -> None:
        if self._acquire_sha is None:
            self._acquire_sha = await redis_client.script_load(_ACQUIRE_SCRIPT)
        if self._reconcile_sha is None:
            self._reconcile_sha = await redis_client.script_load(_RECONCILE_SCRIPT)

    def _global_key(self) -> str:
        return "llm:bucket:global"

    def _customer_key(self, customer_id: str) -> str:
        return f"llm:bucket:customer:{customer_id}"

    async def _customer_capacity(self, customer_id: str) -> int:
        """Look up per-customer TPM; fall back to platform default."""
        stored = await redis_client.get(f"llm:budget_config:{customer_id}")
        if stored:
            return int(stored)
        return settings.LLM_DEFAULT_CUSTOMER_TPM

    async def acquire(self, customer_id: str, estimated_tokens: int) -> AcquireResult:
        """
        Try to reserve `estimated_tokens` against both the global and
        customer buckets.  Returns immediately — never blocks.

        If the global bucket is the bottleneck, wait_ms reflects global
        recovery time.  If the customer bucket is the bottleneck, it
        reflects customer recovery time.  The caller decides what to do
        (sleep and retry, or enqueue the task for later).
        """
        await self._load_scripts()
        now_ms = int(time.time() * 1000)

        global_cap = settings.LLM_TOKENS_PER_MINUTE
        global_burst = int(global_cap * settings.LLM_TOKEN_BUCKET_BURST_MULTIPLIER)
        global_refill = global_cap / 60_000  # tokens per ms

        customer_cap = await self._customer_capacity(customer_id)
        customer_burst = int(customer_cap * settings.LLM_TOKEN_BUCKET_BURST_MULTIPLIER)
        customer_refill = customer_cap / 60_000

        global_result = await redis_client.evalsha(
            self._acquire_sha,
            1,
            self._global_key(),
            global_burst,
            estimated_tokens,
            global_refill,
            now_ms,
        )

        if not global_result[0]:
            logger.warning(
                "rate_limit_global",
                extra={
                    "customer_id": customer_id,
                    "requested_tokens": estimated_tokens,
                    "wait_ms": global_result[1],
                    "remaining_tokens": global_result[2],
                },
            )
            return AcquireResult(allowed=False, wait_ms=int(global_result[1]), remaining=int(global_result[2]))

        customer_result = await redis_client.evalsha(
            self._acquire_sha,
            1,
            self._customer_key(customer_id),
            customer_burst,
            estimated_tokens,
            customer_refill,
            now_ms,
        )

        if not customer_result[0]:
            # Global tokens were already consumed; credit them back.
            await self._credit_back(self._global_key(), global_burst, global_refill, estimated_tokens, now_ms)
            logger.warning(
                "rate_limit_customer",
                extra={
                    "customer_id": customer_id,
                    "requested_tokens": estimated_tokens,
                    "wait_ms": customer_result[1],
                    "remaining_tokens": customer_result[2],
                },
            )
            return AcquireResult(allowed=False, wait_ms=int(customer_result[1]), remaining=int(customer_result[2]))

        return AcquireResult(allowed=True, wait_ms=0, remaining=int(min(global_result[2], customer_result[2])))

    async def _credit_back(self, key: str, capacity: int, refill_per_ms: float, tokens: int, now_ms: int) -> None:
        await redis_client.evalsha(
            self._reconcile_sha, 1, key, capacity, tokens, now_ms, refill_per_ms
        )

    async def reconcile(self, customer_id: str, estimated_tokens: int, actual_tokens: int) -> None:
        """
        After an LLM call completes, adjust both buckets for the difference
        between estimated and actual token consumption.
        """
        delta = estimated_tokens - actual_tokens  # positive = we overcharged
        if delta == 0:
            return

        await self._load_scripts()
        now_ms = int(time.time() * 1000)

        global_cap = settings.LLM_TOKENS_PER_MINUTE
        global_burst = int(global_cap * settings.LLM_TOKEN_BUCKET_BURST_MULTIPLIER)
        global_refill = global_cap / 60_000

        customer_cap = await self._customer_capacity(customer_id)
        customer_burst = int(customer_cap * settings.LLM_TOKEN_BUCKET_BURST_MULTIPLIER)
        customer_refill = customer_cap / 60_000

        await redis_client.evalsha(
            self._reconcile_sha, 1,
            self._global_key(), global_burst, delta, now_ms, global_refill,
        )
        await redis_client.evalsha(
            self._reconcile_sha, 1,
            self._customer_key(customer_id), customer_burst, delta, now_ms, customer_refill,
        )

    async def get_global_capacity_ratio(self) -> float:
        """Returns 0.0 (idle) → 1.0 (at limit). Used for proportional dispatch delay."""
        data = await redis_client.hmget(self._global_key(), "tokens", "last_ms")
        if data[0] is None:
            return 0.0
        cap = int(settings.LLM_TOKENS_PER_MINUTE * settings.LLM_TOKEN_BUCKET_BURST_MULTIPLIER)
        remaining = float(data[0])
        return max(0.0, min(1.0, 1.0 - remaining / cap))

    async def set_customer_budget(self, customer_id: str, tpm: int) -> None:
        """Persist a custom per-minute token allocation for a customer."""
        tpm = max(settings.LLM_MIN_CUSTOMER_TPM, tpm)
        await redis_client.set(f"llm:budget_config:{customer_id}", tpm)
        logger.info("customer_budget_set", extra={"customer_id": customer_id, "tpm": tpm})


class RateLimitedError(Exception):
    def __init__(self, wait_ms: int):
        self.wait_ms = wait_ms
        super().__init__(f"Rate limited; retry after {wait_ms}ms")


rate_limiter = TokenBucketRateLimiter()
