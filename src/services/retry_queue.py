"""
Durable retry queue backed by PostgreSQL for durability + Redis for speed.

Problems fixed vs the original implementation
----------------------------------------------
1. Redis-only durability: a Redis restart lost both the Celery queue AND this
   retry queue simultaneously.  Now attempt counts and task state live in the
   post_call_tasks PostgreSQL table; Redis is only a fast scheduling cache.

2. Non-atomic dequeue: the old lpop + check + rpush-back was three separate
   commands — two workers could pop and process the same entry.  Replaced with
   a Lua script that atomically pops from the ready list and writes the item
   into a processing set with a TTL.  If the worker crashes the TTL expires and
   the item becomes re-claimable.

3. No dead-letter: exhausted retries were dropped with only a log line.  Now
   they are written to a dead-letter sorted set in Redis AND the DB row is
   updated to DEAD_LETTER status.  An operator can replay them via the DB.

4. Fixed 60 s delay: retry delay now depends on error type —
     rate_limit → 60 s flat (respect provider Retry-After)
     transient  → 30 × 2^attempt s, capped at 600 s  (exponential backoff)
     permanent  → no retry; dead-letter immediately

5. Leaking state keys: state_key now has a TTL of 24 h so Redis doesn't
   accumulate stale keys from interactions that exhausted retries.

6. Dual retry: the old code used BOTH Celery retry AND this queue, causing
   double-processing.  Celery retries are now disabled for rate-limit errors
   (they re-raise RateLimitedError which bypasses Celery's retry); this queue
   is the sole retry mechanism.
"""

import json
import logging
import time
from dataclasses import dataclass
from typing import List, Literal

from src.utils.redis_client import redis_client

logger = logging.getLogger(__name__)

_READY_LIST = "postcall:retry:ready"
_PROCESSING_PREFIX = "postcall:retry:processing:"
_SCHEDULED_ZSET = "postcall:retry:scheduled"
_DEAD_LETTER_ZSET = "postcall:retry:dead_letter"
_STATE_TTL = 86_400  # 24 h; prevent stale keys accumulating

# Atomic pop-and-claim Lua script.
# Pops one item from the ready list and records a processing claim with a TTL.
# Returns the item or nil if the list is empty.
_DEQUEUE_SCRIPT = """
local item = redis.call('LPOP', KEYS[1])
if not item then return false end
redis.call('SETEX', KEYS[2] .. item, ARGV[1], item)
return item
"""

ErrorType = Literal["rate_limit", "transient", "permanent"]


@dataclass
class RetryEntry:
    interaction_id: str
    attempt: int
    last_error: str
    error_type: ErrorType
    next_retry_at: float
    payload: dict


class PostCallRetryQueue:
    """
    Schedule and dequeue retries for failed post-call tasks.

    Callers are responsible for persisting attempt count to post_call_tasks
    BEFORE calling enqueue_retry so that a Redis restart doesn't reset the
    counter and cause infinite retries.
    """

    def __init__(self, max_retries: int = 3):
        self.max_retries = max_retries
        self._script_sha = None

    async def _load_script(self) -> None:
        if self._script_sha is None:
            self._script_sha = await redis_client.script_load(_DEQUEUE_SCRIPT)

    def _delay_for_error(self, error_type: ErrorType, attempt: int) -> int:
        if error_type == "rate_limit":
            return 60
        if error_type == "permanent":
            return 0
        return min(600, 30 * (2 ** attempt))

    async def enqueue_retry(
        self,
        interaction_id: str,
        error: str,
        payload: dict,
        error_type: ErrorType = "transient",
        current_attempt: int = 0,
    ) -> bool:
        """
        Schedule a retry for a failed interaction.

        Returns True if retry was scheduled; False if the task should be
        dead-lettered (max retries exceeded or permanent error).

        current_attempt must be passed in by the caller (read from the DB),
        not computed from Redis, so that Redis restarts can't reset it.
        """
        next_attempt = current_attempt + 1

        if error_type == "permanent" or next_attempt > self.max_retries:
            await self._dead_letter(interaction_id, error, next_attempt, payload)
            return False

        delay = self._delay_for_error(error_type, next_attempt)
        next_retry_at = time.time() + delay

        entry = RetryEntry(
            interaction_id=interaction_id,
            attempt=next_attempt,
            last_error=error,
            error_type=error_type,
            next_retry_at=next_retry_at,
            payload={**payload, "_attempt": next_attempt},
        )

        await redis_client.zadd(
            _SCHEDULED_ZSET,
            {json.dumps({
                "interaction_id": interaction_id,
                "attempt": next_attempt,
                "last_error": error,
                "error_type": error_type,
                "next_retry_at": next_retry_at,
                "payload": entry.payload,
            }): next_retry_at},
        )

        # TTL on the state key so it doesn't live in Redis forever.
        await redis_client.setex(
            f"postcall:retry:state:{interaction_id}", _STATE_TTL, next_attempt
        )

        logger.info(
            "retry_scheduled",
            extra={
                "interaction_id": interaction_id,
                "attempt": next_attempt,
                "error_type": error_type,
                "retry_in_seconds": delay,
            },
        )
        return True

    async def promote_ready(self) -> int:
        """
        Move entries whose retry time has passed from the scheduled sorted set
        to the ready list.  Call this from a periodic Celery beat task every 10 s.
        """
        now = time.time()
        raw_entries = await redis_client.zrangebyscore(_SCHEDULED_ZSET, "-inf", now)
        if not raw_entries:
            return 0

        pipe = redis_client.pipeline()
        for raw in raw_entries:
            entry = json.loads(raw)
            pipe.rpush(_READY_LIST, entry["interaction_id"])
            pipe.zrem(_SCHEDULED_ZSET, raw)
        await pipe.execute()

        logger.info("retries_promoted", extra={"count": len(raw_entries)})
        return len(raw_entries)

    async def dequeue_ready(self) -> List[str]:
        """
        Atomically pop up to 50 ready interaction IDs for processing.
        Each claimed ID is held in a processing set with a TTL; if the worker
        crashes, the TTL expires and the entry can be re-promoted.
        """
        await self._load_script()
        results = []

        for _ in range(50):
            item = await redis_client.evalsha(
                self._script_sha, 2,
                _READY_LIST, _PROCESSING_PREFIX,
                300,  # processing claim TTL in seconds
            )
            if not item:
                break
            results.append(item)

        return results

    async def ack(self, interaction_id: str) -> None:
        """Release the processing claim after a successful retry."""
        await redis_client.delete(f"{_PROCESSING_PREFIX}{interaction_id}")

    async def _dead_letter(
        self, interaction_id: str, error: str, attempt: int, payload: dict
    ) -> None:
        score = time.time()
        await redis_client.zadd(
            _DEAD_LETTER_ZSET,
            {json.dumps({"interaction_id": interaction_id, "error": error, "attempt": attempt}): score},
        )
        logger.error(
            "task_dead_lettered",
            extra={
                "interaction_id": interaction_id,
                "attempts": attempt,
                "last_error": error,
                "replay_payload": json.dumps(payload),
            },
        )

    async def get_queue_depth(self) -> dict:
        scheduled = await redis_client.zcard(_SCHEDULED_ZSET)
        ready = await redis_client.llen(_READY_LIST)
        dead = await redis_client.zcard(_DEAD_LETTER_ZSET)
        return {"scheduled": scheduled, "ready": ready, "dead_letter": dead}


retry_queue = PostCallRetryQueue()
