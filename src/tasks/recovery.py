"""
Worker startup crash recovery.

Run this once when a Celery worker starts:
    from src.tasks.recovery import recover_stale_tasks
    asyncio.run(recover_stale_tasks())

What it does
------------
Queries post_call_tasks for any IN_PROGRESS rows whose last_heartbeat
is older than POSTCALL_TASK_STALE_SECONDS (default 5 min). These are
tasks that were being processed by a worker that crashed or was killed.

For each stale task:
  1. Reset status to QUEUED in the DB (so it won't be found again).
  2. Re-enqueue into Celery with the original payload.

Why this matters
----------------
Without this, a worker crash silently loses every in-flight task.
Celery's acks_late=True redelivers tasks that were in the broker queue
but NOT tasks that had already been popped and were being processed.
This recovery job covers that gap.

How to wire it
--------------
In your Celery worker entrypoint (celeryconfig.py or app startup):

    from celery.signals import worker_ready
    from src.tasks.recovery import recover_stale_tasks
    import asyncio

    @worker_ready.connect
    def on_worker_ready(**kwargs):
        asyncio.run(recover_stale_tasks())
"""

import asyncio
import logging

from src.services.task_store import get_stale_tasks, reset_for_retry
from src.tasks.celery_app import celery_app
from src.config import settings

logger = logging.getLogger(__name__)


async def recover_stale_tasks() -> int:
    """
    Re-enqueue all stale IN_PROGRESS tasks. Returns the number recovered.

    Safe to call multiple times (idempotent): reset_for_retry uses
    WHERE status = 'IN_PROGRESS', so a task that was already reset by
    another worker won't be double-enqueued.
    """
    stale = await get_stale_tasks()

    if not stale:
        logger.info("recovery_scan_clean", extra={"stale_count": 0})
        return 0

    recovered = 0
    for task in stale:
        interaction_id = task["interaction_id"]
        attempt_count = task.get("attempt_count", 0)

        if attempt_count >= settings.POSTCALL_MAX_RETRIES:
            logger.error(
                "recovery_task_exhausted",
                extra={
                    "interaction_id": interaction_id,
                    "attempt_count": attempt_count,
                },
            )
            continue

        try:
            await reset_for_retry(interaction_id)

            payload = task.get("payload", {})
            if isinstance(payload, str):
                import json
                payload = json.loads(payload)

            from src.tasks.celery_tasks import process_interaction_end_background_task
            process_interaction_end_background_task.apply_async(
                args=[payload],
                queue=settings.POSTCALL_CELERY_QUEUE,
            )

            logger.warning(
                "task_recovered",
                extra={
                    "interaction_id": interaction_id,
                    "previous_attempt": attempt_count,
                    "correlation_id": task.get("correlation_id", ""),
                },
            )
            recovered += 1

        except Exception as e:
            logger.exception(
                "recovery_failed_for_task",
                extra={"interaction_id": interaction_id, "error": str(e)},
            )

    logger.warning(
        "recovery_complete",
        extra={"recovered": recovered, "found": len(stale)},
    )
    return recovered


# ── Celery Beat tasks ─────────────────────────────────────────────────────────

@celery_app.task(name="periodic_stale_task_recovery")
def periodic_stale_task_recovery():
    """Beat task: re-enqueue crashed IN_PROGRESS tasks every 5 minutes."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        count = loop.run_until_complete(recover_stale_tasks())
        return {"recovered": count}
    finally:
        loop.close()


@celery_app.task(name="promote_ready_retries")
def promote_ready_retries():
    """Beat task: move due retries from scheduled set to ready list every 10s."""
    from src.services.retry_queue import retry_queue as rq
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        count = loop.run_until_complete(rq.promote_ready())
        return {"promoted": count}
    finally:
        loop.close()
