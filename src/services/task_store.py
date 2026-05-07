"""
post_call_tasks — PostgreSQL-backed durable task state machine.

This is the piece that makes the "durability" claim in the design doc real.
Every promise made about crash recovery depends on this module actually
writing to the database, not just to Redis.

State transitions:
    QUEUED → IN_PROGRESS → COMPLETED
                        → FAILED (re-queued with next_attempt_after)
                        → DEAD_LETTER (exhausted retries)

Heartbeat:
    The Celery task calls update_heartbeat() every 30s while processing.
    The recovery job (tasks/recovery.py) queries for IN_PROGRESS rows
    where last_heartbeat is stale (> POSTCALL_TASK_STALE_SECONDS old)
    and re-enqueues them. This is the crash recovery mechanism.

Why not use interactions.status?
    interactions tracks what happened on the call.
    post_call_tasks tracks the processing pipeline — a different lifecycle.
    One interaction can have multiple task attempts (retries). Mixing them
    into one table makes it impossible to audit failures independently of
    call outcomes.
"""

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
from uuid import uuid4

from sqlalchemy import text

from src.config import settings
from src.utils.db import async_session_factory

logger = logging.getLogger(__name__)


async def create_task(
    interaction_id: str,
    customer_id: str,
    campaign_id: str,
    correlation_id: str,
    payload: Dict[str, Any],
) -> str:
    """
    Insert a new QUEUED task row. Returns the task UUID.
    Called from the API endpoint immediately after Celery enqueue,
    so the task is durable before the worker picks it up.
    """
    task_id = str(uuid4())
    async with async_session_factory() as session:
        await session.execute(
            text("""
                INSERT INTO post_call_tasks
                    (id, interaction_id, customer_id, campaign_id,
                     correlation_id, status, payload, created_at, updated_at)
                VALUES
                    (:id, :interaction_id, :customer_id, :campaign_id,
                     :correlation_id, 'QUEUED', :payload::jsonb, NOW(), NOW())
                ON CONFLICT (interaction_id) DO NOTHING
            """),
            {
                "id": task_id,
                "interaction_id": interaction_id,
                "customer_id": customer_id,
                "campaign_id": campaign_id,
                "correlation_id": correlation_id,
                "payload": str(payload).replace("'", '"'),
            },
        )
        await session.commit()
    logger.info("task_created", extra={"task_id": task_id, "interaction_id": interaction_id})
    return task_id


async def mark_started(interaction_id: str, celery_task_id: str) -> None:
    """Transition QUEUED → IN_PROGRESS. Sets initial heartbeat."""
    async with async_session_factory() as session:
        await session.execute(
            text("""
                UPDATE post_call_tasks
                SET status = 'IN_PROGRESS',
                    celery_task_id = :celery_task_id,
                    started_at = NOW(),
                    last_heartbeat = NOW(),
                    attempt_count = attempt_count + 1,
                    updated_at = NOW()
                WHERE interaction_id = :interaction_id
            """),
            {"interaction_id": interaction_id, "celery_task_id": celery_task_id},
        )
        await session.commit()


async def update_heartbeat(interaction_id: str) -> None:
    """
    Refreshes last_heartbeat. Called every POSTCALL_TASK_HEARTBEAT_SECONDS
    by the Celery worker while the task is running.
    If this stops being called, the recovery job considers the task stale.
    """
    async with async_session_factory() as session:
        await session.execute(
            text("""
                UPDATE post_call_tasks
                SET last_heartbeat = NOW(), updated_at = NOW()
                WHERE interaction_id = :interaction_id
            """),
            {"interaction_id": interaction_id},
        )
        await session.commit()


async def update_step_status(
    interaction_id: str,
    step: str,
    status: str,
    tokens_estimated: Optional[int] = None,
    tokens_actual: Optional[int] = None,
) -> None:
    """
    Update the per-step status columns (recording_status, analysis_status,
    signal_jobs_status) so the dashboard can show exactly which step is running.
    """
    col_map = {
        "recording": "recording_status",
        "analysis": "analysis_status",
        "signal_jobs": "signal_jobs_status",
    }
    col = col_map.get(step)
    if not col:
        return

    extras = ""
    params: Dict[str, Any] = {"interaction_id": interaction_id, "status": status}
    if tokens_estimated is not None:
        extras += ", tokens_estimated = :tokens_estimated"
        params["tokens_estimated"] = tokens_estimated
    if tokens_actual is not None:
        extras += ", tokens_actual = :tokens_actual"
        params["tokens_actual"] = tokens_actual

    async with async_session_factory() as session:
        await session.execute(
            text(f"""
                UPDATE post_call_tasks
                SET {col} = :status{extras}, updated_at = NOW()
                WHERE interaction_id = :interaction_id
            """),
            params,
        )
        await session.commit()


async def mark_completed(
    interaction_id: str,
    tokens_actual: int,
    call_stage: str,
) -> None:
    """Transition IN_PROGRESS → COMPLETED."""
    async with async_session_factory() as session:
        await session.execute(
            text("""
                UPDATE post_call_tasks
                SET status = 'COMPLETED',
                    tokens_actual = :tokens_actual,
                    analysis_status = 'COMPLETED',
                    signal_jobs_status = 'COMPLETED',
                    completed_at = NOW(),
                    updated_at = NOW()
                WHERE interaction_id = :interaction_id
            """),
            {"interaction_id": interaction_id, "tokens_actual": tokens_actual},
        )
        await session.commit()
    logger.info(
        "task_completed",
        extra={"interaction_id": interaction_id, "call_stage": call_stage, "tokens": tokens_actual},
    )


async def mark_failed(
    interaction_id: str,
    error: str,
    error_type: str,
    retry_delay_seconds: int,
) -> None:
    """
    Transition IN_PROGRESS → FAILED. Sets next_attempt_after so the
    recovery job knows when this task is eligible for re-enqueue.
    """
    next_attempt = datetime.utcnow() + timedelta(seconds=retry_delay_seconds)
    async with async_session_factory() as session:
        await session.execute(
            text("""
                UPDATE post_call_tasks
                SET status = 'FAILED',
                    last_error = :error,
                    last_error_type = :error_type,
                    next_attempt_after = :next_attempt,
                    updated_at = NOW()
                WHERE interaction_id = :interaction_id
            """),
            {
                "interaction_id": interaction_id,
                "error": error,
                "error_type": error_type,
                "next_attempt": next_attempt,
            },
        )
        await session.commit()


async def mark_dead_letter(interaction_id: str, error: str) -> None:
    """Transition any status → DEAD_LETTER. Terminal state."""
    async with async_session_factory() as session:
        await session.execute(
            text("""
                UPDATE post_call_tasks
                SET status = 'DEAD_LETTER',
                    last_error = :error,
                    updated_at = NOW()
                WHERE interaction_id = :interaction_id
            """),
            {"interaction_id": interaction_id, "error": error},
        )
        await session.commit()
    logger.error(
        "task_dead_lettered_db",
        extra={"interaction_id": interaction_id, "error": error},
    )


async def get_stale_tasks() -> List[Dict[str, Any]]:
    """
    Return IN_PROGRESS tasks whose heartbeat has gone stale.
    Called by the recovery job on worker startup.

    A stale task means the worker that was processing it crashed or was
    killed without completing. These tasks need to be re-enqueued.
    """
    stale_cutoff = datetime.utcnow() - timedelta(seconds=settings.POSTCALL_TASK_STALE_SECONDS)
    async with async_session_factory() as session:
        result = await session.execute(
            text("""
                SELECT id, interaction_id, customer_id, campaign_id,
                       correlation_id, payload, attempt_count, max_attempts
                FROM post_call_tasks
                WHERE status = 'IN_PROGRESS'
                  AND last_heartbeat < :stale_cutoff
                ORDER BY created_at ASC
                LIMIT 100
            """),
            {"stale_cutoff": stale_cutoff},
        )
        rows = result.mappings().all()
    if rows:
        logger.warning(
            "stale_tasks_found",
            extra={"count": len(rows), "stale_cutoff": stale_cutoff.isoformat()},
        )
    return [dict(r) for r in rows]


async def reset_for_retry(interaction_id: str) -> None:
    """Reset a stale IN_PROGRESS task back to QUEUED for re-enqueue."""
    async with async_session_factory() as session:
        await session.execute(
            text("""
                UPDATE post_call_tasks
                SET status = 'QUEUED',
                    last_heartbeat = NULL,
                    celery_task_id = NULL,
                    updated_at = NOW()
                WHERE interaction_id = :interaction_id
                  AND status = 'IN_PROGRESS'
            """),
            {"interaction_id": interaction_id},
        )
        await session.commit()
