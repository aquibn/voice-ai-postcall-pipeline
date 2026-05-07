"""
Celery tasks for post-call processing.

Key changes from the original
-------------------------------
1. Recording and LLM run in parallel (asyncio.gather).  Previously the 45 s
   recording wait blocked the LLM entirely.  Now both start at the same time;
   the task completes in max(recording_time, llm_time) instead of their sum.

2. Short-transcript gate is enforced HERE, not only in the endpoint.  If a task
   is re-enqueued after a crash it passes through this gate again, preventing a
   crashed-and-restarted worker from sending a short call to the LLM.

3. Single retry mechanism.  The old code used BOTH Celery's self.retry() AND
   the PostCallRetryQueue, which caused double-processing.  Now:
     - RateLimitedError → Celery retry with the specific wait window
     - transient errors  → Celery retry with exponential backoff
     - permanent errors  → dead-letter via retry_queue

4. Signal jobs are triggered AFTER analysis completes, with the real result.
   The old code fired them immediately with an empty dict.

5. Exponential backoff: retry delay = POSTCALL_RETRY_BASE_DELAY * 2^attempt.

6. Correlation ID is threaded into every audit event so the full lifecycle of
   one interaction is queryable by correlation_id alone.
"""

import asyncio
import logging
from datetime import datetime
from typing import Any, Dict

from src.config import settings
from src.services.audit_logger import (
    audit_logger,
    EVENT_TASK_STARTED,
    EVENT_TASK_COMPLETED,
    EVENT_TASK_DEAD_LETTERED,
    EVENT_SIGNAL_JOBS_TRIGGERED,
    EVENT_SIGNAL_JOBS_FAILED,
    EVENT_LEAD_STAGE_UPDATED,
    EVENT_LEAD_STAGE_FAILED,
    EVENT_SHORT_CALL_FAST_PATH,
)
from src.services.post_call_processor import PostCallProcessor, PostCallContext
from src.services.rate_limiter import RateLimitedError
from src.services.recording import fetch_and_upload_recording
from src.services.retry_queue import retry_queue
from src.services.signal_jobs import trigger_signal_jobs, update_lead_stage
from src.services import task_store
from src.tasks.celery_app import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(
    name="process_interaction_end_background_task",
    bind=True,
    max_retries=settings.POSTCALL_MAX_RETRIES,
    acks_late=True,
    queue=settings.POSTCALL_CELERY_QUEUE,
)
def process_interaction_end_background_task(self, payload: Dict[str, Any]):
    """
    Main post-call processing task.

    Celery workers are synchronous; we spin an event loop per task.
    The short-transcript gate runs first so that a task re-enqueued after
    a crash still skips the LLM if the transcript is short.
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(_process_interaction(self, payload))
    except RateLimitedError as e:
        wait_s = max(settings.POSTCALL_RATE_LIMIT_RETRY_DELAY, e.wait_ms // 1000)
        logger.warning(
            "task_rate_limited",
            extra={
                "interaction_id": payload.get("interaction_id"),
                "wait_seconds": wait_s,
                "attempt": self.request.retries,
                "correlation_id": payload.get("correlation_id", ""),
            },
        )
        raise self.retry(exc=e, countdown=wait_s)
    except Exception as e:
        attempt = self.request.retries
        delay = settings.POSTCALL_RETRY_BASE_DELAY * (2 ** attempt)
        logger.exception(
            "task_failed",
            extra={
                "interaction_id": payload.get("interaction_id"),
                "attempt": attempt,
                "retry_in_seconds": delay,
                "error": str(e),
                "correlation_id": payload.get("correlation_id", ""),
            },
        )
        if attempt >= settings.POSTCALL_MAX_RETRIES:
            loop.run_until_complete(_dead_letter(payload, str(e)))
        else:
            raise self.retry(exc=e, countdown=delay)
    finally:
        loop.close()


async def _process_interaction(task, payload: Dict[str, Any]) -> None:
    interaction_id = payload["interaction_id"]
    correlation_id = payload.get("correlation_id", "")
    customer_id = payload.get("customer_id", "")
    campaign_id = payload.get("campaign_id", "")

    # Mark IN_PROGRESS in the durable task table — this is what makes crash
    # recovery possible. The recovery job finds stale IN_PROGRESS rows.
    await task_store.mark_started(interaction_id, task.request.id or "")

    audit_logger.log(
        EVENT_TASK_STARTED,
        interaction_id=interaction_id,
        correlation_id=correlation_id,
        customer_id=customer_id,
        campaign_id=campaign_id,
        step="task",
        status="started",
        extra={"attempt": task.request.retries},
    )

    ctx = PostCallContext(
        interaction_id=interaction_id,
        session_id=payload["session_id"],
        lead_id=payload["lead_id"],
        campaign_id=campaign_id,
        customer_id=customer_id,
        agent_id=payload["agent_id"],
        call_sid=payload.get("call_sid", ""),
        transcript_text=payload.get("transcript_text", ""),
        conversation_data=payload.get("conversation_data", {}),
        additional_data=payload.get("additional_data", {}),
        ended_at=datetime.fromisoformat(payload["ended_at"]),
        correlation_id=correlation_id,
        exotel_account_id=payload.get("exotel_account_id"),
    )

    # Short-transcript gate: re-checked here in case this task was re-enqueued
    # after a crash (the endpoint gate won't run again).
    transcript = ctx.conversation_data.get("transcript", [])
    if len(transcript) < settings.SHORT_TRANSCRIPT_TURN_THRESHOLD:
        audit_logger.log(
            EVENT_SHORT_CALL_FAST_PATH,
            interaction_id=interaction_id,
            correlation_id=correlation_id,
            customer_id=customer_id,
            campaign_id=campaign_id,
            step="task",
            extra={"turns": len(transcript)},
        )
        await _finish_short_call(ctx)
        return

    # Recording and LLM analysis are independent: run them in parallel.
    # A recording failure does not cancel the analysis.
    recording_s3_key, result = await asyncio.gather(
        fetch_and_upload_recording(
            interaction_id=ctx.interaction_id,
            call_sid=ctx.call_sid,
            exotel_account_id=ctx.exotel_account_id or "",
            correlation_id=correlation_id,
        ),
        PostCallProcessor().process_post_call(ctx, single_prompt=True),
        return_exceptions=True,
    )

    if isinstance(recording_s3_key, Exception):
        logger.warning(
            "recording_failed_analysis_continues",
            extra={
                "interaction_id": interaction_id,
                "error": str(recording_s3_key),
                "correlation_id": correlation_id,
            },
        )
        recording_s3_key = None

    # If analysis raised (including RateLimitedError), propagate so the
    # outer handler can apply the correct retry strategy.
    if isinstance(result, Exception):
        raise result

    # ── Signal jobs — fired with the REAL analysis result ────────────────────
    try:
        await trigger_signal_jobs(
            interaction_id=ctx.interaction_id,
            session_id=ctx.session_id,
            campaign_id=ctx.campaign_id,
            analysis_result=result.raw_response,
        )
        audit_logger.log(
            EVENT_SIGNAL_JOBS_TRIGGERED,
            interaction_id=interaction_id,
            correlation_id=correlation_id,
            customer_id=customer_id,
            campaign_id=campaign_id,
            step="signal_jobs",
            status="completed",
        )
    except Exception as e:
        audit_logger.log(
            EVENT_SIGNAL_JOBS_FAILED,
            interaction_id=interaction_id,
            correlation_id=correlation_id,
            customer_id=customer_id,
            campaign_id=campaign_id,
            step="signal_jobs",
            status="failed",
            error=str(e),
        )
        logger.warning("signal_jobs_failed", extra={"interaction_id": interaction_id, "error": str(e)})

    # ── Lead stage update ─────────────────────────────────────────────────────
    try:
        await update_lead_stage(
            lead_id=ctx.lead_id,
            interaction_id=ctx.interaction_id,
            call_stage=result.call_stage,
        )
        audit_logger.log(
            EVENT_LEAD_STAGE_UPDATED,
            interaction_id=interaction_id,
            correlation_id=correlation_id,
            customer_id=customer_id,
            campaign_id=campaign_id,
            step="lead_stage",
            status="completed",
            extra={"call_stage": result.call_stage},
        )
    except Exception as e:
        audit_logger.log(
            EVENT_LEAD_STAGE_FAILED,
            interaction_id=interaction_id,
            correlation_id=correlation_id,
            customer_id=customer_id,
            campaign_id=campaign_id,
            step="lead_stage",
            status="failed",
            error=str(e),
        )
        logger.warning("lead_stage_update_failed", extra={"interaction_id": interaction_id, "error": str(e)})

    # Mark COMPLETED in the durable task table.
    await task_store.mark_completed(
        interaction_id=interaction_id,
        tokens_actual=result.tokens_used,
        call_stage=result.call_stage,
    )

    audit_logger.log(
        EVENT_TASK_COMPLETED,
        interaction_id=interaction_id,
        correlation_id=correlation_id,
        customer_id=customer_id,
        campaign_id=campaign_id,
        step="task",
        status="completed",
        extra={
            "call_stage": result.call_stage,
            "recording_uploaded": recording_s3_key is not None,
            "tokens_used": result.tokens_used,
        },
    )


async def _finish_short_call(ctx: PostCallContext) -> None:
    """Update lead stage for a short call; no LLM needed."""
    try:
        await trigger_signal_jobs(
            interaction_id=ctx.interaction_id,
            session_id=ctx.session_id,
            campaign_id=ctx.campaign_id,
            analysis_result={"call_stage": "short_call"},
        )
    except Exception as e:
        logger.warning("short_call_signal_jobs_failed", extra={"error": str(e)})

    try:
        await update_lead_stage(
            lead_id=ctx.lead_id,
            interaction_id=ctx.interaction_id,
            call_stage="short_call",
        )
    except Exception as e:
        logger.warning("short_call_lead_stage_failed", extra={"error": str(e)})


async def _dead_letter(payload: Dict[str, Any], error: str) -> None:
    interaction_id = payload["interaction_id"]

    # Write terminal state to PostgreSQL — this is the replayable record.
    # An operator can set status back to QUEUED to re-process.
    await task_store.mark_dead_letter(interaction_id, error)

    await retry_queue.enqueue_retry(
        interaction_id=interaction_id,
        error=error,
        payload=payload,
        error_type="permanent",
        current_attempt=settings.POSTCALL_MAX_RETRIES + 1,
    )
    audit_logger.log(
        EVENT_TASK_DEAD_LETTERED,
        interaction_id=interaction_id,
        correlation_id=payload.get("correlation_id", ""),
        customer_id=payload.get("customer_id", ""),
        campaign_id=payload.get("campaign_id", ""),
        step="task",
        status="dead_lettered",
        error=error,
    )
