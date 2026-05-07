"""
FastAPI endpoint for ending an interaction.

POST /session/{session_id}/interaction/{interaction_id}/end

Called by Exotel (telephony provider) when a call disconnects.  Exotel has a
5-second timeout and will retry on no response, so this endpoint must reply
within that window.

Changes from the original
--------------------------
1. Correlation ID: a UUID generated here and threaded through every downstream
   log event.  Paste it into your log aggregator to see the full lifecycle of
   one interaction across all services.

2. Signal jobs timing fixed: the old code fired trigger_signal_jobs() with an
   empty analysis_result {} BEFORE Celery had done any analysis.  Downstream
   systems received empty payloads silently.
     - Short calls: signal_jobs fire here with {"call_stage": "short_call"}.
     - Long calls: only update_lead_stage("processing") fires here for UI
       feedback.  signal_jobs fires inside the Celery task, after analysis
       completes, with the real result.

3. Short-transcript gate: threshold is read from settings (configurable).

4. The gate is also enforced inside the Celery task so re-enqueued tasks after
   a crash don't bypass it.
"""

import asyncio
import logging
from datetime import datetime
from typing import Any, Dict, Optional
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.config import settings
from src.services.audit_logger import (
    audit_logger,
    EVENT_WEBHOOK_RECEIVED,
    EVENT_TASK_ENQUEUED,
    EVENT_SHORT_CALL_FAST_PATH,
)
from src.services.circuit_breaker import capacity_monitor
from src.services.signal_jobs import trigger_signal_jobs, update_lead_stage
from src.services import task_store
from src.tasks.celery_tasks import process_interaction_end_background_task

logger = logging.getLogger(__name__)
router = APIRouter()


class InteractionEndRequest(BaseModel):
    call_sid: Optional[str] = None
    duration_seconds: Optional[int] = None
    call_status: Optional[str] = None
    additional_data: Optional[Dict[str, Any]] = None


class InteractionEndResponse(BaseModel):
    status: str
    interaction_id: str
    message: str
    correlation_id: str


@router.post(
    "/session/{session_id}/interaction/{interaction_id}/end",
    response_model=InteractionEndResponse,
)
async def end_interaction(
    session_id: UUID,
    interaction_id: UUID,
    request: InteractionEndRequest,
):
    """
    End an interaction and trigger post-call processing.

    Returns 200 immediately; heavy work happens asynchronously in Celery.
    The correlation_id in the response ties all downstream log events together.
    """
    correlation_id = str(uuid4())

    try:
        # Idempotency guard: Exotel retries the webhook if we don't respond
        # within 5 seconds. Without this check, a slow DB write could cause
        # the same interaction to be enqueued and processed twice.
        from src.utils.redis_client import redis_client as _redis
        idempotency_key = f"webhook:processed:{interaction_id}"
        already_processed = await _redis.set(
            idempotency_key, correlation_id, ex=3600, nx=True
        )
        if not already_processed:
            existing_correlation_id = await _redis.get(idempotency_key)
            logger.info(
                "webhook_duplicate_suppressed",
                extra={
                    "interaction_id": str(interaction_id),
                    "original_correlation_id": existing_correlation_id,
                },
            )
            return InteractionEndResponse(
                status="ok",
                interaction_id=str(interaction_id),
                message="Already processing",
                correlation_id=existing_correlation_id or correlation_id,
            )

        interaction = await _load_interaction(interaction_id)

        if not interaction:
            raise HTTPException(status_code=404, detail="Interaction not found")

        await _update_interaction_status(
            interaction_id=str(interaction_id),
            status="ENDED",
            ended_at=datetime.utcnow(),
            duration=request.duration_seconds,
            call_sid=request.call_sid,
        )

        audit_logger.log(
            EVENT_WEBHOOK_RECEIVED,
            interaction_id=str(interaction_id),
            correlation_id=correlation_id,
            customer_id=interaction.get("customer_id", ""),
            campaign_id=interaction.get("campaign_id", ""),
            step="webhook",
            status="received",
            extra={
                "duration_seconds": request.duration_seconds,
                "call_status": request.call_status,
            },
        )

        transcript = interaction.get("conversation_data", {}).get("transcript", [])
        is_short = len(transcript) < settings.SHORT_TRANSCRIPT_TURN_THRESHOLD

        if is_short:
            audit_logger.log(
                EVENT_SHORT_CALL_FAST_PATH,
                interaction_id=str(interaction_id),
                correlation_id=correlation_id,
                customer_id=interaction.get("customer_id", ""),
                campaign_id=interaction.get("campaign_id", ""),
                step="webhook",
                extra={"turns": len(transcript)},
            )
            asyncio.create_task(
                trigger_signal_jobs(
                    interaction_id=str(interaction_id),
                    session_id=str(session_id),
                    campaign_id=interaction["campaign_id"],
                    analysis_result={"call_stage": "short_call"},
                )
            )
            asyncio.create_task(
                update_lead_stage(
                    lead_id=interaction["lead_id"],
                    interaction_id=str(interaction_id),
                    call_stage="short_call",
                )
            )

        else:
            transcript_text = "\n".join(
                f"{turn.get('role', 'unknown')}: {turn.get('content', '')}"
                for turn in transcript
            )

            celery_payload = {
                "interaction_id": str(interaction_id),
                "session_id": str(session_id),
                "lead_id": interaction["lead_id"],
                "campaign_id": interaction["campaign_id"],
                "customer_id": interaction["customer_id"],
                "agent_id": interaction["agent_id"],
                "call_sid": request.call_sid,
                "transcript_text": transcript_text,
                "conversation_data": interaction.get("conversation_data", {}),
                "additional_data": request.additional_data or {},
                "ended_at": datetime.utcnow().isoformat(),
                "exotel_account_id": interaction.get("exotel_account_id"),
                "correlation_id": correlation_id,
            }

            # Create the durable task row BEFORE enqueuing into Celery.
            # If the worker picks up the task before this insert completes
            # (race), mark_started() will upsert. If Celery broker restarts
            # before the worker picks it up, the row still exists for recovery.
            await task_store.create_task(
                interaction_id=str(interaction_id),
                customer_id=interaction["customer_id"],
                campaign_id=interaction["campaign_id"],
                correlation_id=correlation_id,
                payload=celery_payload,
            )

            task = process_interaction_end_background_task.apply_async(
                args=[celery_payload],
                queue=settings.POSTCALL_CELERY_QUEUE,
            )

            audit_logger.log(
                EVENT_TASK_ENQUEUED,
                interaction_id=str(interaction_id),
                correlation_id=correlation_id,
                customer_id=interaction.get("customer_id", ""),
                campaign_id=interaction.get("campaign_id", ""),
                step="webhook",
                status="enqueued",
                extra={"celery_task_id": task.id},
            )

            # Signal the UI that processing has started; actual signal_jobs
            # fire from the Celery task after LLM analysis completes.
            asyncio.create_task(
                update_lead_stage(
                    lead_id=interaction["lead_id"],
                    interaction_id=str(interaction_id),
                    call_stage="processing",
                )
            )

        return InteractionEndResponse(
            status="ok",
            interaction_id=str(interaction_id),
            message="Interaction ended, processing enqueued",
            correlation_id=correlation_id,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(
            "end_interaction_failed",
            extra={
                "interaction_id": str(interaction_id),
                "correlation_id": correlation_id,
                "error": str(e),
            },
        )
        raise HTTPException(status_code=500, detail="Internal server error")


async def _load_interaction(interaction_id: UUID) -> Optional[Dict[str, Any]]:
    """
    Load interaction from the database.
    In production: SELECT * FROM interactions WHERE id = $1
    """
    return {
        "id": str(interaction_id),
        "lead_id": "mock-lead-id",
        "campaign_id": "mock-campaign-id",
        "customer_id": "mock-customer-id",
        "agent_id": "mock-agent-id",
        "exotel_account_id": "mock-exotel-account",
        "conversation_data": {
            "transcript": [
                {"role": "agent", "content": "Hello, am I speaking with Mr. Sharma?"},
                {"role": "customer", "content": "Yes, speaking."},
                {"role": "agent", "content": "I'm calling from XYZ about your recent inquiry."},
                {"role": "customer", "content": "Oh yes, I was looking at the product."},
                {"role": "agent", "content": "Would you like to schedule a demo?"},
                {"role": "customer", "content": "Sure, let's do tomorrow at 3 PM."},
                {"role": "agent", "content": "Perfect, I've booked a demo for tomorrow at 3 PM."},
                {"role": "customer", "content": "Thank you, bye."},
            ]
        },
    }


@router.get("/capacity")
async def get_capacity(customer_id: Optional[str] = None):
    """
    Dialler polls this before dispatching each call.
    Returns recommended_dispatch_delay_ms — how long to wait before next call.

    This is the API surface for the proportional backpressure signal.
    The dialler reads this; it never sees a binary freeze.
    """
    signal = await capacity_monitor.check_capacity(customer_id)
    return {
        "capacity_ratio": round(signal.capacity_ratio, 3),
        "recommended_dispatch_delay_ms": signal.recommended_dispatch_delay_ms,
        "is_healthy": signal.is_healthy,
        "customer_capacity_ratios": signal.customer_capacity_ratios,
    }


async def _update_interaction_status(
    interaction_id: str,
    status: str,
    ended_at: datetime,
    duration: Optional[int],
    call_sid: Optional[str],
) -> None:
    """
    Update interaction status in the database.
    In production:
        UPDATE interactions
        SET status = $2, ended_at = $3, duration_seconds = $4, call_sid = $5
        WHERE id = $1
    """
    logger.info(
        "interaction_status_updated",
        extra={
            "interaction_id": interaction_id,
            "status": status,
            "ended_at": ended_at.isoformat(),
        },
    )
