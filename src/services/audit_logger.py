"""
Structured audit logger for the post-call processing pipeline.

Every significant event in the pipeline writes a record here.  The audit log
is the single source of truth for answering:
  "What happened to interaction X, and when?"
  "Which step failed, and what was the error?"
  "How many tokens did customer Y consume in the last hour?"

Implementation
--------------
Events are written to two places in parallel:
  1. Python structured log (JSON) — picked up by the log aggregator (Datadog/
     CloudWatch/etc.) for alerting and search.
  2. interaction_audit_log table — for long-term retention and SQL queries.

The DB write is non-blocking (fire-and-forget via asyncio.create_task) so audit
logging never adds latency to the hot path.  Lost audit writes on crash are
acceptable; the structured log is the durable record.

Correlation ID
--------------
A UUID generated at the webhook entry point and threaded through every log event
for the lifetime of that request.  Paste it into your log aggregator to see the
full lifecycle of one call in chronological order across all services.
"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from uuid import UUID

from src.utils.db import async_session_factory

logger = logging.getLogger(__name__)

# All valid event types — explicit list prevents typos in callers.
EVENT_WEBHOOK_RECEIVED = "webhook_received"
EVENT_TASK_ENQUEUED = "task_enqueued"
EVENT_TASK_STARTED = "task_started"
EVENT_TASK_COMPLETED = "task_completed"
EVENT_TASK_FAILED = "task_failed"
EVENT_TASK_DEAD_LETTERED = "task_dead_lettered"

EVENT_RECORDING_POLL_START = "recording_poll_start"
EVENT_RECORDING_POLL_ATTEMPT = "recording_poll_attempt"
EVENT_RECORDING_UPLOADED = "recording_uploaded"
EVENT_RECORDING_MISSING = "recording_missing"

EVENT_LLM_ACQUIRE = "llm_token_acquire"
EVENT_LLM_RATE_LIMITED = "llm_rate_limited"
EVENT_LLM_CALLED = "llm_called"
EVENT_LLM_COMPLETED = "llm_completed"
EVENT_LLM_FAILED = "llm_failed"
EVENT_LLM_RECONCILED = "llm_token_reconciled"

EVENT_SIGNAL_JOBS_TRIGGERED = "signal_jobs_triggered"
EVENT_SIGNAL_JOBS_FAILED = "signal_jobs_failed"
EVENT_LEAD_STAGE_UPDATED = "lead_stage_updated"
EVENT_LEAD_STAGE_FAILED = "lead_stage_update_failed"

EVENT_SHORT_CALL_FAST_PATH = "short_call_fast_path"


class AuditLogger:
    def log(
        self,
        event_type: str,
        interaction_id: str,
        correlation_id: str,
        customer_id: str = "",
        campaign_id: str = "",
        step: str = "",
        status: str = "",
        error: Optional[str] = None,
        tokens_estimated: Optional[int] = None,
        tokens_actual: Optional[int] = None,
        latency_ms: Optional[int] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Emit one structured log event and schedule an async DB write.

        Callers should not await this — it returns immediately.
        """
        payload: Dict[str, Any] = {
            "event_type": event_type,
            "interaction_id": interaction_id,
            "correlation_id": correlation_id,
            "customer_id": customer_id,
            "campaign_id": campaign_id,
            "step": step,
            "status": status,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        if error:
            payload["error"] = error
        if tokens_estimated is not None:
            payload["tokens_estimated"] = tokens_estimated
        if tokens_actual is not None:
            payload["tokens_actual"] = tokens_actual
        if latency_ms is not None:
            payload["latency_ms"] = latency_ms
        if extra:
            payload.update(extra)

        # Structured JSON log — picked up by log aggregator.
        log_level = logging.ERROR if status == "failed" else logging.INFO
        logger.log(log_level, event_type, extra=payload)

        # Async DB write — non-blocking, best-effort.
        asyncio.create_task(self._write_to_db(payload))

    async def _write_to_db(self, payload: Dict[str, Any]) -> None:
        try:
            async with async_session_factory() as session:
                await session.execute(
                    """
                    INSERT INTO interaction_audit_log (
                        interaction_id, customer_id, correlation_id,
                        event_type, step, status,
                        event_data, error_message,
                        tokens_estimated, tokens_actual, latency_ms
                    ) VALUES (
                        :interaction_id, :customer_id, :correlation_id,
                        :event_type, :step, :status,
                        :event_data::jsonb, :error_message,
                        :tokens_estimated, :tokens_actual, :latency_ms
                    )
                    """,
                    {
                        "interaction_id": payload.get("interaction_id"),
                        "customer_id": payload.get("customer_id") or None,
                        "correlation_id": payload.get("correlation_id"),
                        "event_type": payload["event_type"],
                        "step": payload.get("step") or None,
                        "status": payload.get("status") or None,
                        "event_data": str(
                            {k: v for k, v in payload.items() if k not in {
                                "interaction_id", "customer_id", "correlation_id",
                                "event_type", "step", "status", "error", "ts",
                                "tokens_estimated", "tokens_actual", "latency_ms",
                            }}
                        ),
                        "error_message": payload.get("error"),
                        "tokens_estimated": payload.get("tokens_estimated"),
                        "tokens_actual": payload.get("tokens_actual"),
                        "latency_ms": payload.get("latency_ms"),
                    },
                )
                await session.commit()
        except Exception:
            # DB write failure must never crash the pipeline.
            logger.exception("audit_db_write_failed", extra={"event": payload.get("event_type")})


audit_logger = AuditLogger()
