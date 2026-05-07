"""
PostCallProcessor — Runs LLM analysis on a completed call transcript.

Changes from the original
--------------------------
1. Pre-flight token check: acquire() is called BEFORE the LLM request, not
   after.  If the budget is exhausted, RateLimitedError is raised with a
   wait_ms hint so the caller (Celery task) can schedule an intelligent retry.

2. Post-call reconcile: after the real token count is known from the LLM
   response, reconcile() adjusts the bucket so customers that consistently
   use fewer tokens than the estimate don't get penalised.

3. customer_id, not agent_id, drives budget tracking.  The old circuit breaker
   froze at agent_id granularity, which meant one customer's burst could freeze
   agents serving a completely different customer.

4. 429 handling: if the provider returns HTTP 429, record_provider_429() is
   called so the capacity monitor can advise the dialler to slow down.  The
   exception propagates as RateLimitedError so the Celery task applies the
   correct retry delay (not the generic 60 s backoff).
"""

import json
import logging
from datetime import datetime
from dataclasses import dataclass
from typing import Any, Dict, Optional

from src.config import settings
from src.services.audit_logger import (
    audit_logger,
    EVENT_LLM_ACQUIRE,
    EVENT_LLM_CALLED,
    EVENT_LLM_COMPLETED,
    EVENT_LLM_FAILED,
    EVENT_LLM_RATE_LIMITED,
    EVENT_LLM_RECONCILED,
)
from src.services.circuit_breaker import capacity_monitor
from src.services.rate_limiter import rate_limiter, RateLimitedError

logger = logging.getLogger(__name__)


@dataclass
class PostCallContext:
    """Everything needed to process one completed call."""
    interaction_id: str
    session_id: str
    lead_id: str
    campaign_id: str
    customer_id: str
    agent_id: str
    call_sid: str
    transcript_text: str
    conversation_data: dict
    additional_data: dict
    ended_at: datetime
    correlation_id: str = ""
    exotel_account_id: Optional[str] = None


@dataclass
class AnalysisResult:
    call_stage: str
    entities: Dict[str, Any]
    summary: str
    raw_response: Dict[str, Any]
    tokens_used: int
    latency_ms: float
    provider: str
    model: str


class PostCallProcessor:

    async def process_post_call(
        self, ctx: PostCallContext, single_prompt: bool = True
    ) -> AnalysisResult:
        """
        Acquire token budget → call LLM → reconcile budget → return result.

        Raises RateLimitedError if token budget is exhausted; caller should
        retry after result.wait_ms milliseconds.
        """
        estimated = settings.LLM_AVG_TOKENS_PER_CALL

        # Pre-flight: reserve tokens before spending them.
        acquire_result = await rate_limiter.acquire(ctx.customer_id, estimated)

        audit_logger.log(
            EVENT_LLM_ACQUIRE,
            interaction_id=ctx.interaction_id,
            correlation_id=ctx.correlation_id,
            customer_id=ctx.customer_id,
            campaign_id=ctx.campaign_id,
            step="llm",
            status="allowed" if acquire_result.allowed else "rate_limited",
            tokens_estimated=estimated,
            extra={"wait_ms": acquire_result.wait_ms, "remaining": acquire_result.remaining},
        )

        if not acquire_result.allowed:
            audit_logger.log(
                EVENT_LLM_RATE_LIMITED,
                interaction_id=ctx.interaction_id,
                correlation_id=ctx.correlation_id,
                customer_id=ctx.customer_id,
                campaign_id=ctx.campaign_id,
                step="llm",
                status="rate_limited",
                tokens_estimated=estimated,
                extra={"wait_ms": acquire_result.wait_ms},
            )
            raise RateLimitedError(wait_ms=acquire_result.wait_ms)

        prompt = self._build_analysis_prompt(
            ctx.transcript_text, ctx.additional_data, single_prompt
        )

        audit_logger.log(
            EVENT_LLM_CALLED,
            interaction_id=ctx.interaction_id,
            correlation_id=ctx.correlation_id,
            customer_id=ctx.customer_id,
            campaign_id=ctx.campaign_id,
            step="llm",
        )

        start = datetime.utcnow()
        try:
            response = await self._call_llm(prompt)
        except Exception as e:
            error_str = str(e)
            is_429 = "429" in error_str or "rate_limit" in error_str.lower()
            if is_429:
                await capacity_monitor.record_provider_429(retry_after_seconds=60)
                await rate_limiter.reconcile(ctx.customer_id, estimated, 0)
                audit_logger.log(
                    EVENT_LLM_FAILED,
                    interaction_id=ctx.interaction_id,
                    correlation_id=ctx.correlation_id,
                    customer_id=ctx.customer_id,
                    campaign_id=ctx.campaign_id,
                    step="llm",
                    status="rate_limited",
                    error=error_str,
                )
                raise RateLimitedError(wait_ms=60_000)

            await rate_limiter.reconcile(ctx.customer_id, estimated, 0)
            audit_logger.log(
                EVENT_LLM_FAILED,
                interaction_id=ctx.interaction_id,
                correlation_id=ctx.correlation_id,
                customer_id=ctx.customer_id,
                campaign_id=ctx.campaign_id,
                step="llm",
                status="failed",
                error=error_str,
            )
            raise

        elapsed_ms = (datetime.utcnow() - start).total_seconds() * 1000
        result = self._parse_response(response, elapsed_ms)

        # Reconcile: credit back over-estimate or deduct under-estimate.
        await rate_limiter.reconcile(ctx.customer_id, estimated, result.tokens_used)

        audit_logger.log(
            EVENT_LLM_COMPLETED,
            interaction_id=ctx.interaction_id,
            correlation_id=ctx.correlation_id,
            customer_id=ctx.customer_id,
            campaign_id=ctx.campaign_id,
            step="llm",
            status="completed",
            tokens_estimated=estimated,
            tokens_actual=result.tokens_used,
            latency_ms=int(elapsed_ms),
            extra={"call_stage": result.call_stage},
        )
        audit_logger.log(
            EVENT_LLM_RECONCILED,
            interaction_id=ctx.interaction_id,
            correlation_id=ctx.correlation_id,
            customer_id=ctx.customer_id,
            campaign_id=ctx.campaign_id,
            step="llm",
            tokens_estimated=estimated,
            tokens_actual=result.tokens_used,
            extra={"delta": estimated - result.tokens_used},
        )

        await self._update_interaction_metadata(ctx.interaction_id, result)
        return result

    def _build_analysis_prompt(
        self, transcript: str, additional_data: dict, single_prompt: bool
    ) -> str:
        system_prompt = (
            "You are a call analysis assistant. Analyze the following call transcript "
            "and extract:\n"
            "1. call_stage: The outcome/disposition of the call\n"
            "2. entities: Key information mentioned (dates, times, amounts, names)\n"
            "3. summary: A brief summary of what happened\n\n"
            "Respond in JSON format:\n"
            '{"call_stage": "...", "entities": {...}, "summary": "..."}'
        )
        return (
            f"{system_prompt}\n\n"
            f"Transcript:\n{transcript}\n\n"
            f"Additional context:\n{json.dumps(additional_data)}"
        )

    async def _call_llm(self, prompt: str) -> dict:
        """
        Call the configured LLM provider.
        In production: httpx POST to the provider API with Authorization header.
        A 429 response should raise an exception containing '429' in the message.
        """
        return {
            "call_stage": "unknown",
            "entities": {},
            "summary": "Mock analysis result",
            "usage": {"total_tokens": 1500},
        }

    def _parse_response(self, response: dict, latency_ms: float) -> AnalysisResult:
        return AnalysisResult(
            call_stage=response.get("call_stage", "unknown"),
            entities=response.get("entities", {}),
            summary=response.get("summary", ""),
            raw_response=response,
            tokens_used=response.get("usage", {}).get("total_tokens", 0),
            latency_ms=latency_ms,
            provider=settings.LLM_PROVIDER,
            model=settings.LLM_MODEL,
        )

    async def _update_interaction_metadata(
        self, interaction_id: str, result: AnalysisResult
    ) -> None:
        """
        Merge analysis results into interaction_metadata JSONB.

        In production:
            UPDATE interactions
            SET interaction_metadata = interaction_metadata || $2::jsonb,
                updated_at = NOW()
            WHERE id = $1

        Using || (merge) not = (replace) makes retries idempotent — a re-run
        that produces the same call_stage won't erase other previously written
        metadata fields.
        """
        logger.info(
            "metadata_updated",
            extra={"interaction_id": interaction_id, "call_stage": result.call_stage},
        )


post_call_processor = PostCallProcessor()
