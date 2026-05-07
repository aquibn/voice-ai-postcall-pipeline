"""
Tests for the post-call processing pipeline.

Coverage:
  - Rate limiter: token bucket acquire/reconcile, per-customer isolation
  - Recording pipeline: exponential backoff, parallel with LLM
  - Capacity monitor: proportional delay (not binary freeze)
  - Retry queue: error-type delays, dead-letter
  - API endpoint: correlation ID, signal_jobs timing, short-transcript gate
  - Celery task: parallel gather, short-transcript gate in worker
"""

import asyncio
import json
import pytest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch, call

from src.config import settings
from src.services.post_call_processor import PostCallContext, PostCallProcessor, AnalysisResult
from src.services.rate_limiter import TokenBucketRateLimiter, RateLimitedError
from src.services.recording import fetch_and_upload_recording
from src.services.circuit_breaker import CapacityMonitor
from src.services.retry_queue import PostCallRetryQueue


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_context(turns: int = 8, customer_id: str = "cust-001", **kwargs) -> PostCallContext:
    transcript = [
        {"role": "agent" if i % 2 == 0 else "customer", "content": f"Turn {i}"}
        for i in range(turns)
    ]
    return PostCallContext(
        interaction_id="iid-001",
        session_id="sid-001",
        lead_id="lid-001",
        campaign_id="cmp-001",
        customer_id=customer_id,
        agent_id="agt-001",
        call_sid="call-001",
        transcript_text="\n".join(f"{t['role']}: {t['content']}" for t in transcript),
        conversation_data={"transcript": transcript},
        additional_data={},
        ended_at=datetime.utcnow(),
        correlation_id="corr-001",
        **kwargs,
    )


# ── Rate limiter tests ────────────────────────────────────────────────────────

class TestRateLimiter:

    @pytest.mark.asyncio
    async def test_acquire_allowed_when_bucket_has_tokens(self):
        """Tokens available → allowed=True, wait_ms=0."""
        limiter = TokenBucketRateLimiter()

        with patch("src.services.rate_limiter.redis_client") as mock_redis:
            # Script returns [1, 0, 88500] — allowed, no wait, plenty remaining
            mock_redis.script_load = AsyncMock(return_value="sha1")
            mock_redis.evalsha = AsyncMock(return_value=[1, 0, 88500])
            mock_redis.get = AsyncMock(return_value=None)

            result = await limiter.acquire("cust-001", 1500)

        assert result.allowed is True
        assert result.wait_ms == 0

    @pytest.mark.asyncio
    async def test_acquire_denied_when_global_bucket_empty(self):
        """Global bucket exhausted → allowed=False, wait_ms > 0."""
        limiter = TokenBucketRateLimiter()

        with patch("src.services.rate_limiter.redis_client") as mock_redis:
            mock_redis.script_load = AsyncMock(return_value="sha1")
            # Global bucket returns denied with 3000ms wait
            mock_redis.evalsha = AsyncMock(return_value=[0, 3000, 0])
            mock_redis.get = AsyncMock(return_value=None)

            result = await limiter.acquire("cust-001", 1500)

        assert result.allowed is False
        assert result.wait_ms == 3000

    @pytest.mark.asyncio
    async def test_acquire_credits_back_global_when_customer_denied(self):
        """If global passes but customer bucket is empty, global tokens are credited back."""
        limiter = TokenBucketRateLimiter()

        with patch("src.services.rate_limiter.redis_client") as mock_redis:
            mock_redis.script_load = AsyncMock(return_value="sha1")
            mock_redis.get = AsyncMock(return_value=None)

            evalsha_calls = []

            async def evalsha_side_effect(sha, num_keys, *args):
                evalsha_calls.append(args)
                # First call = global (allowed), second = customer (denied), third = credit-back
                if len(evalsha_calls) == 1:
                    return [1, 0, 88500]   # global: allowed
                elif len(evalsha_calls) == 2:
                    return [0, 5000, 0]    # customer: denied
                else:
                    return 88500           # reconcile credit-back

            mock_redis.evalsha = AsyncMock(side_effect=evalsha_side_effect)

            result = await limiter.acquire("cust-001", 1500)

        assert result.allowed is False
        assert result.wait_ms == 5000
        # Three evalsha calls: global acquire, customer acquire, global credit-back
        assert len(evalsha_calls) == 3

    @pytest.mark.asyncio
    async def test_two_customers_are_isolated(self):
        """Customer A being rate-limited does not affect Customer B's bucket."""
        limiter = TokenBucketRateLimiter()

        with patch("src.services.rate_limiter.redis_client") as mock_redis:
            mock_redis.script_load = AsyncMock(return_value="sha1")
            mock_redis.get = AsyncMock(return_value=None)

            call_count = 0

            async def evalsha_side_effect(sha, num_keys, key, *args):
                nonlocal call_count
                call_count += 1
                # Customer A's bucket is exhausted; global and Customer B are not
                if "cust-a" in str(key):
                    return [0, 5000, 0]
                return [1, 0, 85000]

            mock_redis.evalsha = AsyncMock(side_effect=evalsha_side_effect)

            result_b = await limiter.acquire("cust-b", 1500)

        assert result_b.allowed is True


# ── Recording pipeline tests ──────────────────────────────────────────────────

class TestRecordingPipeline:

    @pytest.mark.asyncio
    async def test_returns_s3_key_on_first_poll_success(self):
        """Recording available immediately (at first poll) → returns S3 key quickly."""
        with patch("src.services.recording.asyncio.sleep", new_callable=AsyncMock), \
             patch("src.services.recording._fetch_exotel_recording_url",
                   new_callable=AsyncMock, return_value="https://exotel/rec.mp3") as mock_fetch, \
             patch("src.services.recording._upload_to_s3",
                   new_callable=AsyncMock, return_value="recordings/iid-001.mp3"):

            result = await fetch_and_upload_recording("iid-001", "call-001", "acct-001")

        assert result == "recordings/iid-001.mp3"
        # Only one fetch needed — no wasted polls
        mock_fetch.assert_called_once()

    @pytest.mark.asyncio
    async def test_retries_on_404_then_succeeds(self):
        """Recording not ready on first two polls (404 = None), succeeds on third."""
        attempt = 0

        async def fake_fetch(call_sid, account_id):
            nonlocal attempt
            attempt += 1
            if attempt < 3:
                return None  # 404 not ready
            return "https://exotel/rec.mp3"

        with patch("src.services.recording.asyncio.sleep", new_callable=AsyncMock), \
             patch("src.services.recording._fetch_exotel_recording_url",
                   side_effect=fake_fetch), \
             patch("src.services.recording._upload_to_s3",
                   new_callable=AsyncMock, return_value="recordings/iid-001.mp3"), \
             patch("src.services.recording.audit_logger"):

            result = await fetch_and_upload_recording("iid-001", "call-001", "acct-001")

        assert result == "recordings/iid-001.mp3"
        assert attempt == 3

    @pytest.mark.asyncio
    async def test_returns_none_after_all_attempts_exhausted(self):
        """All polls return None (recording never arrives) → returns None, logs error."""
        with patch("src.services.recording.asyncio.sleep", new_callable=AsyncMock), \
             patch("src.services.recording._fetch_exotel_recording_url",
                   new_callable=AsyncMock, return_value=None), \
             patch("src.services.recording.audit_logger"), \
             patch("src.services.recording.logger") as mock_log:

            result = await fetch_and_upload_recording("iid-001", "call-001", "acct-001")

        assert result is None
        mock_log.error.assert_called_once()
        # Error should mention exhausted attempts — visible to on-call
        assert "exhausted" in mock_log.error.call_args[0][0]

    @pytest.mark.asyncio
    async def test_missing_call_sid_skips_fetch(self):
        """No call_sid means no recording to fetch — skips immediately."""
        with patch("src.services.recording._fetch_exotel_recording_url",
                   new_callable=AsyncMock) as mock_fetch:
            result = await fetch_and_upload_recording("iid-001", "", "acct-001")

        assert result is None
        mock_fetch.assert_not_called()


# ── Capacity monitor tests ─────────────────────────────────────────────────────

class TestCapacityMonitor:

    @pytest.mark.asyncio
    async def test_zero_delay_when_below_low_threshold(self):
        """Below 70% usage → no dispatch delay (full speed)."""
        monitor = CapacityMonitor()
        with patch.object(monitor, "_is_provider_healthy", return_value=True), \
             patch("src.services.circuit_breaker.rate_limiter") as mock_rl:
            mock_rl.get_global_capacity_ratio = AsyncMock(return_value=0.50)

            signal = await monitor.check_capacity()

        assert signal.recommended_dispatch_delay_ms == 0
        assert signal.is_healthy is True

    @pytest.mark.asyncio
    async def test_proportional_delay_between_thresholds(self):
        """At 82% usage (between 70% and 95%) → delay is between 0 and 5000ms."""
        monitor = CapacityMonitor()
        with patch.object(monitor, "_is_provider_healthy", return_value=True), \
             patch("src.services.circuit_breaker.rate_limiter") as mock_rl:
            mock_rl.get_global_capacity_ratio = AsyncMock(return_value=0.82)

            signal = await monitor.check_capacity()

        assert 0 < signal.recommended_dispatch_delay_ms < 5000

    @pytest.mark.asyncio
    async def test_max_delay_at_high_threshold(self):
        """At 95%+ usage → maximum dispatch delay (5000ms), not a freeze."""
        monitor = CapacityMonitor()
        with patch.object(monitor, "_is_provider_healthy", return_value=True), \
             patch("src.services.circuit_breaker.rate_limiter") as mock_rl:
            mock_rl.get_global_capacity_ratio = AsyncMock(return_value=0.98)

            signal = await monitor.check_capacity()

        assert signal.recommended_dispatch_delay_ms == 5000
        # Critically: the dialler is NOT frozen — it just waits 5s between dispatches
        assert signal.is_healthy is True

    @pytest.mark.asyncio
    async def test_provider_429_increases_delay(self):
        """Active 429 from provider bumps delay to at least 10s."""
        monitor = CapacityMonitor()
        with patch.object(monitor, "_is_provider_healthy", return_value=False), \
             patch("src.services.circuit_breaker.rate_limiter") as mock_rl:
            mock_rl.get_global_capacity_ratio = AsyncMock(return_value=0.50)

            signal = await monitor.check_capacity()

        assert signal.recommended_dispatch_delay_ms >= 10_000
        assert signal.is_healthy is False


# ── Retry queue tests ──────────────────────────────────────────────────────────

class TestRetryQueue:

    @pytest.mark.asyncio
    async def test_transient_error_uses_exponential_backoff(self):
        """Transient error: delay = 30 * 2^attempt."""
        queue = PostCallRetryQueue(max_retries=3)
        assert queue._delay_for_error("transient", 0) == 30
        assert queue._delay_for_error("transient", 1) == 60
        assert queue._delay_for_error("transient", 2) == 120
        assert queue._delay_for_error("transient", 3) == 240

    @pytest.mark.asyncio
    async def test_rate_limit_error_uses_fixed_60s(self):
        """Rate limit error always waits 60s (provider Retry-After window)."""
        queue = PostCallRetryQueue()
        for attempt in range(4):
            assert queue._delay_for_error("rate_limit", attempt) == 60

    @pytest.mark.asyncio
    async def test_transient_delay_capped_at_600s(self):
        """Exponential backoff caps at 600s to prevent absurd waits."""
        queue = PostCallRetryQueue()
        assert queue._delay_for_error("transient", 10) == 600

    @pytest.mark.asyncio
    async def test_dead_lettered_when_max_retries_exceeded(self):
        """When attempt > max_retries, task goes to dead letter, returns False."""
        queue = PostCallRetryQueue(max_retries=3)

        with patch("src.services.retry_queue.redis_client") as mock_redis, \
             patch.object(queue, "_dead_letter", new_callable=AsyncMock) as mock_dl:
            mock_redis.zadd = AsyncMock()
            mock_redis.setex = AsyncMock()

            result = await queue.enqueue_retry(
                "iid-001", "some error", {}, "transient", current_attempt=3
            )

        assert result is False
        mock_dl.assert_called_once()

    @pytest.mark.asyncio
    async def test_permanent_error_dead_letters_immediately(self):
        """Permanent error dead-letters on first attempt regardless of max_retries."""
        queue = PostCallRetryQueue(max_retries=3)

        with patch("src.services.retry_queue.redis_client") as mock_redis, \
             patch.object(queue, "_dead_letter", new_callable=AsyncMock) as mock_dl:
            mock_redis.zadd = AsyncMock()

            result = await queue.enqueue_retry(
                "iid-001", "permanent error", {}, "permanent", current_attempt=0
            )

        assert result is False
        mock_dl.assert_called_once()


# ── PostCallProcessor tests ────────────────────────────────────────────────────

class TestPostCallProcessor:

    @pytest.mark.asyncio
    async def test_raises_rate_limited_when_budget_exhausted(self):
        """If token bucket is exhausted, RateLimitedError is raised before any LLM call."""
        ctx = make_context()
        processor = PostCallProcessor()

        with patch("src.services.post_call_processor.rate_limiter") as mock_rl, \
             patch("src.services.post_call_processor.audit_logger"), \
             patch.object(processor, "_call_llm", new_callable=AsyncMock) as mock_llm:

            from src.services.rate_limiter import AcquireResult
            mock_rl.acquire = AsyncMock(
                return_value=AcquireResult(allowed=False, wait_ms=3000, remaining=0)
            )

            with pytest.raises(RateLimitedError) as exc_info:
                await processor.process_post_call(ctx)

        assert exc_info.value.wait_ms == 3000
        mock_llm.assert_not_called()  # LLM never called when rate limited

    @pytest.mark.asyncio
    async def test_reconcile_called_with_actual_tokens(self):
        """After LLM call, reconcile is called with the real token count."""
        ctx = make_context()
        processor = PostCallProcessor()

        with patch("src.services.post_call_processor.rate_limiter") as mock_rl, \
             patch("src.services.post_call_processor.audit_logger"), \
             patch.object(processor, "_call_llm", new_callable=AsyncMock) as mock_llm, \
             patch.object(processor, "_update_interaction_metadata", new_callable=AsyncMock):

            from src.services.rate_limiter import AcquireResult
            mock_rl.acquire = AsyncMock(
                return_value=AcquireResult(allowed=True, wait_ms=0, remaining=88000)
            )
            mock_rl.reconcile = AsyncMock()
            mock_llm.return_value = {
                "call_stage": "rebook_confirmed",
                "entities": {"date": "tomorrow 3pm"},
                "summary": "Customer confirmed rebook.",
                "usage": {"total_tokens": 1200},  # less than the 1500 estimate
            }

            result = await processor.process_post_call(ctx)

        assert result.tokens_used == 1200
        # reconcile(customer_id, estimated=1500, actual=1200) → credits back 300
        mock_rl.reconcile.assert_called_once_with(ctx.customer_id, 1500, 1200)

    @pytest.mark.asyncio
    async def test_provider_429_raises_rate_limited_error(self):
        """When the LLM returns 429, RateLimitedError is raised and provider flag is set."""
        ctx = make_context()
        processor = PostCallProcessor()

        with patch("src.services.post_call_processor.rate_limiter") as mock_rl, \
             patch("src.services.post_call_processor.capacity_monitor") as mock_cm, \
             patch("src.services.post_call_processor.audit_logger"), \
             patch.object(processor, "_call_llm",
                          new_callable=AsyncMock,
                          side_effect=Exception("HTTP 429 Too Many Requests")):

            from src.services.rate_limiter import AcquireResult
            mock_rl.acquire = AsyncMock(
                return_value=AcquireResult(allowed=True, wait_ms=0, remaining=88000)
            )
            mock_rl.reconcile = AsyncMock()
            mock_cm.record_provider_429 = AsyncMock()

            with pytest.raises(RateLimitedError):
                await processor.process_post_call(ctx)

        mock_cm.record_provider_429.assert_called_once()


# ── Celery task tests ─────────────────────────────────────────────────────────

class TestCeleryTask:

    def _make_payload(self, turns: int = 8, **kwargs):
        transcript = [
            {"role": "agent" if i % 2 == 0 else "customer", "content": f"Turn {i}"}
            for i in range(turns)
        ]
        return {
            "interaction_id": "iid-001",
            "session_id": "sid-001",
            "lead_id": "lid-001",
            "campaign_id": "cmp-001",
            "customer_id": "cust-001",
            "agent_id": "agt-001",
            "call_sid": "call-001",
            "transcript_text": "\n".join(f"{t['role']}: {t['content']}" for t in transcript),
            "conversation_data": {"transcript": transcript},
            "additional_data": {},
            "ended_at": datetime.utcnow().isoformat(),
            "correlation_id": "corr-001",
            **kwargs,
        }

    @pytest.mark.asyncio
    async def test_short_transcript_skips_llm_in_worker(self):
        """Short transcript (< threshold) in Celery task skips LLM — crash recovery guard."""
        from src.tasks.celery_tasks import _process_interaction

        payload = self._make_payload(turns=2)  # 2 turns < threshold of 4
        mock_task = MagicMock()
        mock_task.request.retries = 0
        mock_task.request.id = "celery-test-id"

        with patch("src.tasks.celery_tasks.PostCallProcessor") as MockProc, \
             patch("src.tasks.celery_tasks.trigger_signal_jobs", new_callable=AsyncMock), \
             patch("src.tasks.celery_tasks.update_lead_stage", new_callable=AsyncMock), \
             patch("src.tasks.celery_tasks.audit_logger"), \
             patch("src.tasks.celery_tasks.task_store") as mock_ts:
            mock_ts.mark_started = AsyncMock()
            mock_ts.mark_completed = AsyncMock()

            await _process_interaction(mock_task, payload)

        # LLM processor was never instantiated
        MockProc.assert_not_called()

    @pytest.mark.asyncio
    async def test_recording_and_llm_run_in_parallel(self):
        """Recording and LLM analysis run concurrently, not sequentially."""
        from src.tasks.celery_tasks import _process_interaction

        payload = self._make_payload(turns=8)
        mock_task = MagicMock()
        mock_task.request.retries = 0

        call_order = []

        async def fake_recording(*args, **kwargs):
            call_order.append("recording_start")
            await asyncio.sleep(0.05)
            call_order.append("recording_end")
            return "recordings/iid-001.mp3"

        mock_result = AnalysisResult(
            call_stage="rebook_confirmed", entities={}, summary="",
            raw_response={}, tokens_used=1200, latency_ms=100,
            provider="openai", model="gpt-4o",
        )

        async def fake_analysis(*args, **kwargs):
            call_order.append("llm_start")
            await asyncio.sleep(0.01)
            call_order.append("llm_end")
            return mock_result

        mock_task.request.id = "celery-test-id"
        mock_processor = MagicMock()
        mock_processor.process_post_call = fake_analysis

        with patch("src.tasks.celery_tasks.fetch_and_upload_recording", side_effect=fake_recording), \
             patch("src.tasks.celery_tasks.PostCallProcessor", return_value=mock_processor), \
             patch("src.tasks.celery_tasks.trigger_signal_jobs", new_callable=AsyncMock), \
             patch("src.tasks.celery_tasks.update_lead_stage", new_callable=AsyncMock), \
             patch("src.tasks.celery_tasks.audit_logger"), \
             patch("src.tasks.celery_tasks.task_store") as mock_ts:
            mock_ts.mark_started = AsyncMock()
            mock_ts.mark_completed = AsyncMock()

            await _process_interaction(mock_task, payload)

        # Both started before either finished → they ran in parallel
        assert call_order.index("recording_start") < call_order.index("llm_end")
        assert call_order.index("llm_start") < call_order.index("recording_end")

    @pytest.mark.asyncio
    async def test_signal_jobs_fired_with_real_analysis_result(self):
        """signal_jobs receives the actual analysis result, not an empty dict."""
        from src.tasks.celery_tasks import _process_interaction

        payload = self._make_payload(turns=8)
        mock_task = MagicMock()
        mock_task.request.retries = 0

        expected_raw = {"call_stage": "rebook_confirmed", "entities": {"date": "tomorrow"}}
        mock_result = AnalysisResult(
            call_stage="rebook_confirmed", entities={"date": "tomorrow"}, summary="",
            raw_response=expected_raw, tokens_used=1200, latency_ms=100,
            provider="openai", model="gpt-4o",
        )

        mock_processor = MagicMock()
        mock_processor.process_post_call = AsyncMock(return_value=mock_result)

        with patch("src.tasks.celery_tasks.fetch_and_upload_recording",
                   new_callable=AsyncMock, return_value=None), \
             patch("src.tasks.celery_tasks.PostCallProcessor", return_value=mock_processor), \
             patch("src.tasks.celery_tasks.trigger_signal_jobs",
                   new_callable=AsyncMock) as mock_sj, \
             patch("src.tasks.celery_tasks.update_lead_stage", new_callable=AsyncMock), \
             patch("src.tasks.celery_tasks.audit_logger"), \
             patch("src.tasks.celery_tasks.task_store") as mock_ts:
            mock_ts.mark_started = AsyncMock()
            mock_ts.mark_completed = AsyncMock()

            await _process_interaction(mock_task, payload)

        mock_sj.assert_called_once()
        _, kwargs = mock_sj.call_args
        assert kwargs["analysis_result"] == expected_raw  # REAL result, not {}

    @pytest.mark.asyncio
    async def test_recording_failure_does_not_cancel_analysis(self):
        """A recording fetch failure must not prevent LLM analysis from completing."""
        from src.tasks.celery_tasks import _process_interaction

        payload = self._make_payload(turns=8)
        mock_task = MagicMock()
        mock_task.request.retries = 0

        mock_result = AnalysisResult(
            call_stage="not_interested", entities={}, summary="",
            raw_response={"call_stage": "not_interested"}, tokens_used=900,
            latency_ms=80, provider="openai", model="gpt-4o",
        )

        mock_processor = MagicMock()
        mock_processor.process_post_call = AsyncMock(return_value=mock_result)

        with patch("src.tasks.celery_tasks.fetch_and_upload_recording",
                   new_callable=AsyncMock, side_effect=Exception("S3 unavailable")), \
             patch("src.tasks.celery_tasks.PostCallProcessor", return_value=mock_processor), \
             patch("src.tasks.celery_tasks.trigger_signal_jobs", new_callable=AsyncMock), \
             patch("src.tasks.celery_tasks.update_lead_stage", new_callable=AsyncMock), \
             patch("src.tasks.celery_tasks.audit_logger"), \
             patch("src.tasks.celery_tasks.task_store") as mock_ts:
            mock_ts.mark_started = AsyncMock()
            mock_ts.mark_completed = AsyncMock()

            # Should complete without raising
            await _process_interaction(mock_task, payload)

        mock_processor.process_post_call.assert_called_once()


# ── API endpoint tests ─────────────────────────────────────────────────────────

class TestEndpoint:

    @pytest.mark.asyncio
    async def test_response_includes_correlation_id(self):
        """Every response has a unique correlation_id for end-to-end tracing."""
        from fastapi.testclient import TestClient
        from src.app import app

        client = TestClient(app)

        mock_redis = AsyncMock()
        mock_redis.set = AsyncMock(return_value=True)   # nx=True → new key → process
        mock_redis.get = AsyncMock(return_value=None)

        with patch("src.api.endpoints._load_interaction", new_callable=AsyncMock) as mock_load, \
             patch("src.api.endpoints._update_interaction_status", new_callable=AsyncMock), \
             patch("src.api.endpoints.process_interaction_end_background_task") as mock_task, \
             patch("src.api.endpoints.update_lead_stage", new_callable=AsyncMock), \
             patch("src.api.endpoints.audit_logger"), \
             patch("src.api.endpoints.task_store") as mock_ts, \
             patch("src.utils.redis_client.redis_client", mock_redis):

            mock_ts.create_task = AsyncMock(return_value="task-uuid-001")
            mock_load.return_value = {
                "id": "iid-001", "lead_id": "lid-001",
                "campaign_id": "cmp-001", "customer_id": "cust-001",
                "agent_id": "agt-001", "exotel_account_id": "exo-001",
                "conversation_data": {"transcript": [
                    {"role": "agent", "content": "Hello"},
                    {"role": "customer", "content": "Yes"},
                    {"role": "agent", "content": "About your call"},
                    {"role": "customer", "content": "Sure"},
                    {"role": "agent", "content": "Shall we book?"},
                    {"role": "customer", "content": "Yes please"},
                ]},
            }
            mock_task.apply_async = MagicMock(return_value=MagicMock(id="celery-123"))

            r1 = client.post(
                "/api/v1/session/00000000-0000-0000-0000-000000000001/interaction/00000000-0000-0000-0000-000000000002/end",
                json={}
            )
            r2 = client.post(
                "/api/v1/session/00000000-0000-0000-0000-000000000001/interaction/00000000-0000-0000-0000-000000000003/end",
                json={}
            )

        assert r1.status_code == 200
        assert r2.status_code == 200
        # Each response gets a unique correlation_id
        assert r1.json()["correlation_id"] != r2.json()["correlation_id"]

    @pytest.mark.asyncio
    async def test_short_call_does_not_enqueue_celery_task(self):
        """Short transcript (< 4 turns) should NOT go to Celery."""
        from fastapi.testclient import TestClient
        from src.app import app

        client = TestClient(app)

        mock_redis2 = AsyncMock()
        mock_redis2.set = AsyncMock(return_value=True)
        mock_redis2.get = AsyncMock(return_value=None)

        with patch("src.api.endpoints._load_interaction", new_callable=AsyncMock) as mock_load, \
             patch("src.api.endpoints._update_interaction_status", new_callable=AsyncMock), \
             patch("src.api.endpoints.process_interaction_end_background_task") as mock_task, \
             patch("src.api.endpoints.trigger_signal_jobs", new_callable=AsyncMock), \
             patch("src.api.endpoints.update_lead_stage", new_callable=AsyncMock), \
             patch("src.api.endpoints.audit_logger"), \
             patch("src.api.endpoints.task_store") as mock_ts, \
             patch("src.utils.redis_client.redis_client", mock_redis2):
            mock_ts.create_task = AsyncMock(return_value="task-uuid-001")

            mock_load.return_value = {
                "id": "iid-001", "lead_id": "lid-001",
                "campaign_id": "cmp-001", "customer_id": "cust-001",
                "agent_id": "agt-001", "exotel_account_id": "exo-001",
                "conversation_data": {"transcript": [
                    {"role": "agent", "content": "Hello"},
                    {"role": "customer", "content": "Wrong number"},
                ]},
            }

            r = client.post(
                "/api/v1/session/00000000-0000-0000-0000-000000000001/interaction/00000000-0000-0000-0000-000000000002/end",
                json={}
            )

        assert r.status_code == 200
        mock_task.apply_async.assert_not_called()
