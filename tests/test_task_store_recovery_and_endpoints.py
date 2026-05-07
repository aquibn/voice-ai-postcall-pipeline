"""
Tests for previously untested components:
  - task_store.py  : all SQL state transitions
  - recovery.py    : stale task detection and re-enqueue logic
  - GET /capacity  : proportional backpressure endpoint
  - Idempotency    : duplicate webhook suppression
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch, call
from datetime import datetime, timedelta


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_mock_session():
    """Return a mock that behaves like an async context-manager SQLAlchemy session."""
    session = AsyncMock()
    session.execute = AsyncMock()
    session.commit = AsyncMock()

    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=session)
    ctx.__aexit__ = AsyncMock(return_value=False)
    return session, ctx


def mock_factory(ctx):
    """Return a factory callable that yields ctx as the async context manager."""
    return MagicMock(return_value=ctx)


# ── task_store tests ──────────────────────────────────────────────────────────

class TestTaskStore:

    @pytest.mark.asyncio
    async def test_create_task_executes_insert_and_returns_uuid(self):
        """create_task runs an INSERT and returns a non-empty UUID string."""
        from src.services import task_store

        session, ctx = make_mock_session()

        with patch("src.services.task_store.async_session_factory", mock_factory(ctx)):
            result = await task_store.create_task(
                interaction_id="iid-001",
                customer_id="cust-001",
                campaign_id="cmp-001",
                correlation_id="corr-001",
                payload={"foo": "bar"},
            )

        assert isinstance(result, str) and len(result) == 36  # UUID format
        session.execute.assert_called_once()
        session.commit.assert_called_once()

        # The SQL should contain INSERT and post_call_tasks
        sql = str(session.execute.call_args[0][0])
        assert "INSERT" in sql.upper()
        assert "post_call_tasks" in sql

    @pytest.mark.asyncio
    async def test_mark_started_updates_status_and_heartbeat(self):
        """mark_started sets status=IN_PROGRESS and last_heartbeat."""
        from src.services import task_store

        session, ctx = make_mock_session()

        with patch("src.services.task_store.async_session_factory", mock_factory(ctx)):
            await task_store.mark_started("iid-001", "celery-abc")

        session.execute.assert_called_once()
        session.commit.assert_called_once()

        sql = str(session.execute.call_args[0][0])
        assert "IN_PROGRESS" in sql
        assert "last_heartbeat" in sql

        params = session.execute.call_args[0][1]
        assert params["interaction_id"] == "iid-001"
        assert params["celery_task_id"] == "celery-abc"

    @pytest.mark.asyncio
    async def test_update_heartbeat_touches_only_heartbeat_column(self):
        """update_heartbeat only updates last_heartbeat — not status."""
        from src.services import task_store

        session, ctx = make_mock_session()

        with patch("src.services.task_store.async_session_factory", mock_factory(ctx)):
            await task_store.update_heartbeat("iid-001")

        sql = str(session.execute.call_args[0][0])
        assert "last_heartbeat" in sql
        assert "status" not in sql.lower().split("set")[1].split("where")[0]

    @pytest.mark.asyncio
    async def test_mark_completed_sets_completed_status(self):
        """mark_completed writes COMPLETED status and tokens_actual."""
        from src.services import task_store

        session, ctx = make_mock_session()

        with patch("src.services.task_store.async_session_factory", mock_factory(ctx)):
            await task_store.mark_completed("iid-001", tokens_actual=1200, call_stage="rebook_confirmed")

        sql = str(session.execute.call_args[0][0])
        assert "COMPLETED" in sql

        params = session.execute.call_args[0][1]
        assert params["tokens_actual"] == 1200
        assert params["interaction_id"] == "iid-001"

    @pytest.mark.asyncio
    async def test_mark_failed_sets_next_attempt_after(self):
        """mark_failed sets FAILED status and a future next_attempt_after."""
        from src.services import task_store

        session, ctx = make_mock_session()

        before = datetime.utcnow()

        with patch("src.services.task_store.async_session_factory", mock_factory(ctx)):
            await task_store.mark_failed("iid-001", "timeout", "transient", 120)

        params = session.execute.call_args[0][1]
        assert params["error"] == "timeout"
        assert params["error_type"] == "transient"
        # next_attempt_after should be ~120s in the future
        assert params["next_attempt"] > before + timedelta(seconds=100)

        sql = str(session.execute.call_args[0][0])
        assert "FAILED" in sql

    @pytest.mark.asyncio
    async def test_mark_dead_letter_sets_terminal_status(self):
        """mark_dead_letter sets DEAD_LETTER — no further state transitions expected."""
        from src.services import task_store

        session, ctx = make_mock_session()

        with patch("src.services.task_store.async_session_factory", mock_factory(ctx)):
            await task_store.mark_dead_letter("iid-001", "permanent failure")

        sql = str(session.execute.call_args[0][0])
        assert "DEAD_LETTER" in sql

        params = session.execute.call_args[0][1]
        assert params["error"] == "permanent failure"

    @pytest.mark.asyncio
    async def test_get_stale_tasks_queries_in_progress_with_stale_heartbeat(self):
        """get_stale_tasks selects IN_PROGRESS rows with old last_heartbeat."""
        from src.services import task_store

        session, ctx = make_mock_session()

        # Mock the query result chain: result.mappings().all()
        mock_row = {
            "id": "task-uuid-001",
            "interaction_id": "iid-001",
            "customer_id": "cust-001",
            "campaign_id": "cmp-001",
            "correlation_id": "corr-001",
            "payload": '{"interaction_id": "iid-001"}',
            "attempt_count": 1,
            "max_attempts": 3,
        }
        mock_result = MagicMock()
        mock_result.mappings.return_value.all.return_value = [mock_row]
        session.execute = AsyncMock(return_value=mock_result)

        with patch("src.services.task_store.async_session_factory", mock_factory(ctx)):
            rows = await task_store.get_stale_tasks()

        assert len(rows) == 1
        assert rows[0]["interaction_id"] == "iid-001"

        sql = str(session.execute.call_args[0][0])
        assert "IN_PROGRESS" in sql
        assert "last_heartbeat" in sql

    @pytest.mark.asyncio
    async def test_get_stale_tasks_returns_empty_when_none_stale(self):
        """get_stale_tasks returns empty list when no stale tasks exist."""
        from src.services import task_store

        session, ctx = make_mock_session()

        mock_result = MagicMock()
        mock_result.mappings.return_value.all.return_value = []
        session.execute = AsyncMock(return_value=mock_result)

        with patch("src.services.task_store.async_session_factory", mock_factory(ctx)):
            rows = await task_store.get_stale_tasks()

        assert rows == []

    @pytest.mark.asyncio
    async def test_reset_for_retry_uses_conditional_where_clause(self):
        """reset_for_retry only resets IN_PROGRESS tasks — won't touch COMPLETED rows."""
        from src.services import task_store

        session, ctx = make_mock_session()

        with patch("src.services.task_store.async_session_factory", mock_factory(ctx)):
            await task_store.reset_for_retry("iid-001")

        sql = str(session.execute.call_args[0][0])
        assert "QUEUED" in sql
        # Must have the guard: only resets IN_PROGRESS
        assert "IN_PROGRESS" in sql

    @pytest.mark.asyncio
    async def test_update_step_status_recording(self):
        """update_step_status maps 'recording' to recording_status column."""
        from src.services import task_store

        session, ctx = make_mock_session()

        with patch("src.services.task_store.async_session_factory", mock_factory(ctx)):
            await task_store.update_step_status("iid-001", "recording", "COMPLETED")

        sql = str(session.execute.call_args[0][0])
        assert "recording_status" in sql

    @pytest.mark.asyncio
    async def test_update_step_status_invalid_step_is_noop(self):
        """update_step_status with unknown step name does nothing (no DB call)."""
        from src.services import task_store

        session, ctx = make_mock_session()

        with patch("src.services.task_store.async_session_factory", mock_factory(ctx)):
            await task_store.update_step_status("iid-001", "unknown_step", "COMPLETED")

        session.execute.assert_not_called()


# ── recovery tests ────────────────────────────────────────────────────────────

class TestRecovery:

    @pytest.mark.asyncio
    async def test_recover_returns_zero_when_no_stale_tasks(self):
        """When no stale tasks exist, recovery returns 0 and enqueues nothing."""
        from src.tasks.recovery import recover_stale_tasks

        with patch("src.tasks.recovery.get_stale_tasks", new_callable=AsyncMock, return_value=[]), \
             patch("src.tasks.recovery.reset_for_retry", new_callable=AsyncMock) as mock_reset:

            count = await recover_stale_tasks()

        assert count == 0
        mock_reset.assert_not_called()

    @pytest.mark.asyncio
    async def test_recover_reenqueues_stale_task(self):
        """A stale IN_PROGRESS task is reset and re-enqueued into Celery."""
        from src.tasks.recovery import recover_stale_tasks

        stale = [{
            "interaction_id": "iid-001",
            "attempt_count": 1,
            "max_attempts": 3,
            "correlation_id": "corr-001",
            "payload": {"interaction_id": "iid-001", "customer_id": "cust-001"},
        }]

        mock_celery_task = MagicMock()
        mock_celery_task.apply_async = MagicMock()

        with patch("src.tasks.recovery.get_stale_tasks", new_callable=AsyncMock, return_value=stale), \
             patch("src.tasks.recovery.reset_for_retry", new_callable=AsyncMock) as mock_reset, \
             patch("src.tasks.celery_tasks.process_interaction_end_background_task", mock_celery_task):

            count = await recover_stale_tasks()

        assert count == 1
        mock_reset.assert_called_once_with("iid-001")
        mock_celery_task.apply_async.assert_called_once()

    @pytest.mark.asyncio
    async def test_recover_skips_exhausted_tasks(self):
        """Tasks that have hit max_retries are not re-enqueued."""
        from src.tasks.recovery import recover_stale_tasks

        stale = [{
            "interaction_id": "iid-001",
            "attempt_count": 3,   # = POSTCALL_MAX_RETRIES (3)
            "max_attempts": 3,
            "correlation_id": "corr-001",
            "payload": {},
        }]

        mock_celery_task = MagicMock()

        with patch("src.tasks.recovery.get_stale_tasks", new_callable=AsyncMock, return_value=stale), \
             patch("src.tasks.recovery.reset_for_retry", new_callable=AsyncMock) as mock_reset, \
             patch("src.tasks.celery_tasks.process_interaction_end_background_task", mock_celery_task):

            count = await recover_stale_tasks()

        assert count == 0
        mock_reset.assert_not_called()
        mock_celery_task.apply_async.assert_not_called()

    @pytest.mark.asyncio
    async def test_recover_continues_after_one_task_fails(self):
        """If one task's re-enqueue fails, recovery continues with remaining tasks."""
        from src.tasks.recovery import recover_stale_tasks

        stale = [
            {"interaction_id": "iid-001", "attempt_count": 1, "correlation_id": "c1", "payload": {}},
            {"interaction_id": "iid-002", "attempt_count": 1, "correlation_id": "c2", "payload": {}},
        ]

        call_count = 0

        async def flaky_reset(interaction_id):
            nonlocal call_count
            call_count += 1
            if interaction_id == "iid-001":
                raise Exception("DB connection lost")

        mock_celery_task = MagicMock()
        mock_celery_task.apply_async = MagicMock()

        with patch("src.tasks.recovery.get_stale_tasks", new_callable=AsyncMock, return_value=stale), \
             patch("src.tasks.recovery.reset_for_retry", side_effect=flaky_reset), \
             patch("src.tasks.celery_tasks.process_interaction_end_background_task", mock_celery_task):

            count = await recover_stale_tasks()

        # Second task should still be recovered
        assert count == 1
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_recover_decodes_json_string_payload(self):
        """Payload stored as JSON string is parsed before passing to Celery."""
        import json
        from src.tasks.recovery import recover_stale_tasks

        payload_dict = {"interaction_id": "iid-001", "customer_id": "cust-001"}

        stale = [{
            "interaction_id": "iid-001",
            "attempt_count": 0,
            "correlation_id": "corr-001",
            "payload": json.dumps(payload_dict),  # stored as string
        }]

        mock_celery_task = MagicMock()
        mock_celery_task.apply_async = MagicMock()

        with patch("src.tasks.recovery.get_stale_tasks", new_callable=AsyncMock, return_value=stale), \
             patch("src.tasks.recovery.reset_for_retry", new_callable=AsyncMock), \
             patch("src.tasks.celery_tasks.process_interaction_end_background_task", mock_celery_task):

            await recover_stale_tasks()

        # apply_async should receive a dict, not a string
        args = mock_celery_task.apply_async.call_args[1]["args"][0]
        assert isinstance(args, dict)
        assert args["interaction_id"] == "iid-001"


# ── /capacity endpoint tests ───────────────────────────────────────────────────

class TestCapacityEndpoint:

    @pytest.mark.asyncio
    async def test_capacity_endpoint_returns_correct_shape(self):
        """GET /capacity returns capacity_ratio, delay, is_healthy."""
        from fastapi.testclient import TestClient
        from src.app import app
        from src.services.circuit_breaker import CapacitySignal

        client = TestClient(app)

        mock_signal = CapacitySignal(
            capacity_ratio=0.55,
            recommended_dispatch_delay_ms=0,
            is_healthy=True,
        )

        with patch("src.api.endpoints.capacity_monitor") as mock_cm:
            mock_cm.check_capacity = AsyncMock(return_value=mock_signal)
            r = client.get("/api/v1/capacity")

        assert r.status_code == 200
        data = r.json()
        assert "capacity_ratio" in data
        assert "recommended_dispatch_delay_ms" in data
        assert "is_healthy" in data
        assert data["capacity_ratio"] == 0.55
        assert data["recommended_dispatch_delay_ms"] == 0
        assert data["is_healthy"] is True

    @pytest.mark.asyncio
    async def test_capacity_endpoint_with_customer_id(self):
        """GET /capacity?customer_id=X passes customer_id to check_capacity."""
        from fastapi.testclient import TestClient
        from src.app import app
        from src.services.circuit_breaker import CapacitySignal

        client = TestClient(app)

        mock_signal = CapacitySignal(
            capacity_ratio=0.85,
            recommended_dispatch_delay_ms=2500,
            is_healthy=True,
            customer_capacity_ratios={"cust-001": 0.90},
        )

        with patch("src.api.endpoints.capacity_monitor") as mock_cm:
            mock_cm.check_capacity = AsyncMock(return_value=mock_signal)
            r = client.get("/api/v1/capacity?customer_id=cust-001")

        assert r.status_code == 200
        mock_cm.check_capacity.assert_called_once_with("cust-001")
        assert r.json()["recommended_dispatch_delay_ms"] == 2500

    @pytest.mark.asyncio
    async def test_capacity_endpoint_high_usage_non_zero_delay(self):
        """At high capacity, endpoint reports non-zero delay — not a freeze."""
        from fastapi.testclient import TestClient
        from src.app import app
        from src.services.circuit_breaker import CapacitySignal

        client = TestClient(app)

        mock_signal = CapacitySignal(
            capacity_ratio=0.97,
            recommended_dispatch_delay_ms=5000,
            is_healthy=True,
        )

        with patch("src.api.endpoints.capacity_monitor") as mock_cm:
            mock_cm.check_capacity = AsyncMock(return_value=mock_signal)
            r = client.get("/api/v1/capacity")

        assert r.status_code == 200
        data = r.json()
        # Key assertion: even at 97% capacity, the dialler gets a delay recommendation,
        # NOT a "frozen" flag. It slows down; it never stops.
        assert data["recommended_dispatch_delay_ms"] == 5000
        assert data["is_healthy"] is True


# ── Idempotency guard tests ────────────────────────────────────────────────────

class TestIdempotencyGuard:

    def _long_transcript(self):
        return [
            {"role": "agent" if i % 2 == 0 else "customer", "content": f"Turn {i}"}
            for i in range(8)
        ]

    def _mock_interaction(self, transcript=None):
        return {
            "id": "iid-001",
            "lead_id": "lid-001",
            "campaign_id": "cmp-001",
            "customer_id": "cust-001",
            "agent_id": "agt-001",
            "exotel_account_id": "exo-001",
            "conversation_data": {"transcript": transcript or self._long_transcript()},
        }

    @pytest.mark.asyncio
    async def test_first_webhook_is_processed_normally(self):
        """First call to the endpoint processes normally (Redis NX returns True)."""
        from fastapi.testclient import TestClient
        from src.app import app

        client = TestClient(app)

        mock_redis = AsyncMock()
        mock_redis.set = AsyncMock(return_value=True)   # NX succeeds → first time
        mock_redis.get = AsyncMock(return_value=None)

        with patch("src.api.endpoints._load_interaction",
                   new_callable=AsyncMock, return_value=self._mock_interaction()), \
             patch("src.api.endpoints._update_interaction_status", new_callable=AsyncMock), \
             patch("src.api.endpoints.process_interaction_end_background_task") as mock_task, \
             patch("src.api.endpoints.update_lead_stage", new_callable=AsyncMock), \
             patch("src.api.endpoints.audit_logger"), \
             patch("src.api.endpoints.task_store") as mock_ts, \
             patch("src.utils.redis_client.redis_client", mock_redis):

            mock_ts.create_task = AsyncMock(return_value="task-uuid")
            mock_task.apply_async = MagicMock(return_value=MagicMock(id="celery-id"))

            r = client.post(
                "/api/v1/session/00000000-0000-0000-0000-000000000001"
                "/interaction/00000000-0000-0000-0000-000000000002/end",
                json={}
            )

        assert r.status_code == 200
        assert r.json()["status"] == "ok"
        mock_task.apply_async.assert_called_once()

    @pytest.mark.asyncio
    async def test_duplicate_webhook_is_suppressed(self):
        """Second call with same interaction_id returns ok without re-enqueuing."""
        from fastapi.testclient import TestClient
        from src.app import app

        client = TestClient(app)

        mock_redis = AsyncMock()
        # NX fails → key already exists → duplicate
        mock_redis.set = AsyncMock(return_value=None)
        mock_redis.get = AsyncMock(return_value="original-correlation-id")

        with patch("src.api.endpoints._load_interaction",
                   new_callable=AsyncMock, return_value=self._mock_interaction()), \
             patch("src.api.endpoints._update_interaction_status", new_callable=AsyncMock), \
             patch("src.api.endpoints.process_interaction_end_background_task") as mock_task, \
             patch("src.api.endpoints.audit_logger"), \
             patch("src.api.endpoints.task_store") as mock_ts, \
             patch("src.utils.redis_client.redis_client", mock_redis):

            mock_ts.create_task = AsyncMock()
            mock_task.apply_async = MagicMock()

            r = client.post(
                "/api/v1/session/00000000-0000-0000-0000-000000000001"
                "/interaction/00000000-0000-0000-0000-000000000002/end",
                json={}
            )

        assert r.status_code == 200
        # Duplicate returns the ORIGINAL correlation_id
        assert r.json()["correlation_id"] == "original-correlation-id"
        # Critically: Celery was NOT enqueued again
        mock_task.apply_async.assert_not_called()

    @pytest.mark.asyncio
    async def test_duplicate_webhook_message_indicates_already_processing(self):
        """Duplicate response message is distinct so caller knows it was suppressed."""
        from fastapi.testclient import TestClient
        from src.app import app

        client = TestClient(app)

        mock_redis = AsyncMock()
        mock_redis.set = AsyncMock(return_value=None)
        mock_redis.get = AsyncMock(return_value="original-corr-id")

        with patch("src.api.endpoints._load_interaction",
                   new_callable=AsyncMock, return_value=self._mock_interaction()), \
             patch("src.api.endpoints._update_interaction_status", new_callable=AsyncMock), \
             patch("src.api.endpoints.process_interaction_end_background_task"), \
             patch("src.api.endpoints.audit_logger"), \
             patch("src.api.endpoints.task_store"), \
             patch("src.utils.redis_client.redis_client", mock_redis):

            r = client.post(
                "/api/v1/session/00000000-0000-0000-0000-000000000001"
                "/interaction/00000000-0000-0000-0000-000000000003/end",
                json={}
            )

        assert "Already processing" in r.json()["message"]
