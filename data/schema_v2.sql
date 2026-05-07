-- Post-Call Processing Pipeline — Schema Additions (v2)
-- Run after schema.sql.  All new tables; no existing tables are modified.

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ─── Per-customer LLM token budget configuration ─────────────────────────────
-- Stores the negotiated tokens-per-minute allocation for each customer.
-- If a row doesn't exist for a customer, the platform default applies.
CREATE TABLE customer_token_budgets (
    customer_id             UUID        NOT NULL PRIMARY KEY,
    tokens_per_minute       INTEGER     NOT NULL DEFAULT 9000,
    burst_multiplier        NUMERIC(4,2) NOT NULL DEFAULT 1.5,
    -- Soft limit: requests are queued, not rejected, when this is exceeded.
    -- Hard limit: requests are rejected outright (customer must wait).
    hard_limit_multiplier   NUMERIC(4,2) NOT NULL DEFAULT 2.0,
    notes                   TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ─── Durable post-call task state machine ────────────────────────────────────
-- Each interaction that reaches the processing pipeline gets one row here.
-- The status column is the authoritative state; Celery task IDs are a hint.
--
-- On worker startup, any row with status = IN_PROGRESS and last_heartbeat
-- older than POSTCALL_TASK_STALE_SECONDS is re-enqueued.  This is the crash
-- recovery mechanism — we never lose a task because the state is in Postgres,
-- not only in Redis.
CREATE TABLE post_call_tasks (
    id                  UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    interaction_id      UUID        NOT NULL REFERENCES interactions(id),
    customer_id         UUID        NOT NULL,
    campaign_id         UUID        NOT NULL,
    correlation_id      UUID        NOT NULL,

    -- QUEUED → IN_PROGRESS → COMPLETED | FAILED | DEAD_LETTER
    status              VARCHAR(20) NOT NULL DEFAULT 'QUEUED',
    celery_task_id      VARCHAR(255),

    payload             JSONB       NOT NULL DEFAULT '{}',

    attempt_count       INTEGER     NOT NULL DEFAULT 0,
    max_attempts        INTEGER     NOT NULL DEFAULT 3,
    last_error          TEXT,
    -- Drives retry delay: 'rate_limit' | 'transient' | 'permanent'
    last_error_type     VARCHAR(20),
    next_attempt_after  TIMESTAMPTZ,

    -- Step-level tracking for observability
    recording_status    VARCHAR(20) DEFAULT 'PENDING',
    analysis_status     VARCHAR(20) DEFAULT 'PENDING',
    signal_jobs_status  VARCHAR(20) DEFAULT 'PENDING',

    tokens_estimated    INTEGER,
    tokens_actual       INTEGER,

    started_at          TIMESTAMPTZ,
    completed_at        TIMESTAMPTZ,
    last_heartbeat      TIMESTAMPTZ,   -- updated every 30 s by the worker
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE UNIQUE INDEX idx_pct_interaction ON post_call_tasks(interaction_id);
CREATE INDEX idx_pct_status            ON post_call_tasks(status);
CREATE INDEX idx_pct_customer          ON post_call_tasks(customer_id);
-- Crash-recovery query: find stale IN_PROGRESS tasks
CREATE INDEX idx_pct_recovery ON post_call_tasks(status, last_heartbeat)
    WHERE status = 'IN_PROGRESS';
-- Dashboard: pending work for a campaign
CREATE INDEX idx_pct_campaign_queued ON post_call_tasks(campaign_id, status)
    WHERE status IN ('QUEUED', 'IN_PROGRESS');

-- ─── Append-only audit log ────────────────────────────────────────────────────
-- Every significant pipeline event writes one row here.  Append-only: rows are
-- never updated or deleted.  The correlation_id links all events for one
-- webhook invocation.
--
-- Retention: archive rows older than 90 days to cold storage (S3 Parquet).
CREATE TABLE interaction_audit_log (
    id              BIGSERIAL   PRIMARY KEY,
    interaction_id  UUID        NOT NULL,
    customer_id     UUID,
    correlation_id  UUID        NOT NULL,

    event_type      VARCHAR(50) NOT NULL,
    step            VARCHAR(50),       -- 'webhook' | 'recording' | 'llm' | 'signal_jobs' | 'lead_stage'
    status          VARCHAR(20),       -- 'started' | 'completed' | 'failed' | 'rate_limited'

    event_data      JSONB       DEFAULT '{}',
    error_message   TEXT,

    tokens_estimated    INTEGER,
    tokens_actual       INTEGER,
    latency_ms          INTEGER,

    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_aud_interaction  ON interaction_audit_log(interaction_id);
CREATE INDEX idx_aud_correlation  ON interaction_audit_log(correlation_id);
CREATE INDEX idx_aud_created      ON interaction_audit_log(created_at);
CREATE INDEX idx_aud_event_type   ON interaction_audit_log(event_type);
-- Token consumption queries: "how many tokens did customer X use this hour?"
CREATE INDEX idx_aud_customer_tokens
    ON interaction_audit_log(customer_id, created_at)
    WHERE event_type = 'llm_completed';
