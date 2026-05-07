# Post-Call Processing Pipeline — Design Document

**Author:** Naweed Aquib
**Date:** 2026-05-07

---

## 0. The Hard Number (Read This First)

**90,000 TPM ÷ 1,500 avg tokens/call = 60 calls/minute = 3,600 calls/hour = 27.8 hours for 100K calls.**

No queue design, no worker count, no infrastructure change eliminates this. It is a provider hard limit. Every design decision below works within this constraint — the goal is to process those 28 hours of work without losing a single task, without starving any customer, and without the dialler ever seeing a binary freeze.

---

## 1. Assumptions

1. **Provider rate limits are hard, not advisory.** Exceeding them results in HTTP 429 with no grace period. Any design must stay below the limits, not optimistically exceed them and retry.

2. **Token counting, not request counting, is the binding constraint.** A 10-turn conversation uses ~3× the tokens of a 3-turn one. RPM limits are never hit before TPM limits at this call volume.

3. **"100K calls per campaign" means a burst within an 8–12 hour window**, not 100K uniformly spread across days. Campaigns run during business hours and complete on a single day.

4. **LLM analysis latency is 2–5 s on average.** At 90K TPM and 1,500 avg tokens/call: throughput ceiling = 60 calls/minute = 3,600 calls/hour. A 100K-call campaign takes ~28 hours at saturation. This is a fundamental constraint no queue design can eliminate — the business must schedule campaigns accordingly.

5. **Recordings arrive within 10–90 s of call end under normal conditions**, with rare outliers to 120 s. A polling approach covers 95%+ of cases within 3 minutes.

6. **Exotel returns HTTP 404 when the recording isn't ready yet** (still processing), and HTTP 200 when ready. A 404 is a retry signal, not a permanent failure.

7. **The dialler makes dispatch decisions; this system does not place calls.** We expose a capacity signal; the dialler acts on it.

8. **Multiple customers share the platform** with isolated budgets. One customer's burst must not delay another's post-call processing.

9. **The existing Celery/Redis infrastructure is retained.** A full replacement (Temporal, AWS Step Functions) is the right long-term direction but out of scope here. PostgreSQL-backed durability is added on top of Celery.

10. **Transcripts are PII.** They contain names, phone numbers, financial details, and appointment data. At-rest encryption and TLS in transit are assumed for production.

---

## 2. Problem Diagnosis

At 1K calls/day none of the existing issues matter. At 100K calls/campaign five independent failure modes compound:

**2a. No pre-flight rate limiting.** `process_post_call()` fires LLM requests unconditionally. Under burst load, hundreds of tasks hit the LLM simultaneously, all receive 429, and all retry after a flat 60 s — causing another burst at T+60. The system oscillates; it never stabilises.

**2b. No per-customer isolation.** A single queue means Customer A's large campaign saturates the LLM budget and delays Customer B's results by hours with no recourse.

**2c. Recording pipeline wastes 35+ seconds per call.** `asyncio.sleep(45)` blocks the worker and delays LLM analysis. The LLM reads the transcript, not the audio; they are completely independent. Recordings ready in 10 s wait 45 s. Recordings arriving at 60 s are silently dropped.

**2d. Binary circuit breaker causes revenue loss.** Freezing the dialler for 30 minutes when usage hits 90% is the worst possible response. The goal should be "dispatch at the rate we can process," not "stop entirely."

**2e. No audit trail.** Silent failures everywhere: recordings lost, signal_jobs receiving empty payloads, circuit breaker tripping — none surfaced in queryable form. Debugging requires manual log scanning.

---

## 3. Architecture Overview

```
Exotel webhook
      │
      ▼
┌───────────────────────────────────────────────────────────────┐
│  POST /session/{s}/interaction/{i}/end                        │
│                                                               │
│  1. Load interaction, mark ENDED                              │
│  2. Generate correlation_id (UUID)                            │
│  3. Audit log: webhook_received                               │
│  4. Short (< 4 turns)? → signal_jobs("short_call")           │
│                          lead_stage("short_call")             │
│  5. Long transcript?   → Celery queue + correlation_id        │
│                          lead_stage("processing")  [UI only]  │
└───────────────────────────────────────────────────────────────┘
      │
      ▼ Celery worker
┌───────────────────────────────────────────────────────────────┐
│  1. Audit log: task_started                                   │
│  2. Short-transcript gate (crash-recovery guard)              │
│  3. asyncio.gather:                                           │
│       ├── fetch_and_upload_recording (poll w/ backoff)        │
│       └── PostCallProcessor.process_post_call                 │
│               ├── rate_limiter.acquire(customer_id, ~1500)    │
│               │     wait_ms > 0 → RateLimitedError            │
│               ├── _call_llm(prompt)                           │
│               │     429 → capacity_monitor.record_429         │
│               └── rate_limiter.reconcile(actual_tokens)       │
│  4. trigger_signal_jobs(analysis_result)  ← REAL result       │
│  5. update_lead_stage(call_stage)                             │
│  6. Audit log: task_completed                                 │
└───────────────────────────────────────────────────────────────┘
      │ on failure
      ▼
  RateLimitedError → retry countdown = max(60, wait_ms/1000)
  transient error  → retry countdown = 30 × 2^attempt (cap 600s)
  exhausted        → dead_letter + audit_log

Supporting infrastructure:
  Redis    → token buckets, retry scheduling (fast path)
  Postgres → post_call_tasks (durable), interaction_audit_log
  Beat     → promote_ready() every 10s for deferred retries
```

### Key design decisions

1. **Acquire-then-reconcile** for tokens: estimate upfront, correct after. Prevents the 429-oscillation caused by post-call detection.
2. **Parallel recording + analysis** via `asyncio.gather`: a recording failure does not cancel LLM analysis.
3. **PostgreSQL durability layer**: Celery+Redis handles scheduling; Postgres is source of truth for task state.
4. **Proportional dispatch delay** not binary freeze: capacity signal returns a millisecond wait recommendation.

---

## 4. Rate Limit Management

### How we track rate limit usage

A Redis token bucket (Lua script, atomic) maintains two counters:

- **Global** `llm:bucket:global`: capacity = 90K × 1.5 burst = 135K tokens, refill = 1,500 tokens/s.
- **Per-customer** `llm:bucket:customer:{id}`: capacity = customer's TPM × 1.5.

Both use **continuous refill** (tokens accumulate proportional to elapsed milliseconds) — not discrete 1-minute windows. Avoids the thundering herd at window reset.

### How we decide what to process now vs. defer

`rate_limiter.acquire(customer_id, estimated_tokens)` is called before every LLM request. It atomically checks and debits both buckets. If either is empty it returns `AcquireResult(allowed=False, wait_ms=N)` where `wait_ms` is exactly how long until the deficit refills. The Celery task schedules its retry with `countdown = max(60, N/1000)`.

### What happens when the limit is hit

- No 429 sent to the LLM provider — the check is pre-flight.
- Celery retries with the computed wait time, distributed by customer, not all at once.
- State visible in `post_call_tasks.status = QUEUED, next_attempt_after`.

---

## 5. Per-Customer Token Budgeting

**Default allocation**: 9,000 TPM per customer (10% of 90K global).
**Burst**: 1.5× = 13,500 TPM for short spikes.

| Scenario | Behaviour |
|---|---|
| One customer at 5K TPM | Runs freely; remaining 85K TPM is unallocated headroom |
| Customer A bursts to 12K TPM | Allowed (under 13.5K burst cap) |
| Customer A at 20K TPM | Capped at 13.5K; excess waits via retry |
| Customer A at burst cap, Customer B starts burst | Customer B has its own independent bucket |

**Headroom** (global capacity unused by any customer's bucket) is available first-come-first-served. A customer can never consume another customer's *allocated* share.

**Custom budgets**: `rate_limiter.set_customer_budget(customer_id, tpm)` persists to Redis and `customer_token_budgets` (Postgres). Takes effect at the next acquire call.

---

## 6. Differentiated Processing

Short transcripts (< 4 turns) skip LLM: `call_stage = "short_call"` without any API call. Covers wrong numbers, immediate hang-ups, and dropped calls.

All remaining calls currently receive full analysis. A planned follow-up introduces two-stage processing:
1. **Fast classification** (< 100 tokens): determine call_stage only.
2. **Full analysis** only for outcomes needing entities (e.g. confirmed bookings need date/time).

This would reduce average token spend by ~40% for typical campaign distributions. Deferred because it requires measuring the call_stage distribution in production to tune thresholds correctly.

---

## 7. Recording Pipeline

**Polling schedule**: wait `[5, 10, 20, 30, 45, 60]` seconds between each of 6 attempts. Total window ~170 s.

- First poll at T+5 s catches most recordings.
- HTTP 404 = not ready, continue polling.
- HTTP 410 = recording will never exist (call never connected), stop immediately.
- Other errors = transient, continue polling.
- All attempts exhausted → `ERROR recording_all_attempts_exhausted` with full context.

Recording runs **in parallel with LLM analysis** via `asyncio.gather`. A recording failure is logged and the analysis continues unaffected.

**What failure looks like to on-call**:
```
ERROR recording_all_attempts_exhausted {
  "interaction_id": "...", "call_sid": "...",
  "attempts": 6, "correlation_id": "..."
}
```
Searchable by `event_type` in any log aggregator. `interaction_audit_log` has a row per poll attempt for the same `correlation_id`.

---

## 8. Reliability & Durability

**PostgreSQL task table** (`post_call_tasks`): every task written here when enqueued. Transitions: `QUEUED → IN_PROGRESS → COMPLETED | DEAD_LETTER`.

**Crash recovery**: on worker startup, query for `status = IN_PROGRESS AND last_heartbeat < NOW() - 5min`, reset to QUEUED, re-enqueue. `acks_late=True` on Celery task ensures the broker also redelivers on crash.

**Redis restart**: token bucket state lost but refills within 60 s. Retry state recovered from `post_call_tasks`.

**Dead-letter**: tasks exhausting all retries written to `post_call_tasks.status = DEAD_LETTER` + ERROR log. Replayable by setting status to QUEUED.

**Signal jobs and lead stage**: try/except + audit log. Not automatically retried; idempotent and replayable manually.

---

## 9. Auditability & Observability

### Debugging a specific interaction 3 days later

```sql
SELECT event_type, step, status, error_message, tokens_actual, latency_ms, created_at
FROM interaction_audit_log
WHERE interaction_id = '<id>'
ORDER BY created_at;
```

Or by correlation_id from the webhook response:
```sql
SELECT * FROM interaction_audit_log
WHERE correlation_id = '<correlation_id>'
ORDER BY created_at;
```

The result shows the complete timeline: webhook → task enqueued → recording polls (each attempt) → LLM acquire → LLM completed → signal_jobs → lead_stage. Any failure shows which step and the error message.

### What every event includes

All events: `event_type`, `interaction_id`, `correlation_id`, `customer_id`, `campaign_id`, `step`, `status`, `ts`.

LLM events additionally: `tokens_estimated`, `tokens_actual`, `latency_ms`, `call_stage`.

Error events additionally: `error` (message), `attempt` (retry count).

### Alert conditions

| Condition | Severity | Mechanism |
|---|---|---|
| `recording_all_attempts_exhausted` rate > 5% of calls | WARNING | Log metric alert |
| `task_dead_lettered` any occurrence | ERROR | PagerDuty |
| `llm_provider_429` fired | WARNING | Log + Redis flag |
| Global capacity ratio > 90% sustained > 5 min | WARNING | Token bucket metric |
| `post_call_tasks` stale IN_PROGRESS > 10 min | ERROR | Scheduled DB query |

---

## 10. Data Model

```sql
-- See data/schema_v2.sql for complete DDL.

-- New tables:
--   customer_token_budgets  — per-customer TPM allocation
--   post_call_tasks         — durable processing state machine
--   interaction_audit_log   — append-only event log

-- Additions to interactions (in production):
ALTER TABLE interactions
    ADD COLUMN IF NOT EXISTS recording_s3_key      VARCHAR(512),
    ADD COLUMN IF NOT EXISTS postcall_correlation_id UUID;
```

**Why `post_call_tasks` separate from `interactions.status`?**
`interactions` tracks the call. `post_call_tasks` tracks the processing pipeline — different lifecycles (one call can have multiple task attempts). Mixing them complicates queries and makes it impossible to audit processing failures independently of call outcomes.

**Why append-only audit log instead of updating `interaction_metadata`?**
A JSONB merge on retries can silently overwrite fields. An append-only log is always accurate; you can reconstruct any point-in-time state. The hot cache (`interaction_metadata`) is still updated for the dashboard.

---

## 11. Security

| Data | Sensitivity | Protection |
|---|---|---|
| Call transcripts | High PII | Encrypted at rest (pgcrypto), TLS in transit, column-level access control |
| Recording audio | High PII | S3 SSE-AES256, bucket policy blocks public access and requires HTTPS |
| LLM API key | Critical | Environment variable only; never logged |
| Celery payload | Contains PII | Follow-up: move to reference-only (interaction_id → DB fetch in worker) |
| Audit log | Metadata only | Must never contain transcript content |

**Transcript in Celery payload** is the largest current risk: the full transcript lives in Redis (the Celery broker) as JSON. The fix is small — pass only the `interaction_id` and fetch the transcript inside the worker. This is the top follow-up item.

---

## 12. API Interface

The API contract is **unchanged**:
```
POST /session/{session_id}/interaction/{interaction_id}/end
```

One non-breaking addition: the response now includes `correlation_id` (UUID, ignored by existing callers). This enables end-to-end tracing when included in support tickets or referenced in logs.

---

## 13. Trade-offs & Alternatives Considered

| Option | Why Considered | Why Rejected / What Chosen Instead |
|---|---|---|
| Window-based rate limiting | Simple to implement | Thundering herd at window reset. Chosen: continuous token bucket. |
| Temporal / AWS Step Functions | True durability, step visibility | Significant infrastructure change; out of scope. Mitigated: PostgreSQL task table. |
| Reference-only Celery payloads | Reduces PII in Redis | Extra DB read per task; deferred to follow-up (not blocking correctness). |
| Per-campaign Celery queues | True isolation | Dynamic queue management overhead; token bucket achieves same isolation. |
| Two-stage LLM (classify then analyse) | ~40% token reduction | Requires production data to tune; deferred follow-up. |

---

## 14. Known Weaknesses

1. **One Celery task per worker process**: throughput is bounded by worker count, not by concurrency within a worker. Using `gevent` pool or switching to an async task framework would multiply throughput without infrastructure changes.

2. **Transcripts in Celery payload** are PII exposed in Redis. Fix is small and high priority (follow-up item 1).

3. **Short-call `create_task` in the endpoint is not durable**: if the API process restarts in the milliseconds between returning 200 and those tasks completing, the signal_jobs and lead_stage updates for short calls are lost.

4. **Audit log DB writes are fire-and-forget**: if the DB is unavailable, audit events are lost (structured logs remain). For strict compliance, an outbox pattern is needed.

5. **28-hour processing ceiling for 100K calls**: this is a provider limit, not a design flaw, but it must be communicated to the business. No queue design eliminates it.

---

## 15. What I Did NOT Build (and Why)

**Two-stage LLM classification** — fast call_stage check (< 100 tokens) before full analysis. Would save ~40% tokens. Did not build it because it requires production data on the call_stage distribution to tune the classification boundary safely. A misclassified "rebook_confirmed" that skips entity extraction loses more revenue than the token cost it saves. This is an optimisation that needs measurement before implementation.

**Temporal / AWS Step Functions migration** — the right long-term answer. Rejected because it requires a week of infrastructure work and a migration path for in-flight tasks. The PostgreSQL task table achieves 80% of the durability benefit with 5% of the complexity. Correct trade-off at this stage.

**Per-campaign Celery queues** — token bucket already isolates customers. Adding queue proliferation on top is redundant complexity without additional isolation benefit at the current scale.

---

## 16. What I Would Do With More Time

1. **Reference-only Celery payloads** (1 day): remove PII from Redis broker by fetching transcript inside the worker. Biggest security gain.

2. **Two-stage LLM processing** (2 days): fast call_stage classification before full analysis. ~40% token reduction for typical campaigns.

3. **Per-campaign priority queues** (1 day): high-value campaigns (confirmed bookings) processed ahead of low-value ones (not-interested). High business impact, low implementation cost.

4. **Temporal migration** (1 week): replace Celery + PostgreSQL task table with Temporal for true workflow durability, step-level visibility, and built-in compensation. The current design is the 80% solution.

5. **Token consumption dashboard** (0.5 days): Grafana panel over `interaction_audit_log` showing real-time per-customer token use, queue depth, dead-letter rate. Eliminates the need for Redis manual inspection.

---

## 17. What I Would Ask in the Debrief

**1. Is the 90K TPM limit per API key or per OpenAI organisation?**
If you have multiple keys, the entire budget model changes — we'd pool across keys instead of blocking against one, and the 28-hour ceiling becomes negotiable. This is the single highest-leverage question in the whole design.

**2. When signal_jobs misses a "rebook_confirmed" call, what is the actual revenue loss per missed conversion?**
This number should determine the retry budget and SLA for signal_jobs. If a missed WhatsApp follow-up costs ₹500 in lost revenue and we process 10K confirmed rebooking calls per campaign, even a 1% miss rate is ₹50,000 per campaign. That changes whether signal_jobs should be a fire-and-forget or a guaranteed-delivery system.
