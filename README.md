# voice-ai-postcall-pipeline

Production-grade post-call processing pipeline for a voice AI platform — built to handle 100K calls/campaign without hitting LLM rate limits, losing tasks on crashes, or freezing the dialler for 30 minutes when load spikes.

---

## The Hard Constraint Nobody Talks About

Before any queue design: at 90K TPM and 1,500 avg tokens/call, the processing ceiling is **60 calls/minute = 28 hours for 100K calls**. No amount of worker scaling or queue tuning changes this — it's a provider hard limit. The right response is to make this visible to the business, not hide it behind a spinning queue.

---

## The One Architectural Bet I Made

I chose **continuous token bucket refill** over sliding window rate limiting.

Most implementations use sliding windows. At 100K calls arriving in a burst, sliding windows create a thundering herd at the reset boundary — every blocked task retries simultaneously at T+60. A continuous bucket means each blocked task wakes at a different time (its specific deficit ÷ refill rate), staggering retries naturally with zero coordination overhead.

Implemented atomically in Lua so concurrent Celery workers never double-debit the same tokens.

---

## What I Fixed

| Problem | Root Cause | Fix |
|---|---|---|
| LLM 429 oscillation under burst | No pre-flight rate check; all tasks hit LLM simultaneously | Token bucket acquire-before-call, Celery retry with computed wait_ms |
| Customer A starves Customer B | One shared queue, no budget isolation | Per-customer Redis bucket, independent of global |
| 35s wasted per call | asyncio.sleep(45) blocked LLM which doesn't need the recording | asyncio.gather: recording + LLM in parallel |
| Dialler frozen for 30 min | Binary circuit breaker at 90% usage | Proportional dispatch delay (0ms → 5000ms), never freezes |
| Tasks lost on worker crash | State only in Redis; Redis restart = lost tasks | PostgreSQL post_call_tasks table + startup recovery scan |
| Signal jobs got empty payload | Fired before Celery ran the LLM | Moved to after analysis, with real result |
| No audit trail | Silent failures everywhere | Correlation ID + append-only interaction_audit_log |

---

## What I Explicitly Did NOT Build

**Two-stage LLM classification** (fast call_stage check before full analysis): would save ~40% tokens, but requires production data on call_stage distribution to tune correctly. Building an optimization without knowing what you're optimizing would create classification errors on "rebook_confirmed" calls — the highest-value outcome. Deferred.

**Temporal/workflow engine migration**: the right long-term answer, but it's a week of infrastructure work. The PostgreSQL task table achieves 80% of the durability benefit with 5% of the complexity. Correct decision at this scale.

**Per-campaign Celery queues**: the token bucket already isolates customers. Adding queue proliferation on top is redundant complexity with no additional isolation benefit.

---

## Architecture

```
POST /end  →  create_task (Postgres)  →  Celery queue
                                              │
                                    ┌─────────┴──────────┐
                              recording poll         LLM analysis
                              (backoff: 5-60s)   (token bucket gate)
                                    └─────────┬──────────┘
                                              │
                                    signal_jobs (real result)
                                    lead_stage update
                                    mark_completed (Postgres)
```

On worker startup: recovery scan re-enqueues any `IN_PROGRESS` rows with stale heartbeat.

---

## Running Tests

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
# 26 tests, ~3 seconds, no Docker needed
```

## Running Full Stack

```bash
docker compose up -d          # Postgres + Redis
uvicorn src.app:app --reload  # API on :8000

curl -X POST http://localhost:8000/api/v1/session/<uuid>/interaction/<uuid>/end \
  -H "Content-Type: application/json" \
  -d '{"duration_seconds": 120}'
# Response includes correlation_id for end-to-end tracing
```

---

## Project Structure

```
src/
  api/endpoints.py          — webhook receiver, correlation ID generation
  services/
    rate_limiter.py         — token bucket (Lua/Redis), per-customer budgets
    recording.py            — exponential backoff polling
    circuit_breaker.py      — proportional capacity signal
    post_call_processor.py  — LLM analysis with pre-flight rate check
    audit_logger.py         — structured event log, DB + structured logs
    retry_queue.py          — atomic retry scheduling, dead-letter
    task_store.py           — PostgreSQL durable task state machine
  tasks/
    celery_tasks.py         — main processing task
    recovery.py             — worker startup crash recovery
data/
  schema.sql                — original schema
  schema_v2.sql             — additions: post_call_tasks, audit_log, budgets
SUBMISSION_TEMPLATE.md      — full design document
COVER_NOTE.md               — submission cover note
```
