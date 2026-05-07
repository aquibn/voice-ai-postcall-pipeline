import os


class Settings:
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL", "postgresql+asyncpg://postgres:postgres@localhost:5432/voicebot"
    )
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")

    CELERY_BROKER_URL: str = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/1")
    CELERY_RESULT_BACKEND: str = os.getenv(
        "CELERY_RESULT_BACKEND", "redis://localhost:6379/2"
    )

    # ── LLM ───────────────────────────────────────────────────────────────────
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o")
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "sk-mock-key-for-assessment")
    LLM_TOKENS_PER_MINUTE: int = int(os.getenv("LLM_TOKENS_PER_MINUTE", "90000"))
    LLM_REQUESTS_PER_MINUTE: int = int(os.getenv("LLM_REQUESTS_PER_MINUTE", "500"))
    LLM_AVG_TOKENS_PER_CALL: int = int(os.getenv("LLM_AVG_TOKENS_PER_CALL", "1500"))

    # ── Per-customer token budgeting ──────────────────────────────────────────
    # Default allocation per customer when no custom budget is configured.
    # Burst allows short spikes up to 1.5× the per-minute allocation.
    LLM_DEFAULT_CUSTOMER_TPM: int = int(os.getenv("LLM_DEFAULT_CUSTOMER_TPM", "9000"))
    LLM_MIN_CUSTOMER_TPM: int = int(os.getenv("LLM_MIN_CUSTOMER_TPM", "1500"))
    LLM_TOKEN_BUCKET_BURST_MULTIPLIER: float = float(
        os.getenv("LLM_TOKEN_BUCKET_BURST_MULTIPLIER", "1.5")
    )

    # ── Recording ─────────────────────────────────────────────────────────────
    # Polling schedule: wait this many seconds before each attempt.
    # Total window: 5+10+20+30+45+60 = 170s with 6 attempts.
    # Recordings that arrive after ~3 minutes are declared missing (rare).
    RECORDING_POLL_SCHEDULE: list = [5, 10, 20, 30, 45, 60]
    S3_BUCKET: str = os.getenv("S3_BUCKET", "voicebot-recordings")

    # ── Capacity signalling (replaces binary circuit breaker) ─────────────────
    # These thresholds drive proportional dispatch delay, not binary freeze.
    # Below LOW: dispatch freely. Above HIGH: pause 5s between dispatches.
    CAPACITY_LOW_THRESHOLD: float = float(os.getenv("CAPACITY_LOW_THRESHOLD", "0.70"))
    CAPACITY_HIGH_THRESHOLD: float = float(os.getenv("CAPACITY_HIGH_THRESHOLD", "0.95"))

    # ── Post-call processing ──────────────────────────────────────────────────
    POSTCALL_CELERY_QUEUE: str = "postcall_processing"
    POSTCALL_MAX_RETRIES: int = 3
    # Base delay for exponential backoff. Actual delay = base * 2^attempt.
    POSTCALL_RETRY_BASE_DELAY: int = 30
    POSTCALL_RATE_LIMIT_RETRY_DELAY: int = 60  # honour Retry-After window

    # ── Durable task tracking ─────────────────────────────────────────────────
    # Tasks in IN_PROGRESS with no heartbeat for this long are considered stale
    # and eligible for re-enqueue on next worker startup.
    POSTCALL_TASK_STALE_SECONDS: int = int(
        os.getenv("POSTCALL_TASK_STALE_SECONDS", "300")
    )
    POSTCALL_TASK_HEARTBEAT_SECONDS: int = int(
        os.getenv("POSTCALL_TASK_HEARTBEAT_SECONDS", "30")
    )

    # ── Short-transcript gate ─────────────────────────────────────────────────
    # Calls with fewer than this many turns skip LLM analysis entirely.
    SHORT_TRANSCRIPT_TURN_THRESHOLD: int = int(
        os.getenv("SHORT_TRANSCRIPT_TURN_THRESHOLD", "4")
    )


settings = Settings()
