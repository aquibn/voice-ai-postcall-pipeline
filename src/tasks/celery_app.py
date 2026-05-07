from celery import Celery
from celery.schedules import crontab

from src.config import settings

celery_app = Celery(
    "voicebot",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_default_queue=settings.POSTCALL_CELERY_QUEUE,
    # ── Beat schedule ──────────────────────────────────────────────────────────
    # promote_ready: move deferred retries from sorted set to ready list
    # periodic_stale_task_recovery: re-enqueue crashed tasks from Postgres
    beat_schedule={
        "promote-ready-retries": {
            "task": "promote_ready_retries",
            "schedule": 10.0,  # every 10 seconds
        },
        "stale-task-recovery": {
            "task": "periodic_stale_task_recovery",
            "schedule": 300.0,  # every 5 minutes
        },
    },
)
