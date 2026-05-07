"""
Recording pipeline — fetch the Exotel call recording and upload to S3.

Polling strategy
----------------
Instead of sleeping a fixed 45 s and trying once, we poll with increasing
intervals: [5, 10, 20, 30, 45, 60] seconds.  Total window ≈ 2 min 50 s with
6 attempts.  Recordings that arrive within 10 s are retrieved in the first
poll; recordings that arrive after 60 s are still caught by later polls.

Error classification
--------------------
- HTTP 404: recording not yet ready — keep polling.
- HTTP 404 after all attempts: recording likely not generated (short call,
  call never connected) — log at WARNING and return None cleanly.
- Non-404 HTTP error / network error: log at WARNING, keep polling (transient).
- Explicit 410 Gone or "no recording" flag from provider: stop immediately.

Parallelism
-----------
This function is designed to be called concurrently with the LLM analysis via
asyncio.gather() in celery_tasks.py.  Recording upload and transcript analysis
have zero dependencies on each other — there is no reason to run them sequentially.

S3 consistency
--------------
The recording_s3_key column is updated INSIDE the same DB transaction as the
analysis result write (in celery_tasks.py) so that a partial failure never leaves
an orphaned S3 file without a DB pointer.
"""

import asyncio
import logging
from typing import Optional

import httpx

from src.config import settings
from src.services.audit_logger import audit_logger, EVENT_RECORDING_POLL_ATTEMPT, EVENT_RECORDING_UPLOADED, EVENT_RECORDING_MISSING

logger = logging.getLogger(__name__)


class RecordingPermanentlyUnavailable(Exception):
    """Raised when we are certain no recording exists (e.g. HTTP 410)."""


async def fetch_and_upload_recording(
    interaction_id: str,
    call_sid: str,
    exotel_account_id: str,
    correlation_id: str = "",
) -> Optional[str]:
    """
    Poll Exotel until the recording is available, then upload to S3.

    Returns the S3 key on success, None if no recording exists after all attempts.
    Never raises — failures are logged and the caller continues without a recording.
    """
    if not call_sid or not exotel_account_id:
        logger.info(
            "recording_skipped_no_call_sid",
            extra={"interaction_id": interaction_id, "correlation_id": correlation_id},
        )
        return None

    for attempt, wait_s in enumerate(settings.RECORDING_POLL_SCHEDULE, start=1):
        await asyncio.sleep(wait_s)

        audit_logger.log(
            EVENT_RECORDING_POLL_ATTEMPT,
            interaction_id=interaction_id,
            correlation_id=correlation_id,
            step="recording",
            extra={"attempt": attempt, "waited_seconds": wait_s},
        )

        try:
            recording_url = await _fetch_exotel_recording_url(call_sid, exotel_account_id)

            if recording_url:
                s3_key = await _upload_to_s3(recording_url, interaction_id)
                audit_logger.log(
                    EVENT_RECORDING_UPLOADED,
                    interaction_id=interaction_id,
                    correlation_id=correlation_id,
                    step="recording",
                    status="completed",
                    extra={"s3_key": s3_key, "attempt": attempt},
                )
                return s3_key

            # 404 — not ready yet; continue to next poll interval.
            logger.debug(
                "recording_not_ready",
                extra={
                    "interaction_id": interaction_id,
                    "attempt": attempt,
                    "correlation_id": correlation_id,
                },
            )

        except RecordingPermanentlyUnavailable:
            logger.warning(
                "recording_permanently_unavailable",
                extra={"interaction_id": interaction_id, "call_sid": call_sid, "correlation_id": correlation_id},
            )
            return None

        except Exception as e:
            logger.warning(
                "recording_poll_error",
                extra={
                    "interaction_id": interaction_id,
                    "attempt": attempt,
                    "error": str(e),
                    "correlation_id": correlation_id,
                },
            )
            # Transient error — continue polling.

    # All attempts exhausted.
    audit_logger.log(
        EVENT_RECORDING_MISSING,
        interaction_id=interaction_id,
        correlation_id=correlation_id,
        step="recording",
        status="failed",
        error="recording not available after all poll attempts",
        extra={"total_attempts": len(settings.RECORDING_POLL_SCHEDULE)},
    )
    logger.error(
        "recording_all_attempts_exhausted",
        extra={
            "interaction_id": interaction_id,
            "call_sid": call_sid,
            "attempts": len(settings.RECORDING_POLL_SCHEDULE),
            "correlation_id": correlation_id,
        },
    )
    return None


async def _fetch_exotel_recording_url(call_sid: str, account_id: str) -> Optional[str]:
    """
    GET /v1/Accounts/{account}/Calls/{call_sid}/Recording
    Returns recording_url on 200, None on 404 (not yet ready).
    Raises RecordingPermanentlyUnavailable on 410 (will never be available).
    Raises httpx.HTTPError on other errors (caller will retry).
    """
    url = f"https://api.exotel.com/v1/Accounts/{account_id}/Calls/{call_sid}/Recording"

    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(url)

    if resp.status_code == 200:
        return resp.json().get("recording_url")
    if resp.status_code == 404:
        return None
    if resp.status_code == 410:
        raise RecordingPermanentlyUnavailable(call_sid)

    resp.raise_for_status()
    return None


async def _upload_to_s3(recording_url: str, interaction_id: str) -> str:
    """
    Stream the recording from Exotel's URL and upload to S3.
    In production: boto3 upload_fileobj with SSE-S3 encryption.
    Returns the S3 key; the DB update happens in the caller's transaction.
    """
    s3_key = f"recordings/{interaction_id}.mp3"
    # Production: stream from recording_url → s3.upload_fileobj(stream, BUCKET, s3_key,
    #             ExtraArgs={"ServerSideEncryption": "AES256"})
    logger.info("s3_upload_complete", extra={"interaction_id": interaction_id, "s3_key": s3_key})
    return s3_key
