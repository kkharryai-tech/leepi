"""Resilient asyncpg.connect() wrapper for Celery worker tasks.

Retries on transient errors (DNS resolution, connection refused, timeout)
with exponential backoff. Matches the tenacity retry pattern used by
Qdrant operations (platform/vector/qdrant.py).
"""

import asyncio
from typing import Any, Optional

import asyncpg
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.platform.logging import get_logger

logger = get_logger(__name__)

TRANSIENT_ERRORS = (OSError, asyncio.TimeoutError)


def _log_retry(retry_state: Any) -> None:
    """Log retry attempts for asyncpg connections."""
    exception = retry_state.outcome.exception()
    logger.warning(
        f"asyncpg_connect_retrying "
        f"attempt={retry_state.attempt_number} "
        f"error={exception}"
    )


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type(TRANSIENT_ERRORS),
    reraise=True,
    before_sleep=_log_retry,
)
async def connect_with_retry(
    db_url: str,
    timeout: float = 10.0,
    _connect: Optional[Any] = None,
) -> asyncpg.Connection:
    """Connect to PostgreSQL with retry on transient errors.

    Args:
        db_url: asyncpg-compatible connection URL.
        timeout: Connection timeout in seconds.
        _connect: Injectable connect function (default: asyncpg.connect).
            Enables dependency injection so callers can pass their
            module-level asyncpg.connect, preserving existing test mocks.
    """
    connect_fn = _connect or asyncpg.connect
    return await connect_fn(db_url, timeout=timeout)
