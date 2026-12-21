"""LangGraph PostgreSQL checkpointer — singleton pool + cleanup scheduler.

Provides AsyncPostgresSaver backed by psycopg3 AsyncConnectionPool for
durable workflow state checkpointing. Every LangGraph node execution
automatically checkpoints after completion, enabling:
  1. Resume from failure (graph.ainvoke(None, config=...))
  2. Human-in-the-loop pause/resume via interrupt()/Command(resume=...)
  3. Checkpoint history inspection for debugging/audit

CHECKPOINT TABLE GROWTH:
  LangGraph creates 4 tables: checkpoint_migrations, checkpoints,
  checkpoint_blobs, checkpoint_writes. Each node execution = 1 checkpoint.
  A 5-step workflow = 5 checkpoint rows (~2-10KB each).
  With 500 workflows/month (pro tier) = 2,500 rows × ~5KB = ~12.5MB/month.
  Without cleanup: ~150MB/year, eventually slowing queries.
  With 30-day cleanup: steady state ~12.5MB.

  cleanup_stale_checkpoints() runs daily to enforce 30-day retention.
  SAFETY: never deletes checkpoints for 'interrupted' executions (HITL pending).

Typical usage:
    checkpointer = await get_postgres_checkpointer()
    compiled = graph.compile(checkpointer=checkpointer)
    result = await compiled.ainvoke(state, config={"configurable": {"thread_id": exec_id}})

Cleanup:
    schedule_checkpoint_cleanup()  # call once from FastAPI lifespan
    await close_checkpointer_pool()  # call on shutdown
"""

import asyncio
import logging
from typing import Optional

from psycopg_pool import AsyncConnectionPool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.platform.config import get_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level singletons — lazy-initialized, cleaned up on shutdown
# ---------------------------------------------------------------------------

# Connection pool for psycopg3 (NOT asyncpg — LangGraph requires psycopg3)
_checkpointer_pool: Optional[AsyncConnectionPool] = None

# LangGraph checkpointer backed by the pool above
_checkpointer: Optional[AsyncPostgresSaver] = None

# Background cleanup task handle (for cancellation on shutdown)
_cleanup_task: Optional[asyncio.Task] = None

# ---------------------------------------------------------------------------
# Pool defaults — tuned for Railway PostgreSQL (max_connections=100)
# ---------------------------------------------------------------------------

# Minimum connections kept open in the pool.
# 2 is enough for checkpoint writes (sequential, one per node).
_POOL_MIN_SIZE = 2

# Maximum connections the pool can open.
# Checkpoint writes are sequential per workflow, so 5 handles
# concurrent workflows without exhausting Railway's 100-connection limit.
_POOL_MAX_SIZE = 5

# Days to keep checkpoint data before cleanup.
# 30 days covers: immediate failure resume (hours), HITL approval (24h),
# and debugging/audit (billing cycle). After 30 days, the execution record
# in our DB still has checkpoint_state JSON summary — we lose nothing.
CHECKPOINT_RETENTION_DAYS = 30

# Cleanup interval in seconds (24 hours = 86400 seconds).
# Runs once per day at low-traffic hours.
_CLEANUP_INTERVAL_SECONDS = 86400


# ===========================================================================
# Pool Lifecycle
# ===========================================================================


async def get_checkpointer_pool() -> AsyncConnectionPool:
    """Get or create the singleton psycopg3 connection pool.

    Uses settings.database_url directly — psycopg3 accepts standard
    postgresql:// URLs (unlike asyncpg which needs +asyncpg suffix).
    Pool starts closed (open=False) and is explicitly opened here.

    Returns:
        AsyncConnectionPool ready for use.
    """
    global _checkpointer_pool

    if _checkpointer_pool is None:
        settings = get_settings()
        db_url = settings.database_url

        # psycopg3 pool — open=False means we control when it opens
        _checkpointer_pool = AsyncConnectionPool(
            conninfo=db_url,
            min_size=_POOL_MIN_SIZE,
            max_size=_POOL_MAX_SIZE,
            open=False,
        )
        await _checkpointer_pool.open()

        logger.info(
            f"checkpointer_pool_opened min_size={_POOL_MIN_SIZE} "
            f"max_size={_POOL_MAX_SIZE}"
        )

    return _checkpointer_pool


async def close_checkpointer_pool() -> None:
    """Close the checkpointer pool and reset singletons.

    Call from FastAPI shutdown/lifespan cleanup. Cancels the cleanup
    background task if running.
    """
    global _checkpointer_pool, _checkpointer, _cleanup_task

    if _cleanup_task is not None:
        _cleanup_task.cancel()
        _cleanup_task = None

    if _checkpointer_pool is not None:
        await _checkpointer_pool.close()
        logger.info("checkpointer_pool_closed")

    _checkpointer_pool = None
    _checkpointer = None


# ===========================================================================
# AsyncPostgresSaver Singleton
# ===========================================================================


async def get_postgres_checkpointer() -> AsyncPostgresSaver:
    """Get or create the singleton LangGraph checkpointer.

    On first call:
      1. Gets the connection pool (creates if needed)
      2. Creates AsyncPostgresSaver(pool)
      3. Calls setup() to create checkpoint tables (idempotent — IF NOT EXISTS)

    Returns:
        AsyncPostgresSaver ready for use with graph.compile(checkpointer=...).
    """
    global _checkpointer

    if _checkpointer is None:
        pool = await get_checkpointer_pool()

        _checkpointer = AsyncPostgresSaver(pool)

        # Creates tables: checkpoint_migrations, checkpoints,
        # checkpoint_blobs, checkpoint_writes. Idempotent (IF NOT EXISTS).
        await _checkpointer.setup()

        logger.info("postgres_checkpointer_initialized")

    return _checkpointer


# ===========================================================================
# Checkpoint Cleanup — CRITICAL for table growth management
# ===========================================================================


async def cleanup_stale_checkpoints(retention_days: int = CHECKPOINT_RETENTION_DAYS) -> int:
    """Delete checkpoint rows older than retention_days.

    LangGraph's AsyncPostgresSaver stores checkpoints in 4 tables:
      - checkpoint_migrations: schema version tracking (tiny, never cleaned)
      - checkpoints: one row per node execution per thread (main growth)
      - checkpoint_blobs: serialized channel state data (largest per-row)
      - checkpoint_writes: pending/intermediate writes (transient)

    This function deletes from checkpoints + checkpoint_blobs + checkpoint_writes
    where the thread_id (execution_id) maps to a terminal execution
    (completed/failed/cancelled) AND the checkpoint is older than retention_days.

    SAFETY GUARANTEES:
      - NEVER deletes checkpoints for 'interrupted' executions (HITL pending).
        Interrupted executions are awaiting human approval — deleting their
        checkpoints would make them permanently unresumable.
      - NEVER deletes checkpoints for 'running' or 'pending' executions.
      - Uses a JOIN against workflow_executions to determine terminal status,
        so we only delete checkpoints we know are safe to remove.
      - Idempotent: running twice deletes nothing extra.

    GROWTH MATH (why this matters):
      - Each checkpoint row: ~2-10KB (serialized state with step results)
      - 5 steps × 500 workflows/month = 2,500 rows × ~5KB = ~12.5MB/month
      - Without cleanup: ~150MB/year, eventually degrading query performance
      - With 30-day cleanup: steady state ~12.5MB (one month's data)

    Args:
        retention_days: Days to keep checkpoints before deletion.
            Default 30 (covers billing cycles, debugging, audit).
            Set higher in production if extended audit trail needed.

    Returns:
        Number of checkpoint rows deleted across all tables.
    """
    global _checkpointer_pool

    if _checkpointer_pool is None:
        logger.warning("cleanup_skipped reason=pool_not_initialized")
        return 0

    total_deleted = 0

    try:
        async with _checkpointer_pool.connection() as conn:
            # Delete old checkpoint_writes first (FK child, transient data)
            # checkpoint_writes.thread_id links to checkpoints.thread_id
            result = await conn.execute(
                """
                DELETE FROM checkpoint_writes
                WHERE thread_id IN (
                    SELECT CAST(we.id AS TEXT) FROM workflow_executions we
                    WHERE we.status IN ('completed', 'failed', 'cancelled')
                    AND we.created_at < NOW() - INTERVAL '%s days'
                )
                """,
                (retention_days,),
            )
            writes_deleted = result.rowcount if hasattr(result, 'rowcount') else 0
            total_deleted += writes_deleted

            # Delete old checkpoint_blobs (FK child, largest data)
            result = await conn.execute(
                """
                DELETE FROM checkpoint_blobs
                WHERE thread_id IN (
                    SELECT CAST(we.id AS TEXT) FROM workflow_executions we
                    WHERE we.status IN ('completed', 'failed', 'cancelled')
                    AND we.created_at < NOW() - INTERVAL '%s days'
                )
                """,
                (retention_days,),
            )
            blobs_deleted = result.rowcount if hasattr(result, 'rowcount') else 0
            total_deleted += blobs_deleted

            # Delete old checkpoints (main table)
            result = await conn.execute(
                """
                DELETE FROM checkpoints
                WHERE thread_id IN (
                    SELECT CAST(we.id AS TEXT) FROM workflow_executions we
                    WHERE we.status IN ('completed', 'failed', 'cancelled')
                    AND we.created_at < NOW() - INTERVAL '%s days'
                )
                """,
                (retention_days,),
            )
            checkpoints_deleted = result.rowcount if hasattr(result, 'rowcount') else 0
            total_deleted += checkpoints_deleted

            logger.info(
                f"checkpoint_cleanup_completed "
                f"retention_days={retention_days} "
                f"checkpoints_deleted={checkpoints_deleted} "
                f"blobs_deleted={blobs_deleted} "
                f"writes_deleted={writes_deleted} "
                f"total_deleted={total_deleted}"
            )

    except Exception as e:
        # Cleanup failure is non-fatal — log and continue.
        # The next daily run will pick up whatever this run missed.
        logger.error(f"checkpoint_cleanup_failed error={e}")

    return total_deleted


def schedule_checkpoint_cleanup() -> None:
    """Register a daily background task for checkpoint cleanup.

    Creates an asyncio task that sleeps for _CLEANUP_INTERVAL_SECONDS (24h)
    between cleanup runs. Call once from FastAPI lifespan startup.

    WHY NOT CRON: Railway doesn't support cron jobs natively — we'd need
    a separate service or Railway cron (paid add-on).

    WHY NOT CELERY: Leepi.ai uses Redis for caching only, not as a Celery
    broker. Adding Celery for one daily job is over-engineering.

    WHY ASYNCIO LOOP: Zero dependencies, runs in the same process, cancelled
    cleanly on shutdown via close_checkpointer_pool(). Simple and reliable.
    """
    global _cleanup_task

    async def _cleanup_loop():
        """Infinite loop: sleep → cleanup → repeat.

        First run waits one full interval (24h) to avoid cleanup
        on every restart during development/deployment churn.
        """
        while True:
            try:
                # Wait one full interval before first cleanup
                await asyncio.sleep(_CLEANUP_INTERVAL_SECONDS)

                deleted = await cleanup_stale_checkpoints()

                logger.info(
                    f"scheduled_checkpoint_cleanup_completed "
                    f"deleted={deleted}"
                )
            except asyncio.CancelledError:
                # Shutdown signal — exit cleanly
                logger.info("checkpoint_cleanup_task_cancelled")
                break
            except Exception as e:
                # Log and continue — don't let one failure kill the loop
                logger.error(f"checkpoint_cleanup_loop_error error={e}")

    _cleanup_task = asyncio.create_task(_cleanup_loop())

    logger.info(
        f"checkpoint_cleanup_scheduled "
        f"interval_seconds={_CLEANUP_INTERVAL_SECONDS} "
        f"retention_days={CHECKPOINT_RETENTION_DAYS}"
    )
