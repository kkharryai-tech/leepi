"""Celery task definitions for nightly DB maintenance.

Two tasks scheduled via Celery Beat:
  1. enforce_retention — soft-delete expired docs per tier retention policy
  2. purge_and_vacuum — hard-delete from all stores (R2, Qdrant, Neo4j, PG) + VACUUM

Each task uses asyncio.run() to bridge sync Celery workers to async DB logic.
Connections are made via asyncpg (not SQLAlchemy) because VACUUM requires
autocommit mode.
"""

import asyncio
import time
from typing import Any, Dict

import asyncpg

from app.platform.queue.celery_app import celery_app
from app.platform.queue.db_connect import connect_with_retry
from app.platform.config.settings import get_settings
from app.platform.logging import get_logger

logger = get_logger(__name__)


@celery_app.task(
    name="maintenance.enforce_retention",
    bind=True,
    max_retries=1,
    default_retry_delay=300,
    soft_time_limit=300,
    time_limit=600,
    queue="maintenance",
)
def enforce_retention_task(self) -> Dict[str, int]:
    """Nightly: soft-delete expired docs per tier retention policy.

    Returns:
        Dict with total_soft_deleted, orgs_processed, orgs_skipped.
    """
    return asyncio.run(_enforce_retention_async())


@celery_app.task(
    name="maintenance.purge_and_vacuum",
    bind=True,
    max_retries=1,
    default_retry_delay=600,
    soft_time_limit=3600,
    time_limit=7200,
    queue="maintenance",
)
def purge_and_vacuum_task(self) -> Dict[str, Any]:
    """Nightly: hard-delete soft-deleted docs + all external stores + VACUUM FULL.

    Cleans R2 files, Qdrant text/visual vectors, Neo4j entities, and PG rows.

    Returns:
        Dict with docs_purged, chunks_deleted, r2/qdrant/visual/neo4j counts,
        db_size_before/after.
    """
    return asyncio.run(_purge_and_vacuum_async())


async def _enforce_retention_async() -> Dict[str, int]:
    """Async bridge: connect to DB, run retention, close.

    Returns:
        Dict with retention enforcement stats.

    Raises:
        asyncpg.PostgresError: On database connection or query failures.
    """
    from app.platform.maintenance.retention import enforce_retention

    settings = get_settings()
    start = time.perf_counter()
    conn = None
    try:
        conn = await connect_with_retry(str(settings.database_url), _connect=asyncpg.connect)
        result = await enforce_retention(conn, dry_run=False)
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        logger.info(
            f"maintenance_retention_completed "
            f"soft_deleted={result.get('total_soft_deleted', 0)} "
            f"orgs={result.get('orgs_processed', 0)} "
            f"duration_ms={elapsed_ms}"
        )
        return result
    except Exception as e:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        logger.error(
            f"maintenance_retention_failed "
            f"error={e} duration_ms={elapsed_ms}"
        )
        raise
    finally:
        if conn is not None:
            await conn.close()


async def _purge_and_vacuum_async() -> Dict[str, Any]:
    """Async bridge: connect to DB, run purge + VACUUM FULL, close.

    Returns:
        Dict with purge and vacuum stats.

    Raises:
        asyncpg.PostgresError: On database connection or query failures.
    """
    from app.platform.maintenance.purge import purge_deleted_documents

    settings = get_settings()
    start = time.perf_counter()
    conn = None
    try:
        conn = await connect_with_retry(str(settings.database_url), _connect=asyncpg.connect)
        result = await purge_deleted_documents(
            conn, dry_run=False, vacuum_full=True
        )
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        logger.info(
            f"maintenance_purge_completed "
            f"docs_purged={result.get('docs_purged', 0)} "
            f"chunks_deleted={result.get('chunks_deleted', 0)} "
            f"qdrant_deleted={result.get('qdrant_deleted', 0)} "
            f"visual_deleted={result.get('visual_deleted', 0)} "
            f"neo4j_entities={result.get('neo4j_entities_deleted', 0)} "
            f"pg_entities={result.get('pg_entities_deleted', 0)} "
            f"pg_edges={result.get('pg_edges_deleted', 0)} "
            f"duration_ms={elapsed_ms}"
        )
        return result
    except Exception as e:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        logger.error(
            f"maintenance_purge_failed "
            f"error={e} duration_ms={elapsed_ms}"
        )
        raise
    finally:
        if conn is not None:
            await conn.close()
