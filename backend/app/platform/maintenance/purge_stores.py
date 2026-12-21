"""Store-level cleanup helpers for the purge pipeline.

Each function cleans one external store (R2, Qdrant, Visual Qdrant, Neo4j).
All use graceful degradation — ImportError or connection failure skips the
store without aborting the pipeline.
"""

import asyncio
from typing import Any, Dict, List

from app.platform.config import get_settings
from app.platform.logging import get_logger

logger = get_logger(__name__)

# Batch size for bulk DELETE operations (shared with purge.py)
_BATCH_SIZE = 500

# Lazy-imported names (set at call time, avoids import errors when deps missing)
QdrantClient: Any = None
QdrantVisualStore: Any = None
AsyncGraphDatabase: Any = None


async def delete_r2_files(deleted_rows: List[Dict[str, Any]]) -> Dict[str, int]:
    """Delete R2/S3 files for soft-deleted documents.

    Args:
        deleted_rows: List of document rows with 'storage_path' field.

    Returns:
        Dict with deleted, failed, skipped counts.
    """
    r2_success = 0
    r2_failed = 0
    r2_skipped = 0

    try:
        from app.platform.storage.s3 import S3Storage

        storage = S3Storage()

        for row in deleted_rows:
            path = row["storage_path"]
            if not path:
                r2_skipped += 1
                continue
            try:
                await asyncio.to_thread(
                    storage._get_client().delete_object,
                    Bucket=storage._bucket,
                    Key=path,
                )
                r2_success += 1
            except Exception as e:
                r2_failed += 1
                logger.warning(
                    f"purge_r2_delete_failed storage_path={path} error={e}"
                )
    except ImportError:
        logger.warning("purge_r2_skipped reason=S3Storage_not_available")
        r2_skipped = len(deleted_rows)
    except Exception as e:
        logger.warning(f"purge_r2_init_failed error={e}")
        r2_skipped = len(deleted_rows)

    return {"deleted": r2_success, "failed": r2_failed, "skipped": r2_skipped}


async def delete_qdrant_vectors(
    deleted_rows: List[Dict[str, Any]],
) -> Dict[str, int]:
    """Delete Qdrant text vectors for soft-deleted documents.

    Uses sync QdrantClient via asyncio.to_thread(), matching the pattern in
    DocumentService._delete_document_vectors (service.py:1631-1649).

    Args:
        deleted_rows: Document rows with 'id' field.

    Returns:
        Dict with deleted, failed, skipped counts.
    """
    global QdrantClient
    deleted = 0
    failed = 0
    skipped = 0
    client = None

    try:
        if QdrantClient is None:
            from qdrant_client import QdrantClient as _QdrantClient
            QdrantClient = _QdrantClient

        settings = get_settings()
        client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            timeout=30,
        )

        from qdrant_client.models import (
            FieldCondition,
            Filter,
            FilterSelector,
            MatchValue,
        )

        collection = settings.qdrant_collection

        for row in deleted_rows:
            doc_id = row["id"]
            try:
                qdrant_filter = Filter(must=[
                    FieldCondition(
                        key="metadata.document_id",
                        match=MatchValue(value=doc_id),
                    )
                ])
                await asyncio.to_thread(
                    client.delete,
                    collection_name=collection,
                    points_selector=FilterSelector(filter=qdrant_filter),
                )
                deleted += 1
            except (TimeoutError, ConnectionError, OSError) as e:
                failed += 1
                logger.warning(
                    f"purge_qdrant_delete_failed doc_id={doc_id} error={e}"
                )
    except ImportError:
        logger.warning("purge_qdrant_skipped reason=qdrant_client_not_installed")
        skipped = len(deleted_rows)
    except (TimeoutError, ConnectionError, OSError) as e:
        logger.warning(f"purge_qdrant_init_failed error={e}")
        skipped = len(deleted_rows) - deleted - failed
    finally:
        if client is not None:
            client.close()

    return {"deleted": deleted, "failed": failed, "skipped": skipped}


async def delete_visual_vectors(
    deleted_rows: List[Dict[str, Any]],
) -> Dict[str, int]:
    """Delete Qdrant visual vectors (ColPali page embeddings) for soft-deleted documents.

    Reuses QdrantVisualStore.delete_document() from qdrant_visual.py:188-207.

    Args:
        deleted_rows: Document rows with 'id' and 'org_id' fields.

    Returns:
        Dict with deleted, failed, skipped counts.
    """
    global QdrantVisualStore
    deleted = 0
    failed = 0
    skipped = 0
    visual_store = None

    try:
        settings = get_settings()
        if not settings.ENABLE_VISUAL_RETRIEVAL:
            logger.info("purge_visual_skipped reason=visual_retrieval_disabled")
            return {"deleted": 0, "failed": 0, "skipped": len(deleted_rows)}

        if QdrantVisualStore is None:
            from app.platform.visual.qdrant_visual import (
                QdrantVisualStore as _QdrantVisualStore,
            )
            QdrantVisualStore = _QdrantVisualStore

        visual_store = QdrantVisualStore(
            collection_name=settings.visual_qdrant_collection,
            qdrant_url=settings.qdrant_url,
            qdrant_api_key=getattr(settings, "qdrant_api_key", None),
        )

        for row in deleted_rows:
            doc_id = row["id"]
            org_id = row["org_id"]
            try:
                await asyncio.to_thread(
                    visual_store.delete_document,
                    document_id=doc_id,
                    org_id=org_id,
                )
                deleted += 1
            except (TimeoutError, ConnectionError, OSError) as e:
                failed += 1
                logger.warning(
                    f"purge_visual_delete_failed doc_id={doc_id} error={e}"
                )
    except ImportError:
        logger.warning("purge_visual_skipped reason=qdrant_visual_not_available")
        skipped = len(deleted_rows)
    except (TimeoutError, ConnectionError, OSError) as e:
        logger.warning(f"purge_visual_init_failed error={e}")
        skipped = len(deleted_rows) - deleted - failed
    finally:
        if visual_store is not None:
            visual_store.close()

    return {"deleted": deleted, "failed": failed, "skipped": skipped}


async def delete_neo4j_entities(
    conn: Any, deleted_ids: List[str],
) -> Dict[str, int]:
    """Delete orphan Neo4j entities and edges for purged documents.

    Only deletes entities that have NO remaining links to live documents.
    PG graph_entities + graph_edges are always cleaned. Neo4j is cleaned
    only if configured (neo4j_uri is set).

    Args:
        conn: asyncpg connection for PG entity lookups.
        deleted_ids: List of document IDs being purged.

    Returns:
        Dict with neo4j_entities_deleted, neo4j_edges_deleted,
        pg_entities_deleted, pg_edges_deleted counts.
    """
    global AsyncGraphDatabase
    neo4j_entities = 0
    neo4j_edges = 0
    pg_entities = 0
    pg_edges = 0

    if not deleted_ids:
        return {
            "neo4j_entities_deleted": 0, "neo4j_edges_deleted": 0,
            "pg_entities_deleted": 0, "pg_edges_deleted": 0,
        }

    # Find orphan entity IDs — linked ONLY to deleted docs, not to any live docs
    orphan_rows = await conn.fetch(
        """
        SELECT DISTINCT ge.entity_id
        FROM graph_entity_documents ge
        WHERE ge.document_id = ANY($1::text[])
          AND NOT EXISTS (
              SELECT 1 FROM graph_entity_documents ge2
              WHERE ge2.entity_id = ge.entity_id
                AND ge2.document_id != ALL($1::text[])
          )
        """,
        deleted_ids,
    )
    orphan_ids = [row["entity_id"] for row in orphan_rows]

    if not orphan_ids:
        logger.info("purge_neo4j_skipped reason=no_orphan_entities")
        return {
            "neo4j_entities_deleted": 0, "neo4j_edges_deleted": 0,
            "pg_entities_deleted": 0, "pg_edges_deleted": 0,
        }

    logger.info(f"purge_neo4j_start orphan_entities={len(orphan_ids)}")

    # --- Neo4j cleanup (if configured) ---
    settings = get_settings()
    if settings.neo4j_uri:
        driver = None
        try:
            if AsyncGraphDatabase is None:
                from neo4j import AsyncGraphDatabase as _AsyncGraphDatabase
                AsyncGraphDatabase = _AsyncGraphDatabase

            driver = AsyncGraphDatabase.driver(
                settings.neo4j_uri,
                auth=(settings.neo4j_username, settings.neo4j_password),
                max_connection_pool_size=settings.kg_neo4j_pool_size,
                connection_timeout=settings.kg_neo4j_connection_timeout_seconds,
            )

            session = driver.session(database=settings.neo4j_database)
            try:
                # DETACH DELETE removes the entity node and all connected edges
                result = await session.run(
                    "UNWIND $ids AS eid "
                    "MATCH (n:Entity {id: eid}) "
                    "DETACH DELETE n "
                    "RETURN count(n) AS deleted_count",
                    {"ids": orphan_ids},
                )
                record = await result.single()
                neo4j_entities = record["deleted_count"] if record else 0
                await result.consume()
                logger.info(
                    f"purge_neo4j_completed entities={neo4j_entities}"
                )
            finally:
                await session.close()
        except ImportError:
            logger.warning("purge_neo4j_skipped reason=neo4j_driver_not_installed")
        except (ConnectionError, OSError) as e:
            logger.warning(f"purge_neo4j_failed error={e}")
        finally:
            if driver is not None:
                await driver.close()

    # --- PG cleanup: orphan edges + entities ---
    for i in range(0, len(orphan_ids), _BATCH_SIZE):
        batch = orphan_ids[i: i + _BATCH_SIZE]

        n = await conn.execute(
            "DELETE FROM graph_edges "
            "WHERE source_entity_id = ANY($1::text[]) "
            "   OR target_entity_id = ANY($1::text[])",
            batch,
        )
        pg_edges += int(n.split()[-1])

        n = await conn.execute(
            "DELETE FROM graph_entities WHERE id = ANY($1::text[])",
            batch,
        )
        pg_entities += int(n.split()[-1])

    logger.info(
        f"purge_neo4j_pg_completed "
        f"pg_entities={pg_entities} pg_edges={pg_edges}"
    )

    return {
        "neo4j_entities_deleted": neo4j_entities,
        "neo4j_edges_deleted": neo4j_edges,
        "pg_entities_deleted": pg_entities,
        "pg_edges_deleted": pg_edges,
    }
