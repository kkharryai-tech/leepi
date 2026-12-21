"""Purge soft-deleted documents — hard-delete from all stores.

Extracted from backend/scripts/purge_deleted_documents.py for use in the
nightly Celery Beat maintenance scheduler. The CLI script delegates to this module.

Steps:
  1. Delete R2/S3 files for soft-deleted documents
  2. Delete Qdrant text vectors for soft-deleted documents
  3. Delete Qdrant visual vectors (ColPali page embeddings)
  4. Delete orphan Neo4j entities + edges (entities with no remaining live doc links)
  5. Hard-delete DB rows: chunks, classifications, timeline, KG links, entities, edges
  6. Hard-delete document rows
  7. Run VACUUM FULL or VACUUM ANALYZE on affected tables
"""

from typing import Any, Dict

from app.platform.logging import get_logger
from app.platform.maintenance.purge_stores import (
    delete_neo4j_entities,
    delete_qdrant_vectors,
    delete_r2_files,
    delete_visual_vectors,
)

logger = get_logger(__name__)

# Batch size for bulk DELETE operations
_BATCH_SIZE = 500

# Tables to VACUUM after purge
_VACUUM_TABLES = [
    "document_chunks",
    "documents",
    "document_classifications",
    "timeline_entries",
    "graph_entities",
    "graph_edges",
]

# Zero-value result for early returns
_ZERO_RESULT = {
    "docs_purged": 0,
    "chunks_deleted": 0,
    "classifications_deleted": 0,
    "timeline_deleted": 0,
    "kg_links_deleted": 0,
    "r2_deleted": 0,
    "r2_failed": 0,
    "qdrant_deleted": 0,
    "qdrant_failed": 0,
    "visual_deleted": 0,
    "visual_failed": 0,
    "neo4j_entities_deleted": 0,
    "pg_entities_deleted": 0,
    "pg_edges_deleted": 0,
}


async def purge_deleted_documents(
    conn: Any,
    dry_run: bool = True,
    vacuum_full: bool = False,
) -> Dict[str, Any]:
    """Hard-delete soft-deleted documents and related data.

    Args:
        conn: asyncpg connection (autocommit mode required for VACUUM).
        dry_run: If True, count only — no modifications.
        vacuum_full: If True, use VACUUM FULL (locks tables, reclaims disk).
            If False, use VACUUM ANALYZE (marks space reusable, no lock).

    Returns:
        Dict with purge statistics:
            - docs_purged: number of documents hard-deleted
            - chunks_deleted: number of chunks hard-deleted
            - classifications_deleted: number of classifications removed
            - timeline_deleted: number of timeline entries removed
            - kg_links_deleted: number of KG entity-document links removed
            - r2_deleted / r2_failed: R2 file cleanup counts
            - qdrant_deleted / qdrant_failed: Qdrant text vector cleanup counts
            - visual_deleted / visual_failed: Qdrant visual vector cleanup counts
            - neo4j_entities_deleted: Neo4j entity nodes removed
            - pg_entities_deleted / pg_edges_deleted: PG graph cleanup counts
            - db_size_before / db_size_after: database size (after is None if dry_run)

    Raises:
        asyncpg.PostgresError: On database connection or query failures.
    """
    # --- Pre-cleanup stats ---
    total_docs = await conn.fetchval("SELECT COUNT(*) FROM documents")
    deleted_docs = await conn.fetchval(
        "SELECT COUNT(*) FROM documents WHERE is_deleted = true"
    )
    active_docs = total_docs - deleted_docs
    deleted_chunks = await conn.fetchval(
        """
        SELECT COUNT(*) FROM document_chunks c
        JOIN documents d ON c.document_id = d.id
        WHERE d.is_deleted = true
        """
    )
    total_chunks = await conn.fetchval("SELECT COUNT(*) FROM document_chunks")
    db_size_before = await conn.fetchval(
        "SELECT pg_size_pretty(pg_database_size(current_database()))"
    )
    chunks_table_before = await conn.fetchval(
        "SELECT pg_size_pretty(pg_total_relation_size('document_chunks'))"
    )

    logger.info(
        f"purge_stats_before db_size={db_size_before} "
        f"chunks_table={chunks_table_before} "
        f"total_docs={total_docs} active={active_docs} "
        f"deleted={deleted_docs} orphan_chunks={deleted_chunks}"
    )

    if deleted_docs == 0:
        logger.info("purge_skipped reason=no_deleted_documents")
        return {**_ZERO_RESULT, "db_size_before": db_size_before, "db_size_after": None}

    # --- Fetch deleted docs ---
    deleted_rows = await conn.fetch(
        """
        SELECT id, title, storage_path, org_id
        FROM documents
        WHERE is_deleted = true
        ORDER BY deleted_at ASC
        """
    )
    deleted_ids = [row["id"] for row in deleted_rows]

    if dry_run:
        with_path = sum(1 for r in deleted_rows if r["storage_path"])
        logger.info(
            f"purge_dry_run docs={len(deleted_rows)} r2_files={with_path} "
            f"chunks={deleted_chunks}"
        )
        return {
            **_ZERO_RESULT,
            "db_size_before": db_size_before,
            "db_size_after": None,
            "would_purge": len(deleted_rows),
            "would_delete_chunks": deleted_chunks,
        }

    # --- Step 1: Delete R2 files ---
    logger.info(f"purge_r2_start count={len(deleted_rows)}")
    r2_result = await delete_r2_files(deleted_rows)
    logger.info(
        f"purge_r2_completed deleted={r2_result['deleted']} "
        f"failed={r2_result['failed']} skipped={r2_result['skipped']}"
    )

    # --- Step 2: Delete Qdrant text vectors ---
    logger.info(f"purge_qdrant_start count={len(deleted_rows)}")
    qdrant_result = await delete_qdrant_vectors(deleted_rows)
    logger.info(
        f"purge_qdrant_completed deleted={qdrant_result['deleted']} "
        f"failed={qdrant_result['failed']} skipped={qdrant_result['skipped']}"
    )

    # --- Step 3: Delete Qdrant visual vectors ---
    logger.info(f"purge_visual_start count={len(deleted_rows)}")
    visual_result = await delete_visual_vectors(deleted_rows)
    logger.info(
        f"purge_visual_completed deleted={visual_result['deleted']} "
        f"failed={visual_result['failed']} skipped={visual_result['skipped']}"
    )

    # --- Step 4: Delete orphan Neo4j entities + edges ---
    neo4j_result = await delete_neo4j_entities(conn, deleted_ids)
    logger.info(
        f"purge_neo4j_result "
        f"neo4j_entities={neo4j_result['neo4j_entities_deleted']} "
        f"pg_entities={neo4j_result['pg_entities_deleted']} "
        f"pg_edges={neo4j_result['pg_edges_deleted']}"
    )

    # --- Step 5: Hard-delete related DB rows in batches ---
    total_chunks_deleted = 0
    total_classifications_deleted = 0
    total_timeline_deleted = 0
    total_kg_links_deleted = 0

    for i in range(0, len(deleted_ids), _BATCH_SIZE):
        batch = deleted_ids[i: i + _BATCH_SIZE]

        n = await conn.execute(
            "DELETE FROM document_chunks WHERE document_id = ANY($1::text[])",
            batch,
        )
        total_chunks_deleted += int(n.split()[-1])

        n = await conn.execute(
            "DELETE FROM document_classifications WHERE document_id = ANY($1::text[])",
            batch,
        )
        total_classifications_deleted += int(n.split()[-1])

        n = await conn.execute(
            "DELETE FROM timeline_entries WHERE document_id = ANY($1::text[])",
            batch,
        )
        total_timeline_deleted += int(n.split()[-1])

        n = await conn.execute(
            "DELETE FROM graph_entity_documents WHERE document_id = ANY($1::text[])",
            batch,
        )
        total_kg_links_deleted += int(n.split()[-1])

    logger.info(
        f"purge_db_rows_deleted chunks={total_chunks_deleted} "
        f"classifications={total_classifications_deleted} "
        f"timeline={total_timeline_deleted} kg_links={total_kg_links_deleted}"
    )

    # --- Step 6: Hard-delete document rows ---
    for i in range(0, len(deleted_ids), _BATCH_SIZE):
        batch = deleted_ids[i: i + _BATCH_SIZE]
        await conn.execute(
            "DELETE FROM documents WHERE id = ANY($1::text[]) AND is_deleted = true",
            batch,
        )

    logger.info(f"purge_documents_deleted count={len(deleted_ids)}")

    # --- Step 7: VACUUM ---
    vacuum_type = "VACUUM FULL" if vacuum_full else "VACUUM ANALYZE"
    logger.info(f"purge_vacuum_start type={vacuum_type}")

    for table in _VACUUM_TABLES:
        await conn.execute(f"{vacuum_type} {table}")

    logger.info(f"purge_vacuum_completed type={vacuum_type}")

    # --- Post-cleanup stats ---
    db_size_after = await conn.fetchval(
        "SELECT pg_size_pretty(pg_database_size(current_database()))"
    )
    chunks_table_after = await conn.fetchval(
        "SELECT pg_size_pretty(pg_total_relation_size('document_chunks'))"
    )
    remaining_docs = await conn.fetchval("SELECT COUNT(*) FROM documents")
    remaining_chunks = await conn.fetchval("SELECT COUNT(*) FROM document_chunks")

    logger.info(
        f"purge_stats_after db_size={db_size_after} "
        f"chunks_table={chunks_table_after} "
        f"docs={remaining_docs} chunks={remaining_chunks}"
    )

    return {
        "docs_purged": len(deleted_ids),
        "chunks_deleted": total_chunks_deleted,
        "classifications_deleted": total_classifications_deleted,
        "timeline_deleted": total_timeline_deleted,
        "kg_links_deleted": total_kg_links_deleted,
        "r2_deleted": r2_result["deleted"],
        "r2_failed": r2_result["failed"],
        "qdrant_deleted": qdrant_result["deleted"],
        "qdrant_failed": qdrant_result["failed"],
        "visual_deleted": visual_result["deleted"],
        "visual_failed": visual_result["failed"],
        "neo4j_entities_deleted": neo4j_result["neo4j_entities_deleted"],
        "pg_entities_deleted": neo4j_result["pg_entities_deleted"],
        "pg_edges_deleted": neo4j_result["pg_edges_deleted"],
        "db_size_before": db_size_before,
        "db_size_after": db_size_after,
    }
