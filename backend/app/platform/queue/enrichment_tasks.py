"""Celery tasks for document enrichment pipeline.

Two tasks:
1. classify_document_task — FastFit classification (Mar 11, replaced SetFit)
2. enrich_document_task — Full enrichment: NER + YAKE Hybrid + PG + Qdrant + KG

Both run on Celery worker (prefork pool, 4 children).
API workers exclusively handle requests (queries, chat, studio, upload Phase 1).

NOTE: This module lives in platform.queue (not business.documents) to avoid
transitive FastAPI imports — business.documents.__init__.py imports service.py
which depends on FastAPI, but the slim Celery worker doesn't install FastAPI.

IMPORT NOTE: The _load_module_direct() helper bypasses package __init__.py
chains. intelligence/__init__.py and extractors/__init__.py eagerly import
ALL extractors (spaCy, YAKE, LLM → tenacity, httpx, etc.) which are NOT
installed on the slim worker. Direct module loading avoids this entirely.
DB writes use raw SQL to avoid importing the repository/models chain.
"""

import asyncio
import importlib.util
import json
import os
import random
import sys
import time
import uuid
from typing import Any, Dict, List

import asyncpg
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.platform.queue.celery_app import celery_app
from app.platform.queue.db_connect import connect_with_retry
from app.platform.config.settings import get_settings
from app.platform.logging import get_logger

logger = get_logger(__name__)

# Base path for direct module imports (bypasses __init__.py chains)
_APP_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _load_module_direct(mod_name: str, rel_path: str):
    """Load a Python module directly from file, bypassing package __init__.py.

    Args:
        mod_name: Unique key for sys.modules cache.
        rel_path: Path relative to app/ directory.

    Returns:
        The loaded module object.

    Raises:
        Exception: If module execution fails (removed from sys.modules to
            prevent poisoned cache on subsequent calls).
    """
    if mod_name in sys.modules:
        return sys.modules[mod_name]

    full_path = os.path.join(_APP_DIR, rel_path)
    spec = importlib.util.spec_from_file_location(mod_name, full_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return mod


@celery_app.task(
    name="enrichment.classify_document",
    bind=True,
    max_retries=2,
    default_retry_delay=30,
    soft_time_limit=60,
    time_limit=120,
    queue="enrichment",
    ignore_result=True,
)
def classify_document_task(
    self,
    doc_id: str,
    org_id: str,
    user_id: str,
    sample_text: str,
) -> Dict[str, Any]:
    """Classify document via FastFit on Celery worker.

    Args:
        doc_id: Document ID.
        org_id: Organization ID.
        user_id: User ID who uploaded the document.
        sample_text: Text sample from first ~5 chunks.

    Returns:
        Dict with status and classification details.
    """
    return asyncio.run(
        _classify_document_async(doc_id, org_id, user_id, sample_text)
    )


async def _classify_document_async(
    doc_id: str,
    org_id: str,
    user_id: str,
    sample_text: str,
) -> Dict[str, Any]:
    """Async bridge: load FastFit, classify, save to DB.

    Uses direct module import for FastFit (bypasses extractors/__init__.py)
    and raw SQL for DB write (bypasses intelligence/repository.py import chain).

    Args:
        doc_id: Document ID.
        org_id: Organization ID.
        user_id: User ID.
        sample_text: Text to classify.

    Returns:
        Dict with status key and classification details.

    Raises:
        Exception: On DB write failure (Celery handles retry).
    """
    # Direct module import — bypasses extractors/__init__.py which imports
    # spaCy, YAKE, LLM providers (not installed on slim celery worker)
    _fastfit_mod = _load_module_direct(
        "_fastfit_classifier_direct",
        "features/intelligence/extractors/fastfit_classifier.py",
    )
    get_fastfit_classifier = _fastfit_mod.get_fastfit_classifier

    settings = get_settings()
    start = time.perf_counter()

    # 1. Check feature flags
    if not (
        getattr(settings, "ENABLE_AUTO_CLASSIFICATION", False)
        and getattr(settings, "ENABLE_FASTFIT_CLASSIFICATION", False)
    ):
        return {"status": "disabled"}

    # 2. Load and run FastFit
    classifier = get_fastfit_classifier()
    if classifier is None:
        logger.warning(f"classify_task_skipped doc_id={doc_id} reason=model_unavailable")
        return {"status": "model_unavailable"}

    result = classifier.classify(sample_text)

    # 3. Always save — confidence field tells consumers how reliable it is.
    #    Save via asyncpg direct connection (avoids SQLAlchemy engine
    #    event loop issue — asyncio.run() creates a new loop per task, but
    #    SQLAlchemy's module-level async_engine binds to the first loop)
    reasoning = f"Auto-classified during upload: {result.category} ({result.confidence:.2f})"
    db_url = settings.database_url
    if db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgres://", 1)
    conn = await connect_with_retry(db_url, _connect=asyncpg.connect)
    try:
        await conn.execute(
            """
            INSERT INTO document_classifications
                (id, org_id, created_by_id, document_id, category,
                 confidence, classifier_type, reasoning,
                 is_primary, is_manual_override, created_at, updated_at)
            VALUES
                ($1, $2, $3, $4, $5,
                 $6, $7, $8,
                 TRUE, FALSE, NOW(), NOW())
            """,
            str(uuid.uuid4()),
            org_id,
            user_id or None,
            doc_id,
            result.category,
            result.confidence,
            "fastfit_auto",
            reasoning,
        )
    finally:
        await conn.close()

    elapsed = int((time.perf_counter() - start) * 1000)
    logger.info(
        f"classification_saved doc_id={doc_id} category={result.category} "
        f"confidence={result.confidence:.2f} elapsed_ms={elapsed}"
    )
    return {
        "status": "classified",
        "category": result.category,
        "confidence": result.confidence,
    }


# ---------------------------------------------------------------------------
# Helpers for enrichment task
# ---------------------------------------------------------------------------


def _get_db_url() -> str:
    """Get asyncpg-compatible database URL from settings.

    Returns:
        Database URL with postgres:// scheme (asyncpg requires this).
    """
    settings = get_settings()
    db_url = settings.database_url
    if db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgres://", 1)
    return db_url


def _get_qdrant_client():
    """Create sync QdrantClient for payload merge.

    Direct instantiation — no factory chain needed on worker.

    Returns:
        qdrant_client.QdrantClient instance.
    """
    from qdrant_client import QdrantClient

    settings = get_settings()
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=getattr(settings, "qdrant_api_key", None),
        timeout=30,
    )


async def _run_kg_sync(
    enrichment_metadata: List[Dict[str, Any]],
    org_id: str,
    doc_id: str,
    timeout: float = 30.0,
) -> None:
    """Run KG incremental update with a task-local SQLAlchemy engine.

    Creates a fresh async engine with NullPool (no connection pool to leak)
    scoped to the current asyncio.run() event loop. This avoids the
    module-level engine's event loop binding issue (MEMORY.md rule #5).

    Args:
        enrichment_metadata: Entity metadata from chunk enrichment.
        org_id: Organization ID.
        doc_id: Document ID.
        timeout: Max seconds for KG sync (default 30).
    """
    try:
        db_url = _get_db_url()
        if db_url.startswith("postgres://"):
            db_url = db_url.replace("postgres://", "postgresql://", 1)
        async_url = db_url.replace("postgresql://", "postgresql+asyncpg://")

        engine = create_async_engine(async_url, poolclass=NullPool)
        session_factory = async_sessionmaker(
            bind=engine, class_=AsyncSession, expire_on_commit=False
        )

        try:
            async with session_factory() as kg_session:
                _kg_deps_mod = _load_module_direct(
                    "_kg_dependencies_direct",
                    "features/knowledge_graph/dependencies.py",
                )
                service = await _kg_deps_mod.build_kg_service(kg_session)

                result = await asyncio.wait_for(
                    service.incremental_update(
                        enrichment_metadata=enrichment_metadata,
                        document_id=doc_id,
                        org_id=org_id,
                    ),
                    timeout=timeout,
                )
                await kg_session.commit()

                logger.info(
                    f"kg_sync_completed doc_id={doc_id} "
                    f"entities={result.get('entities_created', 0)} "
                    f"resolved={result.get('entities_resolved', 0)} "
                    f"links={result.get('links_created', 0)} "
                    f"edges={result.get('edges_created', 0)} "
                    f"resolve_ms={result.get('resolve_ms', 0)} "
                    f"total_ms={result.get('total_ms', 0)}"
                )
        finally:
            await engine.dispose()

    except asyncio.TimeoutError:
        logger.error(f"kg_sync_timeout doc_id={doc_id} timeout={timeout}s")
    except Exception as e:
        logger.error(f"kg_sync_failed doc_id={doc_id} error={type(e).__name__}: {e}")
        # NEVER re-raise — KG failure must not block enrichment pipeline


# ---------------------------------------------------------------------------
# enrich_document_task — Full enrichment pipeline on Celery worker
# ---------------------------------------------------------------------------


@celery_app.task(
    name="enrichment.enrich_document",
    bind=True,
    max_retries=3,
    default_retry_delay=60,
    soft_time_limit=300,
    time_limit=600,
    queue="enrichment",
    ignore_result=True,
)
def enrich_document_task(
    self,
    doc_id: str,
    org_id: str,
    point_ids: List[str],
) -> Dict[str, Any]:
    """Enrich document chunks via NER + YAKE Hybrid on Celery worker.

    Full pipeline: load chunks → NER+YAKE → PG metadata update →
    Qdrant payload merge → KG sync.

    Uses asyncio.run() bridge (each Celery task gets its own event loop).
    DB via asyncpg direct (not SQLAlchemy — event loop binding issue).
    Qdrant via sync client (direct instantiation, no factory chain).

    Args:
        doc_id: Document ID.
        org_id: Organization ID.
        point_ids: Qdrant point IDs from Phase 1 (for payload merge).

    Returns:
        Dict with status and enrichment details.
    """
    return asyncio.run(
        _enrich_document_async(doc_id, org_id, point_ids, task_self=self)
    )


async def _enrich_document_async(
    doc_id: str,
    org_id: str,
    point_ids: List[str],
    task_self: Any = None,
) -> Dict[str, Any]:
    """Async bridge: load chunks, enrich, update PG + Qdrant, sync KG.

    Uses direct module import for pipeline (bypasses extractors/__init__.py).
    Uses asyncpg for DB (bypasses SQLAlchemy event loop issue).
    Uses sync QdrantClient for payload merge (direct instantiation).

    Args:
        doc_id: Document ID.
        org_id: Organization ID.
        point_ids: Qdrant point IDs from Phase 1.

    Returns:
        Dict with status key and enrichment details.

    Raises:
        Exception: On DB connection/write failure (Celery handles retry).
    """
    settings = get_settings()
    start = time.perf_counter()

    # 1. Check feature flag
    if not getattr(settings, "ENABLE_DEFERRED_ENRICHMENT", True):
        return {"status": "disabled"}

    # 2. Load chunks from PG via asyncpg
    db_url = _get_db_url()
    conn = await connect_with_retry(db_url, _connect=asyncpg.connect)
    try:
        chunk_rows = await conn.fetch(
            """
            SELECT id, content, chunk_index
            FROM document_chunks
            WHERE document_id = $1 AND org_id = $2
              AND is_parent = FALSE
            ORDER BY chunk_index
            """,
            doc_id,
            org_id,
        )

        if not chunk_rows:
            retries = task_self.request.retries if task_self else 0
            if task_self and retries < task_self.max_retries:
                base_delay = 5 * (retries + 1)
                jitter = random.uniform(0, base_delay * 0.5)
                countdown = base_delay + jitter
                logger.info(
                    f"enrich_no_chunks_retrying doc_id={doc_id} "
                    f"attempt={retries + 1}/{task_self.max_retries} "
                    f"countdown={countdown:.1f}s"
                )
                raise task_self.retry(countdown=countdown)
            logger.warning(
                f"enrich_no_chunks_exhausted doc_id={doc_id} "
                f"retries={retries}"
            )
            return {"status": "no_chunks"}

        chunk_texts = [row["content"] for row in chunk_rows]
        chunk_ids = [row["id"] for row in chunk_rows]

        # 2b. (Optional) Classify document to select NER models
        selected_models = None  # None = use all models from settings.NER_MODELS
        if getattr(settings, "ENABLE_NER_MODEL_ROUTING", False):
            try:
                _fastfit_mod = _load_module_direct(
                    "_fastfit_classifier_direct",
                    "features/intelligence/extractors/fastfit_classifier.py",
                )
                classifier = _fastfit_mod.get_fastfit_classifier()
                if classifier is not None:
                    sample = " ".join(chunk_texts[:5])[:getattr(settings, "FASTFIT_MAX_CHARS", 2000)]
                    classify_result = classifier.classify(sample)

                    _multi_ner_mod = _load_module_direct(
                        "_multi_model_ner_direct",
                        "features/intelligence/extractors/multi_model_ner.py",
                    )
                    all_models_str = getattr(settings, "NER_MODELS", "en_core_web_sm")
                    all_models = [m.strip() for m in all_models_str.split(",") if m.strip()]
                    threshold = getattr(settings, "NER_ROUTING_CONFIDENCE_THRESHOLD", 0.7)

                    selected_models = _multi_ner_mod.select_ner_models(
                        category=classify_result.category,
                        confidence=classify_result.confidence,
                        all_model_names=all_models,
                        confidence_threshold=threshold,
                    )
                    logger.info(
                        f"ner_model_routing doc_id={doc_id} "
                        f"category={classify_result.category} "
                        f"confidence={classify_result.confidence:.2f} "
                        f"models_selected={len(selected_models)}/{len(all_models)} "
                        f"models={selected_models}"
                    )
            except Exception as e:
                logger.warning(f"ner_routing_failed doc_id={doc_id} error={e} fallback=all_models")
                selected_models = None

        # 3. Run enrichment pipeline (NER + YAKE Hybrid + DataDetector)
        _t1 = time.perf_counter()
        enrichment_failed = False
        try:
            _pipeline_mod = _load_module_direct(
                "_pipeline_direct",
                "features/intelligence/extractors/pipeline.py",
            )
            pipeline = _pipeline_mod.ChunkEnrichmentPipeline(settings, ner_model_names=selected_models)
            enrichment_metadata = pipeline.enrich_batch(chunk_texts)
            # Inject chunk_id so KG _map_entity_chunks() can track per-chunk entities
            for meta, cid in zip(enrichment_metadata, chunk_ids):
                meta["chunk_id"] = cid
        except Exception as e:
            logger.error(f"enrichment_pipeline_failed doc_id={doc_id} error={e}")
            enrichment_metadata = [{} for _ in chunk_texts]
            enrichment_failed = True
        _t_enrich = int((time.perf_counter() - _t1) * 1000)
        total_entities = sum(m.get("entity_count", 0) for m in enrichment_metadata)
        total_keywords = sum(len(m.get("meta_keywords", [])) for m in enrichment_metadata)
        logger.info(
            f"enrichment_step_pipeline_completed doc_id={doc_id} "
            f"chunk_count={len(chunk_texts)} entity_count={total_entities} "
            f"keyword_count={total_keywords} elapsed_ms={_t_enrich}"
        )

        # 4. Batch PG metadata update (executemany — 1 round-trip, not N)
        _t2 = time.perf_counter()
        update_params = [
            (json.dumps(meta), cid)
            for meta, cid in zip(enrichment_metadata, chunk_ids)
        ]
        await conn.executemany(
            """
            UPDATE document_chunks
            SET metadata_json = $1::jsonb, updated_at = NOW()
            WHERE id = $2
            """,
            update_params,
        )
        _t_pg = int((time.perf_counter() - _t2) * 1000)
        logger.info(
            f"enrichment_step_pg_completed doc_id={doc_id} "
            f"update_count={len(update_params)} elapsed_ms={_t_pg}"
        )

        # 5. Batch Qdrant payload merge (batch_update_points — 1 API call, not N)
        _t3 = time.perf_counter()
        _qdrant_op_count = 0
        try:
            from qdrant_client.models import SetPayloadOperation, SetPayload

            client = _get_qdrant_client()
            collection = settings.qdrant_collection

            operations = []
            for pid, meta in zip(point_ids, enrichment_metadata):
                if meta:
                    operations.append(
                        SetPayloadOperation(
                            set_payload=SetPayload(
                                payload=meta,
                                points=[pid],
                                key="metadata",
                            )
                        )
                    )

            _qdrant_op_count = len(operations)
            if operations:
                client.batch_update_points(
                    collection_name=collection,
                    update_operations=operations,
                )
        except Exception as e:
            logger.error(f"qdrant_batch_merge_failed doc_id={doc_id} error={e}")
        _t_qdrant = int((time.perf_counter() - _t3) * 1000)
        logger.info(
            f"enrichment_step_qdrant_completed doc_id={doc_id} "
            f"operation_count={_qdrant_op_count} elapsed_ms={_t_qdrant}"
        )

        # 6. KG PG sync + dispatch Neo4j projection as separate task
        _t4 = time.perf_counter()
        if getattr(settings, "enable_knowledge_graph", False) and enrichment_metadata:
            kg_timeout = settings.KG_INLINE_TIMEOUT_SECONDS
            try:
                await _run_kg_sync_pg_only(
                    enrichment_metadata, org_id, doc_id, timeout=kg_timeout,
                )
                # Dispatch Neo4j projection as separate Celery task (5s delay
                # for PG commit propagation). All Neo4j ops are idempotent
                # MERGE — safe to retry on failure.
                sync_neo4j_for_document.apply_async(
                    args=[doc_id, org_id], countdown=5,
                )
            except Exception as e:
                logger.error(f"kg_sync_outer_error doc_id={doc_id} error={e}")
        _t_kg = int((time.perf_counter() - _t4) * 1000)

        _total = int((time.perf_counter() - start) * 1000)
        logger.info(
            f"deferred_enrichment_completed doc_id={doc_id} "
            f"enrich_ms={_t_enrich} pg_update_ms={_t_pg} "
            f"qdrant_merge_ms={_t_qdrant} kg_sync_ms={_t_kg} "
            f"total_ms={_total} chunk_count={len(chunk_rows)}"
        )

        result = {
            "status": "enriched",
            "chunk_count": len(chunk_rows),
            "enrich_ms": _t_enrich,
            "pg_update_ms": _t_pg,
            "qdrant_merge_ms": _t_qdrant,
            "kg_sync_ms": _t_kg,
            "total_ms": _total,
        }
        if enrichment_failed:
            result["enrichment_failed"] = True
        return result

    finally:
        await conn.close()


# ---------------------------------------------------------------------------
# _run_kg_sync_pg_only — PG-only KG sync (no Neo4j)
# ---------------------------------------------------------------------------


async def _run_kg_sync_pg_only(
    enrichment_metadata: List[Dict[str, Any]],
    org_id: str,
    doc_id: str,
    timeout: float = 120.0,
) -> None:
    """Run KG incremental update (PG only, no Neo4j sync).

    Same pattern as _run_kg_sync but passes neo4j_sync=False to
    incremental_update(). Neo4j projection is handled by the separate
    sync_neo4j_for_document Celery task.

    Args:
        enrichment_metadata: Entity metadata from chunk enrichment.
        org_id: Organization ID.
        doc_id: Document ID.
        timeout: Max seconds for PG KG sync.
    """
    try:
        db_url = _get_db_url()
        if db_url.startswith("postgres://"):
            db_url = db_url.replace("postgres://", "postgresql://", 1)
        async_url = db_url.replace("postgresql://", "postgresql+asyncpg://")

        engine = create_async_engine(async_url, poolclass=NullPool)
        session_factory = async_sessionmaker(
            bind=engine, class_=AsyncSession, expire_on_commit=False
        )

        try:
            async with session_factory() as kg_session:
                _kg_deps_mod = _load_module_direct(
                    "_kg_dependencies_direct",
                    "features/knowledge_graph/dependencies.py",
                )
                service = await _kg_deps_mod.build_kg_service(kg_session)

                # Load document title for Neo4j Document node
                from sqlalchemy import text as sa_text
                title_row = await kg_session.execute(
                    sa_text(
                        "SELECT title FROM documents "
                        "WHERE id = :id AND org_id = :org_id"
                    ),
                    {"id": doc_id, "org_id": org_id},
                )
                title_result = title_row.fetchone()
                doc_title = title_result[0] if title_result else ""

                result = await asyncio.wait_for(
                    service.incremental_update(
                        enrichment_metadata=enrichment_metadata,
                        document_id=doc_id,
                        org_id=org_id,
                        neo4j_sync=False,
                        document_title=doc_title,
                    ),
                    timeout=timeout,
                )
                await kg_session.commit()

                # Check for partial failures (e.g., edges failed but entities OK)
                kg_error = result.get("error")
                if kg_error:
                    logger.warning(
                        f"kg_incremental_update_partial_failure doc_id={doc_id} "
                        f"error_type={result.get('error_type', 'unknown')} "
                        f"error={kg_error}"
                    )
                else:
                    logger.info(
                        f"kg_pg_sync_completed doc_id={doc_id} "
                        f"entities={result.get('entities_created', 0)} "
                        f"resolved={result.get('entities_resolved', 0)} "
                        f"links={result.get('links_created', 0)} "
                        f"edges={result.get('edges_created', 0)} "
                        f"total_ms={result.get('total_ms', 0)}"
                    )
        finally:
            await engine.dispose()

    except asyncio.TimeoutError:
        logger.error(f"kg_pg_sync_timeout doc_id={doc_id} timeout={timeout}s")
    except Exception as e:
        logger.error(f"kg_pg_sync_failed doc_id={doc_id} error={type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# _update_sync_status — Update KGSyncStatus via raw SQL (no ORM imports)
# ---------------------------------------------------------------------------


async def _update_sync_status(
    doc_id: str, status: str, error_msg: str | None = None,
) -> None:
    """Update or create KGSyncStatus record via raw SQL.

    Uses asyncpg direct to avoid importing KG models on the worker.

    Args:
        doc_id: Document ID.
        status: New sync status (PENDING, SYNCED, FAILED, ABANDONED).
        error_msg: Optional error message for FAILED status.
    """
    try:
        db_url = _get_db_url()
        conn = await connect_with_retry(db_url, _connect=asyncpg.connect)
        try:
            await conn.execute(
                """
                INSERT INTO kg_sync_status (
                    id, document_id, org_id, sync_status,
                    last_attempt_at, retry_count, error_message,
                    created_at, updated_at, is_deleted
                )
                SELECT $1, $2::text, org_id, $3,
                    now(), 1, $4,
                    now(), now(), false
                FROM documents WHERE id::text = $2::text
                ON CONFLICT (document_id) DO UPDATE SET
                    sync_status = $3,
                    last_attempt_at = now(),
                    retry_count = kg_sync_status.retry_count + 1,
                    error_message = $4,
                    updated_at = now()
                """,
                str(uuid.uuid4()), doc_id, status, error_msg,
            )
        finally:
            await conn.close()
    except Exception as e:
        logger.error(
            f"kg_sync_status_update_failed doc_id={doc_id} "
            f"status={status} error_type={type(e).__name__} error={e}"
        )


# ---------------------------------------------------------------------------
# _sync_neo4j_async — Core logic for Neo4j projection task
# ---------------------------------------------------------------------------


async def _sync_neo4j_async(
    doc_id: str,
    org_id: str,
) -> dict:
    """Project document's KG data from PG to Neo4j.

    Creates a task-local SQLAlchemy engine, builds KG service, and calls
    sync_document_to_neo4j(). Updates KGSyncStatus on success/failure.

    Args:
        doc_id: Document ID.
        org_id: Organization ID.

    Returns:
        Stats dict from sync_document_to_neo4j().

    Raises:
        Exception: Re-raises after updating status to FAILED (for Celery retry).
    """
    # Reset Neo4j singleton to bind to THIS event loop.
    # asyncio.run() in Celery tasks creates a new loop each time,
    # but the singleton driver binds conditions to the old loop.
    _kg_deps_mod = _load_module_direct(
        "_kg_dependencies_direct",
        "features/knowledge_graph/dependencies.py",
    )
    await _kg_deps_mod.reset_neo4j_store()

    db_url = _get_db_url()
    if db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql://", 1)
    async_url = db_url.replace("postgresql://", "postgresql+asyncpg://")

    engine = create_async_engine(async_url, poolclass=NullPool)
    session_factory = async_sessionmaker(
        bind=engine, class_=AsyncSession, expire_on_commit=False
    )

    try:
        async with session_factory() as kg_session:
            service = await _kg_deps_mod.build_kg_service(kg_session)

            result = await service.sync_document_to_neo4j(doc_id, org_id)

            await _update_sync_status(doc_id, "SYNCED")
            return result
    except Exception as e:
        await _update_sync_status(doc_id, "FAILED", str(e))
        raise
    finally:
        await engine.dispose()


# ---------------------------------------------------------------------------
# sync_neo4j_for_document — Celery task for Neo4j projection
# ---------------------------------------------------------------------------


@celery_app.task(
    name="enrichment.sync_neo4j_for_document",
    bind=True,
    max_retries=3,
    default_retry_delay=120,
    soft_time_limit=180,
    time_limit=300,
    queue="enrichment",
    ignore_result=True,
)
def sync_neo4j_for_document(self, doc_id: str, org_id: str) -> dict:
    """Project document's KG data from PG to Neo4j.

    Runs as a separate Celery task after enrichment. All Neo4j operations
    use MERGE (idempotent), so this is safe to retry.

    Args:
        doc_id: Document ID.
        org_id: Organization ID.

    Returns:
        Stats dict with entities_synced, links_synced, edges_synced.
    """
    try:
        return asyncio.run(_sync_neo4j_async(doc_id, org_id))
    except Exception as e:
        logger.error(
            f"neo4j_sync_task_failed doc_id={doc_id} "
            f"retry={self.request.retries} error={e}"
        )
        raise self.retry(
            exc=e,
            countdown=120 * (2 ** self.request.retries),
        )


# ---------------------------------------------------------------------------
# sweep_pending_neo4j_syncs — Beat task to catch missed/failed syncs
# ---------------------------------------------------------------------------


@celery_app.task(
    name="enrichment.sweep_pending_neo4j_syncs",
    soft_time_limit=120,
    time_limit=180,
    queue="enrichment",
    ignore_result=True,
)
def sweep_pending_neo4j_syncs() -> dict:
    """Sweep for PENDING/FAILED Neo4j syncs and re-dispatch.

    Runs every 15 minutes via Celery Beat. Finds documents where Neo4j
    sync is PENDING or FAILED (last attempt > 5 min ago, retry_count < 5)
    and dispatches sync_neo4j_for_document for each.

    Returns:
        Dict with dispatched count.
    """
    return asyncio.run(_sweep_pending_syncs_async())


async def _sweep_pending_syncs_async() -> dict:
    """Core sweep logic — query PG for stale sync records."""
    try:
        db_url = _get_db_url()
        conn = await connect_with_retry(db_url, _connect=asyncpg.connect)
        try:
            # Find stale PENDING/FAILED records
            rows = await conn.fetch(
                """
                SELECT document_id, org_id, retry_count
                FROM kg_sync_status
                WHERE sync_status IN ('PENDING', 'FAILED')
                  AND (last_attempt_at IS NULL
                       OR last_attempt_at < now() - interval '5 minutes')
                  AND retry_count < 5
                ORDER BY last_attempt_at ASC NULLS FIRST
                LIMIT 50
                """
            )

            dispatched = 0
            for row in rows:
                sync_neo4j_for_document.apply_async(
                    args=[row["document_id"], row["org_id"]],
                )
                dispatched += 1

            # Mark docs with retry_count >= 5 as ABANDONED
            abandoned = await conn.execute(
                """
                UPDATE kg_sync_status
                SET sync_status = 'ABANDONED', updated_at = now()
                WHERE sync_status IN ('PENDING', 'FAILED')
                  AND retry_count >= 5
                """
            )

            if dispatched > 0 or abandoned:
                logger.info(
                    f"neo4j_sweep_completed dispatched={dispatched} "
                    f"abandoned={abandoned}"
                )

            return {"dispatched": dispatched}
        finally:
            await conn.close()
    except Exception as e:
        logger.error(f"neo4j_sweep_failed error={e}")
        return {"dispatched": 0, "error": str(e)}
