"""
Leepi.ai - Main FastAPI Application

This module registers all API routers from the modular architecture.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Optional, List
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.platform.config import get_settings

settings = get_settings()
from app.security.rate_limiter import setup_rate_limiting
from app.platform.logging import get_logger, setup_logging

# Explicitly use uvloop for high-performance networking
try:
    import uvloop
    uvloop.install()
except ImportError:
    pass

# Initialize logging immediately
setup_logging(level=settings.log_level, format=settings.log_format)
from app.platform.logging.middleware import RequestLoggingMiddleware
from fastapi.exceptions import RequestValidationError, WebSocketRequestValidationError
from fastapi.responses import JSONResponse, ORJSONResponse
from starlette.websockets import WebSocket

logger = get_logger(__name__)

# Visual collection readiness flag — set True at startup if init succeeds
_visual_collection_ready: bool = False

# Sentry error tracking — initialized early so all exceptions are captured
if settings.sentry_dsn:
    try:
        import sentry_sdk
        from sentry_sdk.integrations.fastapi import FastApiIntegration
        from sentry_sdk.integrations.sqlalchemy import SqlalchemyIntegration
        from fastapi import HTTPException

        def _sentry_before_send(event, hint):
            """Filter out expected client errors."""
            exc_info = hint.get("exc_info")
            if exc_info:
                exc = exc_info[1]
                if isinstance(exc, HTTPException) and exc.status_code in (401, 403, 404, 422):
                    return None
            return event

        def _sentry_traces_sampler(ctx):
            """Dynamic sampling: lower for high-traffic paths."""
            path = ctx.get("asgi_scope", {}).get("path", "")
            if "/health" in path:
                return 0.0
            if "/chat/" in path:
                return 0.05
            if "/workflows/" in path:
                return 0.5
            return 0.1

        sentry_sdk.init(
            dsn=settings.sentry_dsn,
            environment=settings.environment,
            traces_sampler=_sentry_traces_sampler,
            before_send=_sentry_before_send,
            send_default_pii=False,
            integrations=[FastApiIntegration(), SqlalchemyIntegration()],
        )
        logger.info("sentry_initialized")
    except ImportError:
        logger.warning("sentry_dsn configured but sentry-sdk not installed")


async def global_exception_handler(request: Request, exc: Exception):
    """Catch-all handler to prevent stack trace leaks to clients."""
    logger.error(f"unhandled_exception path={request.url.path} method={request.method} error={exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )

async def validation_exception_handler(request: Request, exc: RequestValidationError):
    body = "Could not read body"
    try:
        body = await request.body()
    except Exception:
        pass
    logger.error(f"Validation error: {exc.errors()} body: {body}")
    # Safely serialize errors - convert any non-serializable objects to strings
    errors = []
    for error in exc.errors():
        safe_error = {}
        for key, value in error.items():
            try:
                # Test if value is JSON serializable
                import json
                json.dumps(value)
                safe_error[key] = value
            except (TypeError, ValueError):
                safe_error[key] = str(value)
        errors.append(safe_error)
    return JSONResponse(
        status_code=422,
        content={"detail": errors},
    )

# =============================================================================
# Platform Routers
# =============================================================================
from app.platform.health.router import router as health_router
from app.platform.admin_router import router as admin_debug_router, prod_router as admin_prod_router

# =============================================================================
# Identity Domain Routers
# =============================================================================
from app.identity.auth.router import router as auth_router
from app.identity.users.router import router as users_router
from app.identity.tenants.router import router as tenants_router
from app.identity.billing.router import router as billing_router

# =============================================================================
# Business Domain Routers
# =============================================================================
from app.business.documents.router import router as documents_router
from app.business.search.router import router as search_router
from app.business.rag.router import router as rag_router
from app.business.chat.router import router as chat_router

# =============================================================================
# Features Domain Routers
# =============================================================================
from app.features.templates.router import router as templates_router
from app.features.diff.router import router as diff_router
from app.features.timeline.router import router as timeline_router
from app.features.intelligence.router import router as intelligence_router
from app.features.research.router import router as research_router
from app.features.sharing.router import router as sharing_router
from app.features.knowledge_graph.router import router as knowledge_graph_router
from app.features.knowledge_graph.prediction.router import prediction_router as kg_prediction_router
from app.features.intelligence.prediction.router import forecast_router
from app.features.knowledge_graph.event_handlers import register_kg_handlers
from app.features.agents.router import router as workflows_router


# Import identity models FIRST to register them with SQLAlchemy Base.metadata
# Organization must be imported before any model with TenantAwareMixin (foreign key to organizations)
from app.identity.tenants.models import Organization, Team, Membership, Invitation  # noqa: F401
from app.identity.users.models import User  # noqa: F401

# Import document models to ensure tables are created
from app.business.documents.models import (  # noqa: F401
    Document, DocumentChunk, DocumentCollection, 
    DocumentTag, document_collection_members, document_tag_associations
)

# Import timeline models (depends on Organization being registered)
from app.features.timeline.models import TimelineEntry, DocumentVersion, DocumentSnapshot  # noqa: F401
from app.features.timeline.event_handlers import register_timeline_handlers

# Import analytics models so their tables are created by init_db()
from app.observability.analytics.models import (  # noqa: F401
    UsageEvent, UsageAggregate, CostBreakdown,
    UserEngagement, DashboardSnapshot,
)

# Import research models to register them with SQLAlchemy Base.metadata
from app.features.research.models import (  # noqa: F401
    ResearchSession, ResearchMessage, WebSearchResult, ResearchReport
)

# Import sharing models for folder hierarchy and sharing
from app.features.sharing.models import FolderShare  # noqa: F401

# Import chat session share model for shareable chat links
from app.business.chat.models import ChatSessionShare  # noqa: F401

# Import intelligence models for clause library and contract analysis
from app.features.intelligence.models import (  # noqa: F401
    ClauseTemplate, ContractAnalysisResult
)

# Import knowledge graph models for entity-relationship storage
from app.features.knowledge_graph.models import (  # noqa: F401
    GraphEntity, GraphEdge, GraphEntityDocument
)

# Import workflow/agent models for workflow execution + custom workflows + sharing
from app.features.agents.models import (  # noqa: F401
    WorkflowExecution, WorkflowQuotaUsage, CustomWorkflow, ExecutionShare
)

# Import connector models for connected third-party apps
from app.integrations.connectors.models import ConnectedAccount  # noqa: F401

# =============================================================================
# Security Domain Routers
# =============================================================================
from app.security.audit.router import router as audit_router
from app.security.permissions.router import router as permissions_router

# =============================================================================
# Observability Domain Routers
# =============================================================================
from app.observability.analytics.router import router as analytics_router
from app.observability.analytics.events import register_analytics_handlers
from app.observability.evaluation.router import router as evaluation_router
from app.observability.evaluation.models import EvaluationRun, EvaluationResult  # noqa: F401
from app.observability.logging.router import router as logging_router
from app.observability.logging.models import LogRecord  # noqa: F401

# =============================================================================
# Integrations Domain Routers
# =============================================================================
from app.integrations.notifications.router import router as notifications_router
from app.integrations.connectors.router import router as connectors_router


# =============================================================================
# Application Lifespan
# =============================================================================

class LangChainEmbeddingAdapter:
    """Adapter to make LangChain embeddings conform to IEmbeddingService protocol."""

    def __init__(self, langchain_embeddings, dimension: int = 1536):
        self._embeddings = langchain_embeddings
        self._dimension = dimension

    async def embed(self, text: str) -> list:
        """Generate embedding for a single text."""
        import asyncio
        # LangChain embeddings are sync, run in executor
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            self._embeddings.embed_query,
            text,
        )

    async def embed_batch(self, texts: list) -> list:
        """Generate embeddings for multiple texts."""
        import asyncio
        import time as _time
        import structlog
        _logger = structlog.get_logger(__name__)

        _t0 = _time.perf_counter()
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            self._embeddings.embed_documents,
            texts,
        )
        _elapsed_ms = int((_time.perf_counter() - _t0) * 1000)
        _logger.info(
            "openai_embed_batch_timing",
            text_count=len(texts),
            total_chars=sum(len(t) for t in texts),
            embedding_dim=len(result[0]) if result else 0,
            elapsed_ms=_elapsed_ms,
        )
        return result

    @property
    def embedding_dimension(self) -> int:
        """Return the dimension of generated embeddings."""
        return self._dimension


class VectorSearchResult:
    """Result from vector search."""

    def __init__(self, id: str, score: float, content: str, metadata: dict):
        self.id = id
        self.score = score
        self.content = content
        self.metadata = metadata


class LangChainVectorStoreAdapter:
    """Adapter to make LangChain vector store conform to expected interface."""

    def __init__(self, langchain_vector_store):
        self._store = langchain_vector_store

    def _convert_filter(self, filter_dict: dict):
        """Convert simple filter dict to Qdrant Filter model."""
        if not filter_dict:
            return None

        try:
            from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny, Range

            conditions = []
            for key, value in filter_dict.items():
                # Handle different value types
                if isinstance(value, dict):
                    # ── Operator dict: {"$in": [...]} or {"$gt": 5} etc. ──
                    if "$in" in value:
                        # MatchAny: field value must be one of the listed values.
                        # Used by metadata query filters for entity matching:
                        #   entities_organization ∈ ["TechCrunch", "Reuters"]
                        conditions.append(
                            FieldCondition(
                                key=key,
                                match=MatchAny(any=value["$in"]),
                            )
                        )
                    elif "$gt" in value:
                        conditions.append(FieldCondition(key=key, range=Range(gt=value["$gt"])))
                    elif "$gte" in value:
                        conditions.append(FieldCondition(key=key, range=Range(gte=value["$gte"])))
                    elif "$lt" in value:
                        conditions.append(FieldCondition(key=key, range=Range(lt=value["$lt"])))
                    elif "$lte" in value:
                        conditions.append(FieldCondition(key=key, range=Range(lte=value["$lte"])))
                    elif "$ne" in value:
                        # Must-not via separate filter — skip for now, log
                        logger.debug(f"filter_operator_not_supported operator=$ne key={key}")
                else:
                    # Simple equality match
                    conditions.append(
                        FieldCondition(
                            key=key,  # Don't add metadata. prefix - already included by filter builder
                            match=MatchValue(value=value),
                        )
                    )

            if conditions:
                return Filter(must=conditions)  # type: ignore[arg-type]
            return None
        except Exception as e:
            logger.error(
                "filter_conversion_failed",
                error=str(e),
                filter_keys=list(filter_dict.keys()) if filter_dict else [],
                exc_info=True,
            )
            # CRITICAL: Preserve org_id filter even if other filters fail.
            # Returning None would drop ALL filtering including tenant isolation.
            try:
                from qdrant_client.models import Filter, FieldCondition, MatchValue
                for key, value in filter_dict.items():
                    if key == "metadata.org_id" and not isinstance(value, dict):
                        logger.warning("filter_fallback_org_only", org_id=value)
                        return Filter(must=[
                            FieldCondition(key=key, match=MatchValue(value=value))
                        ])
            except Exception:
                pass
            # Never return None — that drops tenant isolation entirely.
            raise ValueError(
                f"Failed to build Qdrant filter and org_id fallback also failed: {e}"
            )

    async def search(
        self,
        embedding: list,
        top_k: int = 10,
        filter: Optional[dict] = None,
        include_metadata: bool = True,
    ) -> list:
        """Search by embedding vector."""
        import asyncio

        loop = asyncio.get_event_loop()
        qdrant_filter = self._convert_filter(filter) if filter else None

        logger.info(
            "vector_store_search",
            filter_input=str(filter),
            qdrant_filter=str(qdrant_filter),
            top_k=top_k,
        )

        # Use similarity_search_with_score_by_vector for score access
        def _search():
            return self._store.similarity_search_with_score_by_vector(
                embedding=embedding,
                k=top_k,
                filter=qdrant_filter,
            )

        results = await loop.run_in_executor(None, _search)
        logger.info("vector_store_search_results", count=len(results))

        if len(results) == 0 and filter:
            logger.warning(
                "vector_store_zero_results_with_filter",
                filter_keys=list(filter.keys()),
                qdrant_filter_applied=qdrant_filter is not None,
            )

        # Convert to expected format
        # Qdrant with cosine distance returns values in [0, 2] where 0 is identical
        # Convert distance to similarity: similarity = 1 - (distance / 2)
        search_results = []
        for doc, distance in results:
            # Convert cosine distance to similarity score [0, 1]
            similarity = 1.0 - (distance / 2.0)
            result = VectorSearchResult(
                id=doc.metadata.get("chunk_id", doc.metadata.get("id", "")),
                score=similarity,
                content=doc.page_content,
                metadata=doc.metadata,
            )
            search_results.append(result)

        return search_results

    async def add_texts(
        self,
        texts: List[str],
        metadatas: Optional[List[dict]] = None,
    ) -> List[str]:
        """Add texts with metadata to the vector store."""
        import asyncio

        loop = asyncio.get_event_loop()

        def _add():
            return self._store.add_texts(
                texts=texts,
                metadatas=metadatas,
            )

        ids = await loop.run_in_executor(None, _add)
        logger.info("vector_store_add_texts", count=len(texts))
        return ids

    async def add_with_embeddings(
        self,
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: Optional[List[dict]] = None,
    ) -> List[str]:
        """Upsert texts with pre-computed embeddings to Qdrant.

        Bypasses the embedding step in add_texts() for use when embeddings
        are computed separately (e.g., in parallel with enrichment).

        Args:
            texts: Chunk text content.
            embeddings: Pre-computed embedding vectors (one per text).
            metadatas: Optional metadata dicts (one per text).

        Returns:
            List of generated point IDs.
        """
        import asyncio
        from uuid import uuid4
        from qdrant_client.models import PointStruct
        from app.platform.config import get_settings

        loop = asyncio.get_event_loop()
        settings = get_settings()

        # Build Qdrant points matching LangChain's payload format
        ids = [str(uuid4()) for _ in texts]
        points = []
        for i, (text, embedding) in enumerate(zip(texts, embeddings)):
            payload = {
                "page_content": text,
                "metadata": metadatas[i] if metadatas else {},
            }
            points.append(PointStruct(id=ids[i], vector=embedding, payload=payload))

        # Batch upsert to avoid Qdrant Cloud write timeouts on large documents
        BATCH_SIZE = 100

        def _upsert():
            for start in range(0, len(points), BATCH_SIZE):
                batch = points[start:start + BATCH_SIZE]
                self._store.client.upsert(
                    collection_name=self._store.collection_name,
                    points=batch,
                )

        await asyncio.wait_for(
            loop.run_in_executor(None, _upsert),
            timeout=settings.QDRANT_UPSERT_TIMEOUT_SECONDS,
        )
        logger.info(f"vector_store_add_with_embeddings count={len(texts)}")
        return ids


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup and shutdown events."""
    # Startup
    logger.info("application_starting", version="1.0.0")

    # Enable faulthandler for crash diagnostics — dumps Python traceback
    # on SIGSEGV/SIGFPE/SIGABRT before process dies (zero overhead)
    import faulthandler
    import sys as _sys
    faulthandler.enable(file=_sys.stderr)
    # Deadlock watchdog: dump traceback if main thread stuck >300s
    # One-shot (repeat=False) to avoid flooding Railway log buffer.
    # faulthandler.enable() above still catches SIGSEGV/SIGABRT immediately.
    faulthandler.dump_traceback_later(timeout=300, repeat=False)
    logger.info("faulthandler_enabled")

    # Right-size the default thread pool for Railway's ~2 vCPU.
    # Default is min(32, cpu_count+4) ≈ 32 threads — excessive context switching.
    # 8 threads/worker × 4 workers = 32 total, enough for concurrent
    # reranking + NER + DocLing without thrashing.
    from concurrent.futures import ThreadPoolExecutor
    import asyncio as _asyncio
    _loop = _asyncio.get_event_loop()
    _loop.set_default_executor(ThreadPoolExecutor(max_workers=8))
    logger.info("thread_pool_configured", max_workers=8)

    # Validate production secrets before anything else
    settings.validate_production_secrets()

    # Configure search engine factory with vector store
    try:
        from app.business.search.engines.factory import get_search_engine_factory
        
        logger.info("configuring_vector_store")

        def _configure_vector_store_sync():
            """Synchronous vector store configuration to be run in a thread."""
            # Create embeddings (inlined from deleted VectorStoreService)
            embedding_dimension = settings.qdrant_vector_size

            from langchain_openai import OpenAIEmbeddings
            embeddings = OpenAIEmbeddings(
                model=settings.openai_embedding_model,
                openai_api_key=settings.openai_api_key,
                dimensions=settings.openai_embedding_dimensions,
            )
    
            # Create vector store
            from langchain_qdrant import QdrantVectorStore
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams

            qdrant_client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key,
                timeout=30,
            )
            # Create collection if not exists - THIS IS BLOCKING
            collections = [c.name for c in qdrant_client.get_collections().collections]
            if settings.qdrant_collection not in collections:
                qdrant_client.create_collection(
                    collection_name=settings.qdrant_collection,
                    vectors_config=VectorParams(size=embedding_dimension, distance=Distance.COSINE),
                )
                logger.info(f"Created Qdrant collection: {settings.qdrant_collection}")

            # Qdrant collection lifecycle (4 collections total):
            # 1. 'documents' — created HERE on startup with metadata.* indexes
            #    (metadata.org_id, metadata.document_id, metadata.collection_ids).
            #    Payload nested under {"metadata": {...}}, so filters use dotted paths.
            # 2. qdrant.py:_ensure_collection — safety fallback that NEVER fires in
            #    prod (this startup always runs first). Uses wrong bare field names.
            # 3. visual_* — created by qdrant_visual.py with top-level payload
            #    (org_id, document_id, page_number). No metadata. prefix needed.
            # 4. ref_global — created by collection_setup.py with top-level pack_name.
            #
            # Ensure payload indexes exist (idempotent, skips existing).
            # MatchAny filters require indexes — without them, document_ids
            # and collection_ids filtering fails with 400 errors.
            from qdrant_client.models import PayloadSchemaType

            desired_indexes = {
                # ── Core indexes (required for tenant isolation + scoping) ──
                "metadata.org_id": PayloadSchemaType.KEYWORD,
                "metadata.document_id": PayloadSchemaType.KEYWORD,
                "metadata.collection_ids": PayloadSchemaType.KEYWORD,
                # ── Metadata-aware retrieval indexes ──────────────────────
                # These enable query-time NER pre-filtering. When a user
                # asks "What did TechCrunch report?", the query router
                # extracts ORG="TechCrunch" via spaCy NER and builds a
                # Qdrant filter on entities_organization. Without indexes,
                # Qdrant falls back to full-scan filtering (slow/inaccurate).
                #
                # These fields are populated during Phase 2 enrichment by
                # the celery-worker's NER pipeline (SpacyNERAdapter).
                # The query-time extractor uses the SAME NER_LABEL_MAP
                # (from platform/constants/ner_labels.py) to guarantee
                # filter values match the stored payload values.
                #
                # TEXT index on document_title enables full-text search
                # within titles (substring matching, not just equality).
                # KEYWORD indexes on entity arrays enable MatchAny filters.
                "metadata.document_title": PayloadSchemaType.TEXT,
                "metadata.entities_organization": PayloadSchemaType.KEYWORD,
                "metadata.entities_person": PayloadSchemaType.KEYWORD,
                "metadata.entities_date": PayloadSchemaType.KEYWORD,
                "metadata.meta_keywords": PayloadSchemaType.KEYWORD,
            }
            try:
                collection_info = qdrant_client.get_collection(settings.qdrant_collection)
                existing = set(collection_info.payload_schema.keys()) if collection_info.payload_schema else set()

                created = 0
                for field_name, field_schema in desired_indexes.items():
                    if field_name not in existing:
                        qdrant_client.create_payload_index(
                            collection_name=settings.qdrant_collection,
                            field_name=field_name,
                            field_schema=field_schema,
                        )
                        created += 1
                        logger.info(f"Created Qdrant index: {field_name}")

                if created:
                    logger.info(f"Created {created} new Qdrant payload indexes")
                else:
                    logger.debug("All Qdrant payload indexes already exist")
            except Exception as e:
                logger.warning(f"Failed to ensure Qdrant indexes: {e}")
            vector_db = QdrantVectorStore(
                client=qdrant_client,
                collection_name=settings.qdrant_collection,
                embedding=embeddings,
            )
    
            # Create adapters for langchain components
            embedding_adapter = LangChainEmbeddingAdapter(
                langchain_embeddings=embeddings,
                dimension=embedding_dimension,
            )
            vector_store_adapter = LangChainVectorStoreAdapter(
                langchain_vector_store=vector_db,
            )
    
            # Configure the search engine factory with the adapted components
            factory = get_search_engine_factory()
            factory.configure(
                vector_store=vector_store_adapter,
                embedding_service=embedding_adapter,
            )
            return settings.vector_provider

        # Run configuration in a thread with timeout
        import asyncio
        try:
            db_type = await asyncio.wait_for(
                asyncio.to_thread(_configure_vector_store_sync),
                timeout=30.0
            )
            logger.info("vector_store_configured", db_type=db_type)
        except asyncio.TimeoutError:
            logger.error("vector_store_configuration_timed_out_after_30s_skipping")
            
    except Exception as e:
        logger.warning(
            "vector_store_configuration_failed",
            error=str(e),
            message="Search will work without semantic search capability"
        )

    # Initialize visual Qdrant collection if enabled
    global _visual_collection_ready
    _visual_collection_ready = False
    try:
        if settings.ENABLE_VISUAL_RETRIEVAL:
            from app.platform.visual.qdrant_visual import QdrantVisualStore

            visual_store = QdrantVisualStore(
                collection_name=settings.visual_qdrant_collection,
                qdrant_url=settings.qdrant_url,
                qdrant_api_key=getattr(settings, "qdrant_api_key", None),
            )
            if settings.RECREATE_VISUAL_COLLECTION:
                await asyncio.wait_for(
                    asyncio.to_thread(visual_store.recreate_collection), timeout=30
                )
                logger.warning(
                    "visual_collection_recreated — set RECREATE_VISUAL_COLLECTION=false now"
                )
            else:
                await asyncio.wait_for(
                    asyncio.to_thread(visual_store.ensure_collection), timeout=30
                )
            visual_store.close()
            _visual_collection_ready = True
            logger.info("visual_qdrant_collection_initialized")
    except Exception as e:
        logger.warning(f"visual_collection_init_failed error={e}")

    # Initialize database tables (create any missing tables)
    from app.platform.database.connection import init_async_db
    import asyncio
    try:
        # Set a timeout for DB initialization to prevent app startup hang
        await asyncio.wait_for(init_async_db(), timeout=60.0)
        logger.info("database_tables_initialized")
        logger.info("research_models_registered", models=["ResearchSession", "ResearchMessage", "WebSearchResult", "ResearchReport"])
    except asyncio.TimeoutError:
        logger.error("database_init_timed_out_skipping")
    except Exception as e:
        logger.warning("database_init_failed", error=str(e))

    # Clean up documents stuck in processing (from previous crashes/restarts)
    try:
        from app.platform.database.connection import get_async_db_context
        from sqlalchemy import update, and_
        from sqlalchemy.exc import OperationalError, ProgrammingError
        from app.business.documents.models import Document

        async with get_async_db_context() as session:
            cutoff = datetime.utcnow() - timedelta(minutes=30)
            result = await session.execute(
                update(Document)
                .where(
                    and_(
                        Document.status == "processing",
                        Document.processing_started_at < cutoff,
                    )
                )
                .values(
                    status="failed",
                    processing_error="Processing interrupted by server restart",
                )
            )
            if result.rowcount > 0:
                await session.commit()
                logger.info(
                    "stuck_documents_cleaned_up",
                    count=result.rowcount,
                    cutoff_minutes=30,
                )
            else:
                await session.commit()
    except (OperationalError, ProgrammingError) as e:
        logger.warning("stuck_document_cleanup_failed", error=str(e))

    # Register timeline event handlers
    try:
        register_timeline_handlers()
        logger.info("timeline_event_handlers_registered")
    except Exception as e:
        logger.warning("timeline_handlers_registration_failed", error=str(e))

    # Register analytics event handlers
    try:
        register_analytics_handlers()
        logger.info("analytics_event_handlers_registered")
    except Exception as e:
        logger.warning("analytics_handlers_registration_failed", error=str(e))

    # Register knowledge graph event handlers
    try:
        register_kg_handlers()
        logger.info("kg_event_handlers_registered")
    except Exception as e:
        logger.warning("kg_handlers_registration_failed", error=str(e))

    # Initialize ConnectorService for /connectors API (requires Nango + feature flag)
    try:
        if settings.enable_connectors and settings.nango_secret_key:
            from app.integrations.connectors.nango_client import NangoClient
            from app.integrations.connectors.tool_registry import ConnectorToolRegistry
            from app.integrations.connectors.quota import ConnectorQuotaManager
            from app.integrations.connectors.service import ConnectorService
            from app.integrations.connectors.router import init_connector_service
            from app.platform.cache import get_cache

            _nango_client = NangoClient(
                secret_key=settings.nango_secret_key,
                base_url=settings.nango_base_url,
                timeout=settings.connector_import_timeout_seconds,
            )
            _conn_registry = ConnectorToolRegistry()
            if settings.enable_google_drive_connector:
                from app.integrations.connectors.providers.google_drive import GoogleDriveProvider
                _conn_registry.register(GoogleDriveProvider())
            if settings.enable_notion_connector:
                from app.integrations.connectors.providers.notion import NotionProvider
                _conn_registry.register(NotionProvider())
            if settings.enable_slack_connector:
                from app.integrations.connectors.providers.slack import SlackProvider
                _conn_registry.register(SlackProvider())

            try:
                _conn_cache = get_cache()
            except Exception:
                _conn_cache = None  # fail-open: quota manager works without cache

            _conn_service = ConnectorService(
                nango=_nango_client,
                registry=_conn_registry,
                quota_manager=ConnectorQuotaManager(cache=_conn_cache),
            )
            init_connector_service(_conn_service)
            logger.info(f"connector_service_initialized providers={_conn_registry.count}")
        else:
            logger.info("connector_service_skipped enable_connectors=False or no nango_secret_key")
    except Exception as e:
        logger.warning(f"connector_service_initialization_failed error={e}")

    # Initialize Langfuse tracing
    try:
        from app.platform.observability.tracing import init_tracing
        init_tracing()
    except Exception as e:
        logger.warning("tracing_initialization_failed", error=str(e))

    # Warmup ML models (avoid cold-start delays on first document upload)
    try:
        import asyncio
        logger.info("model_warmup_starting")
        
        def _warmup_models():
            """Pre-load all ML models to avoid cold-start delays."""
            import time
            start = time.perf_counter()
            
            # NER removed — enrichment runs on celery-worker only
            # Cross-encoder reranker removed — reranker_type=remote (dedicated reranker-worker service)
            # FastFit classification runs on celery-worker, API reads from DB cache

            from app.platform.config import get_settings as _get_warmup_settings
            _warmup_settings = _get_warmup_settings()

            # 1. DocLing converter (if enabled — feature-flagged)
            # Uses the cached singleton from pdf_processor.py (not a throwaway instance)
            try:
                if getattr(_warmup_settings, 'ENABLE_DOCLING_EXTRACTION', False):
                    from app.business.documents.processors.pdf_processor import _get_or_create_converter
                    _get_or_create_converter(
                        ocr_enabled=getattr(_warmup_settings, 'DOCLING_OCR_ENABLED', True),
                        table_mode=getattr(_warmup_settings, 'DOCLING_TABLE_MODE', 'fast'),
                        num_threads=getattr(_warmup_settings, 'DOCLING_NUM_THREADS', 4),
                        ocr_batch_size=getattr(_warmup_settings, 'DOCLING_OCR_BATCH_SIZE', 4),
                    )
                    logger.info("warmup_docling_loaded")
            except Exception as e:
                logger.warning(f"warmup_docling_failed error={e}")

            # 2. spaCy POS model for query router comparison detection (~13MB)
            # Eliminates cold-start on first RAG query after deploy
            try:
                from app.business.rag.optimization.query_router import _get_spacy
                _get_spacy()
                logger.info("warmup_spacy_router_loaded")
            except (OSError, ImportError) as e:
                logger.warning(f"warmup_spacy_router_skipped error={e}")

            elapsed = int((time.perf_counter() - start) * 1000)
            logger.info("model_warmup_completed", elapsed_ms=elapsed)
            return elapsed
        
        # Run warmup in background thread with timeout
        warmup_ms = await asyncio.wait_for(
            asyncio.to_thread(_warmup_models),
            timeout=120.0
        )
        logger.info("all_models_warmed_up", total_ms=warmup_ms)
    except asyncio.TimeoutError:
        logger.warning("model_warmup_timed_out_continuing")
    except Exception as e:
        logger.warning("model_warmup_failed", error=str(e))

    yield

    # Shutdown
    logger.info("application_shutting_down")

    # Cancel faulthandler deadlock watchdog
    try:
        import faulthandler
        faulthandler.cancel_dump_traceback_later()
    except Exception:
        pass

    # Flush pending traces
    try:
        from app.platform.observability.tracing import shutdown_tracing
        shutdown_tracing()
    except Exception as e:
        logger.warning("tracing_shutdown_failed", error=str(e))

    # Enrichment pipeline release removed — enrichment runs on celery-worker only

    # FastFit release removed — model no longer loaded on API workers (celery-worker only)

    # Release NLI grounding model to free memory (~70MB)
    try:
        from app.features.intelligence.summary_grounding import release_nli_model
        release_nli_model()
    except Exception:
        pass

    # Release cached ProcessorFactory instances
    try:
        from app.business.documents.processors.factory import release_processor_factory_cache
        release_processor_factory_cache()
    except Exception:
        pass

    # Close Redis cache singleton (releases connection pool)
    try:
        from app.platform.cache import get_cache, reset_cache
        cache = get_cache()
        if hasattr(cache, 'close'):
            await cache.close()
        reset_cache()
        logger.info("redis_cache_singleton_closed")
    except Exception as e:
        logger.warning(f"redis_cache_shutdown_failed error={e}")

    # Close LLM provider singletons (releases httpx.AsyncClient pools)
    try:
        from app.platform.llm.factory import _provider_cache, reset_provider_cache
        provider_count = len(_provider_cache)
        for provider in _provider_cache.values():
            if hasattr(provider, 'close'):
                await provider.close()
        reset_provider_cache()
        logger.info(f"llm_provider_cache_closed count={provider_count}")
    except Exception as e:
        logger.warning(f"llm_provider_shutdown_failed error={e}")

    # Dispose database connection pools
    try:
        from app.platform.database.connection import dispose_async_db
        await dispose_async_db()
        logger.info("async_db_pool_disposed")
    except Exception as e:
        logger.warning(f"async_db_disposal_failed error={e}")


# =============================================================================
# Trailing Slash Middleware
# =============================================================================


class TrailingSlashMiddleware:
    """Strip trailing slashes from request paths before routing.

    Rewrites /api/v1/chat/sessions/ → /api/v1/chat/sessions so FastAPI
    matches the route regardless of whether the client sends a trailing slash.
    This is a path rewrite (not a redirect), so no CORS or body-loss issues.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            path = scope["path"]
            if len(path) > 1 and path.endswith("/"):
                scope = dict(scope)
                scope["path"] = path.rstrip("/")
        await self.app(scope, receive, send)


# =============================================================================
# Application Setup
# =============================================================================

app = FastAPI(
    title="Leepi.ai API",
    description="AI for all your knowledge sources — documents, audio, video, images, and URLs",
    version="1.0.0",
    lifespan=lifespan,
    default_response_class=ORJSONResponse,
    docs_url=None if settings.is_production else "/docs",
    redoc_url=None if settings.is_production else "/redoc",
    openapi_url=None if settings.is_production else "/openapi.json",
)

# GZip compression — compress responses > 1KB (after CORS headers added)
from starlette.middleware.gzip import GZipMiddleware
app.add_middleware(GZipMiddleware, minimum_size=1000)

# CORS configuration - MUST be added before other middleware
# Updated: 2026-01-26 - Explicit origins required when using credentials
# Note: Cannot use ["*"] with allow_credentials=True (CORS spec violation)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.effective_cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Request-ID", "X-User-Id", "X-Org-Id"],
    expose_headers=["X-Total-Count", "X-Request-ID", "Retry-After"],
)

# Security headers middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response as StarletteResponse


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Add security headers to all HTTP responses."""

    async def dispatch(self, request: Request, call_next):
        response: StarletteResponse = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        if settings.is_production:
            response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
        return response


app.add_middleware(SecurityHeadersMiddleware)


class RequestTimeoutMiddleware(BaseHTTPMiddleware):
    """Cancel stuck requests before gunicorn's 120s hard kill.

    Returns HTTP 504 after 90s instead of letting gunicorn SIGKILL the
    entire worker at 120s (which drops ALL in-flight requests on that worker).
    Skips streaming endpoints (SSE/chunked) and health checks.
    """

    TIMEOUT_SECONDS = 90
    # Paths that legitimately take a long time or stream responses
    SKIP_PREFIXES = (
        "/health",
        "/api/v1/chat/ws",
        "/api/v1/chat/sessions",      # REST chat does inline RAG (3-30s+)
        "/api/v1/rag/query_stream",
        "/api/v1/workflows/generate",  # covers /generate and /generate-and-run
        "/api/v1/agents",             # agent runs: Gemini video + OpenAI slides (60-180s)
    )

    async def dispatch(self, request: Request, call_next):
        import asyncio as _aio
        for prefix in self.SKIP_PREFIXES:
            if request.url.path.startswith(prefix):
                return await call_next(request)
        try:
            return await _aio.wait_for(
                call_next(request), timeout=self.TIMEOUT_SECONDS
            )
        except _aio.TimeoutError:
            logger.warning(
                f"request_timeout path={request.url.path} "
                f"method={request.method} timeout={self.TIMEOUT_SECONDS}s"
            )
            return JSONResponse(
                {"detail": "Request timeout"}, status_code=504
            )


app.add_middleware(RequestTimeoutMiddleware)


class RequestBodySizeLimitMiddleware(BaseHTTPMiddleware):
    """Reject request bodies exceeding MAX_BODY_BYTES.

    Prevents memory exhaustion from oversized payloads on non-upload endpoints.
    File upload paths are excluded (they enforce their own tier-based limits).
    """

    MAX_BODY_BYTES = 10 * 1024 * 1024  # 10 MB
    SKIP_PREFIXES = ("/api/v1/documents",)

    async def dispatch(self, request: Request, call_next):
        for prefix in self.SKIP_PREFIXES:
            if request.url.path.startswith(prefix):
                return await call_next(request)

        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > self.MAX_BODY_BYTES:
            return JSONResponse(
                {"detail": "Request body too large"},
                status_code=413,
            )
        return await call_next(request)


app.add_middleware(RequestBodySizeLimitMiddleware)

# Request/Response logging middleware
app.add_middleware(RequestLoggingMiddleware, slow_request_threshold_ms=2000)

async def ws_validation_exception_handler(websocket: WebSocket, exc: WebSocketRequestValidationError):
    """Safety net: log WS dependency validation failures loudly.

    FastAPI's default handler silently sends close code 1008, which uvicorn
    translates to HTTP 403. This makes WS dependency bugs nearly impossible
    to diagnose from logs alone. This handler logs the full error details
    before closing, so the root cause is visible in production logs.
    """
    logger.error(
        f"ws_validation_failed path={websocket.url.path} "
        f"errors={exc.errors()} "
        f"hint=Check Depends() functions for **kwargs or missing params"
    )
    await websocket.close(code=1008, reason="Validation failed")


app.add_exception_handler(RequestValidationError, validation_exception_handler)
app.add_exception_handler(WebSocketRequestValidationError, ws_validation_exception_handler)
app.add_exception_handler(Exception, global_exception_handler)

# Trailing slash normalization — strips /path/ → /path before routing.
# Added last so it executes first (Starlette middleware is LIFO).
app.add_middleware(TrailingSlashMiddleware)

# Setup rate limiting (must be done before adding routes)
if settings.rate_limit_enabled:
    setup_rate_limiting(app)


# =============================================================================
# Register Routers
# =============================================================================

# Platform
app.include_router(health_router)
app.include_router(admin_prod_router)  # Tier mgmt + metrics (superuser, all envs)
if not settings.is_production:
    app.include_router(admin_debug_router)  # Debug endpoints (dev/staging only)

# Identity Domain
app.include_router(auth_router, prefix="/api/v1/auth", tags=["auth"])
app.include_router(users_router)  # Has prefix built-in: /api/v1/users
app.include_router(tenants_router)  # Has prefix built-in: /api/v1
app.include_router(billing_router)  # Has prefix built-in: /api/v1/billing

# Business Domain
app.include_router(documents_router, prefix="/api/v1/documents", tags=["documents"])
app.include_router(search_router)  # Has prefix built-in: /api/v1/search
app.include_router(rag_router, prefix="/api/v1", tags=["rag"])  # Has partial prefix: /rag
app.include_router(chat_router, prefix="/api/v1/chat", tags=["chat"])

# Features Domain
app.include_router(templates_router, prefix="/api/v1/templates", tags=["templates"])
app.include_router(diff_router, prefix="/api/v1", tags=["diff"])  # Has partial prefix: /diff
app.include_router(timeline_router)  # Has prefix built-in: /api/v1/timeline
app.include_router(intelligence_router, prefix="/api/v1/intelligence", tags=["intelligence"])
app.include_router(forecast_router, prefix="/api/v1/intelligence", tags=["intelligence-forecasts"])
app.include_router(research_router)  # Has prefix built-in: /api/v1/research
app.include_router(sharing_router)  # Has prefix built-in: /api/v1/folders
app.include_router(knowledge_graph_router, prefix="/api/v1/knowledge-graph", tags=["knowledge-graph"])
app.include_router(kg_prediction_router, prefix="/api/v1/knowledge-graph/predictions", tags=["knowledge-graph-predictions"])
app.include_router(workflows_router, prefix="/api/v1/workflows", tags=["workflows"])


from app.features.agents.user_agents.router import router as user_agents_router
app.include_router(user_agents_router, prefix="/api/v1/agents", tags=["agents"])

# Public shared endpoints (no auth required)
from app.features.agents.router import public_router as shared_workflows_router
app.include_router(shared_workflows_router, prefix="/api/v1/workflows", tags=["shared-workflows"])

from app.business.chat.router import public_chat_router
app.include_router(public_chat_router, prefix="/api/v1/chat", tags=["shared-chat"])

# Security Domain
app.include_router(audit_router)  # Has prefix built-in: /api/v1
app.include_router(permissions_router)  # Has prefix built-in: /api/v1

# Observability Domain
app.include_router(analytics_router, prefix="/api/v1/analytics", tags=["analytics"])
app.include_router(evaluation_router, prefix="/api/v1", tags=["evaluation"])
app.include_router(logging_router, prefix="/api/v1", tags=["logging"])

# Integrations Domain
app.include_router(notifications_router)  # Has prefix built-in: /api/v1/notifications
app.include_router(connectors_router, prefix="/api/v1/connectors", tags=["connectors"])


# =============================================================================
# Root Endpoint
# =============================================================================

@app.get("/")
async def root():
    return {
        "message": "Leepi.ai API",
        "docs": "/docs",
        "health": "/health",
        "health_detailed": "/health/detailed",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
