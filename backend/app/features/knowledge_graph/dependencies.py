"""FastAPI Depends() providers for Knowledge Graph module.

Wires service, store factory, resolver, and cache using DI Hub pattern.
Constructor args with defaults; this file reads get_settings() and wires.
"""

from typing import Optional

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.knowledge_graph.cache.graph_cache import GraphQueryCache
from app.features.knowledge_graph.graph_store.factory import (
    GraphStoreFactory,
)
from app.features.knowledge_graph.graph_store.neo4j_store import (
    Neo4jGraphStore,
)
from app.features.knowledge_graph.graph_store.postgres_store import (
    PostgresGraphStore,
)
from app.features.knowledge_graph.repository import (
    KnowledgeGraphRepository,
)
from app.features.knowledge_graph.resolution.resolver import EntityResolver
from app.features.knowledge_graph.service import KnowledgeGraphService
from app.identity.auth.current_user import CurrentUser, get_current_user
from app.platform.config import get_settings
from app.platform.database.connection import get_db
from app.platform.logging import get_logger

logger = get_logger(__name__)

# Process-level singletons
_graph_cache: Optional[GraphQueryCache] = None
_store_factory: Optional[GraphStoreFactory] = None
_neo4j_store: Optional[Neo4jGraphStore] = None
_neo4j_store_initialized: bool = False


def get_graph_cache() -> GraphQueryCache:
    """Get or create the process-level graph cache singleton.

    Returns:
        GraphQueryCache instance.
    """
    global _graph_cache
    if _graph_cache is None:
        settings = get_settings()
        _graph_cache = GraphQueryCache(
            max_entries=settings.kg_cache_max_entries,
            ttl_seconds=settings.kg_cache_ttl_seconds,
        )
    return _graph_cache


async def require_kg_enabled() -> None:
    """Dependency that raises 404 when Knowledge Graph feature is disabled.

    Raises:
        HTTPException: 404 if enable_knowledge_graph is False.
    """
    from fastapi import HTTPException

    settings = get_settings()
    if not settings.enable_knowledge_graph:
        raise HTTPException(
            status_code=404,
            detail="Knowledge Graph is not enabled. Set ENABLE_KNOWLEDGE_GRAPH=true to activate.",
        )


async def _get_neo4j_store() -> Optional[Neo4jGraphStore]:
    """Get or create the process-level Neo4j store singleton.

    Creates driver, connects (verify + ensure indexes) ONCE per process.

    Returns:
        Neo4jGraphStore instance or None if unavailable.
    """
    global _neo4j_store, _neo4j_store_initialized
    if _neo4j_store_initialized:
        return _neo4j_store
    _neo4j_store_initialized = True

    settings = get_settings()
    if not settings.neo4j_uri:
        return None
    try:
        from neo4j import AsyncGraphDatabase

        driver = AsyncGraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_username, settings.neo4j_password),
            max_connection_pool_size=settings.kg_neo4j_pool_size,
            connection_timeout=settings.kg_neo4j_connection_timeout_seconds,
            connection_acquisition_timeout=settings.kg_neo4j_connection_timeout_seconds,
        )
        _neo4j_store = Neo4jGraphStore(
            driver=driver,
            database=settings.neo4j_database,
            query_timeout=settings.kg_neo4j_query_timeout_seconds,
        )
        await _neo4j_store.connect()
        logger.info("neo4j_store_singleton_initialized")
    except ImportError:
        logger.warning("neo4j_driver_not_installed")
        _neo4j_store = None
    except Exception as e:
        logger.error(f"neo4j_init_failed error={e}")
        _neo4j_store = None
    return _neo4j_store


async def reset_neo4j_store() -> None:
    """Close and reset the Neo4j singleton.

    Call before reuse in a new event loop (e.g. Celery tasks that use
    asyncio.run(), which creates a fresh loop each time).
    """
    global _neo4j_store, _neo4j_store_initialized
    if _neo4j_store is not None:
        try:
            await _neo4j_store.close()
        except Exception:
            pass
    _neo4j_store = None
    _neo4j_store_initialized = False


async def build_kg_service(session: AsyncSession) -> KnowledgeGraphService:
    """Build KnowledgeGraphService with all deps wired from settings.

    Shared factory used by: get_kg_service (API), _process_kg_inline (upload),
    and GraphRAGRetriever (query-time lazy construction).

    Args:
        session: Async SQLAlchemy session.

    Returns:
        Configured KnowledgeGraphService.
    """
    settings = get_settings()

    pg_store = PostgresGraphStore(
        session=session, batch_size=settings.kg_batch_size
    )

    # Neo4j store — process-level singleton (connect + indexes once)
    neo4j_store = await _get_neo4j_store()

    # Factory with circuit breaker
    factory = GraphStoreFactory(
        postgres_store=pg_store,
        neo4j_store=neo4j_store,
        circuit_breaker_threshold=settings.kg_circuit_breaker_threshold,
        circuit_breaker_timeout_seconds=settings.kg_circuit_breaker_timeout_seconds,
    )

    # Embedding adapter for Tier 3 entity resolution
    from app.platform.llm import get_llm_provider
    from app.features.knowledge_graph.resolution.embedding_adapter import (
        LLMEmbeddingAdapter,
    )

    openai_provider = get_llm_provider(provider="openai")
    embedding_adapter = LLMEmbeddingAdapter(openai_provider)

    # Entity resolver with embedding-based Tier 3
    resolver = EntityResolver(
        embedding_service=embedding_adapter,
        fuzzy_threshold=settings.kg_fuzzy_match_threshold,
        embedding_threshold=settings.kg_embedding_match_threshold,
    )

    cache = get_graph_cache()
    repository = KnowledgeGraphRepository(session=session)

    # Parse entity type blocklist from comma-separated setting
    blocklist = frozenset(
        t.strip().upper()
        for t in settings.kg_entity_type_blocklist.split(",")
        if t.strip()
    ) if settings.kg_entity_type_blocklist else frozenset()

    return KnowledgeGraphService(
        session=session,
        store_factory=factory,
        entity_resolver=resolver,
        cache=cache,
        repository=repository,
        batch_size=settings.kg_batch_size,
        cooccurrence_min_count=settings.kg_cooccurrence_min_count,
        pmi_filter_negative=settings.kg_pmi_filter_negative,
        entity_type_blocklist=blocklist,
        entity_min_length=settings.kg_entity_min_length,
        enable_content_filter=settings.kg_enable_content_filter,
        edge_min_pmi=settings.kg_edge_min_pmi,
    )


async def get_kg_service(
    db: AsyncSession = Depends(get_db),
    current_user: CurrentUser = Depends(get_current_user),
) -> KnowledgeGraphService:
    """Provide KnowledgeGraphService with all dependencies wired.

    Args:
        db: Async SQLAlchemy session from request.
        current_user: Authenticated user context.

    Returns:
        Configured KnowledgeGraphService.
    """
    return await build_kg_service(db)
