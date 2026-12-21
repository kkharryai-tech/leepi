"""
Factory for creating search engine instances.

Provides a centralized way to create and configure search engines
based on application settings.
"""

from typing import Any, Optional
from enum import Enum

from app.platform.config import get_settings
from app.platform.logging import get_logger
from app.business.search.engines.base import ISearchEngine, IEmbeddingService
from app.business.search.engines.semantic import SemanticSearchEngine
from app.business.search.engines.hybrid import HybridSearchEngine

logger = get_logger(__name__)


class SearchEngineType(str, Enum):
    """Types of search engines available."""

    SEMANTIC = "semantic"
    BM25 = "bm25"
    HYBRID = "hybrid"


class SearchEngineFactory:
    """
    Factory for creating search engine instances.

    Manages the lifecycle of search engines and their dependencies.
    Uses singleton pattern for shared resources like BM25 index.
    """

    _instance: Optional["SearchEngineFactory"] = None
    _semantic_engine: Optional[SemanticSearchEngine] = None
    _bm25_engine: Optional[Any] = None  # PostgresBM25SearchEngine (lazy import)
    _hybrid_engine: Optional[HybridSearchEngine] = None
    _visual_engine: Optional[Any] = None  # VisualSearchEngine (lazy import)

    def __new__(cls):
        """Ensure singleton instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """Initialize factory with settings."""
        self._settings = get_settings()
        self._vector_store = None
        self._embedding_service = None

    def configure(
        self,
        vector_store=None,
        embedding_service: Optional[IEmbeddingService] = None,
    ) -> "SearchEngineFactory":
        """
        Configure the factory with required dependencies.

        Args:
            vector_store: Vector store instance for semantic search
            embedding_service: Embedding service for query embeddings

        Returns:
            Self for chaining
        """
        self._vector_store = vector_store
        self._embedding_service = embedding_service
        return self

    def get_bm25_engine(self):
        """Get or create the BM25 search engine (PostgreSQL FTS)."""
        if self._bm25_engine is None:
            from app.business.search.engines.postgres_bm25 import PostgresBM25SearchEngine
            self._bm25_engine = PostgresBM25SearchEngine()
            logger.info("postgres_bm25_engine_created")
        return self._bm25_engine

    def get_semantic_engine(self) -> Optional[SemanticSearchEngine]:
        """
        Get or create the semantic search engine.
        
        Returns:
            Semantic search engine or None if dependencies missing
        """
        if self._semantic_engine is None:
            if self._vector_store is None or self._embedding_service is None:
                logger.warning("semantic_search_engine_not_configured", reason="missing_dependencies")
                return None

            self._semantic_engine = SemanticSearchEngine(
                vector_store=self._vector_store,
                embedding_service=self._embedding_service,
            )
            logger.info("semantic_search_engine_created")

        return self._semantic_engine

    def get_visual_engine(self) -> Optional[Any]:
        """Get or create the visual search engine (ColPali).

        Returns:
            VisualSearchEngine instance or None if visual retrieval is disabled.
        """
        if self._visual_engine is None:
            if not self._settings.ENABLE_VISUAL_RETRIEVAL:
                return None
            try:
                from app.business.search.engines.visual import VisualSearchEngine
                from app.platform.visual.modal_client import ModalVisualClient
                from app.platform.visual.qdrant_visual import QdrantVisualStore

                client = ModalVisualClient(
                    app_name=self._settings.MODAL_APP_NAME,
                    function_name=self._settings.MODAL_FUNCTION_NAME,
                    timeout=self._settings.MODAL_EMBED_TIMEOUT,
                )
                store = QdrantVisualStore(
                    collection_name=self._settings.visual_qdrant_collection,
                    qdrant_url=self._settings.qdrant_url,
                    qdrant_api_key=getattr(self._settings, "qdrant_api_key", None),
                    timeout=self._settings.MODAL_EMBED_TIMEOUT,
                )
                self._visual_engine = VisualSearchEngine(client=client, store=store)
                logger.info("visual_search_engine_created")
            except Exception as e:
                logger.warning(f"visual_search_engine_creation_failed error={e}")
                return None
        return self._visual_engine

    def get_hybrid_engine(
        self,
        semantic_weight: Optional[float] = None,
        bm25_weight: Optional[float] = None,
    ) -> HybridSearchEngine:
        """
        Get or create the hybrid search engine.

        Args:
            semantic_weight: Weight for semantic results
            bm25_weight: Weight for BM25 results
        """
        if self._hybrid_engine is None:
            sw = semantic_weight if semantic_weight is not None else self._settings.hybrid_search_semantic_weight
            bw = bm25_weight if bm25_weight is not None else (1.0 - sw)

            # Check if visual engine should be included
            visual_engine = self.get_visual_engine()
            vw = 0.0
            if visual_engine is not None:
                vw = self._settings.visual_search_weight
                # Renormalize weights so they sum to 1.0
                total = sw + bw + vw
                if total <= 0:
                    sw, bw, vw = 0.5, 0.3, 0.2
                else:
                    sw = sw / total
                    bw = bw / total
                    vw = vw / total

            self._hybrid_engine = HybridSearchEngine(
                semantic_engine=self.get_semantic_engine(),
                bm25_engine=self.get_bm25_engine(),
                visual_engine=visual_engine,
                rrf_k=self._settings.hybrid_search_rrf_k,
                default_semantic_weight=sw,
                default_bm25_weight=bw,
                default_visual_weight=vw,
                fetch_k_cap=self._settings.hybrid_search_fetch_k_cap,
            )
            logger.info(
                "hybrid_search_engine_created",
                semantic_weight=sw,
                bm25_weight=bw,
                visual_weight=vw,
            )
        return self._hybrid_engine

    def get_engine(
        self,
        engine_type: SearchEngineType = SearchEngineType.HYBRID,
    ) -> ISearchEngine:
        """
        Get a search engine by type.

        Args:
            engine_type: Type of engine to create

        Returns:
            Search engine instance
        """
        if engine_type == SearchEngineType.SEMANTIC:
            return self.get_semantic_engine()
        elif engine_type == SearchEngineType.BM25:
            return self.get_bm25_engine()
        else:
            return self.get_hybrid_engine()

    def reset(self) -> None:
        """
        Reset all cached engines.

        Useful for testing or reconfiguration.
        """
        self._semantic_engine = None
        self._bm25_engine = None
        self._hybrid_engine = None
        self._visual_engine = None
        self._vector_store = None
        self._embedding_service = None
        logger.info("search_engine_factory_reset")


# Global factory instance
_factory: Optional[SearchEngineFactory] = None


def get_search_engine_factory() -> SearchEngineFactory:
    """Get the global search engine factory instance."""
    global _factory
    if _factory is None:
        _factory = SearchEngineFactory()
    return _factory


def get_search_engine(
    engine_type: SearchEngineType = SearchEngineType.HYBRID,
    vector_store=None,
    embedding_service: Optional[IEmbeddingService] = None,
) -> ISearchEngine:
    """
    Convenience function to get a configured search engine.

    Args:
        engine_type: Type of engine to create
        vector_store: Optional vector store override
        embedding_service: Optional embedding service override

    Returns:
        Configured search engine
    """
    factory = get_search_engine_factory()

    if vector_store or embedding_service:
        factory.configure(
            vector_store=vector_store,
            embedding_service=embedding_service,
        )

    return factory.get_engine(engine_type)
