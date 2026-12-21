"""
Semantic search engine implementation.

Uses vector similarity search with embeddings for semantic understanding
of queries against document chunks.
"""

import time
from typing import Optional, List, Dict, Any, Tuple

from app.platform.logging import get_logger
from app.platform.observability import traced
from app.business.search.engines.base import (
    ISearchEngine,
    IEmbeddingService,
    SearchEngineResult,
    SearchEngineMetrics,
)
from app.business.search.exceptions import (
    EmbeddingError,
    VectorStoreError,
    SearchTimeoutError,
)

logger = get_logger(__name__)


class SemanticSearchEngine:
    """
    Vector similarity search engine.

    Uses embeddings to find semantically similar document chunks
    based on meaning rather than keyword matching.
    """

    def __init__(
        self,
        vector_store,  # IVectorStore from platform
        embedding_service: IEmbeddingService,
        default_top_k: int = 10,
        timeout_seconds: float = 30.0,
    ):
        """
        Initialize semantic search engine.

        Args:
            vector_store: Vector store for similarity search
            embedding_service: Service for generating embeddings
            default_top_k: Default number of results
            timeout_seconds: Search timeout in seconds
        """
        self._vector_store = vector_store
        self._embedding_service = embedding_service
        self._default_top_k = default_top_k
        self._timeout_seconds = timeout_seconds

    @property
    def engine_type(self) -> str:
        """Return the type of this search engine."""
        return "semantic"

    @traced("vector_search")
    async def search(
        self,
        query: str,
        org_id: str,
        top_k: int = 10,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
        min_score: float = 0.0,
        session=None,
    ) -> Tuple[List[SearchEngineResult], SearchEngineMetrics]:
        """
        Execute a semantic search query.

        Generates an embedding for the query and finds similar vectors
        in the vector store.

        Args:
            query: The search query text
            org_id: Organization ID for tenant isolation
            top_k: Maximum number of results to return
            document_ids: Optional document ID scope
            collection_ids: Optional collection ID scope
            filters: Optional metadata filters
            min_score: Minimum similarity score

        Returns:
            Tuple of (results, metrics)
        """
        total_start = time.perf_counter()

        logger.info(
            "semantic_search_started",
            query_length=len(query),
            org_id=org_id,
            top_k=top_k,
            has_document_scope=bool(document_ids),
            has_collection_scope=bool(collection_ids),
        )

        # Generate embedding for query
        embedding_start = time.perf_counter()
        try:
            query_embedding = await self._embedding_service.embed(query)
        except Exception as e:
            logger.error(
                "embedding_generation_failed",
                error=str(e),
                query_length=len(query),
            )
            raise EmbeddingError(
                message="Failed to generate query embedding",
                query=query,
                original_error=e,
            )
        embedding_latency_ms = int((time.perf_counter() - embedding_start) * 1000)

        # Search by embedding
        results, metrics = await self.search_by_embedding(
            embedding=query_embedding,
            org_id=org_id,
            top_k=top_k,
            document_ids=document_ids,
            collection_ids=collection_ids,
            filters=filters,
            min_score=min_score,
        )

        # Update metrics with embedding time
        total_latency_ms = int((time.perf_counter() - total_start) * 1000)
        metrics.embedding_latency_ms = embedding_latency_ms
        metrics.latency_ms = total_latency_ms

        logger.info(
            "semantic_search_completed",
            result_count=len(results),
            total_latency_ms=total_latency_ms,
            embedding_latency_ms=embedding_latency_ms,
        )

        return results, metrics

    async def search_by_embedding(
        self,
        embedding: List[float],
        org_id: str,
        top_k: int = 10,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
        min_score: float = 0.0,
    ) -> Tuple[List[SearchEngineResult], SearchEngineMetrics]:
        """
        Search using a pre-computed embedding.

        Args:
            embedding: The query embedding vector
            org_id: Organization ID for tenant isolation
            top_k: Maximum number of results
            document_ids: Optional document ID scope
            collection_ids: Optional collection ID scope
            filters: Optional metadata filters
            min_score: Minimum similarity score

        Returns:
            Tuple of (results, metrics)
        """
        search_start = time.perf_counter()

        # Build filter for vector store
        vector_filter = self._build_vector_filter(
            org_id=org_id,
            document_ids=document_ids,
            collection_ids=collection_ids,
            filters=filters,
        )

        try:
            # Search vector store
            raw_results = await self._vector_store.search(
                embedding=embedding,
                top_k=top_k,
                filter=vector_filter,
                include_metadata=True,
            )
        except Exception as e:
            logger.error(
                "vector_search_failed",
                error=str(e),
                org_id=org_id,
            )
            raise VectorStoreError(
                message="Vector search operation failed",
                operation="search",
                original_error=e,
            )

        search_latency_ms = int((time.perf_counter() - search_start) * 1000)

        # Convert to SearchEngineResults
        results: List[SearchEngineResult] = []
        filtered_count = 0

        for raw in raw_results:
            score = raw.score if hasattr(raw, 'score') else raw.get('score', 0.0)

            # Apply minimum score filter
            if score < min_score:
                filtered_count += 1
                continue

            metadata = raw.metadata if hasattr(raw, 'metadata') else raw.get('metadata', {})

            result = SearchEngineResult(
                chunk_id=raw.id if hasattr(raw, 'id') else raw.get('id', ''),
                document_id=metadata.get('document_id', ''),
                document_title=metadata.get('document_title', ''),
                document_type=metadata.get('document_type', ''),
                content=raw.content if hasattr(raw, 'content') else raw.get('content', ''),
                page_number=metadata.get('page_number'),
                chunk_index=metadata.get('chunk_index', 0),
                score=score,
                metadata=metadata,
            )
            results.append(result)

        metrics = SearchEngineMetrics(
            total_candidates=len(raw_results) + filtered_count,
            filtered_count=filtered_count,
            returned_count=len(results),
            latency_ms=search_latency_ms,
        )

        return results, metrics

    async def get_similar(
        self,
        chunk_id: str,
        org_id: str,
        top_k: int = 10,
        exclude_same_document: bool = True,
        min_score: float = 0.0,
    ) -> Tuple[List[SearchEngineResult], SearchEngineMetrics]:
        """
        Find chunks similar to a given chunk.

        Args:
            chunk_id: The source chunk ID
            org_id: Organization ID for tenant isolation
            top_k: Maximum number of results
            exclude_same_document: Exclude chunks from same document
            min_score: Minimum similarity score

        Returns:
            Tuple of (results, metrics)
        """
        start_time = time.perf_counter()

        logger.info(
            "find_similar_started",
            chunk_id=chunk_id,
            org_id=org_id,
            top_k=top_k,
            exclude_same_document=exclude_same_document,
        )

        try:
            # Get the source chunk's embedding
            source_chunks = await self._vector_store.get([chunk_id])
            if not source_chunks:
                logger.warning(
                    "source_chunk_not_found",
                    chunk_id=chunk_id,
                )
                return [], SearchEngineMetrics()

            source_chunk = source_chunks[0]
            source_embedding = source_chunk.get('embedding') or source_chunk.get('vector')
            source_doc_id = source_chunk.get('metadata', {}).get('document_id')

            if not source_embedding:
                logger.warning(
                    "source_embedding_not_found",
                    chunk_id=chunk_id,
                )
                return [], SearchEngineMetrics()

        except Exception as e:
            logger.error(
                "get_source_chunk_failed",
                chunk_id=chunk_id,
                error=str(e),
            )
            raise VectorStoreError(
                message="Failed to retrieve source chunk",
                operation="get",
                original_error=e,
            )

        # Search for similar chunks
        # Request extra if excluding same document
        search_top_k = top_k + 10 if exclude_same_document else top_k + 1

        results, metrics = await self.search_by_embedding(
            embedding=source_embedding,
            org_id=org_id,
            top_k=search_top_k,
            min_score=min_score,
        )

        # Filter results
        filtered_results = []
        for result in results:
            # Skip the source chunk itself
            if result.chunk_id == chunk_id:
                continue

            # Skip same document if requested
            if exclude_same_document and result.document_id == source_doc_id:
                continue

            filtered_results.append(result)

            if len(filtered_results) >= top_k:
                break

        total_latency_ms = int((time.perf_counter() - start_time) * 1000)

        logger.info(
            "find_similar_completed",
            result_count=len(filtered_results),
            latency_ms=total_latency_ms,
        )

        return filtered_results, SearchEngineMetrics(
            total_candidates=len(results),
            filtered_count=len(results) - len(filtered_results),
            returned_count=len(filtered_results),
            latency_ms=total_latency_ms,
        )

    async def health_check(self) -> bool:
        """Check if the search engine is healthy."""
        try:
            return await self._vector_store.health_check()
        except Exception:
            return False

    def _build_vector_filter(
        self,
        org_id: str,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Build filter dictionary for vector store query.

        Args:
            org_id: Organization ID (required)
            document_ids: Optional document ID filter
            collection_ids: Optional collection ID filter
            filters: Optional additional metadata filters

        Returns:
            Filter dictionary for vector store
        """
        vector_filter: Dict[str, Any] = {"metadata.org_id": org_id}

        if document_ids:
            vector_filter["metadata.document_id"] = {"$in": document_ids}

        if collection_ids:
            vector_filter["metadata.collection_ids"] = {"$in": collection_ids}

        if filters:
            # Merge additional filters
            for key, value in filters.items():
                if key not in vector_filter:
                    vector_filter[key] = value

        return vector_filter
