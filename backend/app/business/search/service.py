"""
Search service implementation.

Provides the main search functionality, orchestrating search engines,
reranking, caching, and history tracking.
"""

import hashlib
import time
from typing import Optional, List, Dict, Any, Protocol
from uuid import uuid4

from app.platform.logging import get_logger
from app.platform.events import publish_event
from app.platform.cache import get_cache

from app.business.search.models import SearchHistory, SavedSearch
from app.business.search.schemas import (
    SearchRequest,
    SearchResponse,
    SearchResult,
    SearchFilters,
    SearchDebugInfo,
    SearchHistoryResponse,
    SearchHistoryItem,
    SearchStatsResponse,
    SearchFeedbackRequest,
    SimilarChunksRequest,
    SavedSearchCreate,
    SavedSearchUpdate,
    SavedSearchResponse,
    RunSavedSearchRequest,
    SearchSuggestion,
    SearchSuggestionsResponse,
    PopularQueryItem,
    SearchTypeStats,
    SearchType,
)
from app.business.search.repository import (
    SearchHistoryRepository,
    SavedSearchRepository,
)
from app.business.documents.repository import IDocumentCollectionRepository
from app.features.sharing.repository import IFolderShareRepository
from app.business.search.engines.base import ISearchEngine, SearchEngineResult
from app.business.search.engines.factory import (
    SearchEngineFactory,
    SearchEngineType,
    get_search_engine_factory,
)
from app.business.search.reranking.base import IReranker, RerankerResult
from app.business.search.reranking.factory import (
    RerankerFactory,
    RerankerType,
    get_reranker_factory,
)
from app.business.search.filters.builder import FilterBuilder, SearchFilter
from app.business.search.events import (
    SearchExecuted,
    SearchFeedbackReceived,
    SavedSearchCreated,
    SavedSearchDeleted,
    SavedSearchExecuted,
    SearchCacheHit,
    SearchCacheMiss,
    SearchReranked,
    SimilarChunksFound,
)
from app.business.search.exceptions import (
    InvalidSearchQueryError,
    SavedSearchNotFoundError,
    SearchError,
)

logger = get_logger(__name__)


class ISearchService(Protocol):
    """Protocol for search service."""

    async def search(
        self,
        request: SearchRequest,
        user_id: str,
        org_id: str,
        session=None,
    ) -> SearchResponse:
        """Execute a search query."""
        ...

    async def semantic_search(
        self,
        query: str,
        org_id: str,
        top_k: int = 10,
        document_ids: Optional[List[str]] = None,
        filters: Optional[SearchFilters] = None,
    ) -> List[SearchResult]:
        """Execute semantic search only."""
        ...

    async def bm25_search(
        self,
        query: str,
        org_id: str,
        top_k: int = 10,
        document_ids: Optional[List[str]] = None,
        filters: Optional[SearchFilters] = None,
    ) -> List[SearchResult]:
        """Execute BM25 keyword search only."""
        ...

    async def hybrid_search(
        self,
        query: str,
        org_id: str,
        top_k: int = 10,
        semantic_weight: float = 0.6,
        bm25_weight: float = 0.3,
        document_ids: Optional[List[str]] = None,
        filters: Optional[SearchFilters] = None,
    ) -> List[SearchResult]:
        """Execute hybrid search."""
        ...

    async def find_similar_chunks(
        self,
        request: SimilarChunksRequest,
        org_id: str,
    ) -> List[SearchResult]:
        """Find chunks similar to a given chunk."""
        ...

    async def submit_feedback(
        self,
        request: SearchFeedbackRequest,
        user_id: str,
        org_id: str,
    ) -> None:
        """Submit feedback on search results."""
        ...

    async def get_history(
        self,
        user_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> SearchHistoryResponse:
        """Get search history for a user."""
        ...

    async def clear_history(
        self,
        user_id: str,
        org_id: str,
    ) -> int:
        """Clear search history. Returns count of deleted records."""
        ...

    async def get_stats(
        self,
        org_id: str,
        days: int = 30,
    ) -> SearchStatsResponse:
        """Get search statistics."""
        ...

    async def get_suggestions(
        self,
        query_prefix: str,
        user_id: str,
        org_id: str,
        limit: int = 5,
    ) -> SearchSuggestionsResponse:
        """Get search suggestions."""
        ...

    # Saved searches
    async def create_saved_search(
        self,
        data: SavedSearchCreate,
        user_id: str,
        org_id: str,
    ) -> SavedSearchResponse:
        """Create a saved search."""
        ...

    async def run_saved_search(
        self,
        saved_search_id: str,
        request: RunSavedSearchRequest,
        user_id: str,
        org_id: str,
    ) -> SearchResponse:
        """Execute a saved search."""
        ...

    async def list_saved_searches(
        self,
        user_id: str,
        org_id: str,
    ) -> List[SavedSearchResponse]:
        """List saved searches for a user."""
        ...

    async def get_saved_search(
        self,
        saved_search_id: str,
        org_id: str,
    ) -> SavedSearchResponse:
        """Get a saved search by ID."""
        ...

    async def update_saved_search(
        self,
        saved_search_id: str,
        data: SavedSearchUpdate,
        user_id: str,
        org_id: str,
    ) -> SavedSearchResponse:
        """Update a saved search."""
        ...

    async def delete_saved_search(
        self,
        saved_search_id: str,
        user_id: str,
        org_id: str,
    ) -> None:
        """Delete a saved search."""
        ...


class SearchService:
    """
    Main search service implementation.

    Orchestrates search engines, reranking, caching, and history tracking
    to provide comprehensive search functionality.
    """

    def __init__(
        self,
        history_repo: SearchHistoryRepository,
        saved_search_repo: SavedSearchRepository,
        engine_factory: Optional[SearchEngineFactory] = None,
        reranker_factory: Optional[RerankerFactory] = None,
        cache_enabled: bool = True,
        cache_ttl_seconds: int = 300,
        collection_repo: Optional[IDocumentCollectionRepository] = None,
        share_repo: Optional[IFolderShareRepository] = None,
    ):
        """
        Initialize search service.

        Args:
            history_repo: Repository for search history
            saved_search_repo: Repository for saved searches
            engine_factory: Factory for search engines
            reranker_factory: Factory for rerankers
            cache_enabled: Whether to cache search results
            cache_ttl_seconds: Cache TTL in seconds
            collection_repo: Repository for document collections (folder access)
            share_repo: Repository for folder shares (shared folder access)
        """
        self._history_repo = history_repo
        self._saved_search_repo = saved_search_repo
        self._engine_factory = engine_factory or get_search_engine_factory()
        self._reranker_factory = reranker_factory or get_reranker_factory()
        self._cache_enabled = cache_enabled
        self._cache_ttl = cache_ttl_seconds
        self._collection_repo = collection_repo
        self._share_repo = share_repo

    async def search(
        self,
        request: SearchRequest,
        user_id: str,
        org_id: str,
        session=None,
    ) -> SearchResponse:
        """
        Execute a search query.

        Args:
            request: Search request with query and options
            user_id: User performing the search
            org_id: Organization context
            session: Optional async session to avoid greenlet conflicts

        Returns:
            SearchResponse with results and metrics
        """
        start_time = time.perf_counter()
        search_id = str(uuid4())

        logger.info(
            "search_started",
            search_id=search_id,
            query_length=len(request.query),
            search_type=request.search_type.value,
            top_k=request.top_k,
            rerank=request.rerank,
            user_id=user_id,
            org_id=org_id,
        )

        # Validate query
        if not request.query.strip():
            raise InvalidSearchQueryError(
                message="Search query cannot be empty",
                query=request.query,
                reason="empty_query",
            )

        # Apply folder access filtering (SECURITY CRITICAL)
        if user_id and user_id != "anonymous":
            accessible_folder_ids = await self._get_accessible_folder_ids(user_id, org_id)
            if accessible_folder_ids is not None:
                if not request.collection_ids:
                    # No specific folders requested - search all accessible folders
                    request.collection_ids = accessible_folder_ids
                    logger.debug(
                        "search_scope_set_to_accessible_folders",
                        user_id=user_id,
                        folder_count=len(accessible_folder_ids),
                    )
                else:
                    # Specific folders requested - filter to only accessible ones
                    original_count = len(request.collection_ids)
                    accessible_set = set(accessible_folder_ids)
                    request.collection_ids = [
                        fid for fid in request.collection_ids
                        if fid in accessible_set
                    ]
                    filtered_count = len(request.collection_ids)
                    if filtered_count < original_count:
                        logger.warning(
                            "search_scope_filtered_inaccessible_folders",
                            user_id=user_id,
                            original_count=original_count,
                            filtered_count=filtered_count,
                        )

        # Check cache
        cache_key = self._make_cache_key(request, org_id)
        cached_results = None

        if self._cache_enabled:
            cached_results = await self._get_cached_results(cache_key)
            if cached_results:
                publish_event(SearchCacheHit(
                    query_hash=cache_key,
                    cache_age_seconds=0,
                    cache_type="query",
                    org_id=org_id,
                    user_id=user_id,
                ))

        if cached_results is None:
            publish_event(SearchCacheMiss(
                query_hash=cache_key,
                cache_type="query",
                org_id=org_id,
                user_id=user_id,
            ))

            # Execute search
            cached_results = await self._execute_search(request, org_id, session=session)

            # Cache results
            if self._cache_enabled:
                await self._cache_results(cache_key, cached_results)

        # Unpack cached results
        engine_results, embedding_latency_ms, search_latency_ms = cached_results

        # Rerank if requested
        rerank_latency_ms = None
        reranker_type = None
        if request.rerank and engine_results:
            reranked, rerank_latency_ms, reranker_type = await self.rerank_results(
                query=request.query,
                results=engine_results,
                top_n=min(request.top_k, len(engine_results)),
            )
            engine_results = reranked

            # Two-pass retrieval (Qdrant v1.17): use reranker scores as
            # relevance feedback to find additional chunks the first
            # cosine-similarity pass missed. Feature-flagged off by default.
            # See _apply_relevance_feedback() for the full flow.
            engine_results = await self._apply_relevance_feedback(
                reranked_results=engine_results,
                query=request.query,
                original_filter=request.filters.to_vector_store_filter(org_id)
                    if request.filters else None,
            )

        # Apply minimum score filter
        filtered_results = [
            r for r in engine_results
            if r.score >= request.min_score
        ]

        # Limit to top_k
        final_results = filtered_results[:request.top_k]

        # Convert to response schema
        search_results = self._convert_to_search_results(
            final_results,
            include_content=request.include_content,
            include_highlights=request.include_highlights,
        )

        total_latency_ms = int((time.perf_counter() - start_time) * 1000)

        # Build debug info if requested
        debug_info = None
        if request.include_debug:
            debug_info = SearchDebugInfo(
                query_embedding_preview=[0.0] * 10,  # Placeholder
                semantic_results_count=len(engine_results) if request.search_type != SearchType.BM25 else 0,
                bm25_results_count=len(engine_results) if request.search_type != SearchType.SEMANTIC else 0,
                merged_results_count=len(filtered_results),
                reranked=request.rerank,
                filters_applied=request.filters.model_dump() if request.filters else {},
                cache_hit=cached_results is not None,
            )

        # Create response
        response = SearchResponse(
            search_id=search_id,
            query=request.query,
            search_type=request.search_type.value,
            results=search_results,
            total_results=len(filtered_results),
            latency_ms=total_latency_ms,
            embedding_latency_ms=embedding_latency_ms,
            search_latency_ms=search_latency_ms,
            rerank_latency_ms=rerank_latency_ms,
            debug=debug_info,
        )

        # Record in history (skip for RAG pipeline calls where user_id is None)
        if user_id:
            await self._record_history(
                search_id=search_id,
                request=request,
                results=final_results,
                latency_ms=total_latency_ms,
                embedding_latency_ms=embedding_latency_ms,
                search_latency_ms=search_latency_ms,
                rerank_latency_ms=rerank_latency_ms,
                reranker_type=reranker_type,
                user_id=user_id,
                org_id=org_id,
            )

        # Emit event
        publish_event(SearchExecuted(
            search_id=search_id,
            query=request.query,
            search_type=request.search_type.value,
            result_count=len(search_results),
            latency_ms=total_latency_ms,
            document_scope=request.document_ids,
            collection_scope=request.collection_ids,
            rerank_enabled=request.rerank,
            filters_applied=request.filters.model_dump() if request.filters else {},
            org_id=org_id,
            user_id=user_id,
        ))

        logger.info(
            "search_completed",
            search_id=search_id,
            result_count=len(search_results),
            latency_ms=total_latency_ms,
        )

        return response

    async def semantic_search(
        self,
        query: str,
        org_id: str,
        top_k: int = 10,
        document_ids: Optional[List[str]] = None,
        filters: Optional[SearchFilters] = None,
    ) -> List[SearchResult]:
        """Execute semantic search only."""
        request = SearchRequest(
            query=query,
            search_type=SearchType.SEMANTIC,
            top_k=top_k,
            document_ids=document_ids,
            filters=filters,
            rerank=False,
        )
        response = await self.search(request, user_id=None, org_id=org_id)
        return response.results

    async def bm25_search(
        self,
        query: str,
        org_id: str,
        top_k: int = 10,
        document_ids: Optional[List[str]] = None,
        filters: Optional[SearchFilters] = None,
    ) -> List[SearchResult]:
        """Execute BM25 keyword search only."""
        request = SearchRequest(
            query=query,
            search_type=SearchType.BM25,
            top_k=top_k,
            document_ids=document_ids,
            filters=filters,
            rerank=False,
        )
        response = await self.search(request, user_id=None, org_id=org_id)
        return response.results

    async def hybrid_search(
        self,
        query: str,
        org_id: str,
        top_k: int = 10,
        semantic_weight: float = 0.6,
        bm25_weight: float = 0.3,
        document_ids: Optional[List[str]] = None,
        filters: Optional[SearchFilters] = None,
    ) -> List[SearchResult]:
        """Execute hybrid search."""
        request = SearchRequest(
            query=query,
            search_type=SearchType.HYBRID,
            top_k=top_k,
            semantic_weight=semantic_weight,
            bm25_weight=bm25_weight,
            document_ids=document_ids,
            filters=filters,
            rerank=True,
        )
        response = await self.search(request, user_id=None, org_id=org_id)
        return response.results

    async def find_similar_chunks(
        self,
        request: SimilarChunksRequest,
        org_id: str,
    ) -> List[SearchResult]:
        """Find chunks similar to a given chunk."""
        start_time = time.perf_counter()

        logger.info(
            "find_similar_started",
            chunk_id=request.chunk_id,
            top_k=request.top_k,
            org_id=org_id,
        )

        # Use semantic engine for similarity
        engine = self._engine_factory.get_semantic_engine()
        results, metrics = await engine.get_similar(
            chunk_id=request.chunk_id,
            org_id=org_id,
            top_k=request.top_k,
            exclude_same_document=request.exclude_same_document,
            min_score=request.min_score,
        )

        search_results = self._convert_to_search_results(results)

        latency_ms = int((time.perf_counter() - start_time) * 1000)

        publish_event(SimilarChunksFound(
            source_chunk_id=request.chunk_id,
            result_count=len(search_results),
            latency_ms=latency_ms,
            excluded_same_document=request.exclude_same_document,
            org_id=org_id,
        ))

        logger.info(
            "find_similar_completed",
            result_count=len(search_results),
            latency_ms=latency_ms,
        )

        return search_results

    async def submit_feedback(
        self,
        request: SearchFeedbackRequest,
        user_id: str,
        org_id: str,
    ) -> None:
        """Submit feedback on search results."""
        logger.info(
            "feedback_submitted",
            search_id=request.search_id,
            clicked_index=request.clicked_result_index,
            helpful=request.result_helpful,
            user_id=user_id,
            org_id=org_id,
        )

        await self._history_repo.update_feedback(
            history_id=request.search_id,
            org_id=org_id,
            clicked_result_index=request.clicked_result_index,
            result_helpful=request.result_helpful,
        )

        publish_event(SearchFeedbackReceived(
            search_id=request.search_id,
            clicked_result_index=request.clicked_result_index,
            result_helpful=request.result_helpful,
            feedback_type="explicit",
            org_id=org_id,
            user_id=user_id,
        ))

    async def get_history(
        self,
        user_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
        search_type: Optional[str] = None,
    ) -> SearchHistoryResponse:
        """Get search history for a user."""
        items, total = await self._history_repo.get_user_history(
            user_id=user_id,
            org_id=org_id,
            page=page,
            page_size=page_size,
            search_type=search_type,
        )

        history_items = [
            SearchHistoryItem(
                id=item.id,
                query=item.query,
                search_type=item.search_type,
                result_count=item.result_count,
                latency_ms=item.latency_ms,
                created_at=item.created_at,
                clicked_result_index=item.clicked_result_index,
                result_helpful=item.result_helpful,
            )
            for item in items
        ]

        return SearchHistoryResponse(
            items=history_items,
            total=total,
            page=page,
            page_size=page_size,
        )

    async def clear_history(
        self,
        user_id: str,
        org_id: str,
    ) -> int:
        """Clear search history for a user."""
        count = await self._history_repo.delete_user_history(
            user_id=user_id,
            org_id=org_id,
        )

        logger.info(
            "history_cleared",
            user_id=user_id,
            org_id=org_id,
            count=count,
        )

        return count

    async def get_stats(
        self,
        org_id: str,
        days: int = 30,
    ) -> SearchStatsResponse:
        """Get search statistics for an organization."""
        stats = await self._history_repo.get_stats(org_id=org_id, days=days)

        return SearchStatsResponse(
            total_searches=stats["total_searches"],
            searches_today=stats["searches_today"],
            avg_latency_ms=stats["avg_latency_ms"],
            avg_results_per_search=stats["avg_results_per_search"],
            popular_queries=[
                PopularQueryItem(**q) for q in stats["popular_queries"]
            ],
            search_type_distribution=[
                SearchTypeStats(**t) for t in stats["search_type_distribution"]
            ],
            helpful_rate=stats["helpful_rate"],
            click_through_rate=stats["click_through_rate"],
        )

    async def get_suggestions(
        self,
        query_prefix: str,
        user_id: str,
        org_id: str,
        limit: int = 5,
    ) -> SearchSuggestionsResponse:
        """Get search suggestions based on prefix."""
        # Get from history
        history_suggestions = await self._history_repo.get_suggestions_from_history(
            user_id=user_id,
            org_id=org_id,
            query_prefix=query_prefix,
            limit=limit,
        )

        suggestions = [
            SearchSuggestion(
                text=text,
                source="history",
                score=1.0 - (i * 0.1),  # Decrease score by position
            )
            for i, text in enumerate(history_suggestions)
        ]

        return SearchSuggestionsResponse(
            suggestions=suggestions[:limit],
            query_prefix=query_prefix,
        )

    # Saved search methods

    async def create_saved_search(
        self,
        data: SavedSearchCreate,
        user_id: str,
        org_id: str,
    ) -> SavedSearchResponse:
        """Create a saved search."""
        saved_search = await self._saved_search_repo.create(
            org_id=org_id,
            user_id=user_id,
            data=data,
        )

        publish_event(SavedSearchCreated(
            saved_search_id=saved_search.id,
            name=saved_search.name,
            search_type=saved_search.search_type,
            is_shared=saved_search.is_shared,
            org_id=org_id,
            user_id=user_id,
        ))

        logger.info(
            "saved_search_created",
            saved_search_id=saved_search.id,
            name=saved_search.name,
            user_id=user_id,
            org_id=org_id,
        )

        return SavedSearchResponse.model_validate(saved_search)

    async def run_saved_search(
        self,
        saved_search_id: str,
        request: RunSavedSearchRequest,
        user_id: str,
        org_id: str,
    ) -> SearchResponse:
        """Execute a saved search."""
        # Get saved search
        saved_search = await self._saved_search_repo.get_by_id(
            saved_search_id=saved_search_id,
            org_id=org_id,
        )

        if not saved_search:
            raise SavedSearchNotFoundError(saved_search_id)

        # Render query template
        try:
            query = saved_search.render_query(request.variables)
        except ValueError as e:
            raise InvalidSearchQueryError(
                message=str(e),
                query=saved_search.query_template,
                reason="missing_variable",
            )

        # Build search request
        search_request = SearchRequest(
            query=query,
            search_type=SearchType(saved_search.search_type),
            top_k=request.override_top_k or saved_search.top_k,
            document_ids=saved_search.document_ids,
            collection_ids=saved_search.collection_ids,
            rerank=saved_search.rerank_enabled,
            semantic_weight=saved_search.semantic_weight,
            bm25_weight=saved_search.bm25_weight,
            min_score=saved_search.min_score,
        )

        if saved_search.filters_json:
            search_request.filters = SearchFilters(**saved_search.filters_json)

        # Execute search
        response = await self.search(search_request, user_id=user_id, org_id=org_id)

        # Update usage
        await self._saved_search_repo.increment_usage(saved_search_id, org_id)

        publish_event(SavedSearchExecuted(
            saved_search_id=saved_search_id,
            search_id=response.search_id,
            variables_used=request.variables,
            org_id=org_id,
            user_id=user_id,
        ))

        return response

    async def list_saved_searches(
        self,
        user_id: str,
        org_id: str,
    ) -> List[SavedSearchResponse]:
        """List saved searches for a user."""
        saved_searches = await self._saved_search_repo.list_for_user(
            user_id=user_id,
            org_id=org_id,
        )

        return [
            SavedSearchResponse.model_validate(ss)
            for ss in saved_searches
        ]

    async def get_saved_search(
        self,
        saved_search_id: str,
        org_id: str,
    ) -> SavedSearchResponse:
        """Get a saved search by ID."""
        saved_search = await self._saved_search_repo.get_by_id(
            saved_search_id=saved_search_id,
            org_id=org_id,
        )

        if not saved_search:
            raise SavedSearchNotFoundError(saved_search_id)

        return SavedSearchResponse.model_validate(saved_search)

    async def update_saved_search(
        self,
        saved_search_id: str,
        data: SavedSearchUpdate,
        user_id: str,
        org_id: str,
    ) -> SavedSearchResponse:
        """Update a saved search."""
        saved_search = await self._saved_search_repo.update(
            saved_search_id=saved_search_id,
            org_id=org_id,
            data=data,
        )

        if not saved_search:
            raise SavedSearchNotFoundError(saved_search_id)

        logger.info(
            "saved_search_updated",
            saved_search_id=saved_search_id,
            user_id=user_id,
            org_id=org_id,
        )

        return SavedSearchResponse.model_validate(saved_search)

    async def delete_saved_search(
        self,
        saved_search_id: str,
        user_id: str,
        org_id: str,
    ) -> None:
        """Delete a saved search."""
        # Get name before deletion for event
        saved_search = await self._saved_search_repo.get_by_id(saved_search_id, org_id)
        if not saved_search:
            raise SavedSearchNotFoundError(saved_search_id)

        name = saved_search.name

        success = await self._saved_search_repo.delete(
            saved_search_id=saved_search_id,
            user_id=user_id,
            org_id=org_id,
        )

        if not success:
            raise SavedSearchNotFoundError(saved_search_id)

        publish_event(SavedSearchDeleted(
            saved_search_id=saved_search_id,
            name=name,
            org_id=org_id,
            user_id=user_id,
        ))

        logger.info(
            "saved_search_deleted",
            saved_search_id=saved_search_id,
            user_id=user_id,
            org_id=org_id,
        )

    # Private helper methods

    async def _get_accessible_folder_ids(
        self,
        user_id: str,
        org_id: str,
    ) -> Optional[List[str]]:
        """
        Get all folder IDs the user can access (owned + shared).

        Returns None if repositories are not configured (backward compatibility).
        Used for filtering search results to only accessible folders.

        Args:
            user_id: ID of the user
            org_id: Organization ID

        Returns:
            List of accessible folder IDs, or None if access control is disabled
        """
        if not self._collection_repo or not self._share_repo:
            # Repositories not configured - skip access control
            return None

        # Get folders owned by user
        owned_folders = await self._collection_repo.get_folders_by_owner(user_id, org_id)
        owned_ids = [str(f.id) for f in owned_folders]

        # Get folders shared with user
        shares = await self._share_repo.get_active_shares_for_user(user_id, org_id)
        shared_ids = [str(s.folder_id) for s in shares]

        logger.debug(
            "accessible_folders_retrieved",
            user_id=user_id,
            org_id=org_id,
            owned_count=len(owned_ids),
            shared_count=len(shared_ids),
        )

        return owned_ids + shared_ids

    async def _execute_search(
        self,
        request: SearchRequest,
        org_id: str,
        session=None,
    ) -> tuple:
        """Execute the search using appropriate engine."""
        # Build filter
        search_filter = None
        if request.filters:
            search_filter = FilterBuilder.from_search_filters(request.filters)

        # Get engine
        engine_type = SearchEngineType(request.search_type.value)

        if engine_type == SearchEngineType.HYBRID:
            engine = self._engine_factory.get_hybrid_engine(
                semantic_weight=request.semantic_weight,
                bm25_weight=request.bm25_weight,
            )
        else:
            engine = self._engine_factory.get_engine(engine_type)

        # Execute search
        filters_dict = search_filter.to_vector_store_filter(org_id) if search_filter else None

        results, metrics = await engine.search(
            query=request.query,
            org_id=org_id,
            top_k=request.rerank_top_n if request.rerank else request.top_k,
            document_ids=request.document_ids,
            collection_ids=request.collection_ids,
            filters=filters_dict,
            min_score=0.0,  # Apply min_score after reranking
            session=session,
        )

        return results, metrics.embedding_latency_ms, metrics.latency_ms

    async def rerank_results(
        self,
        query: str,
        results: List[SearchEngineResult],
        top_n: int,
    ) -> tuple:
        """Rerank search results."""
        start_time = time.perf_counter()

        # Get reranker type from settings
        from app.platform.config import get_settings
        settings = get_settings()
        reranker_type_str = settings.reranker_type.lower()
        if reranker_type_str == "remote":
            reranker_type = RerankerType.REMOTE
        elif reranker_type_str == "cohere":
            reranker_type = RerankerType.COHERE
        elif reranker_type_str == "none":
            return results, None, None
        else:
            reranker_type = RerankerType.REMOTE
        
        reranker = self._reranker_factory.get_reranker(reranker_type)

        if not reranker:
            return results, None, None

        # Prepare results for reranker
        results_dicts = [
            {
                "chunk_id": r.chunk_id,
                "document_id": r.document_id,
                "content": r.content,
                "score": r.score,
                "metadata": r.metadata,
            }
            for r in results
        ]

        # Rerank with graceful fallback to original scores on failure
        try:
            reranked = await reranker.rerank(
                query=query,
                results=results_dicts,
                top_n=top_n,
            )
        except Exception as e:
            logger.warning(
                "reranker_failed_using_original_scores",
                error=str(e),
                error_type=type(e).__name__,
                results_count=len(results),
            )
            sorted_results = sorted(results, key=lambda r: r.score, reverse=True)[:top_n]
            return sorted_results, None, None

        latency_ms = int((time.perf_counter() - start_time) * 1000)

        # Apply Smart K adaptive cutoff if enabled
        smart_k_value = None
        if settings.rag_smart_k_enabled and reranked:
            from app.business.search.reranking.smart_k import compute_smart_k
            all_scores = [r.rerank_score for r in reranked]
            smart_k_value = compute_smart_k(
                scores=all_scores,
                min_k=settings.rag_smart_k_min,
                max_k=settings.rag_smart_k_max,
                z_threshold=settings.rag_smart_k_z_threshold,
                score_floor=settings.rag_smart_k_score_floor,
            )
            logger.info(
                "smart_k_computed",
                smart_k=smart_k_value,
                total_scored=len(all_scores),
                top_score=all_scores[0] if all_scores else 0,
                cutoff_score=all_scores[smart_k_value - 1] if smart_k_value > 0 and smart_k_value <= len(all_scores) else 0,
            )
            reranked = reranked[:smart_k_value]

        # Convert back to SearchEngineResult
        reranked_results = []
        for r in reranked:
            # Find original result to preserve full metadata
            original = next((o for o in results if o.chunk_id == r.chunk_id), None)
            if original:
                reranked_results.append(SearchEngineResult(
                    chunk_id=r.chunk_id,
                    document_id=r.document_id,
                    document_title=original.document_title,
                    document_type=original.document_type,
                    content=r.content,
                    page_number=original.page_number,
                    chunk_index=original.chunk_index,
                    score=r.rerank_score,
                    metadata={
                        **original.metadata,
                        "original_score": r.original_score,
                        "rerank_score": r.rerank_score,
                    },
                    highlights=original.highlights,
                ))

        publish_event(SearchReranked(
            search_id="",  # Will be set by caller
            reranker_type=reranker.reranker_type,
            input_count=len(results),
            output_count=len(reranked_results),
            latency_ms=latency_ms,
        ))

        return reranked_results, latency_ms, reranker.reranker_type

    async def _apply_relevance_feedback(
        self,
        reranked_results: List[SearchEngineResult],
        query: str,
        original_filter: Optional[Dict[str, Any]],
        settings=None,
    ) -> List[SearchEngineResult]:
        """Run Qdrant v1.17 Relevance Feedback as a second retrieval pass.

        Uses reranker scores from the first pass as positive/negative signals
        to find additional relevant chunks that cosine similarity missed.

        Feature-flagged via rag_relevance_feedback_enabled (default False).
        Graceful fallback: returns original results on any error.
        """
        if settings is None:
            from app.platform.config import get_settings
            settings = get_settings()

        # Feature flag check — when disabled (default), skip entirely
        # and return the reranked results unchanged
        if not settings.rag_relevance_feedback_enabled or not reranked_results:
            return reranked_results

        try:
            # Get the vector store (Qdrant) and embedding service (OpenAI)
            # from the engine factory. These are shared singletons configured
            # at startup in rag/dependencies.py.
            # We check both self._vector_store (test injection) and the factory.
            vector_store = getattr(self, '_vector_store', None)
            if vector_store is None:
                vector_store = getattr(self._engine_factory, '_vector_store', None)
            embedding_service = getattr(self, '_embedding_service', None)
            if embedding_service is None:
                embedding_service = getattr(self._engine_factory, '_embedding_service', None)

            # If either dependency is missing, skip feedback gracefully.
            # This can happen in test environments or during startup.
            if vector_store is None or embedding_service is None:
                return reranked_results

            # Re-embed the query to get the target vector for feedback.
            # This is a second embedding call (~20ms, <$0.001) because
            # the first embedding was generated inside SemanticSearchEngine
            # and isn't exposed to SearchService.
            query_embedding = await embedding_service.embed(query)

            pos_n = settings.rag_relevance_feedback_positive_n
            neg_n = settings.rag_relevance_feedback_negative_n

            # Split reranked results into positive and negative examples.
            # Top-N (highest rerank scores) = positive — "find more like these"
            # Bottom-N (lowest rerank scores) = negative — "avoid these"
            # The reranker has already scored these, so we trust its judgment.
            positive = reranked_results[:pos_n]
            negative = reranked_results[-neg_n:] if len(reranked_results) > pos_n else []

            # Build feedback items with chunk IDs (= Qdrant point IDs) and
            # their reranker scores. These flow into Qdrant's
            # RelevanceFeedbackQuery as FeedbackItem objects.
            feedback_items = [
                {"point_id": r.chunk_id, "score": r.score}
                for r in positive + negative
            ]

            # Collect all chunk IDs from pass 1 so we can exclude them
            # from pass 2 — we don't want duplicates
            already_retrieved = {r.chunk_id for r in reranked_results}

            # Execute the second Qdrant pass using Relevance Feedback.
            # This tells Qdrant: "given the query vector and these scored
            # examples, find additional chunks that are similar to the
            # high-scored ones and dissimilar to the low-scored ones."
            # Adds ~20-50ms latency for the extra Qdrant network call.
            feedback_results = await vector_store.search_with_relevance_feedback(
                query_embedding=query_embedding,
                feedback_items=feedback_items,
                top_k=settings.rag_relevance_feedback_limit,
                filter=original_filter,
                exclude_ids=list(already_retrieved),
            )

            # If the feedback pass found nothing new, return pass 1 as-is
            if not feedback_results:
                return reranked_results

            # Merge pass 1 (reranked) + pass 2 (feedback) results.
            # Pass 1 results keep their positions. Pass 2 results are
            # appended at the end. Dedup by chunk_id — if feedback
            # returns something already in pass 1, we skip it
            # (pass 1 result already has the reranker score).
            merged = list(reranked_results)
            existing_ids = already_retrieved.copy()

            for fr in feedback_results:
                if fr.id not in existing_ids:
                    # Convert SearchResult (from Qdrant) → SearchEngineResult
                    # (used by the rest of the pipeline). Tag with
                    # source=relevance_feedback for observability.
                    merged.append(SearchEngineResult(
                        chunk_id=fr.id,
                        document_id=fr.metadata.get("document_id", ""),
                        document_title=fr.metadata.get("document_title", ""),
                        document_type=fr.metadata.get("document_type", ""),
                        content=fr.content,
                        page_number=fr.metadata.get("page_number", 0),
                        chunk_index=fr.metadata.get("chunk_index", 0),
                        score=fr.score,
                        metadata={**fr.metadata, "source": "relevance_feedback"},
                    ))
                    existing_ids.add(fr.id)

            logger.info(
                f"relevance_feedback_merged "
                f"first_pass={len(reranked_results)} "
                f"feedback_new={len(merged) - len(reranked_results)} "
                f"total={len(merged)}"
            )
            return merged

        except Exception as e:
            # Graceful fallback: if anything goes wrong (Qdrant timeout,
            # embedding failure, etc.), return the first-pass results
            # unchanged. The feedback pass is an optimization, not
            # a requirement — the pipeline must never break because of it.
            logger.warning(f"relevance_feedback_failed error={e}")
            return reranked_results

    def _convert_to_search_results(
        self,
        engine_results: List[SearchEngineResult],
        include_content: bool = True,
        include_highlights: bool = True,
    ) -> List[SearchResult]:
        """Convert engine results to response schema."""
        return [
            SearchResult(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                document_title=r.document_title,
                document_type=r.document_type,
                content=r.content if include_content else None,
                highlights=r.highlights if include_highlights else None,
                page_number=r.page_number,
                chunk_index=r.chunk_index,
                score=r.score,
                semantic_score=r.metadata.get("semantic_score"),
                bm25_score=r.metadata.get("bm25_score"),
                rerank_score=r.metadata.get("rerank_score"),
                metadata=r.metadata,
            )
            for r in engine_results
        ]

    async def _record_history(
        self,
        search_id: str,
        request: SearchRequest,
        results: List[SearchEngineResult],
        latency_ms: int,
        embedding_latency_ms: Optional[int],
        search_latency_ms: int,
        rerank_latency_ms: Optional[int],
        reranker_type: Optional[str],
        user_id: str,
        org_id: str,
    ) -> None:
        """Record search in history."""
        scores = [r.score for r in results] if results else []

        await self._history_repo.create(
            org_id=org_id,
            user_id=user_id,
            query=request.query,
            search_type=request.search_type.value,
            result_count=len(results),
            top_document_ids=[r.document_id for r in results[:10]],
            latency_ms=latency_ms,
            embedding_latency_ms=embedding_latency_ms,
            search_latency_ms=search_latency_ms,
            rerank_latency_ms=rerank_latency_ms,
            filters_json=request.filters.model_dump() if request.filters else {},
            document_ids=request.document_ids,
            collection_ids=request.collection_ids,
            rerank_enabled=request.rerank,
            reranker_type=reranker_type,
            min_score=min(scores) if scores else None,
            max_score=max(scores) if scores else None,
            avg_score=sum(scores) / len(scores) if scores else None,
        )

    def _make_cache_key(self, request: SearchRequest, org_id: str) -> str:
        """Create cache key for search request."""
        key_parts = [
            org_id,
            request.query,
            request.search_type.value,
            str(request.top_k),
            str(request.semantic_weight),
            str(request.bm25_weight),
        ]

        if request.document_ids:
            key_parts.append(":".join(sorted(request.document_ids)))
        if request.filters:
            key_parts.append(str(request.filters.model_dump()))

        key_string = "|".join(key_parts)
        return hashlib.sha256(key_string.encode()).hexdigest()[:32]

    async def _get_cached_results(self, cache_key: str) -> Optional[tuple]:
        """Get cached search results."""
        try:
            cache = get_cache()
            full_key = f"search:{cache_key}"
            return await cache.get(full_key)
        except Exception:
            return None

    async def _cache_results(self, cache_key: str, results: tuple) -> None:
        """Cache search results."""
        try:
            cache = get_cache()
            full_key = f"search:{cache_key}"
            await cache.set(full_key, results, ttl=self._cache_ttl)
        except Exception:
            pass  # Caching is optional
