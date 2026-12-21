"""
Search module for Leepi.ai.

Provides semantic, BM25, and hybrid search capabilities with reranking support.
"""

from app.business.search.models import SavedSearch, SearchHistory
from app.business.search.schemas import (
    SavedSearchCreate,
    SavedSearchResponse,
    SavedSearchUpdate,
    SearchDebugInfo,
    SearchFeedbackRequest,
    SearchFilters,
    SearchHistoryItem,
    SearchHistoryResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
    SearchStatsResponse,
    SimilarChunksRequest,
)
from app.business.search.service import ISearchService, SearchService
from app.business.search.events import (
    SavedSearchCreated,
    SavedSearchDeleted,
    SavedSearchExecuted,
    SearchCacheHit,
    SearchCacheMiss,
    SearchExecuted,
    SearchFeedbackReceived,
)
from app.business.search.exceptions import (
    EmbeddingError,
    InvalidSearchQueryError,
    RerankerError,
    SavedSearchNotFoundError,
    SearchError,
    SearchTimeoutError,
    VectorStoreError,
)

__all__ = [
    # Models
    "SearchHistory",
    "SavedSearch",
    # Schemas
    "SearchRequest",
    "SearchResponse",
    "SearchResult",
    "SearchFilters",
    "SearchDebugInfo",
    "SearchHistoryItem",
    "SearchHistoryResponse",
    "SearchStatsResponse",
    "SearchFeedbackRequest",
    "SimilarChunksRequest",
    "SavedSearchCreate",
    "SavedSearchUpdate",
    "SavedSearchResponse",
    # Service
    "ISearchService",
    "SearchService",
    # Events
    "SearchExecuted",
    "SearchFeedbackReceived",
    "SavedSearchCreated",
    "SavedSearchDeleted",
    "SavedSearchExecuted",
    "SearchCacheHit",
    "SearchCacheMiss",
    # Exceptions
    "SearchError",
    "SearchTimeoutError",
    "EmbeddingError",
    "VectorStoreError",
    "RerankerError",
    "InvalidSearchQueryError",
    "SavedSearchNotFoundError",
]
