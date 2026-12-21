"""
Domain events for the Search module.

Events are emitted during search operations for:
- Cross-module communication
- Analytics tracking
- Audit logging
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

from app.platform.events import DomainEvent


@dataclass
class SearchExecuted(DomainEvent):
    """
    Emitted when a search operation is executed.

    Used for analytics, monitoring, and audit logging.
    """

    search_id: str = ""
    query: str = ""
    search_type: str = ""  # semantic, bm25, hybrid
    result_count: int = 0
    latency_ms: int = 0
    document_scope: Optional[List[str]] = None
    collection_scope: Optional[List[str]] = None
    rerank_enabled: bool = False
    filters_applied: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchFeedbackReceived(DomainEvent):
    """
    Emitted when user provides feedback on search results.

    Used for search quality improvement and analytics.
    """

    search_id: str = ""
    clicked_result_index: Optional[int] = None
    result_helpful: Optional[bool] = None
    feedback_type: str = ""  # click, thumbs, explicit


@dataclass
class SavedSearchCreated(DomainEvent):
    """Emitted when a saved search is created."""

    saved_search_id: str = ""
    name: str = ""
    search_type: str = ""
    is_shared: bool = False


@dataclass
class SavedSearchUpdated(DomainEvent):
    """Emitted when a saved search is updated."""

    saved_search_id: str = ""
    name: str = ""
    changes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SavedSearchDeleted(DomainEvent):
    """Emitted when a saved search is deleted."""

    saved_search_id: str = ""
    name: str = ""


@dataclass
class SavedSearchExecuted(DomainEvent):
    """Emitted when a saved search is executed."""

    saved_search_id: str = ""
    search_id: str = ""
    variables_used: Dict[str, str] = field(default_factory=dict)


@dataclass
class SearchCacheHit(DomainEvent):
    """Emitted when search results are served from cache."""

    query_hash: str = ""
    cache_age_seconds: int = 0
    cache_type: str = ""  # query, embedding


@dataclass
class SearchCacheMiss(DomainEvent):
    """Emitted when search cache misses."""

    query_hash: str = ""
    cache_type: str = ""  # query, embedding


@dataclass
class SearchReranked(DomainEvent):
    """Emitted when search results are reranked."""

    search_id: str = ""
    reranker_type: str = ""
    input_count: int = 0
    output_count: int = 0
    latency_ms: int = 0


@dataclass
class SearchIndexUpdated(DomainEvent):
    """Emitted when the search index is updated."""

    index_type: str = ""  # bm25, vector
    document_count: int = 0
    operation: str = ""  # add, update, delete
    latency_ms: int = 0


@dataclass
class SearchSuggestionsGenerated(DomainEvent):
    """Emitted when search suggestions are generated."""

    query_prefix: str = ""
    suggestion_count: int = 0
    source: str = ""  # history, popular, semantic


@dataclass
class SimilarChunksFound(DomainEvent):
    """Emitted when similar chunks are found."""

    source_chunk_id: str = ""
    result_count: int = 0
    latency_ms: int = 0
    excluded_same_document: bool = False
