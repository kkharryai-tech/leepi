"""
Pydantic schemas for the Search module.

Provides request/response validation and serialization for:
- Search operations (semantic, BM25, hybrid)
- Search history and saved searches
- Search filters and configuration
"""

from datetime import datetime
from typing import Optional, List, Dict, Any
from enum import Enum

from pydantic import BaseModel, Field, field_validator, model_validator


class SearchType(str, Enum):
    """Types of search operations supported."""

    SEMANTIC = "semantic"
    BM25 = "bm25"
    HYBRID = "hybrid"


class SortOrder(str, Enum):
    """Sort order for results."""

    ASC = "asc"
    DESC = "desc"


# ============================================================================
# Filter Schemas
# ============================================================================


class SearchFilters(BaseModel):
    """
    Filters to apply to search results.

    Supports filtering by file type, date range, tags, and custom metadata.
    """

    file_types: Optional[List[str]] = Field(
        default=None,
        description="Filter by file types (e.g., ['pdf', 'docx'])",
        examples=[["pdf", "docx", "txt"]],
    )
    date_from: Optional[datetime] = Field(
        default=None,
        description="Filter documents created after this date",
    )
    date_to: Optional[datetime] = Field(
        default=None,
        description="Filter documents created before this date",
    )
    tags: Optional[List[str]] = Field(
        default=None,
        description="Filter by document tags",
        examples=[["important", "reviewed"]],
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Custom metadata filters as key-value pairs",
        examples=[{"department": "engineering", "year": 2024}],
    )
    collections: Optional[List[str]] = Field(
        default=None,
        description="Filter by collection IDs",
    )
    has_people: Optional[bool] = Field(
        default=None,
        description="Filter chunks mentioning people",
    )
    has_organizations: Optional[bool] = Field(
        default=None,
        description="Filter chunks mentioning organizations",
    )
    has_dates: Optional[bool] = Field(
        default=None,
        description="Filter chunks mentioning dates",
    )
    has_money: Optional[bool] = Field(
        default=None,
        description="Filter chunks mentioning money",
    )
    has_locations: Optional[bool] = Field(
        default=None,
        description="Filter chunks mentioning locations",
    )
    required_keywords: Optional[List[str]] = Field(
        default=None,
        description="Filter chunks containing these keywords",
    )

    @model_validator(mode="after")
    def validate_date_range(self):
        """Ensure date_from is before date_to."""
        if self.date_from and self.date_to:
            if self.date_from > self.date_to:
                raise ValueError("date_from must be before date_to")
        return self


# ============================================================================
# Search Request Schemas
# ============================================================================


class SearchRequest(BaseModel):
    """
    Main search request schema.

    Supports semantic, BM25, and hybrid search with configurable weights,
    filtering, reranking, and pagination.
    """

    query: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Search query text",
        examples=["How do I configure authentication?"],
    )
    search_type: SearchType = Field(
        default=SearchType.HYBRID,
        description="Type of search to perform",
    )

    # Scope
    document_ids: Optional[List[str]] = Field(
        default=None,
        description="Limit search to specific document IDs",
        max_length=100,
    )
    collection_ids: Optional[List[str]] = Field(
        default=None,
        description="Limit search to specific collection IDs",
        max_length=50,
    )

    # Pagination
    top_k: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Number of results to return",
    )
    offset: int = Field(
        default=0,
        ge=0,
        description="Offset for pagination",
    )

    # Reranking
    rerank: bool = Field(
        default=True,
        description="Whether to rerank results",
    )
    rerank_top_n: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Number of results to consider for reranking",
    )

    # Hybrid search weights
    semantic_weight: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="Weight for semantic search in hybrid mode",
    )
    bm25_weight: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description="Weight for BM25 search in hybrid mode",
    )

    # Filters
    filters: Optional[SearchFilters] = Field(
        default=None,
        description="Filters to apply to search results",
    )

    # Options
    include_content: bool = Field(
        default=True,
        description="Include chunk content in results",
    )
    include_highlights: bool = Field(
        default=True,
        description="Include matched text highlights",
    )
    min_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum score threshold for results",
    )
    include_debug: bool = Field(
        default=False,
        description="Include debug information in response",
    )

    @model_validator(mode="after")
    def validate_weights(self):
        """Validate that weights sum to approximately 1.0."""
        if self.search_type == SearchType.HYBRID:
            total = self.semantic_weight + self.bm25_weight
            if not (0.99 <= total <= 1.01):
                raise ValueError(
                    f"Semantic weight ({self.semantic_weight}) and BM25 weight "
                    f"({self.bm25_weight}) must sum to 1.0"
                )
        return self


class SimilarChunksRequest(BaseModel):
    """Request to find similar chunks to a given chunk."""

    chunk_id: str = Field(
        ...,
        description="ID of the source chunk",
    )
    top_k: int = Field(
        10,
        ge=1,
        le=50,
        description="Number of similar chunks to return",
    )
    exclude_same_document: bool = Field(
        True,
        description="Exclude chunks from the same document",
    )
    min_score: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score",
    )


class SearchFeedbackRequest(BaseModel):
    """Request to submit feedback on search results."""

    search_id: str = Field(
        ...,
        description="ID of the search to provide feedback for",
    )
    clicked_result_index: Optional[int] = Field(
        None,
        ge=0,
        description="Index of the result that was clicked",
    )
    result_helpful: Optional[bool] = Field(
        None,
        description="Whether the search results were helpful",
    )

    @model_validator(mode="after")
    def validate_feedback_provided(self):
        """Ensure at least one feedback field is provided."""
        if self.clicked_result_index is None and self.result_helpful is None:
            raise ValueError(
                "At least one of clicked_result_index or result_helpful must be provided"
            )
        return self


# ============================================================================
# Search Response Schemas
# ============================================================================


class SearchResult(BaseModel):
    """Single search result item."""

    chunk_id: str = Field(..., description="ID of the matched chunk")
    document_id: str = Field(..., description="ID of the parent document")
    document_title: str = Field(..., description="Title of the document")
    document_type: str = Field(..., description="Type/format of the document")

    content: Optional[str] = Field(
        None,
        description="Content of the matched chunk",
    )
    highlights: Optional[List[str]] = Field(
        None,
        description="Matched text snippets with highlighting",
    )

    # Positioning
    page_number: Optional[int] = Field(
        None,
        description="Page number in the document",
    )
    chunk_index: int = Field(
        ...,
        description="Index of the chunk within the document",
    )

    # Scores
    score: float = Field(
        ...,
        description="Final combined relevance score",
    )
    semantic_score: Optional[float] = Field(
        None,
        description="Semantic similarity score",
    )
    bm25_score: Optional[float] = Field(
        None,
        description="BM25 keyword match score",
    )
    rerank_score: Optional[float] = Field(
        None,
        description="Score after reranking",
    )

    # Metadata
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional chunk metadata",
    )

    model_config = {"from_attributes": True}


class SearchDebugInfo(BaseModel):
    """Debug information for search operations."""

    query_embedding_preview: List[float] = Field(
        ...,
        description="First 10 dimensions of query embedding",
    )
    semantic_results_count: int = Field(
        ...,
        description="Number of results from semantic search",
    )
    bm25_results_count: int = Field(
        ...,
        description="Number of results from BM25 search",
    )
    merged_results_count: int = Field(
        ...,
        description="Number of results after merging",
    )
    reranked: bool = Field(
        ...,
        description="Whether results were reranked",
    )
    filters_applied: Dict[str, Any] = Field(
        ...,
        description="Filters that were applied",
    )
    cache_hit: bool = Field(
        False,
        description="Whether results were served from cache",
    )


class SearchResponse(BaseModel):
    """Complete search response."""

    search_id: str = Field(
        ...,
        description="Unique ID for this search (for feedback tracking)",
    )
    query: str = Field(
        ...,
        description="The search query that was executed",
    )
    search_type: str = Field(
        ...,
        description="Type of search that was performed",
    )

    results: List[SearchResult] = Field(
        ...,
        description="Search results",
    )
    total_results: int = Field(
        ...,
        description="Total number of results found",
    )

    # Performance metrics
    latency_ms: int = Field(
        ...,
        description="Total search latency in milliseconds",
    )
    embedding_latency_ms: Optional[int] = Field(
        None,
        description="Time to generate query embedding",
    )
    search_latency_ms: int = Field(
        ...,
        description="Time spent searching",
    )
    rerank_latency_ms: Optional[int] = Field(
        None,
        description="Time spent reranking",
    )

    # Debug info (optional)
    debug: Optional[SearchDebugInfo] = Field(
        None,
        description="Debug information (if requested)",
    )

    model_config = {"from_attributes": True}


# ============================================================================
# Search History Schemas
# ============================================================================


class SearchHistoryItem(BaseModel):
    """Single search history item."""

    id: str = Field(..., description="Search history ID")
    query: str = Field(..., description="Search query")
    search_type: str = Field(..., description="Type of search")
    result_count: int = Field(..., description="Number of results")
    latency_ms: int = Field(..., description="Search latency")
    created_at: datetime = Field(..., description="When the search was performed")
    clicked_result_index: Optional[int] = Field(
        None,
        description="Index of clicked result",
    )
    result_helpful: Optional[bool] = Field(
        None,
        description="Whether results were helpful",
    )

    model_config = {"from_attributes": True}


class SearchHistoryResponse(BaseModel):
    """Paginated search history response."""

    items: List[SearchHistoryItem] = Field(..., description="History items")
    total: int = Field(..., description="Total number of items")
    page: int = Field(..., description="Current page number")
    page_size: int = Field(..., description="Items per page")


class ClearHistoryRequest(BaseModel):
    """Request to clear search history."""

    before_date: Optional[datetime] = Field(
        None,
        description="Clear history before this date",
    )
    search_type: Optional[SearchType] = Field(
        None,
        description="Clear only history of this search type",
    )


# ============================================================================
# Saved Search Schemas
# ============================================================================


class SavedSearchCreate(BaseModel):
    """Request to create a saved search."""

    name: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="Name of the saved search",
    )
    description: Optional[str] = Field(
        default=None,
        max_length=1000,
        description="Description of the saved search",
    )
    query_template: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Query template (can include {variables})",
    )
    search_type: SearchType = Field(
        default=SearchType.HYBRID,
        description="Type of search",
    )
    document_ids: Optional[List[str]] = Field(
        default=None,
        description="Limit search to specific documents",
    )
    collection_ids: Optional[List[str]] = Field(
        default=None,
        description="Limit search to specific collections",
    )
    filters: Optional[SearchFilters] = Field(
        default=None,
        description="Filters to apply",
    )
    top_k: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Number of results to return",
    )
    rerank_enabled: bool = Field(
        default=True,
        description="Whether to enable reranking",
    )
    semantic_weight: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="Semantic weight for hybrid search",
    )
    bm25_weight: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description="BM25 weight for hybrid search",
    )
    is_shared: bool = Field(
        default=False,
        description="Share with organization",
    )


class SavedSearchUpdate(BaseModel):
    """Request to update a saved search."""

    name: Optional[str] = Field(
        None,
        min_length=1,
        max_length=255,
        description="Name of the saved search",
    )
    description: Optional[str] = Field(
        None,
        max_length=1000,
        description="Description of the saved search",
    )
    query_template: Optional[str] = Field(
        None,
        min_length=1,
        max_length=1000,
        description="Query template",
    )
    search_type: Optional[SearchType] = Field(
        None,
        description="Type of search",
    )
    document_ids: Optional[List[str]] = Field(
        None,
        description="Limit search to specific documents",
    )
    collection_ids: Optional[List[str]] = Field(
        None,
        description="Limit search to specific collections",
    )
    filters: Optional[SearchFilters] = Field(
        None,
        description="Filters to apply",
    )
    top_k: Optional[int] = Field(
        None,
        ge=1,
        le=100,
        description="Number of results to return",
    )
    rerank_enabled: Optional[bool] = Field(
        None,
        description="Whether to enable reranking",
    )
    is_shared: Optional[bool] = Field(
        None,
        description="Share with organization",
    )


class SavedSearchResponse(BaseModel):
    """Saved search response."""

    id: str = Field(..., description="Saved search ID")
    name: str = Field(..., description="Name")
    description: Optional[str] = Field(None, description="Description")
    query_template: str = Field(..., description="Query template")
    search_type: str = Field(..., description="Search type")
    top_k: int = Field(..., description="Number of results")
    rerank_enabled: bool = Field(..., description="Reranking enabled")
    use_count: int = Field(..., description="Number of times used")
    last_used_at: Optional[datetime] = Field(None, description="Last used time")
    is_shared: bool = Field(..., description="Shared with organization")
    created_at: datetime = Field(..., description="Creation time")
    created_by_id: Optional[str] = Field(None, description="Creator ID")

    model_config = {"from_attributes": True}


class RunSavedSearchRequest(BaseModel):
    """Request to run a saved search."""

    variables: Dict[str, str] = Field(
        default_factory=dict,
        description="Variables to substitute in query template",
    )
    override_top_k: Optional[int] = Field(
        None,
        ge=1,
        le=100,
        description="Override the saved top_k value",
    )


# ============================================================================
# Search Statistics Schemas
# ============================================================================


class PopularQueryItem(BaseModel):
    """Popular query statistics."""

    query: str = Field(..., description="Search query")
    count: int = Field(..., description="Number of times searched")
    avg_latency_ms: float = Field(..., description="Average latency")
    avg_result_count: float = Field(..., description="Average result count")


class SearchTypeStats(BaseModel):
    """Statistics per search type."""

    search_type: str = Field(..., description="Search type")
    count: int = Field(..., description="Number of searches")
    avg_latency_ms: float = Field(..., description="Average latency")


class SearchStatsResponse(BaseModel):
    """Search statistics response."""

    total_searches: int = Field(..., description="Total number of searches")
    searches_today: int = Field(..., description="Searches performed today")
    avg_latency_ms: float = Field(..., description="Average search latency")
    avg_results_per_search: float = Field(
        ...,
        description="Average results per search",
    )
    popular_queries: List[PopularQueryItem] = Field(
        ...,
        description="Most popular queries",
    )
    search_type_distribution: List[SearchTypeStats] = Field(
        ...,
        description="Searches by type",
    )
    helpful_rate: float = Field(
        ...,
        description="Percentage of searches marked helpful",
    )
    click_through_rate: float = Field(
        ...,
        description="Percentage of searches with result clicks",
    )


# ============================================================================
# Search Suggestions Schemas
# ============================================================================


class SearchSuggestion(BaseModel):
    """Single search suggestion."""

    text: str = Field(..., description="Suggested search text")
    source: str = Field(
        ...,
        description="Source of suggestion (history, popular, semantic)",
    )
    score: Optional[float] = Field(
        None,
        description="Relevance score",
    )


class SearchSuggestionsResponse(BaseModel):
    """Search suggestions response."""

    suggestions: List[SearchSuggestion] = Field(
        ...,
        description="Search suggestions",
    )
    query_prefix: str = Field(
        ...,
        description="The query prefix used for suggestions",
    )
