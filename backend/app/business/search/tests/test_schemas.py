"""
Tests for Search module Pydantic schemas.

Tests request/response validation and serialization.
"""

import pytest
from datetime import datetime, timedelta
from pydantic import ValidationError

from app.business.search.schemas import (
    SearchRequest,
    SearchResponse,
    SearchResult,
    SearchFilters,
    SearchDebugInfo,
    SearchHistoryItem,
    SearchHistoryResponse,
    SearchStatsResponse,
    SearchFeedbackRequest,
    SimilarChunksRequest,
    SavedSearchCreate,
    SavedSearchUpdate,
    SavedSearchResponse,
    RunSavedSearchRequest,
    SearchSuggestion,
    SearchSuggestionsResponse,
    ClearHistoryRequest,
    SearchType,
    PopularQueryItem,
    SearchTypeStats,
)


class TestSearchFilters:
    """Tests for SearchFilters schema."""

    def test_empty_filters(self):
        """Test creating empty filters."""
        filters = SearchFilters()
        assert filters.file_types is None
        assert filters.date_from is None
        assert filters.date_to is None
        assert filters.tags is None
        assert filters.metadata is None

    def test_filters_with_all_fields(self):
        """Test filters with all fields."""
        now = datetime.utcnow()
        yesterday = now - timedelta(days=1)

        filters = SearchFilters(
            file_types=["pdf", "docx"],
            date_from=yesterday,
            date_to=now,
            tags=["important", "reviewed"],
            metadata={"department": "engineering"},
        )

        assert filters.file_types == ["pdf", "docx"]
        assert filters.date_from == yesterday
        assert filters.date_to == now
        assert filters.tags == ["important", "reviewed"]
        assert filters.metadata == {"department": "engineering"}

    def test_date_range_validation(self):
        """Test date range validation (from < to)."""
        now = datetime.utcnow()
        yesterday = now - timedelta(days=1)

        # Valid: date_from before date_to
        filters = SearchFilters(date_from=yesterday, date_to=now)
        assert filters.date_from < filters.date_to

        # Invalid: date_from after date_to
        with pytest.raises(ValidationError) as exc_info:
            SearchFilters(date_from=now, date_to=yesterday)
        assert "date_from must be before date_to" in str(exc_info.value)


class TestSearchRequest:
    """Tests for SearchRequest schema."""

    def test_minimal_request(self):
        """Test minimal search request."""
        request = SearchRequest(query="test query")

        assert request.query == "test query"
        assert request.search_type == SearchType.HYBRID
        assert request.top_k == 10
        assert request.rerank is True

    def test_full_request(self):
        """Test full search request."""
        request = SearchRequest(
            query="how to configure authentication",
            search_type=SearchType.SEMANTIC,
            document_ids=["doc1", "doc2"],
            collection_ids=["col1"],
            top_k=20,
            offset=10,
            rerank=True,
            rerank_top_n=30,
            semantic_weight=0.8,
            bm25_weight=0.2,
            filters=SearchFilters(file_types=["pdf"]),
            include_content=True,
            include_highlights=True,
            min_score=0.5,
            include_debug=True,
        )

        assert request.search_type == SearchType.SEMANTIC
        assert request.top_k == 20
        assert request.semantic_weight == 0.8

    def test_query_validation(self):
        """Test query validation."""
        # Empty query
        with pytest.raises(ValidationError):
            SearchRequest(query="")

        # Too long query
        with pytest.raises(ValidationError):
            SearchRequest(query="x" * 1001)

    def test_top_k_validation(self):
        """Test top_k validation."""
        # Too small
        with pytest.raises(ValidationError):
            SearchRequest(query="test", top_k=0)

        # Too large
        with pytest.raises(ValidationError):
            SearchRequest(query="test", top_k=101)

    def test_weights_validation(self):
        """Test hybrid weights must sum to 1.0."""
        # Valid weights
        request = SearchRequest(
            query="test",
            search_type=SearchType.HYBRID,
            semantic_weight=0.6,
            bm25_weight=0.4,
        )
        assert request.semantic_weight + request.bm25_weight == 1.0

        # Invalid weights (don't sum to 1)
        with pytest.raises(ValidationError) as exc_info:
            SearchRequest(
                query="test",
                search_type=SearchType.HYBRID,
                semantic_weight=0.6,
                bm25_weight=0.5,
            )
        assert "must sum to 1.0" in str(exc_info.value)


class TestSearchResult:
    """Tests for SearchResult schema."""

    def test_minimal_result(self):
        """Test minimal search result."""
        result = SearchResult(
            chunk_id="chunk1",
            document_id="doc1",
            document_title="Test Doc",
            document_type="pdf",
            chunk_index=0,
            score=0.85,
        )

        assert result.chunk_id == "chunk1"
        assert result.score == 0.85

    def test_full_result(self):
        """Test full search result."""
        result = SearchResult(
            chunk_id="chunk1",
            document_id="doc1",
            document_title="Test Doc",
            document_type="pdf",
            content="This is the content...",
            highlights=["...matching **text**..."],
            page_number=5,
            chunk_index=10,
            score=0.85,
            semantic_score=0.9,
            bm25_score=0.75,
            rerank_score=0.88,
            metadata={"author": "John"},
        )

        assert result.content == "This is the content..."
        assert result.semantic_score == 0.9


class TestSearchResponse:
    """Tests for SearchResponse schema."""

    def test_search_response(self):
        """Test search response."""
        response = SearchResponse(
            search_id="search123",
            query="test query",
            search_type="hybrid",
            results=[
                SearchResult(
                    chunk_id="chunk1",
                    document_id="doc1",
                    document_title="Test",
                    document_type="pdf",
                    chunk_index=0,
                    score=0.85,
                )
            ],
            total_results=1,
            latency_ms=150,
            search_latency_ms=100,
        )

        assert response.search_id == "search123"
        assert len(response.results) == 1
        assert response.latency_ms == 150


class TestSearchFeedbackRequest:
    """Tests for SearchFeedbackRequest schema."""

    def test_feedback_with_click(self):
        """Test feedback with click."""
        feedback = SearchFeedbackRequest(
            search_id="search123",
            clicked_result_index=2,
        )
        assert feedback.clicked_result_index == 2

    def test_feedback_with_helpful(self):
        """Test feedback with helpfulness."""
        feedback = SearchFeedbackRequest(
            search_id="search123",
            result_helpful=True,
        )
        assert feedback.result_helpful is True

    def test_feedback_requires_at_least_one_field(self):
        """Test feedback requires at least one field."""
        with pytest.raises(ValidationError) as exc_info:
            SearchFeedbackRequest(search_id="search123")
        assert "at least one of" in str(exc_info.value).lower()


class TestSimilarChunksRequest:
    """Tests for SimilarChunksRequest schema."""

    def test_minimal_request(self):
        """Test minimal similar chunks request."""
        request = SimilarChunksRequest(chunk_id="chunk123")

        assert request.chunk_id == "chunk123"
        assert request.top_k == 10
        assert request.exclude_same_document is True

    def test_full_request(self):
        """Test full similar chunks request."""
        request = SimilarChunksRequest(
            chunk_id="chunk123",
            top_k=20,
            exclude_same_document=False,
            min_score=0.5,
        )

        assert request.top_k == 20
        assert request.exclude_same_document is False


class TestSavedSearchCreate:
    """Tests for SavedSearchCreate schema."""

    def test_minimal_saved_search(self):
        """Test minimal saved search creation."""
        saved = SavedSearchCreate(
            name="My Search",
            query_template="test query",
        )

        assert saved.name == "My Search"
        assert saved.search_type == SearchType.HYBRID
        assert saved.top_k == 10

    def test_full_saved_search(self):
        """Test full saved search creation."""
        saved = SavedSearchCreate(
            name="Full Search",
            description="A detailed search",
            query_template="How to {action} in {component}?",
            search_type=SearchType.SEMANTIC,
            document_ids=["doc1"],
            collection_ids=["col1"],
            filters=SearchFilters(file_types=["pdf"]),
            top_k=20,
            rerank_enabled=False,
            semantic_weight=0.8,
            bm25_weight=0.2,
            is_shared=True,
        )

        assert saved.description == "A detailed search"
        assert saved.top_k == 20


class TestSavedSearchUpdate:
    """Tests for SavedSearchUpdate schema."""

    def test_partial_update(self):
        """Test partial update."""
        update = SavedSearchUpdate(name="New Name")
        assert update.name == "New Name"
        assert update.description is None

    def test_full_update(self):
        """Test full update."""
        update = SavedSearchUpdate(
            name="Updated",
            description="New description",
            query_template="new query",
            top_k=15,
        )
        assert update.name == "Updated"
        assert update.top_k == 15


class TestRunSavedSearchRequest:
    """Tests for RunSavedSearchRequest schema."""

    def test_empty_request(self):
        """Test empty request (no variables)."""
        request = RunSavedSearchRequest()
        assert request.variables == {}

    def test_with_variables(self):
        """Test request with variables."""
        request = RunSavedSearchRequest(
            variables={"action": "configure", "component": "database"},
            override_top_k=20,
        )
        assert request.variables["action"] == "configure"
        assert request.override_top_k == 20


class TestSearchHistoryResponse:
    """Tests for SearchHistoryResponse schema."""

    def test_history_response(self):
        """Test history response."""
        response = SearchHistoryResponse(
            items=[
                SearchHistoryItem(
                    id="hist1",
                    query="test",
                    search_type="hybrid",
                    result_count=10,
                    latency_ms=100,
                    created_at=datetime.utcnow(),
                )
            ],
            total=1,
            page=1,
            page_size=20,
        )

        assert len(response.items) == 1
        assert response.total == 1


class TestSearchStatsResponse:
    """Tests for SearchStatsResponse schema."""

    def test_stats_response(self):
        """Test stats response."""
        response = SearchStatsResponse(
            total_searches=100,
            searches_today=10,
            avg_latency_ms=150.5,
            avg_results_per_search=8.5,
            popular_queries=[
                PopularQueryItem(
                    query="test",
                    count=50,
                    avg_latency_ms=100.0,
                    avg_result_count=10.0,
                )
            ],
            search_type_distribution=[
                SearchTypeStats(
                    search_type="hybrid",
                    count=80,
                    avg_latency_ms=150.0,
                )
            ],
            helpful_rate=85.0,
            click_through_rate=45.0,
        )

        assert response.total_searches == 100
        assert response.helpful_rate == 85.0


class TestSearchSuggestionsResponse:
    """Tests for SearchSuggestionsResponse schema."""

    def test_suggestions_response(self):
        """Test suggestions response."""
        response = SearchSuggestionsResponse(
            suggestions=[
                SearchSuggestion(
                    text="test query",
                    source="history",
                    score=0.9,
                )
            ],
            query_prefix="test",
        )

        assert len(response.suggestions) == 1
        assert response.query_prefix == "test"
