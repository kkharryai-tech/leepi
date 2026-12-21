"""
Tests for Search router.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient
from fastapi import FastAPI

from app.business.search.router import router
from app.business.search.dependencies import (
    get_search_service,
    get_user_context,
    UserContext,
)
from app.business.search.schemas import (
    SearchResponse,
    SearchResult,
    SearchHistoryResponse,
    SearchHistoryItem,
    SearchStatsResponse,
    SearchSuggestionsResponse,
    SavedSearchResponse,
    PopularQueryItem,
    SearchTypeStats,
)
from datetime import datetime


@pytest.fixture
def mock_search_service():
    """Create a mock search service."""
    service = AsyncMock()

    # Mock search response
    service.search.return_value = SearchResponse(
        search_id="search123",
        query="test query",
        search_type="hybrid",
        results=[
            SearchResult(
                chunk_id="chunk1",
                document_id="doc1",
                document_title="Test Doc",
                document_type="pdf",
                content="Test content",
                chunk_index=0,
                score=0.9,
            )
        ],
        total_results=1,
        latency_ms=100,
        search_latency_ms=80,
    )

    # Mock find_similar_chunks
    service.find_similar_chunks.return_value = [
        SearchResult(
            chunk_id="chunk2",
            document_id="doc2",
            document_title="Similar Doc",
            document_type="pdf",
            chunk_index=0,
            score=0.85,
        )
    ]

    # Mock history
    service.get_history.return_value = SearchHistoryResponse(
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

    # Mock stats
    service.get_stats.return_value = SearchStatsResponse(
        total_searches=100,
        searches_today=10,
        avg_latency_ms=150.0,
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

    # Mock suggestions
    service.get_suggestions.return_value = SearchSuggestionsResponse(
        suggestions=[],
        query_prefix="test",
    )

    # Mock saved search
    service.create_saved_search.return_value = SavedSearchResponse(
        id="saved1",
        name="Test Search",
        query_template="test query",
        search_type="hybrid",
        top_k=10,
        rerank_enabled=True,
        use_count=0,
        is_shared=False,
        created_at=datetime.utcnow(),
    )

    service.list_saved_searches.return_value = []
    service.get_saved_search.return_value = SavedSearchResponse(
        id="saved1",
        name="Test Search",
        query_template="test query",
        search_type="hybrid",
        top_k=10,
        rerank_enabled=True,
        use_count=0,
        is_shared=False,
        created_at=datetime.utcnow(),
    )

    # Mock run_saved_search
    service.run_saved_search.return_value = SearchResponse(
        search_id="search456",
        query="test query from saved",
        search_type="hybrid",
        results=[
            SearchResult(
                chunk_id="chunk1",
                document_id="doc1",
                document_title="Test Doc",
                document_type="pdf",
                content="Test content",
                chunk_index=0,
                score=0.9,
            )
        ],
        total_results=1,
        latency_ms=100,
        search_latency_ms=80,
    )

    service.clear_history.return_value = 5

    return service


@pytest.fixture
def mock_user_context():
    """Create a mock user context."""
    return UserContext(user_id="user1", org_id="org1")


@pytest.fixture
def app(mock_search_service, mock_user_context):
    """Create a test FastAPI app."""
    app = FastAPI()
    app.include_router(router)

    # Override dependencies
    app.dependency_overrides[get_search_service] = lambda: mock_search_service
    app.dependency_overrides[get_user_context] = lambda: mock_user_context

    return app


@pytest.fixture
def client(app):
    """Create a test client."""
    return TestClient(app)


class TestSearchEndpoints:
    """Tests for search endpoints."""

    def test_search(self, client, mock_search_service):
        """Test POST /api/v1/search."""
        response = client.post(
            "/api/v1/search",
            json={"query": "test query"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["search_id"] == "search123"
        assert len(data["results"]) == 1

    def test_search_with_filters(self, client, mock_search_service):
        """Test search with filters."""
        response = client.post(
            "/api/v1/search",
            json={
                "query": "test query",
                "search_type": "semantic",
                "filters": {"file_types": ["pdf"]},
            },
        )

        assert response.status_code == 200

    def test_semantic_search(self, client, mock_search_service):
        """Test POST /api/v1/search/semantic."""
        response = client.post(
            "/api/v1/search/semantic",
            json={"query": "test query"},
        )

        assert response.status_code == 200

    def test_bm25_search(self, client, mock_search_service):
        """Test POST /api/v1/search/bm25."""
        response = client.post(
            "/api/v1/search/bm25",
            json={"query": "test query"},
        )

        assert response.status_code == 200

    def test_find_similar(self, client, mock_search_service):
        """Test POST /api/v1/search/similar."""
        response = client.post(
            "/api/v1/search/similar",
            json={"chunk_id": "chunk1"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1


class TestFeedbackEndpoints:
    """Tests for feedback endpoints."""

    def test_submit_feedback(self, client, mock_search_service):
        """Test POST /api/v1/search/feedback."""
        response = client.post(
            "/api/v1/search/feedback",
            json={
                "search_id": "search123",
                "clicked_result_index": 0,
                "result_helpful": True,
            },
        )

        assert response.status_code == 204


class TestHistoryEndpoints:
    """Tests for history endpoints."""

    def test_get_history(self, client, mock_search_service):
        """Test GET /api/v1/search/history."""
        response = client.get("/api/v1/search/history")

        assert response.status_code == 200
        data = response.json()
        assert "items" in data
        assert "total" in data

    def test_get_history_with_pagination(self, client, mock_search_service):
        """Test history with pagination."""
        response = client.get(
            "/api/v1/search/history",
            params={"page": 2, "page_size": 10},
        )

        assert response.status_code == 200

    def test_clear_history(self, client, mock_search_service):
        """Test DELETE /api/v1/search/history."""
        response = client.delete("/api/v1/search/history")

        assert response.status_code == 200
        data = response.json()
        assert data["deleted_count"] == 5


class TestStatsEndpoints:
    """Tests for stats endpoints."""

    def test_get_stats(self, client, mock_search_service):
        """Test GET /api/v1/search/stats."""
        response = client.get("/api/v1/search/stats")

        assert response.status_code == 200
        data = response.json()
        assert "total_searches" in data
        assert "avg_latency_ms" in data

    def test_get_stats_with_days(self, client, mock_search_service):
        """Test stats with custom days parameter."""
        response = client.get(
            "/api/v1/search/stats",
            params={"days": 7},
        )

        assert response.status_code == 200


class TestSuggestionsEndpoints:
    """Tests for suggestions endpoints."""

    def test_get_suggestions(self, client, mock_search_service):
        """Test GET /api/v1/search/suggestions."""
        response = client.get(
            "/api/v1/search/suggestions",
            params={"q": "test"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "suggestions" in data
        assert data["query_prefix"] == "test"


class TestSavedSearchEndpoints:
    """Tests for saved search endpoints."""

    def test_create_saved_search(self, client, mock_search_service):
        """Test POST /api/v1/search/saved."""
        response = client.post(
            "/api/v1/search/saved",
            json={
                "name": "Test Search",
                "query_template": "test query",
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "Test Search"

    def test_list_saved_searches(self, client, mock_search_service):
        """Test GET /api/v1/search/saved."""
        response = client.get("/api/v1/search/saved")

        assert response.status_code == 200
        assert isinstance(response.json(), list)

    def test_get_saved_search(self, client, mock_search_service):
        """Test GET /api/v1/search/saved/{id}."""
        response = client.get("/api/v1/search/saved/saved1")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "saved1"

    def test_run_saved_search(self, client, mock_search_service):
        """Test POST /api/v1/search/saved/{id}/run."""
        response = client.post(
            "/api/v1/search/saved/saved1/run",
            json={"variables": {}},
        )

        assert response.status_code == 200

    def test_update_saved_search(self, client, mock_search_service):
        """Test PATCH /api/v1/search/saved/{id}."""
        mock_search_service.update_saved_search.return_value = SavedSearchResponse(
            id="saved1",
            name="Updated",
            query_template="test query",
            search_type="hybrid",
            top_k=10,
            rerank_enabled=True,
            use_count=0,
            is_shared=False,
            created_at=datetime.utcnow(),
        )

        response = client.patch(
            "/api/v1/search/saved/saved1",
            json={"name": "Updated"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Updated"

    def test_delete_saved_search(self, client, mock_search_service):
        """Test DELETE /api/v1/search/saved/{id}."""
        response = client.delete("/api/v1/search/saved/saved1")

        assert response.status_code == 204
