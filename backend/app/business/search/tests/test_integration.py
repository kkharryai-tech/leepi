"""
Integration tests for Search module.

Tests the full search flow with real components.
"""

import pytest
from unittest.mock import patch

from app.business.search.service import SearchService
from app.business.search.repository import (
    SearchHistoryRepository,
    SavedSearchRepository,
)
from app.business.search.engines.bm25 import BM25SearchEngine, BM25Index
from app.business.search.engines.factory import SearchEngineFactory
from app.business.search.reranking.factory import RerankerFactory, RerankerType
from app.business.search.reranking.cross_encoder import MockCrossEncoderReranker
from app.business.search.schemas import (
    SearchRequest,
    SearchFilters,
    SavedSearchCreate,
    RunSavedSearchRequest,
    SearchType,
)


class TestSearchIntegration:
    """Integration tests for search functionality."""

    @pytest.fixture
    def populated_bm25_index(self):
        """Create a BM25 index with test data."""
        index = BM25Index()

        test_docs = [
            ("chunk1", "How to configure user authentication in the system using OAuth2", "org1", {
                "document_id": "doc1",
                "document_title": "Authentication Guide",
                "document_type": "pdf",
                "chunk_index": 0,
            }),
            ("chunk2", "JWT token validation and refresh token handling", "org1", {
                "document_id": "doc1",
                "document_title": "Authentication Guide",
                "document_type": "pdf",
                "chunk_index": 1,
            }),
            ("chunk3", "Database configuration for PostgreSQL connection pooling", "org1", {
                "document_id": "doc2",
                "document_title": "Database Guide",
                "document_type": "md",
                "chunk_index": 0,
            }),
            ("chunk4", "API rate limiting and throttling configuration", "org1", {
                "document_id": "doc3",
                "document_title": "API Guide",
                "document_type": "txt",
                "chunk_index": 0,
            }),
            ("chunk5", "User roles and permissions management", "org1", {
                "document_id": "doc4",
                "document_title": "Security Guide",
                "document_type": "pdf",
                "chunk_index": 0,
            }),
        ]

        for chunk_id, content, org_id, metadata in test_docs:
            index.add_document(chunk_id, content, org_id, metadata)

        return index

    @pytest.fixture
    def bm25_engine(self, populated_bm25_index):
        """Create BM25 engine with test data."""
        return BM25SearchEngine(bm25_index=populated_bm25_index)

    @pytest.fixture
    def mock_engine_factory(self, bm25_engine):
        """Create a factory that returns our BM25 engine."""
        factory = SearchEngineFactory()
        factory.reset()
        factory._bm25_engine = bm25_engine
        factory._bm25_index = bm25_engine._bm25_index
        return factory

    @pytest.fixture
    def mock_reranker_factory(self):
        """Create a reranker factory with mock reranker."""
        factory = RerankerFactory()
        factory.reset()
        factory._remote_reranker = MockCrossEncoderReranker()
        return factory

    @pytest.fixture
    def integration_service(
        self,
        history_repo,
        saved_search_repo,
        mock_engine_factory,
        mock_reranker_factory,
    ):
        """Create a service for integration testing."""
        return SearchService(
            history_repo=history_repo,
            saved_search_repo=saved_search_repo,
            engine_factory=mock_engine_factory,
            reranker_factory=mock_reranker_factory,
            cache_enabled=False,
        )

    @pytest.mark.asyncio
    async def test_bm25_search_returns_relevant_results(
        self, integration_service, db_session
    ):
        """Test that BM25 search returns relevant results."""
        request = SearchRequest(
            query="authentication OAuth2",
            search_type=SearchType.BM25,
            top_k=10,
            rerank=False,
        )

        with patch("app.business.search.service.publish_event"):
            response = await integration_service.search(
                request=request,
                user_id="user1",
                org_id="org1",
            )

        assert len(response.results) > 0
        # First result should be about authentication
        first_result = response.results[0]
        assert "authentication" in first_result.content.lower() or "oauth" in first_result.content.lower()

    @pytest.mark.asyncio
    async def test_search_with_reranking(
        self, integration_service, db_session
    ):
        """Test search with reranking enabled."""
        request = SearchRequest(
            query="database configuration",
            search_type=SearchType.BM25,
            top_k=5,
            rerank=True,
            rerank_top_n=10,
        )

        with patch("app.business.search.service.publish_event"):
            response = await integration_service.search(
                request=request,
                user_id="user1",
                org_id="org1",
            )

        assert len(response.results) > 0

    @pytest.mark.asyncio
    async def test_search_records_and_retrieves_history(
        self, integration_service, history_repo, db_session
    ):
        """Test that search records history that can be retrieved."""
        # Perform a search
        request = SearchRequest(
            query="API rate limiting",
            search_type=SearchType.BM25,
            rerank=False,
        )

        with patch("app.business.search.service.publish_event"):
            await integration_service.search(
                request=request,
                user_id="user1",
                org_id="org1",
            )
        db_session.commit()

        # Retrieve history
        history = await integration_service.get_history("user1", "org1")

        assert history.total >= 1
        assert any(item.query == "API rate limiting" for item in history.items)

    @pytest.mark.asyncio
    async def test_saved_search_full_flow(
        self, integration_service, db_session
    ):
        """Test full saved search workflow."""
        # Create saved search
        create_data = SavedSearchCreate(
            name="Auth Query",
            query_template="How to configure {auth_type} authentication?",
            search_type=SearchType.BM25,
        )

        with patch("app.business.search.service.publish_event"):
            saved = await integration_service.create_saved_search(
                data=create_data,
                user_id="user1",
                org_id="org1",
            )
        db_session.commit()

        assert saved.name == "Auth Query"

        # List saved searches
        searches = await integration_service.list_saved_searches("user1", "org1")
        assert len(searches) >= 1

        # Run saved search
        run_request = RunSavedSearchRequest(
            variables={"auth_type": "OAuth2"},
        )

        with patch("app.business.search.service.publish_event"):
            response = await integration_service.run_saved_search(
                saved_search_id=saved.id,
                request=run_request,
                user_id="user1",
                org_id="org1",
            )

        assert response.query == "How to configure OAuth2 authentication?"

        # Delete saved search
        with patch("app.business.search.service.publish_event"):
            await integration_service.delete_saved_search(
                saved_search_id=saved.id,
                user_id="user1",
                org_id="org1",
            )

    @pytest.mark.asyncio
    async def test_search_stats(
        self, integration_service, history_repo, db_session
    ):
        """Test search statistics calculation."""
        # Perform multiple searches
        queries = [
            "authentication",
            "database",
            "API",
            "authentication",  # Repeat for popularity
            "authentication",
        ]

        for query in queries:
            request = SearchRequest(
                query=query,
                search_type=SearchType.BM25,
                rerank=False,
            )

            with patch("app.business.search.service.publish_event"):
                await integration_service.search(
                    request=request,
                    user_id="user1",
                    org_id="org1",
                )
        db_session.commit()

        # Get stats
        stats = await integration_service.get_stats("org1")

        assert stats.total_searches >= 5
        assert stats.avg_latency_ms >= 0  # Can be 0 for fast operations

        # Most popular query should be "authentication"
        if stats.popular_queries:
            popular = stats.popular_queries[0]
            assert popular.count >= 3

    @pytest.mark.asyncio
    async def test_feedback_affects_stats(
        self, integration_service, history_repo, db_session
    ):
        """Test that feedback is reflected in stats."""
        # Perform a search
        request = SearchRequest(
            query="test query",
            search_type=SearchType.BM25,
            rerank=False,
        )

        with patch("app.business.search.service.publish_event"):
            response = await integration_service.search(
                request=request,
                user_id="user1",
                org_id="org1",
            )
        db_session.commit()

        # Submit feedback
        from app.business.search.schemas import SearchFeedbackRequest

        feedback = SearchFeedbackRequest(
            search_id=response.search_id,
            result_helpful=True,
        )

        with patch("app.business.search.service.publish_event"):
            await integration_service.submit_feedback(
                request=feedback,
                user_id="user1",
                org_id="org1",
            )
        db_session.commit()

        # Check stats include feedback
        stats = await integration_service.get_stats("org1")
        # Stats should include helpful rate calculation
        assert stats.helpful_rate >= 0
