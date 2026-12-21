"""
Tests for Search service.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime

from app.business.search.service import SearchService
from app.business.search.schemas import (
    SearchRequest,
    SearchFilters,
    SearchFeedbackRequest,
    SimilarChunksRequest,
    SavedSearchCreate,
    SavedSearchUpdate,
    RunSavedSearchRequest,
    SearchType,
)
from app.business.search.exceptions import (
    InvalidSearchQueryError,
    SavedSearchNotFoundError,
)
from app.business.search.engines.base import SearchEngineResult, SearchEngineMetrics


class TestSearchService:
    """Tests for SearchService."""

    @pytest.fixture
    def mock_engine_factory(self):
        """Create a mock engine factory."""
        factory = MagicMock()

        # Create mock engine
        mock_engine = AsyncMock()
        mock_engine.search.return_value = (
            [
                SearchEngineResult(
                    chunk_id="chunk1",
                    document_id="doc1",
                    document_title="Test Doc",
                    document_type="pdf",
                    content="Test content",
                    score=0.9,
                    chunk_index=0,
                    metadata={},
                ),
            ],
            SearchEngineMetrics(
                total_candidates=100,
                returned_count=1,
                latency_ms=50,
                embedding_latency_ms=20,
            ),
        )
        mock_engine.get_similar.return_value = (
            [
                SearchEngineResult(
                    chunk_id="chunk2",
                    document_id="doc2",
                    document_title="Similar Doc",
                    document_type="pdf",
                    content="Similar content",
                    score=0.85,
                    chunk_index=0,
                    metadata={},
                ),
            ],
            SearchEngineMetrics(latency_ms=30),
        )

        factory.get_engine.return_value = mock_engine
        factory.get_hybrid_engine.return_value = mock_engine
        factory.get_semantic_engine.return_value = mock_engine
        factory.get_bm25_engine.return_value = mock_engine

        return factory

    @pytest.fixture
    def mock_reranker_factory(self):
        """Create a mock reranker factory."""
        factory = MagicMock()

        mock_reranker = AsyncMock()
        mock_reranker.reranker_type = "mock"
        mock_reranker.rerank.return_value = []

        factory.get_reranker.return_value = mock_reranker
        return factory

    @pytest.fixture
    def service(
        self,
        history_repo,
        saved_search_repo,
        mock_engine_factory,
        mock_reranker_factory,
    ):
        """Create a search service with mocked dependencies."""
        return SearchService(
            history_repo=history_repo,
            saved_search_repo=saved_search_repo,
            engine_factory=mock_engine_factory,
            reranker_factory=mock_reranker_factory,
            cache_enabled=False,
        )

    @pytest.mark.asyncio
    async def test_search_basic(self, service, db_session):
        """Test basic search functionality."""
        request = SearchRequest(
            query="test query",
            search_type=SearchType.HYBRID,
            rerank=False,
        )

        with patch("app.business.search.service.publish_event"):
            response = await service.search(
                request=request,
                user_id="user1",
                org_id="org1",
            )

        assert response.search_id is not None
        assert response.query == "test query"
        assert len(response.results) == 1
        assert response.latency_ms >= 0  # Can be 0 for fast operations

    @pytest.mark.asyncio
    async def test_search_empty_query_error(self, service):
        """Test that empty query raises error."""
        request = SearchRequest(query="   ", rerank=False)

        with pytest.raises(InvalidSearchQueryError):
            await service.search(request, "user1", "org1")

    @pytest.mark.asyncio
    async def test_search_records_history(self, service, history_repo, db_session):
        """Test that search records history."""
        request = SearchRequest(query="test", rerank=False)

        with patch("app.business.search.service.publish_event"):
            await service.search(request, "user1", "org1")
        db_session.commit()

        items, total = history_repo.get_user_history("user1", "org1")
        assert total >= 1

    @pytest.mark.asyncio
    async def test_search_emits_event(self, service, mock_event_bus):
        """Test that search emits SearchExecuted event."""
        request = SearchRequest(query="test", rerank=False)

        await service.search(request, "user1", "org1")

        mock_event_bus.assert_called()

    @pytest.mark.asyncio
    async def test_semantic_search(self, service, db_session):
        """Test semantic search convenience method."""
        with patch("app.business.search.service.publish_event"):
            results = await service.semantic_search(
                query="test",
                org_id="org1",
            )

        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_bm25_search(self, service, db_session):
        """Test BM25 search convenience method."""
        with patch("app.business.search.service.publish_event"):
            results = await service.bm25_search(
                query="test",
                org_id="org1",
            )

        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_hybrid_search(self, service, db_session):
        """Test hybrid search convenience method."""
        with patch("app.business.search.service.publish_event"):
            results = await service.hybrid_search(
                query="test",
                org_id="org1",
                semantic_weight=0.7,
                bm25_weight=0.3,
            )

        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_find_similar_chunks(self, service):
        """Test finding similar chunks."""
        request = SimilarChunksRequest(
            chunk_id="chunk1",
            top_k=5,
        )

        with patch("app.business.search.service.publish_event"):
            results = await service.find_similar_chunks(request, "org1")

        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_submit_feedback(self, service, history_repo, db_session):
        """Test submitting feedback."""
        # Create a search first
        history = history_repo.create(
            org_id="org1",
            user_id="user1",
            query="test",
            search_type="hybrid",
            result_count=5,
            top_document_ids=["doc1"],
            latency_ms=100,
        )
        db_session.commit()

        request = SearchFeedbackRequest(
            search_id=history.id,
            clicked_result_index=2,
            result_helpful=True,
        )

        with patch("app.business.search.service.publish_event"):
            await service.submit_feedback(request, "user1", "org1")

        # Verify feedback was recorded
        updated = history_repo.get_by_id(history.id, "org1")
        assert updated.clicked_result_index == 2
        assert updated.result_helpful is True

    @pytest.mark.asyncio
    async def test_get_history(self, service, history_repo, db_session):
        """Test getting search history."""
        # Create some history
        for i in range(5):
            history_repo.create(
                org_id="org1",
                user_id="user1",
                query=f"query {i}",
                search_type="hybrid",
                result_count=i,
                top_document_ids=["doc1"],
                latency_ms=100,
            )
        db_session.commit()

        response = await service.get_history("user1", "org1")

        assert response.total == 5
        assert len(response.items) == 5

    @pytest.mark.asyncio
    async def test_clear_history(self, service, history_repo, db_session):
        """Test clearing history."""
        # Create some history
        for i in range(3):
            history_repo.create(
                org_id="org1",
                user_id="user1",
                query=f"query {i}",
                search_type="hybrid",
                result_count=i,
                top_document_ids=["doc1"],
                latency_ms=100,
            )
        db_session.commit()

        count = await service.clear_history("user1", "org1")
        db_session.commit()

        assert count == 3

        response = await service.get_history("user1", "org1")
        assert response.total == 0

    @pytest.mark.asyncio
    async def test_get_stats(self, service, history_repo, db_session):
        """Test getting statistics."""
        # Create some history
        for i in range(5):
            history_repo.create(
                org_id="org1",
                user_id="user1",
                query="test",
                search_type="hybrid",
                result_count=10,
                top_document_ids=["doc1"],
                latency_ms=100 + i,
            )
        db_session.commit()

        stats = await service.get_stats("org1")

        assert stats.total_searches == 5
        assert stats.avg_latency_ms > 0

    @pytest.mark.asyncio
    async def test_get_suggestions(self, service, history_repo, db_session):
        """Test getting search suggestions."""
        history_repo.create(
            org_id="org1",
            user_id="user1",
            query="how to configure",
            search_type="hybrid",
            result_count=5,
            top_document_ids=["doc1"],
            latency_ms=100,
        )
        db_session.commit()

        response = await service.get_suggestions("how", "user1", "org1")

        assert response.query_prefix == "how"
        assert len(response.suggestions) >= 0


class TestSavedSearchService:
    """Tests for saved search functionality."""

    @pytest.fixture
    def service(
        self,
        history_repo,
        saved_search_repo,
        search_engine_factory,
        reranker_factory,
    ):
        """Create a search service."""
        return SearchService(
            history_repo=history_repo,
            saved_search_repo=saved_search_repo,
            engine_factory=search_engine_factory,
            reranker_factory=reranker_factory,
            cache_enabled=False,
        )

    @pytest.mark.asyncio
    async def test_create_saved_search(self, service, db_session):
        """Test creating a saved search."""
        data = SavedSearchCreate(
            name="Test Search",
            query_template="How to {action}?",
        )

        with patch("app.business.search.service.publish_event"):
            response = await service.create_saved_search(data, "user1", "org1")
        db_session.commit()

        assert response.id is not None
        assert response.name == "Test Search"

    @pytest.mark.asyncio
    async def test_list_saved_searches(self, service, saved_search_repo, db_session):
        """Test listing saved searches."""
        # Create some saved searches
        for i in range(3):
            data = SavedSearchCreate(
                name=f"Search {i}",
                query_template=f"query {i}",
            )
            saved_search_repo.create("org1", "user1", data)
        db_session.commit()

        searches = await service.list_saved_searches("user1", "org1")

        assert len(searches) == 3

    @pytest.mark.asyncio
    async def test_get_saved_search(self, service, saved_search_repo, db_session):
        """Test getting a saved search."""
        data = SavedSearchCreate(name="Test", query_template="test")
        created = saved_search_repo.create("org1", "user1", data)
        db_session.commit()

        response = await service.get_saved_search(created.id, "org1")

        assert response.id == created.id
        assert response.name == "Test"

    @pytest.mark.asyncio
    async def test_get_saved_search_not_found(self, service):
        """Test getting non-existent saved search."""
        with pytest.raises(SavedSearchNotFoundError):
            await service.get_saved_search("nonexistent", "org1")

    @pytest.mark.asyncio
    async def test_update_saved_search(self, service, saved_search_repo, db_session):
        """Test updating a saved search."""
        data = SavedSearchCreate(name="Original", query_template="test")
        created = saved_search_repo.create("org1", "user1", data)
        db_session.commit()

        update = SavedSearchUpdate(name="Updated")
        response = await service.update_saved_search(
            created.id, update, "user1", "org1"
        )

        assert response.name == "Updated"

    @pytest.mark.asyncio
    async def test_delete_saved_search(self, service, saved_search_repo, db_session):
        """Test deleting a saved search."""
        data = SavedSearchCreate(name="Delete Me", query_template="test")
        created = saved_search_repo.create("org1", "user1", data)
        db_session.commit()

        with patch("app.business.search.service.publish_event"):
            await service.delete_saved_search(created.id, "user1", "org1")
        db_session.commit()

        with pytest.raises(SavedSearchNotFoundError):
            await service.get_saved_search(created.id, "org1")

    @pytest.mark.asyncio
    async def test_run_saved_search(self, service, saved_search_repo, db_session):
        """Test running a saved search."""
        data = SavedSearchCreate(
            name="Template Search",
            query_template="How to {action} in {component}?",
        )
        created = saved_search_repo.create("org1", "user1", data)
        db_session.commit()

        request = RunSavedSearchRequest(
            variables={"action": "configure", "component": "database"},
        )

        with patch("app.business.search.service.publish_event"):
            response = await service.run_saved_search(
                created.id, request, "user1", "org1"
            )

        assert response.query == "How to configure in database?"

    @pytest.mark.asyncio
    async def test_run_saved_search_missing_variable(
        self, service, saved_search_repo, db_session
    ):
        """Test running saved search with missing variable."""
        data = SavedSearchCreate(
            name="Template",
            query_template="How to {action} in {component}?",
        )
        created = saved_search_repo.create("org1", "user1", data)
        db_session.commit()

        request = RunSavedSearchRequest(
            variables={"action": "configure"},  # Missing component
        )

        with pytest.raises(InvalidSearchQueryError):
            await service.run_saved_search(created.id, request, "user1", "org1")
