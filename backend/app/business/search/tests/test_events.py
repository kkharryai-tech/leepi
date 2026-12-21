"""
Tests for Search domain events.
"""

import pytest
from datetime import datetime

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
    SavedSearchUpdated,
    SearchIndexUpdated,
    SearchSuggestionsGenerated,
)


class TestSearchExecuted:
    """Tests for SearchExecuted event."""

    def test_create_event(self):
        """Test creating SearchExecuted event."""
        event = SearchExecuted(
            search_id="search123",
            query="test query",
            search_type="hybrid",
            result_count=10,
            latency_ms=150,
            org_id="org1",
            user_id="user1",
        )

        assert event.search_id == "search123"
        assert event.query == "test query"
        assert event.search_type == "hybrid"
        assert event.result_count == 10
        assert event.latency_ms == 150
        assert event.event_type == "SearchExecuted"

    def test_event_with_scope(self):
        """Test event with document/collection scope."""
        event = SearchExecuted(
            search_id="search123",
            query="test",
            search_type="semantic",
            result_count=5,
            latency_ms=100,
            document_scope=["doc1", "doc2"],
            collection_scope=["col1"],
            rerank_enabled=True,
            filters_applied={"file_types": ["pdf"]},
        )

        assert event.document_scope == ["doc1", "doc2"]
        assert event.collection_scope == ["col1"]
        assert event.rerank_enabled is True

    def test_event_to_dict(self):
        """Test event serialization."""
        event = SearchExecuted(
            search_id="search123",
            query="test",
            search_type="hybrid",
            result_count=10,
            latency_ms=100,
        )

        data = event.to_dict()

        assert data["event_type"] == "SearchExecuted"
        assert data["search_id"] == "search123"


class TestSearchFeedbackReceived:
    """Tests for SearchFeedbackReceived event."""

    def test_create_event(self):
        """Test creating feedback event."""
        event = SearchFeedbackReceived(
            search_id="search123",
            clicked_result_index=2,
            result_helpful=True,
            feedback_type="explicit",
        )

        assert event.search_id == "search123"
        assert event.clicked_result_index == 2
        assert event.result_helpful is True
        assert event.feedback_type == "explicit"


class TestSavedSearchEvents:
    """Tests for saved search events."""

    def test_created_event(self):
        """Test SavedSearchCreated event."""
        event = SavedSearchCreated(
            saved_search_id="saved1",
            name="My Search",
            search_type="hybrid",
            is_shared=True,
        )

        assert event.saved_search_id == "saved1"
        assert event.name == "My Search"
        assert event.is_shared is True

    def test_updated_event(self):
        """Test SavedSearchUpdated event."""
        event = SavedSearchUpdated(
            saved_search_id="saved1",
            name="Updated Search",
            changes={"name": "Updated Search", "top_k": 20},
        )

        assert event.saved_search_id == "saved1"
        assert event.changes["top_k"] == 20

    def test_deleted_event(self):
        """Test SavedSearchDeleted event."""
        event = SavedSearchDeleted(
            saved_search_id="saved1",
            name="Deleted Search",
        )

        assert event.saved_search_id == "saved1"

    def test_executed_event(self):
        """Test SavedSearchExecuted event."""
        event = SavedSearchExecuted(
            saved_search_id="saved1",
            search_id="search123",
            variables_used={"action": "configure"},
        )

        assert event.saved_search_id == "saved1"
        assert event.search_id == "search123"


class TestCacheEvents:
    """Tests for cache events."""

    def test_cache_hit(self):
        """Test SearchCacheHit event."""
        event = SearchCacheHit(
            query_hash="abc123",
            cache_age_seconds=30,
            cache_type="query",
        )

        assert event.query_hash == "abc123"
        assert event.cache_age_seconds == 30

    def test_cache_miss(self):
        """Test SearchCacheMiss event."""
        event = SearchCacheMiss(
            query_hash="abc123",
            cache_type="embedding",
        )

        assert event.query_hash == "abc123"
        assert event.cache_type == "embedding"


class TestSearchReranked:
    """Tests for SearchReranked event."""

    def test_create_event(self):
        """Test creating rerank event."""
        event = SearchReranked(
            search_id="search123",
            reranker_type="remote",
            input_count=20,
            output_count=10,
            latency_ms=50,
        )

        assert event.reranker_type == "remote"
        assert event.input_count == 20
        assert event.output_count == 10


class TestSimilarChunksFound:
    """Tests for SimilarChunksFound event."""

    def test_create_event(self):
        """Test creating similar chunks event."""
        event = SimilarChunksFound(
            source_chunk_id="chunk1",
            result_count=5,
            latency_ms=30,
            excluded_same_document=True,
        )

        assert event.source_chunk_id == "chunk1"
        assert event.result_count == 5
        assert event.excluded_same_document is True


class TestSearchIndexUpdated:
    """Tests for SearchIndexUpdated event."""

    def test_create_event(self):
        """Test creating index update event."""
        event = SearchIndexUpdated(
            index_type="bm25",
            document_count=100,
            operation="add",
            latency_ms=500,
        )

        assert event.index_type == "bm25"
        assert event.document_count == 100
        assert event.operation == "add"


class TestSearchSuggestionsGenerated:
    """Tests for SearchSuggestionsGenerated event."""

    def test_create_event(self):
        """Test creating suggestions event."""
        event = SearchSuggestionsGenerated(
            query_prefix="how to",
            suggestion_count=5,
            source="history",
        )

        assert event.query_prefix == "how to"
        assert event.suggestion_count == 5
        assert event.source == "history"
