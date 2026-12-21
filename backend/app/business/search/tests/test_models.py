"""
Tests for Search module models.

Tests SearchHistory and SavedSearch SQLAlchemy models.
"""

import pytest
from datetime import datetime, timedelta

from app.business.search.models import SearchHistory, SavedSearch


class TestSearchHistory:
    """Tests for SearchHistory model."""

    def test_create_search_history(self, db_session):
        """Test creating a search history record."""
        history = SearchHistory(
            org_id="org1",
            created_by_id="user1",
            query="test query",
            search_type="hybrid",
            result_count=10,
            top_document_ids=["doc1", "doc2"],
            latency_ms=150,
        )
        db_session.add(history)
        db_session.commit()

        assert history.id is not None
        assert history.query == "test query"
        assert history.search_type == "hybrid"
        assert history.result_count == 10
        assert history.latency_ms == 150
        assert history.created_at is not None

    def test_search_history_with_all_fields(self, db_session):
        """Test search history with all optional fields."""
        history = SearchHistory(
            org_id="org1",
            created_by_id="user1",
            query="test query",
            search_type="semantic",
            result_count=5,
            top_document_ids=["doc1"],
            latency_ms=200,
            embedding_latency_ms=50,
            search_latency_ms=100,
            rerank_latency_ms=50,
            filters_json={"file_types": ["pdf"]},
            document_ids=["doc1", "doc2"],
            collection_ids=["col1"],
            rerank_enabled=True,
            reranker_type="remote",
            min_score=0.5,
            max_score=0.9,
            avg_score=0.7,
        )
        db_session.add(history)
        db_session.commit()

        assert history.embedding_latency_ms == 50
        assert history.search_latency_ms == 100
        assert history.rerank_latency_ms == 50
        assert history.filters_json == {"file_types": ["pdf"]}
        assert history.rerank_enabled is True

    def test_record_feedback(self, db_session):
        """Test recording feedback on search history."""
        history = SearchHistory(
            org_id="org1",
            created_by_id="user1",
            query="test query",
            search_type="hybrid",
            result_count=10,
            top_document_ids=["doc1"],
            latency_ms=100,
        )
        db_session.add(history)
        db_session.commit()

        # Record feedback
        history.record_feedback(clicked_index=2, helpful=True)
        db_session.commit()

        assert history.clicked_result_index == 2
        assert history.result_helpful is True
        assert history.feedback_at is not None

    def test_record_partial_feedback(self, db_session):
        """Test recording partial feedback."""
        history = SearchHistory(
            org_id="org1",
            created_by_id="user1",
            query="test query",
            search_type="hybrid",
            result_count=10,
            top_document_ids=["doc1"],
            latency_ms=100,
        )
        db_session.add(history)
        db_session.commit()

        # Record only click
        history.record_feedback(clicked_index=1)
        db_session.commit()

        assert history.clicked_result_index == 1
        assert history.result_helpful is None

        # Record only helpfulness
        history.record_feedback(helpful=False)
        db_session.commit()

        assert history.clicked_result_index == 1
        assert history.result_helpful is False


class TestSavedSearch:
    """Tests for SavedSearch model."""

    def test_create_saved_search(self, db_session):
        """Test creating a saved search."""
        saved = SavedSearch(
            org_id="org1",
            created_by_id="user1",
            name="My Search",
            query_template="How to {action}?",
            search_type="hybrid",
        )
        db_session.add(saved)
        db_session.commit()

        assert saved.id is not None
        assert saved.name == "My Search"
        assert saved.query_template == "How to {action}?"
        assert saved.search_type == "hybrid"
        assert saved.top_k == 10  # default
        assert saved.rerank_enabled is True  # default
        assert saved.use_count == 0
        assert saved.is_deleted is False

    def test_saved_search_with_all_fields(self, db_session):
        """Test saved search with all fields."""
        saved = SavedSearch(
            org_id="org1",
            created_by_id="user1",
            name="Full Search",
            description="A full search configuration",
            query_template="Find {topic} in {area}",
            search_type="semantic",
            document_ids=["doc1", "doc2"],
            collection_ids=["col1"],
            filters_json={"file_types": ["pdf"]},
            top_k=20,
            rerank_enabled=False,
            semantic_weight=0.8,
            bm25_weight=0.2,
            min_score=0.5,
            is_shared=True,
            shared_with_org=True,
        )
        db_session.add(saved)
        db_session.commit()

        assert saved.description == "A full search configuration"
        assert saved.top_k == 20
        assert saved.semantic_weight == 0.8
        assert saved.is_shared is True

    def test_increment_usage(self, db_session):
        """Test incrementing usage count."""
        saved = SavedSearch(
            org_id="org1",
            created_by_id="user1",
            name="Usage Test",
            query_template="test",
            search_type="hybrid",
        )
        db_session.add(saved)
        db_session.commit()

        assert saved.use_count == 0
        assert saved.last_used_at is None

        # Increment usage
        saved.increment_usage()
        db_session.commit()

        assert saved.use_count == 1
        assert saved.last_used_at is not None

        # Increment again
        saved.increment_usage()
        db_session.commit()

        assert saved.use_count == 2

    def test_render_query(self, db_session):
        """Test rendering query template."""
        saved = SavedSearch(
            org_id="org1",
            created_by_id="user1",
            name="Template Test",
            query_template="How to {action} in {component}?",
            search_type="hybrid",
        )
        db_session.add(saved)
        db_session.commit()

        # Render with variables
        rendered = saved.render_query({
            "action": "configure",
            "component": "database",
        })
        assert rendered == "How to configure in database?"

    def test_render_query_missing_variable(self, db_session):
        """Test rendering with missing variable raises error."""
        saved = SavedSearch(
            org_id="org1",
            created_by_id="user1",
            name="Template Test",
            query_template="How to {action} in {component}?",
            search_type="hybrid",
        )
        db_session.add(saved)
        db_session.commit()

        # Missing variable should raise ValueError
        with pytest.raises(ValueError) as exc_info:
            saved.render_query({"action": "configure"})

        assert "Missing required variable" in str(exc_info.value)

    def test_soft_delete(self, db_session):
        """Test soft delete functionality."""
        saved = SavedSearch(
            org_id="org1",
            created_by_id="user1",
            name="Delete Test",
            query_template="test",
            search_type="hybrid",
        )
        db_session.add(saved)
        db_session.commit()

        assert saved.is_deleted is False
        assert saved.deleted_at is None

        # Soft delete
        saved.soft_delete("user1")
        db_session.commit()

        assert saved.is_deleted is True
        assert saved.deleted_at is not None
        assert saved.deleted_by_id == "user1"

    def test_restore_soft_deleted(self, db_session):
        """Test restoring soft deleted record."""
        saved = SavedSearch(
            org_id="org1",
            created_by_id="user1",
            name="Restore Test",
            query_template="test",
            search_type="hybrid",
        )
        db_session.add(saved)
        db_session.commit()

        # Soft delete then restore
        saved.soft_delete("user1")
        db_session.commit()

        saved.restore()
        db_session.commit()

        assert saved.is_deleted is False
        assert saved.deleted_at is None
        assert saved.deleted_by_id is None
