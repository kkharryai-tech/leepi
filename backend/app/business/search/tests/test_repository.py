"""
Tests for Search module repositories.

Tests SearchHistoryRepository and SavedSearchRepository.
"""

import pytest
from datetime import datetime, timedelta

from app.business.search.repository import (
    SearchHistoryRepository,
    SavedSearchRepository,
)
from app.business.search.schemas import SavedSearchCreate, SavedSearchUpdate, SearchType


class TestSearchHistoryRepository:
    """Tests for SearchHistoryRepository."""

    def test_create_history(self, history_repo, db_session):
        """Test creating search history."""
        history = history_repo.create(
            org_id="org1",
            user_id="user1",
            query="test query",
            search_type="hybrid",
            result_count=10,
            top_document_ids=["doc1", "doc2"],
            latency_ms=150,
        )
        db_session.commit()

        assert history.id is not None
        assert history.query == "test query"
        assert history.result_count == 10

    def test_create_history_with_all_fields(self, history_repo, db_session):
        """Test creating history with all fields."""
        history = history_repo.create(
            org_id="org1",
            user_id="user1",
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
        db_session.commit()

        assert history.embedding_latency_ms == 50
        assert history.rerank_enabled is True

    def test_get_by_id(self, history_repo, db_session):
        """Test getting history by ID."""
        created = history_repo.create(
            org_id="org1",
            user_id="user1",
            query="test",
            search_type="hybrid",
            result_count=5,
            top_document_ids=["doc1"],
            latency_ms=100,
        )
        db_session.commit()

        found = history_repo.get_by_id(created.id, "org1")
        assert found is not None
        assert found.id == created.id

    def test_get_by_id_wrong_org(self, history_repo, db_session):
        """Test getting history with wrong org ID."""
        created = history_repo.create(
            org_id="org1",
            user_id="user1",
            query="test",
            search_type="hybrid",
            result_count=5,
            top_document_ids=["doc1"],
            latency_ms=100,
        )
        db_session.commit()

        found = history_repo.get_by_id(created.id, "org2")
        assert found is None

    def test_get_user_history(self, history_repo, db_session):
        """Test getting user history with pagination."""
        # Create 15 history records
        for i in range(15):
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

        # Get first page
        items, total = history_repo.get_user_history(
            user_id="user1",
            org_id="org1",
            page=1,
            page_size=10,
        )

        assert len(items) == 10
        assert total == 15

        # Get second page
        items, total = history_repo.get_user_history(
            user_id="user1",
            org_id="org1",
            page=2,
            page_size=10,
        )

        assert len(items) == 5
        assert total == 15

    def test_get_user_history_filter_by_type(self, history_repo, db_session):
        """Test filtering history by search type."""
        history_repo.create(
            org_id="org1",
            user_id="user1",
            query="semantic query",
            search_type="semantic",
            result_count=5,
            top_document_ids=["doc1"],
            latency_ms=100,
        )
        history_repo.create(
            org_id="org1",
            user_id="user1",
            query="hybrid query",
            search_type="hybrid",
            result_count=5,
            top_document_ids=["doc1"],
            latency_ms=100,
        )
        db_session.commit()

        items, total = history_repo.get_user_history(
            user_id="user1",
            org_id="org1",
            search_type="semantic",
        )

        assert len(items) == 1
        assert items[0].search_type == "semantic"

    def test_update_feedback(self, history_repo, db_session):
        """Test updating feedback."""
        created = history_repo.create(
            org_id="org1",
            user_id="user1",
            query="test",
            search_type="hybrid",
            result_count=5,
            top_document_ids=["doc1"],
            latency_ms=100,
        )
        db_session.commit()

        updated = history_repo.update_feedback(
            history_id=created.id,
            org_id="org1",
            clicked_result_index=2,
            result_helpful=True,
        )
        db_session.commit()

        assert updated is not None
        assert updated.clicked_result_index == 2
        assert updated.result_helpful is True

    def test_delete_user_history(self, history_repo, db_session):
        """Test deleting user history."""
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

        deleted_count = history_repo.delete_user_history(
            user_id="user1",
            org_id="org1",
        )
        db_session.commit()

        assert deleted_count == 5

        items, total = history_repo.get_user_history(
            user_id="user1",
            org_id="org1",
        )
        assert total == 0

    def test_get_stats(self, history_repo, db_session):
        """Test getting search statistics."""
        # Create some history
        for i in range(10):
            history = history_repo.create(
                org_id="org1",
                user_id="user1",
                query="test query",
                search_type="hybrid" if i % 2 == 0 else "semantic",
                result_count=10 - i,
                top_document_ids=["doc1"],
                latency_ms=100 + i * 10,
            )
        db_session.commit()

        stats = history_repo.get_stats(org_id="org1", days=30)

        assert stats["total_searches"] == 10
        assert stats["avg_latency_ms"] > 0
        assert len(stats["popular_queries"]) > 0
        assert len(stats["search_type_distribution"]) > 0

    def test_get_suggestions_from_history(self, history_repo, db_session):
        """Test getting suggestions from history."""
        history_repo.create(
            org_id="org1",
            user_id="user1",
            query="how to configure auth",
            search_type="hybrid",
            result_count=5,
            top_document_ids=["doc1"],
            latency_ms=100,
        )
        history_repo.create(
            org_id="org1",
            user_id="user1",
            query="how to configure database",
            search_type="hybrid",
            result_count=5,
            top_document_ids=["doc1"],
            latency_ms=100,
        )
        db_session.commit()

        suggestions = history_repo.get_suggestions_from_history(
            user_id="user1",
            org_id="org1",
            query_prefix="how to",
            limit=5,
        )

        assert len(suggestions) == 2
        assert all(s.startswith("how to") for s in suggestions)


class TestSavedSearchRepository:
    """Tests for SavedSearchRepository."""

    def test_create_saved_search(self, saved_search_repo, db_session):
        """Test creating a saved search."""
        data = SavedSearchCreate(
            name="My Search",
            query_template="How to {action}?",
            search_type=SearchType.HYBRID,
        )

        saved = saved_search_repo.create(
            org_id="org1",
            user_id="user1",
            data=data,
        )
        db_session.commit()

        assert saved.id is not None
        assert saved.name == "My Search"
        assert saved.query_template == "How to {action}?"

    def test_get_by_id(self, saved_search_repo, db_session):
        """Test getting saved search by ID."""
        data = SavedSearchCreate(
            name="Test",
            query_template="test",
        )
        created = saved_search_repo.create(
            org_id="org1",
            user_id="user1",
            data=data,
        )
        db_session.commit()

        found = saved_search_repo.get_by_id(created.id, "org1")
        assert found is not None
        assert found.id == created.id

    def test_get_by_id_excludes_deleted(self, saved_search_repo, db_session):
        """Test that get_by_id excludes soft-deleted records."""
        data = SavedSearchCreate(
            name="Test",
            query_template="test",
        )
        created = saved_search_repo.create(
            org_id="org1",
            user_id="user1",
            data=data,
        )
        db_session.commit()

        # Soft delete
        saved_search_repo.delete(created.id, "user1", "org1")
        db_session.commit()

        # Should not find deleted
        found = saved_search_repo.get_by_id(created.id, "org1")
        assert found is None

    def test_get_by_name(self, saved_search_repo, db_session):
        """Test getting saved search by name."""
        data = SavedSearchCreate(
            name="Unique Name",
            query_template="test",
        )
        saved_search_repo.create(
            org_id="org1",
            user_id="user1",
            data=data,
        )
        db_session.commit()

        found = saved_search_repo.get_by_name("Unique Name", "user1", "org1")
        assert found is not None
        assert found.name == "Unique Name"

    def test_list_for_user(self, saved_search_repo, db_session):
        """Test listing saved searches for user."""
        # Create some saved searches
        for i in range(3):
            data = SavedSearchCreate(
                name=f"Search {i}",
                query_template=f"query {i}",
            )
            saved_search_repo.create(
                org_id="org1",
                user_id="user1",
                data=data,
            )

        # Create one for another user
        data = SavedSearchCreate(
            name="Other User",
            query_template="other",
        )
        saved_search_repo.create(
            org_id="org1",
            user_id="user2",
            data=data,
        )
        db_session.commit()

        # List for user1 (excluding shared)
        searches = saved_search_repo.list_for_user(
            user_id="user1",
            org_id="org1",
            include_shared=False,
        )

        assert len(searches) == 3

    def test_list_includes_shared(self, saved_search_repo, db_session):
        """Test that list includes shared searches."""
        # Create own search
        data = SavedSearchCreate(
            name="Own Search",
            query_template="own",
        )
        saved_search_repo.create(
            org_id="org1",
            user_id="user1",
            data=data,
        )

        # Create shared search from another user
        data = SavedSearchCreate(
            name="Shared Search",
            query_template="shared",
            is_shared=True,
        )
        saved_search_repo.create(
            org_id="org1",
            user_id="user2",
            data=data,
        )
        db_session.commit()

        # List including shared
        searches = saved_search_repo.list_for_user(
            user_id="user1",
            org_id="org1",
            include_shared=True,
        )

        assert len(searches) == 2

    def test_update_saved_search(self, saved_search_repo, db_session):
        """Test updating a saved search."""
        data = SavedSearchCreate(
            name="Original",
            query_template="original",
        )
        created = saved_search_repo.create(
            org_id="org1",
            user_id="user1",
            data=data,
        )
        db_session.commit()

        update_data = SavedSearchUpdate(
            name="Updated",
            top_k=20,
        )
        updated = saved_search_repo.update(created.id, "org1", update_data)
        db_session.commit()

        assert updated is not None
        assert updated.name == "Updated"
        assert updated.top_k == 20
        assert updated.query_template == "original"  # Not changed

    def test_delete_saved_search(self, saved_search_repo, db_session):
        """Test soft deleting a saved search."""
        data = SavedSearchCreate(
            name="To Delete",
            query_template="delete me",
        )
        created = saved_search_repo.create(
            org_id="org1",
            user_id="user1",
            data=data,
        )
        db_session.commit()

        success = saved_search_repo.delete(created.id, "user1", "org1")
        db_session.commit()

        assert success is True

        # Verify it's soft deleted
        found = saved_search_repo.get_by_id(created.id, "org1")
        assert found is None

    def test_increment_usage(self, saved_search_repo, db_session):
        """Test incrementing usage count."""
        data = SavedSearchCreate(
            name="Usage Test",
            query_template="test",
        )
        created = saved_search_repo.create(
            org_id="org1",
            user_id="user1",
            data=data,
        )
        db_session.commit()

        assert created.use_count == 0

        updated = saved_search_repo.increment_usage(created.id, "org1")
        db_session.commit()

        assert updated.use_count == 1
        assert updated.last_used_at is not None
