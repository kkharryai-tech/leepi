"""Tests for KnowledgeGraphRepository.

Tests soft-delete filtering, pagination, and query correctness.
All DB operations mocked via AsyncMock session.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from app.features.knowledge_graph.repository import KnowledgeGraphRepository


@pytest.fixture
def mock_session():
    """Mock AsyncSession with default result."""
    session = AsyncMock()
    mock_result = MagicMock()
    mock_result.scalar.return_value = 0
    mock_result.scalar_one_or_none.return_value = None
    mock_result.scalars.return_value = MagicMock(all=MagicMock(return_value=[]))
    mock_result.fetchall.return_value = []
    session.execute = AsyncMock(return_value=mock_result)
    return session


class TestSoftDeleteFilters:
    """Every repository query on soft-deletable models must filter is_deleted."""

    @pytest.mark.asyncio
    async def test_get_edge_count_excludes_deleted(self, mock_session, org_id):
        """get_edge_count must filter is_deleted == False."""
        repo = KnowledgeGraphRepository(mock_session)
        await repo.get_edge_count(org_id)

        stmt = mock_session.execute.call_args[0][0]
        compiled = str(stmt.compile(compile_kwargs={"literal_binds": True}))
        assert "is_deleted" in compiled

    @pytest.mark.asyncio
    async def test_get_entity_documents_excludes_deleted(
        self, mock_session, org_id
    ):
        """get_entity_documents must filter is_deleted == False."""
        repo = KnowledgeGraphRepository(mock_session)
        await repo.get_entity_documents("e1", org_id)

        stmt = mock_session.execute.call_args[0][0]
        compiled = str(stmt.compile(compile_kwargs={"literal_binds": True}))
        assert "is_deleted" in compiled

    @pytest.mark.asyncio
    async def test_get_chunk_ids_excludes_deleted_links(
        self, mock_session, org_id
    ):
        """get_chunk_ids_for_entities must filter is_deleted == False."""
        repo = KnowledgeGraphRepository(mock_session)
        await repo.get_chunk_ids_for_entities(["e1"], org_id)

        stmt = mock_session.execute.call_args[0][0]
        compiled = str(stmt.compile(compile_kwargs={"literal_binds": True}))
        assert "is_deleted" in compiled


class TestNeo4jSyncQueries:
    """Repository methods used by the decoupled Neo4j sync task."""

    @pytest.mark.asyncio
    async def test_list_links_for_document_filters_by_doc_and_org(
        self, mock_session, org_id
    ):
        """list_links_for_document returns entity-doc links for a document."""
        repo = KnowledgeGraphRepository(mock_session)
        doc_id = "doc-123"
        await repo.list_links_for_document(doc_id, org_id)

        stmt = mock_session.execute.call_args[0][0]
        compiled = str(stmt.compile(compile_kwargs={"literal_binds": True}))
        assert "document_id" in compiled
        assert "is_deleted" in compiled

    @pytest.mark.asyncio
    async def test_list_links_for_document_returns_list(
        self, mock_session, org_id
    ):
        """Returns list of GraphEntityDocument objects."""
        repo = KnowledgeGraphRepository(mock_session)
        result = await repo.list_links_for_document("doc-123", org_id)
        assert isinstance(result, list)


class TestListEdgesForEntities:
    """list_edges_for_entities must use OR logic (not AND) for entity_ids."""

    @pytest.mark.asyncio
    async def test_uses_or_not_and_between_source_target(self, mock_session, org_id):
        """SQL must use OR (not AND) between source/target IN clauses."""
        repo = KnowledgeGraphRepository(mock_session)
        await repo.list_edges_for_entities(["e1", "e2"], org_id)

        stmt = mock_session.execute.call_args[0][0]
        compiled = str(stmt.compile(compile_kwargs={"literal_binds": True}))
        upper = compiled.upper()
        # The OR must appear in the WHERE clause (not just in column names)
        # SQLAlchemy or_() wraps as: (source IN (...) OR target IN (...))
        assert " OR " in upper, f"Expected OR in SQL: {compiled}"
        assert "is_deleted" in compiled

    @pytest.mark.asyncio
    async def test_returns_edges_where_only_source_in_set(self, mock_session, org_id):
        """Edge A→C returned when only A is in entity_ids (C is external)."""
        edge = MagicMock()
        edge.source_entity_id = "entity-A"
        edge.target_entity_id = "entity-C"

        mock_result = MagicMock()
        mock_result.scalars.return_value = MagicMock(
            all=MagicMock(return_value=[edge])
        )
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = KnowledgeGraphRepository(mock_session)
        result = await repo.list_edges_for_entities(["entity-A", "entity-B"], org_id)

        stmt = mock_session.execute.call_args[0][0]
        compiled = str(stmt.compile(compile_kwargs={"literal_binds": True}))
        assert " OR " in compiled.upper(), f"Expected OR in SQL: {compiled}"
        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_empty_entity_ids_returns_empty(self, mock_session, org_id):
        """Empty entity_ids should short-circuit to empty list."""
        repo = KnowledgeGraphRepository(mock_session)
        result = await repo.list_edges_for_entities([], org_id)
        assert result == []
        mock_session.execute.assert_not_called()


class TestGetEntitiesByIds:
    """Batch entity loader for external entity resolution."""

    @pytest.mark.asyncio
    async def test_returns_entities_matching_ids(self, mock_session, org_id):
        """Queries entities by ID list with tenant isolation."""
        repo = KnowledgeGraphRepository(mock_session)
        await repo.get_entities_by_ids(["e1", "e2"], org_id)

        stmt = mock_session.execute.call_args[0][0]
        compiled = str(stmt.compile(compile_kwargs={"literal_binds": True}))
        assert "is_deleted" in compiled
        assert "org_id" in compiled

    @pytest.mark.asyncio
    async def test_empty_ids_returns_empty(self, mock_session, org_id):
        """Empty IDs should short-circuit."""
        repo = KnowledgeGraphRepository(mock_session)
        result = await repo.get_entities_by_ids([], org_id)
        assert result == []
        mock_session.execute.assert_not_called()


class TestGetOrgEntityFrequencies:
    """Org-wide entity frequency loader for correct PMI computation."""

    @pytest.mark.asyncio
    async def test_returns_summed_mention_counts(self, mock_session, org_id):
        """Returns {entity_id: total_mention_count} across all documents."""
        mock_result = MagicMock()
        mock_result.all.return_value = [("e1", 150), ("e2", 30)]
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = KnowledgeGraphRepository(mock_session)
        result = await repo.get_org_entity_frequencies(["e1", "e2"], org_id)

        assert result == {"e1": 150, "e2": 30}
        stmt = mock_session.execute.call_args[0][0]
        compiled = str(stmt.compile(compile_kwargs={"literal_binds": True}))
        assert "is_deleted" in compiled
        assert "org_id" in compiled

    @pytest.mark.asyncio
    async def test_empty_ids_returns_empty(self, mock_session, org_id):
        """Empty entity_ids should short-circuit."""
        repo = KnowledgeGraphRepository(mock_session)
        result = await repo.get_org_entity_frequencies([], org_id)
        assert result == {}
        mock_session.execute.assert_not_called()
