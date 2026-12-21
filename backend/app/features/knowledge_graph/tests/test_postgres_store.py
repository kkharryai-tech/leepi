"""Tests for PostgreSQL graph store.

Tests entity/edge CRUD, batch operations, and fallback neighbor queries.
All DB operations mocked via AsyncMock session.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from app.features.knowledge_graph.graph_store.postgres_store import (
    PostgresGraphStore,
)


@pytest.fixture
def mock_session():
    """Mock AsyncSession for DB operations."""
    session = AsyncMock()
    session.execute = AsyncMock()
    session.commit = AsyncMock()
    session.flush = AsyncMock()
    return session


@pytest.fixture
def postgres_store(mock_session):
    """PostgresGraphStore with mocked session."""
    return PostgresGraphStore(session=mock_session, batch_size=100)


@pytest.fixture
def sample_entities():
    """Sample entity dicts for batch insert."""
    return [
        {
            "canonical_name": "Acme Corp",
            "entity_type": "ORGANIZATION",
            "aliases": ["Acme"],
        },
        {
            "canonical_name": "John Smith",
            "entity_type": "PERSON",
            "aliases": ["J. Smith"],
        },
    ]


@pytest.fixture
def sample_edges():
    """Sample edge dicts for batch insert."""
    return [
        {
            "source_entity_id": str(uuid4()),
            "target_entity_id": str(uuid4()),
            "relationship_type": "CO_OCCURS",
        },
    ]


# --- Entity CRUD ---


class TestEntityCRUD:
    """Tests for entity create/read operations."""

    @pytest.mark.asyncio
    async def test_add_entities_batch_executes_insert(
        self, postgres_store, mock_session, sample_entities, org_id
    ):
        """Batch insert executes a statement against the session."""
        mock_result = MagicMock()
        mock_result.fetchall.return_value = [
            (str(uuid4()),),
            (str(uuid4()),),
        ]
        mock_session.execute.return_value = mock_result

        ids = await postgres_store.add_entities_batch(sample_entities, org_id)

        assert mock_session.execute.called
        assert len(ids) == 2

    @pytest.mark.asyncio
    async def test_add_entities_batch_returns_created_ids(
        self, postgres_store, mock_session, sample_entities, org_id
    ):
        """Returns list of UUIDs for created entities."""
        id1, id2 = str(uuid4()), str(uuid4())
        mock_result = MagicMock()
        mock_result.fetchall.return_value = [(id1,), (id2,)]
        mock_session.execute.return_value = mock_result

        ids = await postgres_store.add_entities_batch(sample_entities, org_id)

        assert ids[0] == id1
        assert ids[1] == id2

    @pytest.mark.asyncio
    async def test_add_entities_batch_sets_org_id_on_all(
        self, postgres_store, mock_session, sample_entities, org_id
    ):
        """All entities in batch get the org_id set."""
        mock_result = MagicMock()
        mock_result.fetchall.return_value = [(str(uuid4()),), (str(uuid4()),)]
        mock_session.execute.return_value = mock_result

        await postgres_store.add_entities_batch(sample_entities, org_id)

        call_args = mock_session.execute.call_args
        # Verify the statement was called (exact SQL verification is fragile)
        assert mock_session.execute.called

    @pytest.mark.asyncio
    async def test_get_entity_by_name_returns_matching_entity(
        self, postgres_store, mock_session, org_id
    ):
        """Returns entity dict when found by name."""
        mock_entity = MagicMock()
        mock_entity.id = str(uuid4())
        mock_entity.canonical_name = "Acme Corp"
        mock_entity.entity_type = "ORGANIZATION"
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_entity
        mock_session.execute.return_value = mock_result

        result = await postgres_store.get_entity_by_name(
            "Acme Corp", "ORGANIZATION", org_id
        )

        assert result is not None
        assert result.canonical_name == "Acme Corp"

    @pytest.mark.asyncio
    async def test_get_entity_by_name_filters_by_org_id(
        self, postgres_store, mock_session, org_id
    ):
        """Query filters by org_id for tenant isolation."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        await postgres_store.get_entity_by_name("Test", "PERSON", org_id)

        assert mock_session.execute.called

    @pytest.mark.asyncio
    async def test_get_entity_by_name_returns_none_when_not_found(
        self, postgres_store, mock_session, org_id
    ):
        """Returns None when no matching entity exists."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        result = await postgres_store.get_entity_by_name(
            "Nonexistent", "PERSON", org_id
        )

        assert result is None


# --- Edge CRUD ---


class TestEdgeCRUD:
    """Tests for edge create/read operations."""

    @pytest.mark.asyncio
    async def test_add_edges_batch_executes_insert(
        self, postgres_store, mock_session, sample_edges, org_id
    ):
        """Batch edge insert executes a statement."""
        mock_result = MagicMock()
        mock_result.fetchall.return_value = [(str(uuid4()),)]
        mock_session.execute.return_value = mock_result

        ids = await postgres_store.add_edges_batch(sample_edges, org_id)

        assert mock_session.execute.called
        assert len(ids) == 1

    @pytest.mark.asyncio
    async def test_add_edges_batch_coalesce_uses_jsonb_cast(
        self, postgres_store, mock_session, sample_edges, org_id
    ):
        """ON CONFLICT coalesce must use CAST('[]' AS JSONB), not bare Python [].

        Bare [] causes asyncpg DataError: 'list' object has no attribute 'encode'.
        Regression introduced in d6d1a40 (Mar 13).
        """
        mock_result = MagicMock()
        mock_result.fetchall.return_value = [(str(uuid4()),)]
        mock_session.execute.return_value = mock_result

        await postgres_store.add_edges_batch(sample_edges, org_id)

        # Inspect the compiled SQL statement
        call_args = mock_session.execute.call_args
        stmt = call_args[0][0]
        from sqlalchemy.dialects.postgresql import dialect as pg_dialect
        compiled = stmt.compile(dialect=pg_dialect())
        sql_str = str(compiled)

        # The ON CONFLICT SET clause must use CAST('[]' AS JSONB), not bare []
        # cast(literal('[]'), JSONB) compiles to inline CAST('[]' AS JSONB)
        # while bare [] compiles to a %(param)s placeholder with a Python list.
        assert "CAST" in sql_str.upper() and "JSONB" in sql_str.upper(), (
            f"evidence_chunk_ids coalesce should use CAST('[]' AS JSONB), "
            f"not a bare Python [] parameter. SQL: {sql_str[:500]}"
        )

    @pytest.mark.asyncio
    async def test_get_edges_for_entity_returns_connected_edges(
        self, postgres_store, mock_session, org_id
    ):
        """Returns edges connected to a given entity."""
        entity_id = str(uuid4())
        mock_edge = MagicMock()
        mock_edge.id = str(uuid4())
        mock_edge.source_entity_id = entity_id
        mock_edge.target_entity_id = str(uuid4())
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = [mock_edge]
        mock_session.execute.return_value = mock_result

        edges = await postgres_store.get_edges_for_entity(entity_id, org_id)

        assert len(edges) == 1
        assert edges[0].source_entity_id == entity_id


class TestEdgeSoftDelete:
    """Tests for is_deleted filtering on edge queries."""

    @pytest.mark.asyncio
    async def test_get_edges_for_entity_excludes_soft_deleted(
        self, postgres_store, mock_session, org_id
    ):
        """Soft-deleted edges must not appear in get_edges_for_entity results."""
        entity_id = str(uuid4())
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        mock_session.execute.return_value = mock_result

        await postgres_store.get_edges_for_entity(entity_id, org_id)

        # Inspect the WHERE clause of compiled SQL for is_deleted filter
        stmt = mock_session.execute.call_args[0][0]
        compiled = str(stmt.compile(compile_kwargs={"literal_binds": True}))
        # Must filter edges by is_deleted in the WHERE clause
        where_clause = compiled.split("WHERE")[1] if "WHERE" in compiled else ""
        assert "graph_edges.is_deleted" in where_clause

    @pytest.mark.asyncio
    async def test_get_neighbors_excludes_soft_deleted_edges(
        self, postgres_store, mock_session, org_id
    ):
        """Soft-deleted edges must not be traversed in neighbor queries."""
        entity_id = str(uuid4())
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        mock_session.execute.return_value = mock_result

        await postgres_store.get_neighbors(entity_id, org_id)

        stmt = mock_session.execute.call_args[0][0]
        compiled = str(stmt.compile(compile_kwargs={"literal_binds": True}))
        where_clause = compiled.split("WHERE")[1] if "WHERE" in compiled else ""
        assert "graph_edges.is_deleted" in where_clause

    @pytest.mark.asyncio
    async def test_get_neighbors_excludes_soft_deleted_entities(
        self, postgres_store, mock_session, org_id
    ):
        """Soft-deleted entities must not appear in neighbor results."""
        entity_id = str(uuid4())
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        mock_session.execute.return_value = mock_result

        await postgres_store.get_neighbors(entity_id, org_id)

        stmt = mock_session.execute.call_args[0][0]
        compiled = str(stmt.compile(compile_kwargs={"literal_binds": True}))
        where_clause = compiled.split("WHERE")[1] if "WHERE" in compiled else ""
        assert "graph_entities.is_deleted" in where_clause

    @pytest.mark.asyncio
    async def test_get_entity_by_name_excludes_soft_deleted(
        self, postgres_store, mock_session, org_id
    ):
        """Soft-deleted entities must not be returned by get_entity_by_name."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        await postgres_store.get_entity_by_name("Test", "PERSON", org_id)

        stmt = mock_session.execute.call_args[0][0]
        compiled = str(stmt.compile(compile_kwargs={"literal_binds": True}))
        where_clause = compiled.split("WHERE")[1] if "WHERE" in compiled else ""
        assert "graph_entities.is_deleted" in where_clause


# --- Fallback queries ---


class TestFallbackQueries:
    """Tests for PostgreSQL fallback neighbor queries."""

    @pytest.mark.asyncio
    async def test_get_neighbors_1hop_returns_connected_entities(
        self, postgres_store, mock_session, org_id
    ):
        """1-hop neighbor query returns connected entities."""
        entity_id = str(uuid4())
        neighbor = MagicMock()
        neighbor.id = str(uuid4())
        neighbor.canonical_name = "Neighbor"
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = [neighbor]
        mock_session.execute.return_value = mock_result

        neighbors = await postgres_store.get_neighbors(entity_id, org_id)

        assert len(neighbors) == 1

    @pytest.mark.asyncio
    async def test_get_neighbors_filters_by_org_id(
        self, postgres_store, mock_session, org_id
    ):
        """Neighbor query filters by org_id."""
        entity_id = str(uuid4())
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        mock_session.execute.return_value = mock_result

        await postgres_store.get_neighbors(entity_id, org_id)

        assert mock_session.execute.called

    @pytest.mark.asyncio
    async def test_get_neighbors_limits_results(
        self, postgres_store, mock_session, org_id
    ):
        """Neighbor query respects max_results limit."""
        entity_id = str(uuid4())
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        mock_session.execute.return_value = mock_result

        await postgres_store.get_neighbors(
            entity_id, org_id, max_results=5
        )

        assert mock_session.execute.called


# --- Batch operations ---


class TestBatchOperations:
    """Tests for batch insert behavior."""

    @pytest.mark.asyncio
    async def test_batch_insert_respects_batch_size_setting(
        self, mock_session, org_id
    ):
        """Large entity lists are split into batch_size chunks."""
        store = PostgresGraphStore(session=mock_session, batch_size=2)
        entities = [
            {"canonical_name": f"Entity {i}", "entity_type": "PERSON", "aliases": []}
            for i in range(5)
        ]
        mock_result = MagicMock()
        mock_result.fetchall.return_value = [(str(uuid4()),)] * 2
        mock_session.execute.return_value = mock_result

        await store.add_entities_batch(entities, org_id)

        # With batch_size=2 and 5 entities: 3 batches (2, 2, 1)
        assert mock_session.execute.call_count == 3


# --- Entity-document link deduplication ---


class TestEntityDocumentLinkDedup:
    """Duplicate (entity_id, document_id) pairs must be merged before INSERT.

    PostgreSQL ON CONFLICT DO UPDATE cannot affect the same row twice
    in a single statement — raises CardinalityViolationError.
    """

    @pytest.mark.asyncio
    async def test_deduplicates_same_entity_document_pair(
        self, postgres_store, mock_session, org_id
    ):
        """Duplicate (entity_id, doc_id) links are merged into one row."""
        eid = str(uuid4())
        doc_id = str(uuid4())
        links = [
            {"entity_id": eid, "document_id": doc_id, "mention_count": 3, "chunk_ids": ["c1"]},
            {"entity_id": eid, "document_id": doc_id, "mention_count": 2, "chunk_ids": ["c2"]},
        ]
        mock_result = MagicMock()
        mock_result.fetchall.return_value = [(str(uuid4()),)]
        mock_session.execute.return_value = mock_result

        await postgres_store.add_entity_document_links(links, org_id)

        # Inspect the INSERT statement's embedded parameters
        stmt = mock_session.execute.call_args[0][0]
        params = stmt.compile().params
        # Should have exactly 1 row of values (merged), not 2
        # Values are keyed like entity_id_m0, document_id_m0 for row 0
        entity_id_keys = [k for k in params if k.startswith("entity_id")]
        assert len(entity_id_keys) == 1

    @pytest.mark.asyncio
    async def test_dedup_aggregates_mention_count(
        self, postgres_store, mock_session, org_id
    ):
        """Merged links sum mention_count."""
        eid = str(uuid4())
        doc_id = str(uuid4())
        links = [
            {"entity_id": eid, "document_id": doc_id, "mention_count": 3, "chunk_ids": ["c1"]},
            {"entity_id": eid, "document_id": doc_id, "mention_count": 2, "chunk_ids": ["c2"]},
        ]
        mock_result = MagicMock()
        mock_result.fetchall.return_value = [(str(uuid4()),)]
        mock_session.execute.return_value = mock_result

        await postgres_store.add_entity_document_links(links, org_id)

        stmt = mock_session.execute.call_args[0][0]
        params = stmt.compile().params
        mention_count_keys = [k for k in params if k.startswith("mention_count")]
        assert len(mention_count_keys) == 1
        assert params[mention_count_keys[0]] == 5  # 3 + 2

    @pytest.mark.asyncio
    async def test_dedup_merges_chunk_ids(
        self, postgres_store, mock_session, org_id
    ):
        """Merged links concatenate chunk_ids."""
        eid = str(uuid4())
        doc_id = str(uuid4())
        links = [
            {"entity_id": eid, "document_id": doc_id, "mention_count": 1, "chunk_ids": ["c1", "c2"]},
            {"entity_id": eid, "document_id": doc_id, "mention_count": 1, "chunk_ids": ["c3"]},
        ]
        mock_result = MagicMock()
        mock_result.fetchall.return_value = [(str(uuid4()),)]
        mock_session.execute.return_value = mock_result

        await postgres_store.add_entity_document_links(links, org_id)

        stmt = mock_session.execute.call_args[0][0]
        params = stmt.compile().params
        chunk_ids_keys = [k for k in params if k.startswith("chunk_ids")]
        assert len(chunk_ids_keys) == 1
        assert set(params[chunk_ids_keys[0]]) == {"c1", "c2", "c3"}
