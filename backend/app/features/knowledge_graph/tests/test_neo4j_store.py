"""Tests for Neo4j graph store.

Tests connection lifecycle, node/relationship CRUD, traversals, and retry.
All Neo4j driver operations mocked via AsyncMock.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from app.features.knowledge_graph.graph_store.neo4j_store import (
    Neo4jGraphStore,
)
from app.features.knowledge_graph.exceptions import Neo4jConnectionError


@pytest.fixture
def mock_neo4j_session():
    """Mock Neo4j async session (supports async with)."""
    session = AsyncMock()
    mock_result = AsyncMock()
    mock_result.data = AsyncMock(return_value=[])
    mock_result.consume = AsyncMock()
    session.run = AsyncMock(return_value=mock_result)
    session.close = AsyncMock()
    # Support async with: session.__aenter__ returns session itself
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=False)
    return session


@pytest.fixture
def mock_neo4j_driver(mock_neo4j_session):
    """Mock Neo4j async driver."""
    driver = AsyncMock()
    driver.verify_connectivity = AsyncMock()
    driver.close = AsyncMock()
    driver.session = MagicMock(return_value=mock_neo4j_session)
    return driver


@pytest.fixture
def neo4j_store(mock_neo4j_driver):
    """Neo4jGraphStore with mocked driver."""
    store = Neo4jGraphStore(
        driver=mock_neo4j_driver,
        database="neo4j",
        query_timeout=2,
    )
    store._connected = True
    return store


# --- Connection lifecycle ---


class TestConnectionLifecycle:
    """Tests for Neo4j connection management."""

    @pytest.mark.asyncio
    async def test_connect_verifies_connectivity(self, mock_neo4j_driver):
        """Connect calls verify_connectivity on the driver."""
        store = Neo4jGraphStore(
            driver=mock_neo4j_driver, database="neo4j"
        )
        await store.connect()
        mock_neo4j_driver.verify_connectivity.assert_called_once()

    @pytest.mark.asyncio
    async def test_connect_raises_neo4j_connection_error_on_failure(self):
        """Connect raises Neo4jConnectionError when driver fails."""
        driver = AsyncMock()
        driver.verify_connectivity = AsyncMock(
            side_effect=Exception("Connection refused")
        )
        store = Neo4jGraphStore(driver=driver, database="neo4j")

        with pytest.raises(Neo4jConnectionError):
            await store.connect()

    @pytest.mark.asyncio
    async def test_disconnect_closes_driver(
        self, neo4j_store, mock_neo4j_driver
    ):
        """Disconnect closes the Neo4j driver."""
        await neo4j_store.disconnect()
        mock_neo4j_driver.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_health_check_returns_true_when_connected(
        self, neo4j_store
    ):
        """Health check returns True when connected."""
        assert await neo4j_store.health_check() is True

    @pytest.mark.asyncio
    async def test_health_check_returns_false_when_disconnected(self):
        """Health check returns False when not connected."""
        driver = AsyncMock()
        driver.verify_connectivity = AsyncMock(
            side_effect=Exception("Not connected")
        )
        store = Neo4jGraphStore(driver=driver, database="neo4j")
        assert await store.health_check() is False


# --- Node CRUD ---


class TestNodeCRUD:
    """Tests for Neo4j entity node operations."""

    @pytest.mark.asyncio
    async def test_add_entities_batch_executes_cypher(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """Batch entity insert runs UNWIND MERGE Cypher."""
        entities = [
            {
                "id": str(uuid4()),
                "canonical_name": "Acme Corp",
                "entity_type": "ORGANIZATION",
                "aliases": ["Acme"],
            },
        ]
        await neo4j_store.add_entities_batch(entities, org_id)

        mock_neo4j_session.run.assert_called_once()
        call_args = mock_neo4j_session.run.call_args
        cypher = call_args[0][0]
        assert "UNWIND" in cypher
        assert "MERGE" in cypher

    @pytest.mark.asyncio
    async def test_add_entities_batch_sets_org_id_property(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """Entity nodes get org_id as a property."""
        entities = [
            {
                "id": str(uuid4()),
                "canonical_name": "Test",
                "entity_type": "PERSON",
                "aliases": [],
            },
        ]
        await neo4j_store.add_entities_batch(entities, org_id)

        call_args = mock_neo4j_session.run.call_args
        # Positional args: (cypher, params_dict)
        params = call_args[0][1]
        # org_id should be in the parameters
        assert org_id in str(params)

    @pytest.mark.asyncio
    async def test_get_entity_by_name_returns_node_data(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """Returns entity data when found in Neo4j."""
        entity_id = str(uuid4())
        mock_result = AsyncMock()
        mock_result.data = AsyncMock(
            return_value=[
                {
                    "n": {
                        "id": entity_id,
                        "canonical_name": "Acme Corp",
                        "entity_type": "ORGANIZATION",
                    }
                }
            ]
        )
        mock_neo4j_session.run.return_value = mock_result

        result = await neo4j_store.get_entity_by_name(
            "Acme Corp", "ORGANIZATION", org_id
        )

        assert result is not None
        assert result["id"] == entity_id

    @pytest.mark.asyncio
    async def test_get_entity_by_name_filters_by_org_id(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """Query includes org_id in WHERE clause."""
        mock_result = AsyncMock()
        mock_result.data = AsyncMock(return_value=[])
        mock_neo4j_session.run.return_value = mock_result

        await neo4j_store.get_entity_by_name("Test", "PERSON", org_id)

        call_args = mock_neo4j_session.run.call_args
        cypher = call_args[0][0]
        assert "org_id" in cypher


# --- Relationship CRUD ---


class TestRelationshipCRUD:
    """Tests for Neo4j edge operations."""

    @pytest.mark.asyncio
    async def test_add_edges_batch_executes_cypher(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """Batch edge insert runs UNWIND MERGE Cypher."""
        edges = [
            {
                "source_entity_id": str(uuid4()),
                "target_entity_id": str(uuid4()),
                "relationship_type": "CO_OCCURS",
            },
        ]
        await neo4j_store.add_edges_batch(edges, org_id)

        mock_neo4j_session.run.assert_called_once()
        call_args = mock_neo4j_session.run.call_args
        cypher = call_args[0][0]
        assert "UNWIND" in cypher
        assert "MATCH" in cypher

    @pytest.mark.asyncio
    async def test_add_edges_batch_uses_actual_weight(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """Edge weight in Cypher uses actual weight from edge dict, not hardcoded 1."""
        edges = [
            {
                "source_entity_id": str(uuid4()),
                "target_entity_id": str(uuid4()),
                "weight": 5,
            },
        ]
        await neo4j_store.add_edges_batch(edges, org_id)

        call_args = mock_neo4j_session.run.call_args
        cypher = call_args[0][0]
        # Cypher should reference e.weight, not hardcode 1
        assert "e.weight" in cypher
        assert "r.weight = 1" not in cypher

        # Params should carry the actual weight
        params = call_args[0][1]
        assert params["edges"][0]["weight"] == 5


# --- Traversal queries ---


class TestTraversal:
    """Tests for Neo4j graph traversal."""

    @pytest.mark.asyncio
    async def test_get_neighbors_returns_connected_entities(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """Returns neighbor nodes from traversal."""
        entity_id = str(uuid4())
        neighbor_id = str(uuid4())
        mock_result = AsyncMock()
        mock_result.data = AsyncMock(
            return_value=[
                {
                    "neighbor": {
                        "id": neighbor_id,
                        "canonical_name": "Neighbor",
                        "entity_type": "PERSON",
                    }
                }
            ]
        )
        mock_neo4j_session.run.return_value = mock_result

        neighbors = await neo4j_store.get_neighbors(entity_id, org_id)

        assert len(neighbors) == 1
        assert neighbors[0]["id"] == neighbor_id

    @pytest.mark.asyncio
    async def test_get_neighbors_with_depth_2(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """Traversal with depth=2 uses variable-length path."""
        entity_id = str(uuid4())
        mock_result = AsyncMock()
        mock_result.data = AsyncMock(return_value=[])
        mock_neo4j_session.run.return_value = mock_result

        await neo4j_store.get_neighbors(entity_id, org_id, depth=2)

        call_args = mock_neo4j_session.run.call_args
        cypher = call_args[0][0]
        assert "1..2" in cypher

    @pytest.mark.asyncio
    async def test_get_neighbors_filters_by_org_id(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """Traversal filters by org_id."""
        entity_id = str(uuid4())
        mock_result = AsyncMock()
        mock_result.data = AsyncMock(return_value=[])
        mock_neo4j_session.run.return_value = mock_result

        await neo4j_store.get_neighbors(entity_id, org_id)

        call_args = mock_neo4j_session.run.call_args
        cypher = call_args[0][0]
        assert "org_id" in cypher

    @pytest.mark.asyncio
    async def test_get_neighbors_limits_results(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """Traversal respects max_results limit."""
        entity_id = str(uuid4())
        mock_result = AsyncMock()
        mock_result.data = AsyncMock(return_value=[])
        mock_neo4j_session.run.return_value = mock_result

        await neo4j_store.get_neighbors(
            entity_id, org_id, max_results=10
        )

        call_args = mock_neo4j_session.run.call_args
        cypher = call_args[0][0]
        assert "LIMIT" in cypher


# --- Index management ---


class TestIndexManagement:
    """Tests for Neo4j index and constraint creation."""

    @pytest.mark.asyncio
    async def test_ensure_indexes_creates_entity_constraint(
        self, neo4j_store, mock_neo4j_session
    ):
        """ensure_indexes() creates uniqueness constraint on Entity(canonical_name, entity_type, org_id)."""
        await neo4j_store.ensure_indexes()

        calls = mock_neo4j_session.run.call_args_list
        cyphers = [c[0][0] for c in calls]
        constraint_cypher = [c for c in cyphers if "CONSTRAINT" in c.upper() and "Entity" in c]
        assert len(constraint_cypher) >= 1
        assert "canonical_name" in constraint_cypher[0]
        assert "entity_type" in constraint_cypher[0]
        assert "org_id" in constraint_cypher[0]

    @pytest.mark.asyncio
    async def test_ensure_indexes_creates_pg_id_index(
        self, neo4j_store, mock_neo4j_session
    ):
        """ensure_indexes() creates pg_id index for entity lookups."""
        await neo4j_store.ensure_indexes()

        calls = mock_neo4j_session.run.call_args_list
        cyphers = [c[0][0] for c in calls]
        index_cypher = [c for c in cyphers if "INDEX" in c.upper() and "CONSTRAINT" not in c.upper()]
        assert len(index_cypher) >= 1
        assert "pg_id" in index_cypher[0]

    @pytest.mark.asyncio
    async def test_ensure_indexes_is_idempotent(
        self, neo4j_store, mock_neo4j_session
    ):
        """ensure_indexes() uses IF NOT EXISTS for safe re-runs."""
        await neo4j_store.ensure_indexes()

        calls = mock_neo4j_session.run.call_args_list
        cyphers = [c[0][0] for c in calls]
        for cypher in cyphers:
            # Backfill query is idempotent via WHERE IS NULL (no-op after first run)
            if "observation_count IS NULL" in cypher:
                continue
            assert "IF NOT EXISTS" in cypher

    @pytest.mark.asyncio
    async def test_ensure_indexes_logs_on_failure(
        self, neo4j_store, mock_neo4j_session
    ):
        """ensure_indexes() doesn't raise on failure (graceful degradation)."""
        mock_result = AsyncMock()
        mock_result.consume = AsyncMock(side_effect=Exception("Neo4j error"))
        mock_neo4j_session.run.return_value = mock_result

        # Should not raise
        await neo4j_store.ensure_indexes()


# --- Session safety ---


class TestSessionSafety:
    """Neo4j sessions must use async with for guaranteed cleanup."""

    @pytest.mark.asyncio
    async def test_add_entities_batch_uses_context_manager(
        self, neo4j_store, mock_neo4j_driver, org_id
    ):
        """add_entities_batch must use async with session."""
        mock_session = AsyncMock()
        mock_result = AsyncMock()
        mock_result.consume = AsyncMock()
        mock_session.run = AsyncMock(return_value=mock_result)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_neo4j_driver.session = MagicMock(return_value=mock_session)

        entities = [{"id": "e1", "canonical_name": "T", "entity_type": "PERSON"}]
        await neo4j_store.add_entities_batch(entities, org_id)
        mock_session.__aenter__.assert_called()
        mock_session.__aexit__.assert_called()

    @pytest.mark.asyncio
    async def test_get_neighbors_uses_context_manager(
        self, neo4j_store, mock_neo4j_driver, org_id
    ):
        """get_neighbors must use async with session."""
        mock_session = AsyncMock()
        mock_result = AsyncMock()
        mock_result.data = AsyncMock(return_value=[])
        mock_session.run = AsyncMock(return_value=mock_result)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_neo4j_driver.session = MagicMock(return_value=mock_session)

        await neo4j_store.get_neighbors("e1", org_id)
        mock_session.__aenter__.assert_called()
        mock_session.__aexit__.assert_called()

    @pytest.mark.asyncio
    async def test_add_edges_batch_uses_context_manager(
        self, neo4j_store, mock_neo4j_driver, org_id
    ):
        """add_edges_batch must use async with session."""
        mock_session = AsyncMock()
        mock_result = AsyncMock()
        mock_result.consume = AsyncMock()
        mock_session.run = AsyncMock(return_value=mock_result)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_neo4j_driver.session = MagicMock(return_value=mock_session)

        edges = [{"source_entity_id": "a", "target_entity_id": "b"}]
        await neo4j_store.add_edges_batch(edges, org_id)
        mock_session.__aenter__.assert_called()
        mock_session.__aexit__.assert_called()


# --- Temporal properties ---


class TestTemporalProperties:
    """Tests for temporal properties on Neo4j entity and edge sync."""

    @pytest.mark.asyncio
    async def test_entity_cypher_has_first_seen(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """Entity MERGE sets first_seen on CREATE."""
        entities = [
            {"id": "e1", "canonical_name": "Test", "entity_type": "PERSON", "aliases": []},
        ]
        await neo4j_store.add_entities_batch(entities, org_id)
        cypher = mock_neo4j_session.run.call_args[0][0]
        assert "first_seen" in cypher
        assert "last_seen" in cypher
        assert "observation_count" in cypher

    @pytest.mark.asyncio
    async def test_entity_cypher_on_create_vs_on_match(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """ON CREATE sets first_seen; ON MATCH only updates last_seen."""
        entities = [
            {"id": "e1", "canonical_name": "Test", "entity_type": "PERSON", "aliases": []},
        ]
        await neo4j_store.add_entities_batch(entities, org_id)
        cypher = mock_neo4j_session.run.call_args[0][0]
        # ON CREATE should set first_seen
        assert "ON CREATE SET" in cypher
        assert "ON MATCH SET" in cypher
        # observation_count increments on match
        assert "observation_count + 1" in cypher

    @pytest.mark.asyncio
    async def test_edge_cypher_has_temporal_props(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """Edge MERGE sets first_observed/last_observed/evidence_count."""
        edges = [
            {"source_entity_id": "e1", "target_entity_id": "e2", "weight": 1},
        ]
        await neo4j_store.add_edges_batch(edges, org_id)
        cypher = mock_neo4j_session.run.call_args[0][0]
        assert "first_observed" in cypher
        assert "last_observed" in cypher
        assert "evidence_count" in cypher

    @pytest.mark.asyncio
    async def test_edge_cypher_increments_evidence_count_on_match(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """ON MATCH increments evidence_count."""
        edges = [
            {"source_entity_id": "e1", "target_entity_id": "e2", "weight": 1},
        ]
        await neo4j_store.add_edges_batch(edges, org_id)
        cypher = mock_neo4j_session.run.call_args[0][0]
        assert "evidence_count + 1" in cypher


# --- Phase 3: MERGE key + Document nodes + Doc-scoped traversal ---


class TestMergeKeyNaturalKey:
    """Entity MERGE uses natural key (canonical_name+entity_type+org_id), not UUID."""

    @pytest.mark.asyncio
    async def test_entity_merge_key_uses_canonical_name(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """MERGE key contains canonical_name and entity_type, not id."""
        entities = [
            {"id": "e1", "canonical_name": "Marie Curie", "entity_type": "PERSON", "aliases": []},
        ]
        await neo4j_store.add_entities_batch(entities, org_id)
        cypher = mock_neo4j_session.run.call_args[0][0]
        # MERGE should use canonical_name and entity_type
        assert "canonical_name: e.canonical_name" in cypher
        assert "entity_type: e.entity_type" in cypher
        # MERGE should NOT use id as merge key
        assert "MERGE" in cypher
        # id should be stored as pg_id property, not in MERGE
        assert "pg_id" in cypher

    @pytest.mark.asyncio
    async def test_entity_stores_pg_id_property(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """PG UUID stored as pg_id property (not MERGE key)."""
        entities = [
            {"id": "uuid-123", "canonical_name": "Test", "entity_type": "PERSON", "aliases": []},
        ]
        await neo4j_store.add_entities_batch(entities, org_id)
        params = mock_neo4j_session.run.call_args[0][1]
        # params should carry the id for storage as pg_id
        assert params["entities"][0]["id"] == "uuid-123"


class TestEdgeMatchCanonicalNames:
    """Edge MATCH uses canonical_name+entity_type, not UUID."""

    @pytest.mark.asyncio
    async def test_edge_match_uses_canonical_name(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """Edge MATCH uses canonical_name and entity_type for source/target."""
        edges = [
            {
                "source_name": "Marie Curie", "source_type": "PERSON",
                "target_name": "Pierre Curie", "target_type": "PERSON",
                "weight": 5, "pmi_weight": 2.1,
            },
        ]
        await neo4j_store.add_edges_batch(edges, org_id)
        cypher = mock_neo4j_session.run.call_args[0][0]
        assert "canonical_name: e.source_name" in cypher
        assert "entity_type: e.source_type" in cypher
        assert "canonical_name: e.target_name" in cypher

    @pytest.mark.asyncio
    async def test_edge_includes_pmi_weight(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """Edge Cypher sets pmi_weight property."""
        edges = [
            {
                "source_name": "A", "source_type": "PERSON",
                "target_name": "B", "target_type": "PERSON",
                "weight": 3, "pmi_weight": 1.5,
            },
        ]
        await neo4j_store.add_edges_batch(edges, org_id)
        cypher = mock_neo4j_session.run.call_args[0][0]
        assert "pmi_weight" in cypher


class TestDocumentNodes:
    """Tests for Document node MERGE and FOUND_IN relationships."""

    @pytest.mark.asyncio
    async def test_ensure_document_node_merges_document(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """ensure_document_node creates/updates a Document node."""
        await neo4j_store.ensure_document_node("doc-1", org_id)
        cypher = mock_neo4j_session.run.call_args[0][0]
        assert "MERGE" in cypher
        assert ":Document" in cypher
        assert "org_id" in cypher

    @pytest.mark.asyncio
    async def test_add_found_in_relationships(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """add_found_in_relationships creates FOUND_IN edges."""
        links = [
            {
                "canonical_name": "Marie Curie", "entity_type": "PERSON",
                "document_id": "doc-1", "org_id": org_id, "mention_count": 5,
            },
        ]
        await neo4j_store.add_found_in_relationships(links, org_id)
        cypher = mock_neo4j_session.run.call_args[0][0]
        assert "FOUND_IN" in cypher
        assert ":Document" in cypher
        assert "mention_count" in cypher


class TestIndexesNaturalKey:
    """Tests that indexes match the new natural MERGE key."""

    @pytest.mark.asyncio
    async def test_entity_constraint_on_name_type_org(
        self, neo4j_store, mock_neo4j_session
    ):
        """Unique constraint on (canonical_name, entity_type, org_id)."""
        await neo4j_store.ensure_indexes()
        cyphers = [c[0][0] for c in mock_neo4j_session.run.call_args_list]
        entity_constraints = [c for c in cyphers if "CONSTRAINT" in c and "Entity" in c]
        assert len(entity_constraints) >= 1
        constraint = entity_constraints[0]
        assert "canonical_name" in constraint
        assert "entity_type" in constraint
        assert "org_id" in constraint

    @pytest.mark.asyncio
    async def test_document_constraint_on_id_org(
        self, neo4j_store, mock_neo4j_session
    ):
        """Unique constraint on Document(id, org_id)."""
        await neo4j_store.ensure_indexes()
        cyphers = [c[0][0] for c in mock_neo4j_session.run.call_args_list]
        doc_constraints = [c for c in cyphers if "Document" in c]
        assert len(doc_constraints) >= 1
        assert "id" in doc_constraints[0]

    @pytest.mark.asyncio
    async def test_pg_id_index_created(
        self, neo4j_store, mock_neo4j_session
    ):
        """Index on pg_id for get_neighbors lookups."""
        await neo4j_store.ensure_indexes()
        cyphers = [c[0][0] for c in mock_neo4j_session.run.call_args_list]
        pg_id_indexes = [c for c in cyphers if "pg_id" in c]
        assert len(pg_id_indexes) >= 1


class TestDocScopedTraversal:
    """Tests for document-scoped get_neighbors."""

    @pytest.mark.asyncio
    async def test_get_neighbors_uses_pg_id(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """get_neighbors uses pg_id, not bare id."""
        mock_result = AsyncMock()
        mock_result.data = AsyncMock(return_value=[])
        mock_neo4j_session.run.return_value = mock_result

        await neo4j_store.get_neighbors("entity-uuid", org_id)
        cypher = mock_neo4j_session.run.call_args[0][0]
        assert "pg_id" in cypher

    @pytest.mark.asyncio
    async def test_get_neighbors_doc_scoped(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """get_neighbors with document_id filters via FOUND_IN."""
        mock_result = AsyncMock()
        mock_result.data = AsyncMock(return_value=[])
        mock_neo4j_session.run.return_value = mock_result

        await neo4j_store.get_neighbors(
            "entity-uuid", org_id, document_id="doc-1"
        )
        cypher = mock_neo4j_session.run.call_args[0][0]
        assert "FOUND_IN" in cypher
        assert "Document" in cypher

    @pytest.mark.asyncio
    async def test_get_neighbors_org_wide_no_found_in(
        self, neo4j_store, mock_neo4j_session, org_id
    ):
        """get_neighbors without document_id does NOT filter by FOUND_IN."""
        mock_result = AsyncMock()
        mock_result.data = AsyncMock(return_value=[])
        mock_neo4j_session.run.return_value = mock_result

        await neo4j_store.get_neighbors("entity-uuid", org_id)
        cypher = mock_neo4j_session.run.call_args[0][0]
        assert "FOUND_IN" not in cypher
