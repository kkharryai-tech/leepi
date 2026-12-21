"""Tests for KG prediction service — TDD Red phase."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.features.knowledge_graph.prediction.service import (
    LinkPredictionService,
    _MIN_TRIPLES,
)


# ── Fixtures ─────────────────────────────────────────────────────────

def _make_entity(entity_id: str, name: str, etype: str, org_id: str = "org1"):
    """Create a mock GraphEntity."""
    e = MagicMock()
    e.id = entity_id
    e.canonical_name = name
    e.entity_type = etype
    e.org_id = org_id
    e.is_deleted = False
    return e


def _make_edge(source_id: str, target_id: str, rel_type: str, weight: float = 1.0):
    """Create a mock GraphEdge."""
    e = MagicMock()
    e.source_entity_id = source_id
    e.target_entity_id = target_id
    e.relationship_type = rel_type
    e.weight = weight
    e.is_deleted = False
    return e


def _large_fixture():
    """Build 8 entities + 12 edges (>= _MIN_TRIPLES=10) for tests that need training.

    Graph: 8 people/orgs/locations with diverse WORKS_FOR, CO_OCCURS, LOCATED_IN edges.
    This ensures enough triples for TransE to train meaningfully.
    """
    entities = [
        _make_entity("e1", "Alice", "PERSON"),
        _make_entity("e2", "Acme", "ORGANIZATION"),
        _make_entity("e3", "Bob", "PERSON"),
        _make_entity("e4", "NYC", "LOCATION"),
        _make_entity("e5", "Carol", "PERSON"),
        _make_entity("e6", "Beta", "ORGANIZATION"),
        _make_entity("e7", "Dave", "PERSON"),
        _make_entity("e8", "London", "LOCATION"),
    ]
    edges = [
        _make_edge("e1", "e2", "WORKS_FOR"),
        _make_edge("e3", "e2", "WORKS_FOR"),
        _make_edge("e5", "e6", "WORKS_FOR"),
        _make_edge("e7", "e6", "WORKS_FOR"),
        _make_edge("e1", "e3", "CO_OCCURS"),
        _make_edge("e3", "e5", "CO_OCCURS"),
        _make_edge("e5", "e7", "CO_OCCURS"),
        _make_edge("e1", "e7", "CO_OCCURS"),
        _make_edge("e2", "e4", "LOCATED_IN"),
        _make_edge("e6", "e8", "LOCATED_IN"),
        _make_edge("e1", "e4", "LOCATED_IN"),
        _make_edge("e7", "e8", "LOCATED_IN"),
    ]
    return entities, edges


@pytest.fixture
def mock_repository():
    repo = AsyncMock()
    repo._session = AsyncMock()
    return repo


@pytest.fixture
def service(mock_repository):
    return LinkPredictionService(repository=mock_repository)


# ── Test: Load triples ───────────────────────────────────────────────

class TestLoadTriples:
    """Test triple extraction from PG entities+edges."""

    @pytest.mark.asyncio
    async def test_load_triples_returns_named_triples(self, service, mock_repository):
        """Triples should be (source_name, relation_type, target_name)."""
        entities = [
            _make_entity("e1", "Alice", "PERSON"),
            _make_entity("e2", "Acme", "ORGANIZATION"),
        ]
        edges = [_make_edge("e1", "e2", "WORKS_FOR")]

        mock_repository.list_all_entities = AsyncMock(return_value=entities)
        mock_repository.list_all_edges = AsyncMock(return_value=edges)

        triples = await service._load_triples("org1")
        assert len(triples) == 1
        assert triples[0] == ("Alice", "WORKS_FOR", "Acme")

    @pytest.mark.asyncio
    async def test_load_triples_skips_missing_entity(self, service, mock_repository):
        """Edges referencing missing entities should be skipped."""
        entities = [_make_entity("e1", "Alice", "PERSON")]
        edges = [_make_edge("e1", "e_missing", "WORKS_FOR")]

        mock_repository.list_all_entities = AsyncMock(return_value=entities)
        mock_repository.list_all_edges = AsyncMock(return_value=edges)

        triples = await service._load_triples("org1")
        assert len(triples) == 0

    @pytest.mark.asyncio
    async def test_load_triples_document_scoped(self, service, mock_repository):
        """When document_id provided, only load doc-linked entities."""
        entities = [
            _make_entity("e1", "Alice", "PERSON"),
            _make_entity("e2", "Acme", "ORGANIZATION"),
        ]
        edges = [_make_edge("e1", "e2", "WORKS_FOR")]

        mock_repository.list_entities_for_document = AsyncMock(return_value=entities)
        mock_repository.list_edges_for_entities = AsyncMock(return_value=edges)

        triples = await service._load_triples("org1", document_id="doc1")
        assert len(triples) == 1
        mock_repository.list_entities_for_document.assert_awaited_once_with(
            "doc1", "org1"
        )

    @pytest.mark.asyncio
    async def test_load_triples_empty_graph(self, service, mock_repository):
        """Empty graph returns empty triples."""
        mock_repository.list_all_entities = AsyncMock(return_value=[])
        mock_repository.list_all_edges = AsyncMock(return_value=[])

        triples = await service._load_triples("org1")
        assert triples == []


# ── Test: Predict links ──────────────────────────────────────────────

class TestPredictLinks:
    """Test end-to-end link prediction."""

    @pytest.mark.asyncio
    async def test_predict_tails_returns_predictions(self, service, mock_repository):
        """Should return scored predictions for a given entity."""
        entities, edges = _large_fixture()
        mock_repository.list_all_entities = AsyncMock(return_value=entities)
        mock_repository.list_all_edges = AsyncMock(return_value=edges)
        mock_repository.get_entity_by_id = AsyncMock(return_value=entities[0])

        result = await service.predict_links(
            entity_id="e1",
            org_id="org1",
            relationship_type="WORKS_FOR",
            direction="tail",
            top_k=5,
        )

        assert result["entity_id"] == "e1"
        assert result["entity_name"] == "Alice"
        assert result["direction"] == "tail"
        assert result["model_trained"] is True
        assert len(result["predictions"]) > 0
        # Each prediction should have required fields
        for pred in result["predictions"]:
            assert "entity_id" in pred
            assert "entity_name" in pred
            assert "score" in pred
            assert "relationship_type" in pred

    @pytest.mark.asyncio
    async def test_predict_heads_direction(self, service, mock_repository):
        """Head prediction should use predict_heads."""
        entities, edges = _large_fixture()
        mock_repository.list_all_entities = AsyncMock(return_value=entities)
        mock_repository.list_all_edges = AsyncMock(return_value=edges)
        mock_repository.get_entity_by_id = AsyncMock(return_value=entities[1])

        result = await service.predict_links(
            entity_id="e2",
            org_id="org1",
            relationship_type="WORKS_FOR",
            direction="head",
            top_k=5,
        )

        assert result["direction"] == "head"
        assert result["model_trained"] is True

    @pytest.mark.asyncio
    async def test_predict_links_entity_not_found(self, service, mock_repository):
        """Should return empty predictions when entity doesn't exist."""
        mock_repository.get_entity_by_id = AsyncMock(return_value=None)

        result = await service.predict_links(
            entity_id="nonexistent",
            org_id="org1",
            relationship_type="WORKS_FOR",
        )

        assert result["predictions"] == []
        assert result["model_trained"] is False

    @pytest.mark.asyncio
    async def test_predict_links_too_few_triples(self, service, mock_repository):
        """Should return empty when graph has < min triples."""
        entities = [_make_entity("e1", "Alice", "PERSON")]
        mock_repository.list_all_entities = AsyncMock(return_value=entities)
        mock_repository.list_all_edges = AsyncMock(return_value=[])
        mock_repository.get_entity_by_id = AsyncMock(return_value=entities[0])

        result = await service.predict_links(
            entity_id="e1",
            org_id="org1",
            relationship_type="WORKS_FOR",
        )

        assert result["predictions"] == []
        assert result["model_trained"] is False

    @pytest.mark.asyncio
    async def test_predict_links_excludes_known_connections(
        self, service, mock_repository
    ):
        """Known connections should be excluded from predictions."""
        entities, edges = _large_fixture()
        mock_repository.list_all_entities = AsyncMock(return_value=entities)
        mock_repository.list_all_edges = AsyncMock(return_value=edges)
        mock_repository.get_entity_by_id = AsyncMock(return_value=entities[0])

        result = await service.predict_links(
            entity_id="e1",
            org_id="org1",
            relationship_type="WORKS_FOR",
            direction="tail",
            top_k=10,
        )

        predicted_names = [p["entity_name"] for p in result["predictions"]]
        # "Acme" is already connected via WORKS_FOR — should be excluded
        assert "Acme" not in predicted_names

    @pytest.mark.asyncio
    async def test_predict_links_document_scoped(self, service, mock_repository):
        """Document-scoped predictions should only consider doc entities."""
        entities, edges = _large_fixture()

        mock_repository.list_entities_for_document = AsyncMock(return_value=entities)
        mock_repository.list_edges_for_entities = AsyncMock(return_value=edges)
        mock_repository.get_entity_by_id = AsyncMock(return_value=entities[0])

        result = await service.predict_links(
            entity_id="e1",
            org_id="org1",
            relationship_type="WORKS_FOR",
            document_id="doc1",
            top_k=5,
        )

        mock_repository.list_entities_for_document.assert_awaited_once()
        assert result["model_trained"] is True


# ── Test: Training stats ─────────────────────────────────────────────

class TestTrainingStats:
    """Test model caching and training stats."""

    @pytest.mark.asyncio
    async def test_training_stats_included_in_response(
        self, service, mock_repository
    ):
        """Training stats should be returned in prediction response."""
        entities, edges = _large_fixture()
        mock_repository.list_all_entities = AsyncMock(return_value=entities)
        mock_repository.list_all_edges = AsyncMock(return_value=edges)
        mock_repository.get_entity_by_id = AsyncMock(return_value=entities[0])

        result = await service.predict_links(
            entity_id="e1",
            org_id="org1",
            relationship_type="WORKS_FOR",
        )

        stats = result.get("training_stats")
        assert stats is not None
        assert "epochs" in stats
        assert "n_entities" in stats
        assert "n_triples" in stats


# ── Test: Adaptive hyperparameters ─────────────────────────────────

class TestAdaptiveParams:
    """Test _adaptive_params scales dim/epochs/negatives to graph size."""

    def test_small_graph_reduces_dim(self, service):
        """10 entities → n_entities // 2 = 5, but floor is 10."""
        dim, epochs, n_neg = service._adaptive_params(n_entities=10, n_triples=15)
        assert dim == 10  # max(10, min(50, 5)) = 10 (floor)

    def test_tiny_graph_reduces_epochs(self, service):
        """< 20 triples → epochs reduced to epochs // 3."""
        _, epochs, _ = service._adaptive_params(n_entities=6, n_triples=10)
        assert epochs == 33  # 100 // 3

    def test_medium_graph_halves_epochs(self, service):
        """20-99 triples → epochs reduced to epochs // 2."""
        _, epochs, _ = service._adaptive_params(n_entities=30, n_triples=50)
        assert epochs == 50  # 100 // 2

    def test_large_graph_keeps_defaults(self, service):
        """200 entities, 500 triples → no reduction."""
        dim, epochs, n_neg = service._adaptive_params(n_entities=200, n_triples=500)
        assert dim == 50
        assert epochs == 100
        assert n_neg == 5

    def test_min_dim_floor_is_10(self, service):
        """Even 5 entities → dim=10 (floor), not 2."""
        dim, _, _ = service._adaptive_params(n_entities=5, n_triples=10)
        assert dim == 10

    def test_n_negatives_capped_at_entities_minus_2(self, service):
        """3 entities → n_negatives = 1 (min(5, 3-2))."""
        _, _, n_neg = service._adaptive_params(n_entities=3, n_triples=10)
        assert n_neg == 1


# ── Test: MIN_TRIPLES threshold ────────────────────────────────────

class TestMinTriplesThreshold:
    """Test that _MIN_TRIPLES=10 blocks small graphs."""

    def test_min_triples_is_10(self):
        """_MIN_TRIPLES should be 10, not the old value of 3."""
        assert _MIN_TRIPLES == 10

    @pytest.mark.asyncio
    async def test_below_10_triples_returns_empty(self, service, mock_repository):
        """Graphs with < 10 triples should return no predictions."""
        entities = [
            _make_entity("e1", "Alice", "PERSON"),
            _make_entity("e2", "Acme", "ORGANIZATION"),
            _make_entity("e3", "Bob", "PERSON"),
        ]
        edges = [
            _make_edge("e1", "e2", "WORKS_FOR"),
            _make_edge("e3", "e2", "WORKS_FOR"),
        ]
        mock_repository.list_all_entities = AsyncMock(return_value=entities)
        mock_repository.list_all_edges = AsyncMock(return_value=edges)
        mock_repository.get_entity_by_id = AsyncMock(return_value=entities[0])

        result = await service.predict_links(
            entity_id="e1", org_id="org1", relationship_type="WORKS_FOR",
        )

        assert result["predictions"] == []
        assert result["model_trained"] is False


# ── Test: Confidence filtering ─────────────────────────────────────

class TestConfidenceFiltering:
    """Test that low-confidence (flat-scored) predictions are filtered out."""

    @pytest.mark.asyncio
    async def test_predictions_have_confidence_field(self, service, mock_repository):
        """Each prediction should include a 'confidence' float."""
        entities, edges = _large_fixture()
        mock_repository.list_all_entities = AsyncMock(return_value=entities)
        mock_repository.list_all_edges = AsyncMock(return_value=edges)
        mock_repository.get_entity_by_id = AsyncMock(return_value=entities[0])

        result = await service.predict_links(
            entity_id="e1", org_id="org1", relationship_type="WORKS_FOR", top_k=10,
        )

        for pred in result["predictions"]:
            assert "confidence" in pred
            assert isinstance(pred["confidence"], float)
