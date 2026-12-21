"""Tests for Knowledge Graph Pydantic schemas.

Tests request validation and response serialization.
"""

import pytest
from uuid import uuid4

from app.features.knowledge_graph.schemas import (
    BuildGraphRequest,
    MergeEntitiesRequest,
    EntityListRequest,
    EntityResponse,
    EdgeResponse,
    EntityDetailResponse,
    NeighborhoodResponse,
    GraphStatsResponse,
)


class TestBuildGraphRequest:
    """Tests for BuildGraphRequest schema."""

    def test_build_graph_request_valid(self):
        """Valid request with defaults."""
        req = BuildGraphRequest()
        assert req.force_rebuild is False

    def test_build_graph_request_force_rebuild(self):
        """Request with force_rebuild=True."""
        req = BuildGraphRequest(force_rebuild=True)
        assert req.force_rebuild is True


class TestMergeEntitiesRequest:
    """Tests for MergeEntitiesRequest schema."""

    def test_merge_entities_request_requires_two_entity_ids(self):
        """Merge requires both source and target entity IDs."""
        source_id = uuid4()
        target_id = uuid4()
        req = MergeEntitiesRequest(
            source_entity_id=source_id, target_entity_id=target_id
        )
        assert req.source_entity_id == source_id
        assert req.target_entity_id == target_id

    def test_merge_entities_request_rejects_same_id_twice(self):
        """Cannot merge entity with itself."""
        entity_id = uuid4()
        with pytest.raises(ValueError, match="Cannot merge entity with itself"):
            MergeEntitiesRequest(
                source_entity_id=entity_id, target_entity_id=entity_id
            )


class TestEntityListRequest:
    """Tests for EntityListRequest schema."""

    def test_entity_list_request_pagination_defaults(self):
        """Default pagination: page=1, page_size=20."""
        req = EntityListRequest()
        assert req.page == 1
        assert req.page_size == 20

    def test_entity_list_request_filters_by_type(self):
        """Can filter by entity type."""
        req = EntityListRequest(entity_type="PERSON")
        assert req.entity_type == "PERSON"


class TestEntityResponse:
    """Tests for EntityResponse schema."""

    def test_graph_entity_response_from_model(self):
        """Response serializes from model-like object."""
        entity_id = uuid4()
        resp = EntityResponse(
            id=entity_id,
            canonical_name="Acme Corp",
            entity_type="ORGANIZATION",
            aliases=["Acme", "ACME"],
            document_count=5,
            mention_count=23,
        )
        assert resp.id == entity_id
        assert resp.canonical_name == "Acme Corp"
        assert resp.entity_type == "ORGANIZATION"
        assert resp.aliases == ["Acme", "ACME"]
        assert resp.document_count == 5
        assert resp.mention_count == 23


class TestEdgeResponse:
    """Tests for EdgeResponse schema."""

    def test_graph_edge_response_from_model(self):
        """Response serializes edge data."""
        edge_id = uuid4()
        source_id = uuid4()
        target_id = uuid4()
        resp = EdgeResponse(
            id=edge_id,
            source_entity_id=source_id,
            target_entity_id=target_id,
            relationship_type="WORKS_FOR",
            weight=3.0,
        )
        assert resp.id == edge_id
        assert resp.relationship_type == "WORKS_FOR"
        assert resp.weight == 3.0


class TestEntityDetailResponse:
    """Tests for EntityDetailResponse schema."""

    def test_entity_detail_response_includes_edges_and_documents(self):
        """Detail includes related edges and document count."""
        entity_id = uuid4()
        resp = EntityDetailResponse(
            id=entity_id,
            canonical_name="Acme Corp",
            entity_type="ORGANIZATION",
            aliases=[],
            description="A tech firm",
            document_count=3,
            mention_count=10,
            edges=[],
            document_ids=[],
        )
        assert resp.description == "A tech firm"
        assert resp.edges == []
        assert resp.document_ids == []


class TestNeighborhoodResponse:
    """Tests for NeighborhoodResponse schema."""

    def test_neighborhood_response_includes_hop_depth(self):
        """Neighborhood response includes hop depth."""
        entity_id = uuid4()
        center = EntityResponse(
            id=entity_id,
            canonical_name="Acme Corp",
            entity_type="ORGANIZATION",
            aliases=[],
            document_count=1,
            mention_count=1,
        )
        resp = NeighborhoodResponse(
            center_entity=center,
            neighbors=[],
            edges=[],
            hop_depth=2,
        )
        assert resp.hop_depth == 2
        assert resp.center_entity.canonical_name == "Acme Corp"


class TestGraphStatsResponse:
    """Tests for GraphStatsResponse schema."""

    def test_graph_stats_response_has_entity_and_edge_counts(self):
        """Stats response has entity and edge counts."""
        resp = GraphStatsResponse(
            entity_count=150,
            edge_count=320,
            entity_type_counts={"PERSON": 80, "ORGANIZATION": 70},
        )
        assert resp.entity_count == 150
        assert resp.edge_count == 320
        assert resp.entity_type_counts["PERSON"] == 80
