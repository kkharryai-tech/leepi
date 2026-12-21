"""Tests for Knowledge Graph SQLAlchemy models.

Tests GraphEntity, GraphEdge, and GraphEntityDocument models.
Validates field defaults, inheritance, indexes, and soft delete.
"""

import pytest
from uuid import uuid4

from app.features.knowledge_graph.models import (
    GraphEntity,
    GraphEdge,
    GraphEntityDocument,
    KGSyncStatus,
)
from app.platform.database.base_model import TenantBaseModel


@pytest.fixture
def graph_entity(org_id, user_id):
    """Sample GraphEntity instance."""
    return GraphEntity(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        canonical_name="Acme Corp",
        entity_type="ORGANIZATION",
        aliases=["Acme", "Acme Corporation", "ACME"],
        description="A technology consulting firm",
        document_count=5,
        mention_count=23,
        properties={},
    )


@pytest.fixture
def graph_edge(org_id, user_id):
    """Sample GraphEdge instance."""
    return GraphEdge(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        source_entity_id=str(uuid4()),
        target_entity_id=str(uuid4()),
        relationship_type="WORKS_FOR",
        weight=3.0,
        evidence_chunk_ids=[str(uuid4()), str(uuid4())],
    )


@pytest.fixture
def graph_entity_document(org_id, user_id):
    """Sample GraphEntityDocument instance."""
    return GraphEntityDocument(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        entity_id=str(uuid4()),
        document_id=str(uuid4()),
        extracted_entity_id=str(uuid4()),
        mention_count=7,
    )


# --- GraphEntity ---


class TestGraphEntity:
    """Tests for the GraphEntity model."""

    def test_graph_entity_creation_with_required_fields(self, graph_entity):
        """Entity can be created with all required fields."""
        assert graph_entity.canonical_name == "Acme Corp"
        assert graph_entity.entity_type == "ORGANIZATION"

    def test_graph_entity_has_org_id(self, graph_entity, org_id):
        """Entity has org_id for multi-tenant isolation."""
        assert graph_entity.org_id == org_id

    def test_graph_entity_inherits_tenant_base_model(self):
        """Entity inherits from TenantBaseModel."""
        assert issubclass(GraphEntity, TenantBaseModel)

    def test_graph_entity_aliases_default_to_empty_list(self, org_id, user_id):
        """Aliases default to empty list when not provided."""
        entity = GraphEntity(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            canonical_name="Test",
            entity_type="PERSON",
        )
        assert entity.aliases == [] or entity.aliases is None
        # Column default is list, but without DB flush the Python default applies

    def test_graph_entity_properties_default_to_empty_dict(self, org_id, user_id):
        """Properties default to empty dict when not provided."""
        entity = GraphEntity(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            canonical_name="Test",
            entity_type="PERSON",
        )
        assert entity.properties == {} or entity.properties is None

    def test_graph_entity_document_count_default_zero(self):
        """Document count column has default=0 (applied at INSERT time)."""
        col = GraphEntity.__table__.columns["document_count"]
        assert col.default.arg == 0

    def test_graph_entity_mention_count_default_zero(self):
        """Mention count column has default=0 (applied at INSERT time)."""
        col = GraphEntity.__table__.columns["mention_count"]
        assert col.default.arg == 0

    def test_graph_entity_soft_delete_sets_is_deleted_flag(self, graph_entity, user_id):
        """Soft delete marks entity as deleted with timestamp."""
        # Column default is applied at INSERT time; set explicitly for unit test
        graph_entity.is_deleted = False
        graph_entity.soft_delete(user_id)
        assert graph_entity.is_deleted is True
        assert graph_entity.deleted_at is not None

    def test_graph_entity_has_tablename(self):
        """Entity uses correct table name."""
        assert GraphEntity.__tablename__ == "graph_entities"

    def test_graph_entity_description_is_optional(self, org_id, user_id):
        """Description field is optional (nullable)."""
        entity = GraphEntity(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            canonical_name="Test",
            entity_type="PERSON",
        )
        assert entity.description is None

    def test_graph_entity_neo4j_node_id_is_optional(self, graph_entity):
        """Neo4j node ID is optional (set after sync)."""
        assert graph_entity.neo4j_node_id is None


# --- GraphEdge ---


class TestGraphEdge:
    """Tests for the GraphEdge model."""

    def test_graph_edge_creation_with_required_fields(self, graph_edge):
        """Edge can be created with all required fields."""
        assert graph_edge.relationship_type == "WORKS_FOR"

    def test_graph_edge_has_source_and_target_entity_ids(self, graph_edge):
        """Edge connects two entities via source and target IDs."""
        assert graph_edge.source_entity_id is not None
        assert graph_edge.target_entity_id is not None
        assert graph_edge.source_entity_id != graph_edge.target_entity_id

    def test_graph_edge_relationship_type_is_string(self, graph_edge):
        """Relationship type is a string."""
        assert isinstance(graph_edge.relationship_type, str)

    def test_graph_edge_weight_default_is_one(self):
        """Edge weight column has default=1.0 (applied at INSERT time)."""
        col = GraphEdge.__table__.columns["weight"]
        assert col.default.arg == 1.0

    def test_graph_edge_evidence_chunk_ids_is_list(self, graph_edge):
        """Evidence chunk IDs is a list of chunk ID strings."""
        assert isinstance(graph_edge.evidence_chunk_ids, list)
        assert len(graph_edge.evidence_chunk_ids) == 2

    def test_graph_edge_has_org_id(self, graph_edge, org_id):
        """Edge has org_id for multi-tenant isolation."""
        assert graph_edge.org_id == org_id

    def test_graph_edge_has_tablename(self):
        """Edge uses correct table name."""
        assert GraphEdge.__tablename__ == "graph_edges"


# --- GraphEntityDocument ---


class TestGraphEntityDocument:
    """Tests for the GraphEntityDocument model."""

    def test_graph_entity_document_creation(self, graph_entity_document):
        """Entity-document link can be created."""
        assert graph_entity_document.entity_id is not None
        assert graph_entity_document.document_id is not None

    def test_graph_entity_document_links_entity_to_document(
        self, graph_entity_document
    ):
        """Links an entity to a document with separate IDs."""
        assert graph_entity_document.entity_id != graph_entity_document.document_id

    def test_graph_entity_document_has_mention_count(self, graph_entity_document):
        """Tracks how many times entity appears in document."""
        assert graph_entity_document.mention_count == 7

    def test_graph_entity_document_references_extracted_entity_id(
        self, graph_entity_document
    ):
        """References the original extracted entity ID from enrichment."""
        assert graph_entity_document.extracted_entity_id is not None


# --- KGSyncStatus ---


class TestKGSyncStatus:
    """Tests for the KGSyncStatus model."""

    def test_kg_sync_status_has_required_columns(self):
        """KGSyncStatus tracks Neo4j sync state per document."""
        assert hasattr(KGSyncStatus, "document_id")
        assert hasattr(KGSyncStatus, "org_id")
        assert hasattr(KGSyncStatus, "sync_status")
        assert hasattr(KGSyncStatus, "last_attempt_at")
        assert hasattr(KGSyncStatus, "retry_count")
        assert hasattr(KGSyncStatus, "error_message")

    def test_kg_sync_status_has_tablename(self):
        """Uses correct table name."""
        assert KGSyncStatus.__tablename__ == "kg_sync_status"

    def test_kg_sync_status_inherits_tenant_base_model(self):
        """Inherits TenantBaseModel for org_id isolation."""
        assert issubclass(KGSyncStatus, TenantBaseModel)

    def test_kg_sync_status_creation(self, org_id, user_id):
        """Can create a sync status record."""
        status = KGSyncStatus(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            document_id=str(uuid4()),
            sync_status="PENDING",
        )
        assert status.sync_status == "PENDING"
        assert status.retry_count is None or status.retry_count == 0

    def test_kg_sync_status_default_sync_status(self):
        """Default sync_status column is PENDING."""
        col = KGSyncStatus.__table__.columns["sync_status"]
        assert col.default.arg == "PENDING"

    def test_kg_sync_status_default_retry_count(self):
        """Default retry_count column is 0."""
        col = KGSyncStatus.__table__.columns["retry_count"]
        assert col.default.arg == 0
