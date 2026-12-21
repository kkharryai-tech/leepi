"""SQLAlchemy models for Knowledge Graph — PostgreSQL source of truth.

Three tables: graph_entities (canonical entities), graph_edges (relationships),
graph_entity_documents (entity-to-document links). All inherit TenantBaseModel
for multi-tenant isolation, soft delete, and audit fields.
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, Float, Index, Integer, JSON, String, Text, ForeignKey
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.platform.database.base_model import TenantBaseModel


class GraphEntity(TenantBaseModel):
    """Canonical entity node in the knowledge graph.

    Attributes:
        canonical_name: Primary name for this entity.
        entity_type: Type classification (PERSON, ORGANIZATION, etc.).
        aliases: Alternative names that resolve to this entity.
        description: Optional entity description.
        document_count: Number of documents this entity appears in.
        mention_count: Total mentions across all documents.
        properties: Extensible JSON properties.
        neo4j_node_id: Neo4j internal node ID after sync.
    """

    __tablename__ = "graph_entities"

    canonical_name: Mapped[str] = mapped_column(
        String(500), nullable=False
    )
    entity_type: Mapped[str] = mapped_column(
        String(50), nullable=False
    )
    aliases: Mapped[Optional[list]] = mapped_column(JSON, default=list)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    document_count: Mapped[int] = mapped_column(Integer, default=0)
    mention_count: Mapped[int] = mapped_column(Integer, default=0)
    properties: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    neo4j_node_id: Mapped[Optional[str]] = mapped_column(
        String(100), nullable=True
    )

    __table_args__ = (
        Index("ix_graph_entities_org_type", "org_id", "entity_type"),
        Index("ix_graph_entities_org_name", "org_id", "canonical_name"),
    )


class GraphEdge(TenantBaseModel):
    """Relationship edge between two entities in the knowledge graph.

    Attributes:
        source_entity_id: Source entity foreign key.
        target_entity_id: Target entity foreign key.
        relationship_type: Edge label (CO_OCCURS, WORKS_FOR, etc.).
        weight: Edge weight (incremented on repeated co-occurrence).
        evidence_chunk_ids: Chunk IDs where this relationship was observed.
        neo4j_rel_id: Neo4j internal relationship ID after sync.
    """

    __tablename__ = "graph_edges"

    source_entity_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("graph_entities.id"),
        nullable=False,
    )
    target_entity_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("graph_entities.id"),
        nullable=False,
    )
    relationship_type: Mapped[str] = mapped_column(
        String(100), nullable=False, default="CO_OCCURS"
    )
    weight: Mapped[float] = mapped_column(Float, default=1.0)
    pmi_weight: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True
    )
    evidence_chunk_ids: Mapped[Optional[list]] = mapped_column(
        JSONB, default=list
    )
    neo4j_rel_id: Mapped[Optional[str]] = mapped_column(
        String(100), nullable=True
    )

    __table_args__ = (
        Index(
            "ix_graph_edges_org_source_target",
            "org_id",
            "source_entity_id",
            "target_entity_id",
            unique=True,
        ),
        Index("idx_edges_org_target", "org_id", "target_entity_id"),
    )


class GraphEntityDocument(TenantBaseModel):
    """Link between an entity and a document where it was found.

    Attributes:
        entity_id: Foreign key to the canonical entity.
        document_id: Foreign key to the source document.
        extracted_entity_id: Original extracted entity ID from enrichment.
        mention_count: How many times entity appears in this document.
    """

    __tablename__ = "graph_entity_documents"

    entity_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("graph_entities.id"),
        nullable=False,
    )
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id"),
        nullable=False,
    )
    extracted_entity_id: Mapped[Optional[str]] = mapped_column(
        String(36), nullable=True
    )
    mention_count: Mapped[int] = mapped_column(Integer, default=1)
    chunk_ids: Mapped[Optional[list]] = mapped_column(JSONB, default=list)

    __table_args__ = (
        Index(
            "ix_graph_entity_documents_entity_doc",
            "entity_id",
            "document_id",
            unique=True,
        ),
        Index("ix_graph_entity_documents_org", "org_id"),
    )


class KGSyncStatus(TenantBaseModel):
    """Tracks Neo4j sync state per document.

    After enrichment writes entities/edges to PG, a separate Celery task
    projects the data to Neo4j. This table tracks whether that projection
    succeeded, failed, or is pending retry.

    Attributes:
        document_id: Document UUID being synced.
        sync_status: PENDING, SYNCED, FAILED, or ABANDONED.
        last_attempt_at: Timestamp of last sync attempt.
        retry_count: Number of sync attempts so far.
        error_message: Last error message if failed.
    """

    __tablename__ = "kg_sync_status"

    document_id: Mapped[str] = mapped_column(
        String(36), nullable=False, index=True, unique=True
    )
    sync_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="PENDING"
    )
    last_attempt_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime, nullable=True
    )
    retry_count: Mapped[int] = mapped_column(Integer, default=0)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    __table_args__ = (
        Index("ix_kg_sync_status_org_status", "org_id", "sync_status"),
    )
