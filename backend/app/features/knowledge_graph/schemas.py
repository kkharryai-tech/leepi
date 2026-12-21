"""Pydantic request/response DTOs for Knowledge Graph API.

All request schemas validate inputs at API boundaries (security).
All response schemas serialize SQLAlchemy models to JSON.
"""

from typing import Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BuildGraphRequest(BaseModel):
    """Request to build or rebuild the knowledge graph.

    Attributes:
        force_rebuild: If True, rebuild from scratch (drops existing graph).
    """

    force_rebuild: bool = Field(
        default=False, description="Rebuild from scratch"
    )


class MergeEntitiesRequest(BaseModel):
    """Request to merge two entities into one.

    Attributes:
        source_entity_id: Entity to merge from (will be soft-deleted).
        target_entity_id: Entity to merge into (survives).
    """

    source_entity_id: UUID
    target_entity_id: UUID

    @model_validator(mode="after")
    def ids_must_differ(self) -> "MergeEntitiesRequest":
        """Validate that source and target are different entities."""
        if self.source_entity_id == self.target_entity_id:
            raise ValueError("Cannot merge entity with itself")
        return self


class EntityListRequest(BaseModel):
    """Request for paginated entity listing with optional type filter.

    Attributes:
        entity_type: Optional filter by entity type.
        page: Page number (1-based).
        page_size: Items per page (1-100).
    """

    entity_type: Optional[str] = None
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=20, ge=1, le=100)


class EntityResponse(BaseModel):
    """Serialized entity for API responses.

    Attributes:
        id: Entity UUID.
        canonical_name: Primary entity name.
        entity_type: Type classification.
        aliases: Alternative names.
        document_count: Documents containing this entity.
        mention_count: Total mentions across documents.
    """

    id: UUID
    canonical_name: str
    entity_type: str
    aliases: list[str]
    document_count: int
    mention_count: int

    model_config = ConfigDict(from_attributes=True)


class EdgeResponse(BaseModel):
    """Serialized edge for API responses.

    Attributes:
        id: Edge UUID.
        source_entity_id: Source entity UUID.
        target_entity_id: Target entity UUID.
        relationship_type: Edge label.
        weight: Edge weight.
    """

    id: UUID
    source_entity_id: UUID
    target_entity_id: UUID
    relationship_type: str
    weight: float

    model_config = ConfigDict(from_attributes=True)


class EntityDetailResponse(BaseModel):
    """Detailed entity response with edges and document links.

    Attributes:
        id: Entity UUID.
        canonical_name: Primary entity name.
        entity_type: Type classification.
        aliases: Alternative names.
        description: Entity description.
        document_count: Documents containing this entity.
        mention_count: Total mentions.
        edges: Connected edges.
        document_ids: IDs of documents containing this entity.
    """

    id: UUID
    canonical_name: str
    entity_type: str
    aliases: list[str]
    description: Optional[str] = None
    document_count: int
    mention_count: int
    edges: list[EdgeResponse]
    document_ids: list[str]

    model_config = ConfigDict(from_attributes=True)


class NeighborhoodResponse(BaseModel):
    """Graph neighborhood response for entity exploration.

    Attributes:
        center_entity: The starting entity.
        neighbors: Entities within hop distance.
        edges: Edges connecting center to neighbors.
        hop_depth: Number of hops traversed.
    """

    center_entity: EntityResponse
    neighbors: list[EntityResponse]
    edges: list[EdgeResponse]
    hop_depth: int


class GraphStatsResponse(BaseModel):
    """Knowledge graph statistics.

    Attributes:
        entity_count: Total entities in the graph.
        edge_count: Total edges in the graph.
        entity_type_counts: Breakdown by entity type.
    """

    entity_count: int
    edge_count: int
    entity_type_counts: dict[str, int]
