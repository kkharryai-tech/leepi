"""PostgreSQL CRUD repository for Knowledge Graph entities and edges.

Provides paginated listing, entity lookup, and relationship queries.
All operations use async SQLAlchemy patterns with org_id filtering.
"""

from typing import Optional
from uuid import UUID

from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.knowledge_graph.models import (
    GraphEdge,
    GraphEntity,
    GraphEntityDocument,
)
from app.platform.logging import get_logger

logger = get_logger(__name__)


class KnowledgeGraphRepository:
    """Data access layer for Knowledge Graph entities and edges.

    Attributes:
        session: Async SQLAlchemy session.
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_entity_by_id(
        self, entity_id: str, org_id: str
    ) -> Optional[GraphEntity]:
        """Get entity by ID with org_id filtering.

        Args:
            entity_id: Entity UUID string.
            org_id: Organization ID for tenant isolation.

        Returns:
            GraphEntity if found, None otherwise.
        """
        stmt = select(GraphEntity).where(
            GraphEntity.id == entity_id,
            GraphEntity.org_id == org_id,
            GraphEntity.is_deleted == False,  # noqa: E712
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_entities(
        self,
        org_id: str,
        entity_type: Optional[str] = None,
        document_id: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[GraphEntity], int]:
        """List entities with pagination and optional type/document filter.

        Args:
            org_id: Organization ID.
            entity_type: Optional type filter.
            document_id: Optional document filter — only entities linked to this doc.
            page: Page number (1-based).
            page_size: Items per page.

        Returns:
            Tuple of (entity list, total count).
        """
        base = select(GraphEntity).where(
            GraphEntity.org_id == org_id,
            GraphEntity.is_deleted == False,  # noqa: E712
        )
        if entity_type:
            base = base.where(GraphEntity.entity_type == entity_type)
        if document_id:
            base = base.where(
                GraphEntity.id.in_(
                    select(GraphEntityDocument.entity_id).where(
                        GraphEntityDocument.document_id == document_id,
                        GraphEntityDocument.org_id == org_id,
                        GraphEntityDocument.is_deleted == False,  # noqa: E712
                    )
                )
            )

        # Count
        count_stmt = select(func.count()).select_from(base.subquery())
        count_result = await self._session.execute(count_stmt)
        total = count_result.scalar() or 0

        # Paginate
        offset = (page - 1) * page_size
        items_stmt = base.order_by(
            GraphEntity.mention_count.desc()
        ).offset(offset).limit(page_size)
        items_result = await self._session.execute(items_stmt)
        items = items_result.scalars().all()

        return items, total

    async def get_edges_for_entity(
        self, entity_id: str, org_id: str
    ) -> list[GraphEdge]:
        """Get all edges connected to an entity.

        Args:
            entity_id: Entity ID.
            org_id: Organization ID.

        Returns:
            List of GraphEdge objects.
        """
        stmt = select(GraphEdge).where(
            or_(
                GraphEdge.source_entity_id == entity_id,
                GraphEdge.target_entity_id == entity_id,
            ),
            GraphEdge.org_id == org_id,
            GraphEdge.is_deleted == False,  # noqa: E712
        )
        result = await self._session.execute(stmt)
        return result.scalars().all()

    async def get_entity_documents(
        self, entity_id: str, org_id: str
    ) -> list[GraphEntityDocument]:
        """Get document links for an entity.

        Args:
            entity_id: Entity ID.
            org_id: Organization ID.

        Returns:
            List of GraphEntityDocument objects.
        """
        stmt = select(GraphEntityDocument).where(
            GraphEntityDocument.entity_id == entity_id,
            GraphEntityDocument.org_id == org_id,
        )
        result = await self._session.execute(stmt)
        return result.scalars().all()

    async def get_entity_count(self, org_id: str) -> int:
        """Count total non-deleted entities for an org.

        Args:
            org_id: Organization ID.

        Returns:
            Entity count.
        """
        stmt = select(func.count(GraphEntity.id)).where(
            GraphEntity.org_id == org_id,
            GraphEntity.is_deleted == False,  # noqa: E712
        )
        result = await self._session.execute(stmt)
        return result.scalar() or 0

    async def get_edge_count(self, org_id: str) -> int:
        """Count total edges for an org.

        Args:
            org_id: Organization ID.

        Returns:
            Edge count.
        """
        stmt = select(func.count(GraphEdge.id)).where(
            GraphEdge.org_id == org_id,
            GraphEdge.is_deleted == False,  # noqa: E712
        )
        result = await self._session.execute(stmt)
        return result.scalar() or 0

    async def get_entity_type_counts(
        self, org_id: str
    ) -> dict[str, int]:
        """Get entity counts grouped by type.

        Args:
            org_id: Organization ID.

        Returns:
            Dict mapping entity_type to count.
        """
        stmt = (
            select(
                GraphEntity.entity_type,
                func.count(GraphEntity.id),
            )
            .where(
                GraphEntity.org_id == org_id,
                GraphEntity.is_deleted == False,  # noqa: E712
            )
            .group_by(GraphEntity.entity_type)
        )
        result = await self._session.execute(stmt)
        return {row[0]: row[1] for row in result.fetchall()}

    async def get_chunk_ids_for_entities(
        self,
        entity_ids: list[str],
        org_id: str,
        document_ids: Optional[list[str]] = None,
    ) -> list[str]:
        """Get all chunk IDs associated with given entities.

        Args:
            entity_ids: List of entity IDs to look up.
            org_id: Organization ID for tenant isolation.
            document_ids: Optional document filter — only chunks from these docs.

        Returns:
            Deduplicated list of chunk_id strings.
        """
        if not entity_ids:
            return []

        stmt = select(GraphEntityDocument.chunk_ids).where(
            GraphEntityDocument.entity_id.in_(entity_ids),
            GraphEntityDocument.org_id == org_id,
            GraphEntityDocument.is_deleted == False,  # noqa: E712
        )
        if document_ids:
            stmt = stmt.where(
                GraphEntityDocument.document_id.in_(document_ids)
            )
        result = await self._session.execute(stmt)
        all_chunk_ids: set[str] = set()
        for row in result.scalars().all():
            if row:
                all_chunk_ids.update(row)
        logger.debug(
            f"chunk_ids_for_entities entity_count={len(entity_ids)} "
            f"chunk_count={len(all_chunk_ids)} org_id={org_id}"
        )
        return list(all_chunk_ids)

    async def find_entity_by_name(
        self, name: str, entity_type: str, org_id: str
    ) -> GraphEntity | None:
        """Indexed exact lookup by canonical_name + entity_type + org_id.

        Args:
            name: Entity canonical name.
            entity_type: Entity type.
            org_id: Organization ID.

        Returns:
            GraphEntity if found, None otherwise.
        """
        normalized = name.strip().lower()
        stmt = select(GraphEntity).where(
            func.lower(GraphEntity.canonical_name) == normalized,
            GraphEntity.entity_type == entity_type,
            GraphEntity.org_id == org_id,
            GraphEntity.is_deleted == False,  # noqa: E712
        ).limit(1)
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def find_fuzzy_candidates(
        self, entity_type: str, org_id: str, max_candidates: int = 1000
    ) -> list[GraphEntity]:
        """Load same-type entities for fuzzy matching.

        Args:
            entity_type: Entity type to filter by.
            org_id: Organization ID.
            max_candidates: Max entities to load (prevents OOM on large orgs).

        Returns:
            List of same-type GraphEntity objects (bounded).
        """
        stmt = (
            select(GraphEntity)
            .where(
                GraphEntity.entity_type == entity_type,
                GraphEntity.org_id == org_id,
                GraphEntity.is_deleted == False,  # noqa: E712
            )
            .order_by(GraphEntity.mention_count.desc())
            .limit(max_candidates)
        )
        result = await self._session.execute(stmt)
        return result.scalars().all()

    async def increment_entity_counters(
        self, entity_ids: list[str], org_id: str
    ) -> None:
        """Increment document_count and mention_count for resolved entities.

        Args:
            entity_ids: List of entity IDs to increment.
            org_id: Organization ID for tenant isolation.
        """
        if not entity_ids:
            return
        stmt = (
            update(GraphEntity)
            .where(
                GraphEntity.id.in_(entity_ids),
                GraphEntity.org_id == org_id,
            )
            .values(
                document_count=GraphEntity.document_count + 1,
                mention_count=GraphEntity.mention_count + 1,
            )
        )
        result = await self._session.execute(stmt)
        logger.info(
            f"entity_counters_incremented count={result.rowcount} "
            f"requested={len(entity_ids)} org_id={org_id}"
        )

    async def get_all_entities(
        self, org_id: str
    ) -> list[GraphEntity]:
        """Get all non-deleted entities for an org (used for resolution).

        Args:
            org_id: Organization ID.

        Returns:
            List of all GraphEntity objects.
        """
        stmt = select(GraphEntity).where(
            GraphEntity.org_id == org_id,
            GraphEntity.is_deleted == False,  # noqa: E712
        )
        result = await self._session.execute(stmt)
        return result.scalars().all()

    # Aliases used by LinkPredictionService
    list_all_entities = get_all_entities

    async def list_all_edges(
        self, org_id: str
    ) -> list[GraphEdge]:
        """Get all non-deleted edges for an org.

        Args:
            org_id: Organization ID.

        Returns:
            List of all GraphEdge objects.
        """
        stmt = select(GraphEdge).where(
            GraphEdge.org_id == org_id,
            GraphEdge.is_deleted == False,  # noqa: E712
        )
        result = await self._session.execute(stmt)
        return result.scalars().all()

    async def list_entities_for_document(
        self, document_id: str, org_id: str
    ) -> list[GraphEntity]:
        """Get entities linked to a specific document.

        Args:
            document_id: Document ID to filter by.
            org_id: Organization ID.

        Returns:
            List of GraphEntity objects linked to the document.
        """
        entity_ids_subq = (
            select(GraphEntityDocument.entity_id)
            .where(
                GraphEntityDocument.document_id == document_id,
                GraphEntityDocument.org_id == org_id,
                GraphEntityDocument.is_deleted == False,  # noqa: E712
            )
        )
        stmt = select(GraphEntity).where(
            GraphEntity.id.in_(entity_ids_subq),
            GraphEntity.org_id == org_id,
            GraphEntity.is_deleted == False,  # noqa: E712
        )
        result = await self._session.execute(stmt)
        return result.scalars().all()

    async def list_links_for_document(
        self, document_id: str, org_id: str
    ) -> list[GraphEntityDocument]:
        """Get all entity-document links for a specific document.

        Used by the decoupled Neo4j sync task to project FOUND_IN
        relationships from PG to Neo4j.

        Args:
            document_id: Document ID.
            org_id: Organization ID.

        Returns:
            List of GraphEntityDocument objects for this document.
        """
        stmt = select(GraphEntityDocument).where(
            GraphEntityDocument.document_id == document_id,
            GraphEntityDocument.org_id == org_id,
            GraphEntityDocument.is_deleted == False,  # noqa: E712
        )
        result = await self._session.execute(stmt)
        return result.scalars().all()

    async def list_edges_for_entities(
        self, entity_ids: list[str], org_id: str
    ) -> list[GraphEdge]:
        """Get edges where at least one endpoint is in the given entity set.

        Uses OR logic so cross-document edges (where one endpoint is outside
        the document's entity set) are included. This is critical for the
        decoupled Neo4j sync path to capture all CO_OCCURS relationships.

        Args:
            entity_ids: Entity IDs to scope to.
            org_id: Organization ID.

        Returns:
            List of GraphEdge objects with at least one endpoint in entity_ids.
        """
        if not entity_ids:
            return []
        stmt = select(GraphEdge).where(
            or_(
                GraphEdge.source_entity_id.in_(entity_ids),
                GraphEdge.target_entity_id.in_(entity_ids),
            ),
            GraphEdge.org_id == org_id,
            GraphEdge.is_deleted == False,  # noqa: E712
        )
        result = await self._session.execute(stmt)
        return result.scalars().all()

    async def get_entities_by_ids(
        self, entity_ids: list[str], org_id: str
    ) -> list[GraphEntity]:
        """Load entities by ID list (batch).

        Used to resolve external entity endpoints for cross-document edges.

        Args:
            entity_ids: Entity IDs to load.
            org_id: Organization ID.

        Returns:
            List of GraphEntity objects matching the IDs.
        """
        if not entity_ids:
            return []
        stmt = select(GraphEntity).where(
            GraphEntity.id.in_(entity_ids),
            GraphEntity.org_id == org_id,
            GraphEntity.is_deleted == False,  # noqa: E712
        )
        result = await self._session.execute(stmt)
        return result.scalars().all()

    async def get_org_entity_frequencies(
        self, entity_ids: list[str], org_id: str
    ) -> dict[str, int]:
        """Get org-wide chunk frequency for entities.

        Sums mention_count across all documents for each entity,
        giving the total number of chunks containing the entity org-wide.
        Used for correct PMI computation with consistent org-level scope.

        Args:
            entity_ids: Entity IDs to query.
            org_id: Organization ID.

        Returns:
            Mapping {entity_id: total_mention_count}.
        """
        if not entity_ids:
            return {}
        stmt = select(
            GraphEntityDocument.entity_id,
            func.sum(GraphEntityDocument.mention_count),
        ).where(
            GraphEntityDocument.entity_id.in_(entity_ids),
            GraphEntityDocument.org_id == org_id,
            GraphEntityDocument.is_deleted == False,  # noqa: E712
        ).group_by(GraphEntityDocument.entity_id)
        result = await self._session.execute(stmt)
        return {str(row[0]): int(row[1]) for row in result.all()}

    async def get_document_title(
        self, document_id: str, org_id: str
    ) -> str:
        """Load document title from PG (raw SQL to avoid cross-domain import).

        Args:
            document_id: Document UUID.
            org_id: Organization ID.

        Returns:
            Document title or empty string if not found.
        """
        from sqlalchemy import text
        result = await self._session.execute(
            text(
                "SELECT title FROM documents "
                "WHERE id = :id AND org_id = :org_id"
            ),
            {"id": document_id, "org_id": org_id},
        )
        row = result.fetchone()
        return row[0] if row else ""
