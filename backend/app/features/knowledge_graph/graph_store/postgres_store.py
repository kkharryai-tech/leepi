"""PostgreSQL graph store — source of truth for all graph data.

Handles entity/edge CRUD, batch inserts with RETURNING (no N+1),
and 1-hop fallback queries when Neo4j is unavailable.
"""

from typing import Optional
from uuid import uuid4

from sqlalchemy import cast, literal, or_, select
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.sql import func
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.knowledge_graph.models import (
    GraphEdge,
    GraphEntity,
    GraphEntityDocument,
)
from app.platform.logging import get_logger

logger = get_logger(__name__)


class PostgresGraphStore:
    """PostgreSQL-backed graph store for entity and edge CRUD.

    Attributes:
        session: Async SQLAlchemy session.
        batch_size: Max entities/edges per INSERT statement.
    """

    def __init__(
        self,
        session: AsyncSession,
        batch_size: int = 500,
    ) -> None:
        self._session = session
        self._batch_size = batch_size

    async def add_entities_batch(
        self, entities: list[dict], org_id: str
    ) -> list[str]:
        """Insert entities in batches, returning created IDs.

        Args:
            entities: List of entity dicts with canonical_name, entity_type, aliases.
            org_id: Organization ID for tenant isolation.

        Returns:
            List of created entity ID strings.
        """
        all_ids: list[str] = []

        for start in range(0, len(entities), self._batch_size):
            batch = entities[start : start + self._batch_size]
            values = []
            for entity in batch:
                values.append(
                    {
                        "id": str(uuid4()),
                        "org_id": org_id,
                        "canonical_name": entity["canonical_name"],
                        "entity_type": entity["entity_type"],
                        "aliases": entity.get("aliases", []),
                        "description": entity.get("description"),
                        "document_count": entity.get("document_count", 0),
                        "mention_count": entity.get("mention_count", 0),
                        "properties": entity.get("properties", {}),
                    }
                )

            stmt = (
                insert(GraphEntity)
                .values(values)
                .returning(GraphEntity.id)
            )
            result = await self._session.execute(stmt)
            batch_ids = [row[0] for row in result.fetchall()]
            all_ids.extend(batch_ids)

        logger.info(
            f"pg_entities_inserted count={len(all_ids)} org_id={org_id}"
        )
        return all_ids

    async def add_edges_batch(
        self, edges: list[dict], org_id: str
    ) -> list[str]:
        """Insert edges in batches, returning created IDs.

        Uses ON CONFLICT to increment weight for existing edges.

        Args:
            edges: List of edge dicts with source_entity_id, target_entity_id.
            org_id: Organization ID for tenant isolation.

        Returns:
            List of created/updated edge ID strings.
        """
        import time as _time
        _t0 = _time.perf_counter()
        all_ids: list[str] = []

        for start in range(0, len(edges), self._batch_size):
            batch = edges[start : start + self._batch_size]
            values = []
            for edge in batch:
                values.append(
                    {
                        "id": str(uuid4()),
                        "org_id": org_id,
                        "source_entity_id": edge["source_entity_id"],
                        "target_entity_id": edge["target_entity_id"],
                        "relationship_type": edge.get(
                            "relationship_type", "CO_OCCURS"
                        ),
                        "weight": edge.get("weight", 1.0),
                        "pmi_weight": edge.get("pmi_weight"),
                        "evidence_chunk_ids": edge.get(
                            "evidence_chunk_ids", []
                        ),
                    }
                )

            stmt = (
                insert(GraphEdge)
                .values(values)
                .on_conflict_do_update(
                    index_elements=[
                        "org_id",
                        "source_entity_id",
                        "target_entity_id",
                    ],
                    set_={
                        "weight": GraphEdge.weight
                        + insert(GraphEdge).excluded.weight,
                        "pmi_weight": insert(GraphEdge).excluded.pmi_weight,
                        "evidence_chunk_ids": func.coalesce(
                            GraphEdge.evidence_chunk_ids,
                            cast(literal("[]"), JSONB),
                        ) + func.coalesce(
                            insert(GraphEdge).excluded.evidence_chunk_ids,
                            cast(literal("[]"), JSONB),
                        ),
                    },
                )
                .returning(GraphEdge.id)
            )
            result = await self._session.execute(stmt)
            batch_ids = [row[0] for row in result.fetchall()]
            all_ids.extend(batch_ids)

        _elapsed_ms = int((_time.perf_counter() - _t0) * 1000)
        logger.info(
            f"pg_edges_inserted count={len(all_ids)} "
            f"input_edges={len(edges)} elapsed_ms={_elapsed_ms} org_id={org_id}"
        )
        return all_ids

    async def get_entity_by_name(
        self, name: str, entity_type: str, org_id: str
    ) -> Optional[GraphEntity]:
        """Look up an entity by canonical name and type.

        Args:
            name: Entity canonical name.
            entity_type: Entity type (e.g., PERSON, ORGANIZATION).
            org_id: Organization ID for tenant isolation.

        Returns:
            GraphEntity if found, None otherwise.
        """
        stmt = select(GraphEntity).where(
            GraphEntity.canonical_name == name,
            GraphEntity.entity_type == entity_type,
            GraphEntity.org_id == org_id,
            GraphEntity.is_deleted == False,  # noqa: E712
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_edges_for_entity(
        self, entity_id: str, org_id: str
    ) -> list[GraphEdge]:
        """Get all edges connected to an entity.

        Args:
            entity_id: Entity ID to find edges for.
            org_id: Organization ID for tenant isolation.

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

    async def get_neighbors(
        self,
        entity_id: str,
        org_id: str,
        depth: int = 1,
        max_results: int = 20,
        document_id: Optional[str] = None,
    ) -> list[GraphEntity]:
        """Get neighboring entities via 1-hop self-JOIN fallback.

        Args:
            entity_id: Starting entity ID.
            org_id: Organization ID for tenant isolation.
            depth: Hop depth (only 1-hop supported in PostgreSQL fallback).
            max_results: Maximum results to return.
            document_id: Optional document ID to scope neighbors to.

        Returns:
            List of neighbor GraphEntity objects.
        """
        # 1-hop: find entities connected via edges
        stmt = (
            select(GraphEntity)
            .join(
                GraphEdge,
                or_(
                    GraphEdge.target_entity_id == GraphEntity.id,
                    GraphEdge.source_entity_id == GraphEntity.id,
                ),
            )
            .where(
                or_(
                    GraphEdge.source_entity_id == entity_id,
                    GraphEdge.target_entity_id == entity_id,
                ),
                GraphEdge.is_deleted == False,  # noqa: E712
                GraphEntity.is_deleted == False,  # noqa: E712
                GraphEntity.id != entity_id,
                GraphEntity.org_id == org_id,
            )
        )

        # Scope to document if provided
        if document_id:
            doc_entity_ids = select(GraphEntityDocument.entity_id).where(
                GraphEntityDocument.document_id == document_id,
                GraphEntityDocument.org_id == org_id,
                GraphEntityDocument.is_deleted == False,  # noqa: E712
            )
            stmt = stmt.where(GraphEntity.id.in_(doc_entity_ids))

        stmt = stmt.limit(max_results)
        result = await self._session.execute(stmt)
        return result.scalars().all()

    async def add_entity_document_links(
        self, links: list[dict], org_id: str
    ) -> list[str]:
        """Insert entity-document links, upserting on conflict.

        Args:
            links: List of dicts with entity_id, document_id, mention_count.
            org_id: Organization ID for tenant isolation.

        Returns:
            List of created/updated link IDs.
        """
        if not links:
            return []

        # Deduplicate by (entity_id, document_id) — same entity can appear
        # in multiple chunks, producing duplicate pairs. PostgreSQL's
        # ON CONFLICT DO UPDATE can't affect the same row twice per statement.
        merged: dict[tuple[str, str], dict] = {}
        for link in links:
            key = (link["entity_id"], link["document_id"])
            if key in merged:
                merged[key]["mention_count"] += link.get("mention_count", 1)
                merged[key]["chunk_ids"].extend(link.get("chunk_ids", []))
            else:
                merged[key] = {
                    "entity_id": link["entity_id"],
                    "document_id": link["document_id"],
                    "mention_count": link.get("mention_count", 1),
                    "chunk_ids": list(link.get("chunk_ids", [])),
                }

        values = [
            {
                "id": str(uuid4()),
                "org_id": org_id,
                **m,
            }
            for m in merged.values()
        ]

        stmt = (
            insert(GraphEntityDocument)
            .values(values)
            .on_conflict_do_update(
                index_elements=["entity_id", "document_id"],
                set_={
                    "mention_count": GraphEntityDocument.mention_count
                    + insert(GraphEntityDocument).excluded.mention_count,
                    "chunk_ids": GraphEntityDocument.chunk_ids
                    + insert(GraphEntityDocument).excluded.chunk_ids,
                },
            )
            .returning(GraphEntityDocument.id)
        )
        result = await self._session.execute(stmt)
        ids = [row[0] for row in result.fetchall()]

        logger.info(
            f"pg_entity_document_links_inserted count={len(ids)} "
            f"org_id={org_id}"
        )
        return ids
