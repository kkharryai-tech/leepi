"""Protocol interfaces for Knowledge Graph module.

Defines contracts for graph storage, entity resolution, graph retrieval,
and the main service. All cross-domain access uses these Protocols.
"""

from typing import Protocol, Optional
from uuid import UUID


class IGraphStore(Protocol):
    """Graph storage operations (PostgreSQL or Neo4j)."""

    async def add_entities_batch(
        self, entities: list[dict], org_id: str
    ) -> list[UUID]:
        """Insert entities in batch, returning created IDs.

        Args:
            entities: List of entity dicts with canonical_name, entity_type, aliases.
            org_id: Organization ID for tenant isolation.

        Returns:
            List of created entity UUIDs.
        """
        ...

    async def add_edges_batch(
        self, edges: list[dict], org_id: str
    ) -> list[UUID]:
        """Insert edges in batch, returning created IDs.

        Args:
            edges: List of edge dicts with source_entity_id, target_entity_id, relationship_type.
            org_id: Organization ID for tenant isolation.

        Returns:
            List of created edge UUIDs.
        """
        ...

    async def get_neighbors(
        self, entity_id: UUID, org_id: str, depth: int = 1
    ) -> list[dict]:
        """Get neighboring entities within N hops.

        Args:
            entity_id: Starting entity UUID.
            org_id: Organization ID for tenant isolation.
            depth: Number of hops to traverse (1-4).

        Returns:
            List of neighbor entity dicts with relationship info.
        """
        ...

    async def get_entity_by_name(
        self, name: str, entity_type: str, org_id: str
    ) -> Optional[dict]:
        """Look up an entity by canonical name and type.

        Args:
            name: Entity canonical name.
            entity_type: Entity type (e.g., PERSON, ORGANIZATION).
            org_id: Organization ID for tenant isolation.

        Returns:
            Entity dict if found, None otherwise.
        """
        ...


class IEntityResolver(Protocol):
    """Entity deduplication across documents."""

    async def resolve(
        self, name: str, entity_type: str, existing: list
    ) -> Optional[UUID]:
        """Resolve a single entity against existing entities.

        Args:
            name: Entity name to resolve.
            entity_type: Entity type for matching.
            existing: List of existing entity objects to match against.

        Returns:
            UUID of matching entity, or None if no match found.
        """
        ...

    async def resolve_batch(
        self, entities: list[dict], existing: list
    ) -> dict:
        """Resolve a batch of entities against existing entities.

        Args:
            entities: List of entity dicts to resolve.
            existing: List of existing entity objects to match against.

        Returns:
            Mapping of input entity key to resolved UUID (or None for new).
        """
        ...


class IGraphRetriever(Protocol):
    """Graph-based retrieval for RAG pipeline integration."""

    async def retrieve(self, query: str, org_id: str) -> list:
        """Retrieve graph-expanded chunks for a query.

        Args:
            query: User query string.
            org_id: Organization ID for tenant isolation.

        Returns:
            List of chunk results from graph expansion.
        """
        ...


class IKnowledgeGraphService(Protocol):
    """Main service for building, querying, and managing the knowledge graph."""

    async def build_full_graph(self, org_id: str) -> dict:
        """Build complete knowledge graph from all documents in an org.

        Args:
            org_id: Organization ID.

        Returns:
            Build statistics dict with entity_count, edge_count.
        """
        ...

    async def incremental_update(
        self,
        enrichment_metadata: list[dict],
        document_id: str,
        org_id: str,
    ) -> dict:
        """Update graph incrementally from a single document's enrichment.

        Args:
            enrichment_metadata: Entity metadata from chunk enrichment.
            document_id: Document ID being processed.
            org_id: Organization ID.

        Returns:
            Update statistics dict.
        """
        ...

    async def get_entity(self, entity_id: UUID, org_id: str) -> dict:
        """Get entity detail by ID.

        Args:
            entity_id: Entity UUID.
            org_id: Organization ID for tenant isolation.

        Returns:
            Entity detail dict with edges and documents.
        """
        ...

    async def list_entities(
        self,
        org_id: str,
        entity_type: Optional[str],
        document_id: Optional[str],
        page: int,
        page_size: int,
    ) -> dict:
        """List entities with pagination and optional type/document filter.

        Args:
            org_id: Organization ID.
            entity_type: Optional type filter.
            document_id: Optional document filter.
            page: Page number (1-based).
            page_size: Items per page.

        Returns:
            Paginated result dict with items and total count.
        """
        ...
