"""Neo4j graph store — graph queries via Cypher.

Handles entity/edge sync, traversal queries, and neighbor lookups.
Uses UNWIND for batched operations and variable-length paths for multi-hop.
"""

import time
from typing import Optional

from app.features.knowledge_graph.exceptions import Neo4jConnectionError
from app.platform.logging import get_logger

logger = get_logger(__name__)


class Neo4jGraphStore:
    """Neo4j Aura Pro graph store for traversal queries.

    Attributes:
        _driver: Neo4j async driver instance.
        _database: Neo4j database name.
        _query_timeout: Query timeout in seconds.
        _connected: Whether the store is connected.
    """

    def __init__(
        self,
        driver: object,
        database: str = "neo4j",
        query_timeout: int = 15,
    ) -> None:
        self._driver = driver
        self._database = database
        self._query_timeout = query_timeout
        self._connected = False

    async def connect(self) -> None:
        """Verify connectivity to Neo4j.

        Raises:
            Neo4jConnectionError: If connection fails.
        """
        try:
            await self._driver.verify_connectivity()
            self._connected = True
            logger.info(f"neo4j_connected database={self._database}")
            await self.ensure_indexes()
        except Exception as e:
            self._connected = False
            raise Neo4jConnectionError(
                f"Failed to connect to Neo4j: {e}"
            ) from e

    async def disconnect(self) -> None:
        """Close the Neo4j driver."""
        await self._driver.close()
        self._connected = False
        logger.info("neo4j_disconnected")

    async def health_check(self) -> bool:
        """Check if Neo4j is reachable.

        Returns:
            True if connected and reachable, False otherwise.
        """
        try:
            await self._driver.verify_connectivity()
            return True
        except Exception:
            return False

    async def add_entities_batch(
        self, entities: list[dict], org_id: str
    ) -> None:
        """Sync entities to Neo4j via UNWIND MERGE on natural key.

        Args:
            entities: List of entity dicts with id, canonical_name, entity_type.
            org_id: Organization ID for tenant isolation.
        """
        cypher = """
        UNWIND $entities AS e
        MERGE (n:Entity {canonical_name: e.canonical_name, entity_type: e.entity_type, org_id: e.org_id})
        ON CREATE SET n.pg_id = e.id,
            n.aliases = e.aliases,
            n.first_seen = datetime(),
            n.last_seen = datetime(),
            n.observation_count = 1
        ON MATCH SET n.pg_id = e.id,
            n.aliases = e.aliases,
            n.last_seen = datetime(),
            n.observation_count = n.observation_count + 1
        """
        params = {
            "entities": [
                {
                    "id": e["id"],
                    "org_id": org_id,
                    "canonical_name": e["canonical_name"],
                    "entity_type": e["entity_type"],
                    "aliases": e.get("aliases", []),
                }
                for e in entities
            ]
        }

        _t0 = time.perf_counter()
        async with self._driver.session(database=self._database) as session:
            result = await session.run(cypher, params)
            await result.consume()
            elapsed_ms = int((time.perf_counter() - _t0) * 1000)
            logger.info(
                f"neo4j_entities_synced count={len(entities)} "
                f"elapsed_ms={elapsed_ms} org_id={org_id}"
            )

    async def add_edges_batch(
        self, edges: list[dict], org_id: str
    ) -> None:
        """Sync edges to Neo4j via UNWIND MERGE on canonical names.

        Args:
            edges: List of edge dicts with source_name/type, target_name/type.
            org_id: Organization ID for tenant isolation.
        """
        cypher = """
        UNWIND $edges AS e
        MATCH (s:Entity {canonical_name: e.source_name, entity_type: e.source_type, org_id: e.org_id})
        MATCH (t:Entity {canonical_name: e.target_name, entity_type: e.target_type, org_id: e.org_id})
        MERGE (s)-[r:CO_OCCURS]->(t)
        ON CREATE SET r.weight = e.weight, r.org_id = e.org_id,
            r.pmi_weight = e.pmi_weight,
            r.first_observed = datetime(),
            r.last_observed = datetime(),
            r.evidence_count = 1
        ON MATCH SET r.weight = r.weight + e.weight,
            r.pmi_weight = e.pmi_weight,
            r.last_observed = datetime(),
            r.evidence_count = r.evidence_count + 1
        """
        params = {
            "edges": [
                {
                    "source_name": e.get("source_name", ""),
                    "source_type": e.get("source_type", ""),
                    "target_name": e.get("target_name", ""),
                    "target_type": e.get("target_type", ""),
                    "org_id": org_id,
                    "weight": e.get("weight", 1),
                    "pmi_weight": e.get("pmi_weight", 0.0),
                }
                for e in edges
            ]
        }

        _t0 = time.perf_counter()
        async with self._driver.session(database=self._database) as session:
            result = await session.run(cypher, params)
            await result.consume()
            elapsed_ms = int((time.perf_counter() - _t0) * 1000)
            logger.info(
                f"neo4j_edges_synced count={len(edges)} "
                f"elapsed_ms={elapsed_ms} org_id={org_id}"
            )

    async def ensure_indexes(self) -> None:
        """Create indexes and constraints for Entity and Document nodes.

        Idempotent — uses IF NOT EXISTS. Graceful degradation on failure.
        """
        statements = [
            """
            CREATE CONSTRAINT entity_name_type_org_unique IF NOT EXISTS
            FOR (e:Entity) REQUIRE (e.canonical_name, e.entity_type, e.org_id) IS UNIQUE
            """,
            """
            CREATE CONSTRAINT document_id_org_unique IF NOT EXISTS
            FOR (d:Document) REQUIRE (d.id, d.org_id) IS UNIQUE
            """,
            """
            CREATE INDEX entity_pg_id IF NOT EXISTS
            FOR (e:Entity) ON (e.pg_id)
            """,
        ]
        async with self._driver.session(database=self._database) as session:
            try:
                for stmt in statements:
                    result = await session.run(stmt)
                    await result.consume()

                # Backfill observation_count for entities created before temporal
                # property support (ON CREATE SET n.observation_count = 1 in
                # add_entities_batch). Idempotent — matches nothing after first run.
                try:
                    backfill = await session.run(
                        "MATCH (n:Entity) WHERE n.observation_count IS NULL "
                        "SET n.observation_count = 1 "
                        "RETURN count(n) AS backfilled"
                    )
                    record = await backfill.single()
                    if record and record["backfilled"] > 0:
                        logger.info(
                            f"neo4j_observation_count_backfilled "
                            f"count={record['backfilled']}"
                        )
                except Exception:
                    pass  # best-effort backfill, non-critical

                logger.info("neo4j_indexes_ensured")
            except Exception as e:
                logger.warning(f"neo4j_ensure_indexes_failed error={e}")

    async def get_entity_by_name(
        self, name: str, entity_type: str, org_id: str
    ) -> Optional[dict]:
        """Look up an entity by name in Neo4j.

        Args:
            name: Entity canonical name.
            entity_type: Entity type.
            org_id: Organization ID for tenant isolation.

        Returns:
            Entity dict if found, None otherwise.
        """
        cypher = """
        MATCH (n:Entity {canonical_name: $name, entity_type: $type, org_id: $org_id})
        RETURN n
        LIMIT 1
        """
        async with self._driver.session(database=self._database) as session:
            result = await session.run(
                cypher,
                {"name": name, "type": entity_type, "org_id": org_id},
            )
            records = await result.data()
            if records:
                return records[0]["n"]
            return None

    async def ensure_document_node(
        self, document_id: str, org_id: str, title: str = ""
    ) -> None:
        """MERGE a Document node (idempotent).

        Args:
            document_id: Document UUID.
            org_id: Organization ID for tenant isolation.
            title: Optional document title.
        """
        cypher = """
        MERGE (d:Document {id: $doc_id, org_id: $org_id})
        ON CREATE SET d.title = $title, d.created_at = datetime()
        ON MATCH SET d.title = $title
        """
        async with self._driver.session(database=self._database) as session:
            result = await session.run(
                cypher,
                {"doc_id": document_id, "org_id": org_id, "title": title},
            )
            await result.consume()
            logger.info(
                f"neo4j_document_node_synced doc_id={document_id} org_id={org_id}"
            )

    async def add_found_in_relationships(
        self, links: list[dict], org_id: str
    ) -> None:
        """MERGE Entity-[:FOUND_IN]->Document relationships.

        Args:
            links: List of dicts with canonical_name, entity_type, document_id, mention_count.
            org_id: Organization ID for tenant isolation.
        """
        cypher = """
        UNWIND $links AS l
        MATCH (e:Entity {canonical_name: l.canonical_name, entity_type: l.entity_type, org_id: l.org_id})
        MATCH (d:Document {id: l.document_id, org_id: l.org_id})
        MERGE (e)-[r:FOUND_IN]->(d)
        ON CREATE SET r.mention_count = l.mention_count
        ON MATCH SET r.mention_count = r.mention_count + l.mention_count
        """
        _t0 = time.perf_counter()
        async with self._driver.session(database=self._database) as session:
            result = await session.run(cypher, {"links": links})
            await result.consume()
            elapsed_ms = int((time.perf_counter() - _t0) * 1000)
            logger.info(
                f"neo4j_found_in_synced count={len(links)} "
                f"elapsed_ms={elapsed_ms} org_id={org_id}"
            )

    async def get_neighbors(
        self,
        entity_id: str,
        org_id: str,
        depth: int = 1,
        max_results: int = 20,
        document_id: Optional[str] = None,
    ) -> list[dict]:
        """Get neighboring entities via variable-length path traversal.

        Args:
            entity_id: Starting entity PG UUID.
            org_id: Organization ID for tenant isolation.
            depth: Max hop depth (1-4).
            max_results: Maximum results to return.
            document_id: Optional document ID to scope to.

        Returns:
            List of neighbor entity dicts.
        """
        if document_id:
            cypher = f"""
            MATCH (start:Entity {{pg_id: $entity_id, org_id: $org_id}})
                  -[r*1..{depth}]-
                  (neighbor:Entity {{org_id: $org_id}})
            WHERE EXISTS {{
                (neighbor)-[:FOUND_IN]->(:Document {{id: $doc_id}})
            }}
            RETURN DISTINCT neighbor
            LIMIT $limit
            """
        else:
            cypher = f"""
            MATCH (start:Entity {{pg_id: $entity_id, org_id: $org_id}})
                  -[r*1..{depth}]-
                  (neighbor:Entity {{org_id: $org_id}})
            RETURN DISTINCT neighbor
            LIMIT $limit
            """
        params = {
            "entity_id": entity_id,
            "org_id": org_id,
            "limit": max_results,
        }
        if document_id:
            params["doc_id"] = document_id

        async with self._driver.session(database=self._database) as session:
            result = await session.run(cypher, params)
            records = await result.data()
            return [r["neighbor"] for r in records]
