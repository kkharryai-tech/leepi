"""Knowledge Graph service — orchestrates build, query, and management.

Coordinates PostgresGraphStore (source of truth), Neo4jGraphStore (graph queries),
EntityResolver (deduplication), and GraphQueryCache (TTLCache).
Uses explicit session.commit() for background task safety.
"""

import re
import time
from collections import defaultdict
from typing import Optional

from sqlalchemy import func, select

from app.features.knowledge_graph.cache.graph_cache import GraphQueryCache
from app.features.knowledge_graph.exceptions import NodeNotFoundError
from app.features.knowledge_graph.graph_store.factory import (
    GraphStoreFactory,
)
from app.features.knowledge_graph.repository import (
    KnowledgeGraphRepository,
)
from app.features.knowledge_graph.resolution.resolver import EntityResolver
from app.platform.logging import get_logger

logger = get_logger(__name__)

# Entity prefix in enrichment metadata keys (e.g. "entities_person", "entities_drug").
# Auto-discovered at runtime — no hardcoded type list needed.
_ENTITY_KEY_PREFIX = "entities_"


class KnowledgeGraphService:
    """Main service for building, querying, and managing the knowledge graph.

    Attributes:
        _session: Async SQLAlchemy session.
        _store_factory: Dual-store factory with circuit breaker.
        _resolver: Entity resolution chain.
        _cache: Graph query cache.
        _repository: PostgreSQL CRUD repository.
    """

    # Compiled regex for HTML/CSS junk detection — shared across instances.
    _HTML_CSS_RE = re.compile(
        r'[{}<>;]|font|margin|padding|style=|class=|href=',
        re.IGNORECASE,
    )
    # Compiled regex for pure numeric detection.
    _PURE_NUMERIC_RE = re.compile(r'^\d+\.?\d*$')

    def __init__(
        self,
        session: object,
        store_factory: GraphStoreFactory,
        entity_resolver: EntityResolver,
        cache: GraphQueryCache,
        repository: KnowledgeGraphRepository,
        batch_size: int = 500,
        cooccurrence_min_count: int = 1,
        pmi_filter_negative: bool = True,
        entity_type_blocklist: frozenset[str] | None = None,
        entity_min_length: int = 0,
        enable_content_filter: bool = False,
        edge_min_pmi: float = 0.0,
    ) -> None:
        self._session = session
        self._store_factory = store_factory
        self._resolver = entity_resolver
        self._cache = cache
        self._repository = repository
        self._batch_size = batch_size
        self._cooccurrence_min_count = cooccurrence_min_count
        self._pmi_filter_negative = pmi_filter_negative
        self._entity_type_blocklist = entity_type_blocklist or frozenset()
        self._entity_min_length = entity_min_length
        self._enable_content_filter = enable_content_filter
        self._edge_min_pmi = edge_min_pmi

    async def incremental_update(
        self,
        enrichment_metadata: list[dict],
        document_id: str,
        org_id: str,
        neo4j_sync: bool = True,
        document_title: str = "",
    ) -> dict:
        """Update graph incrementally from document enrichment.

        Extracts entities from enrichment metadata, resolves against existing
        graph, creates new entities for unmatched, builds co-occurrence edges,
        and optionally syncs to Neo4j.

        Args:
            enrichment_metadata: Entity metadata from chunk enrichment.
            document_id: Document being processed.
            org_id: Organization ID.
            document_title: Document title for Neo4j Document node.

        Returns:
            Update statistics dict.
        """
        try:
            _t_start = time.perf_counter()

            if not enrichment_metadata:
                return {"entities_created": 0, "edges_created": 0}

            # Extract entities from enrichment metadata
            all_entities = self._extract_entities(enrichment_metadata)
            if not all_entities:
                return {"entities_created": 0, "edges_created": 0}

            # --- Phase 1: Resolution (per-type batching) ---
            _t0 = time.perf_counter()
            name_to_id: dict[tuple[str, str], str] = {}
            # canonical_map: entity_id → (pg_canonical_name, entity_type)
            # Ensures Neo4j uses PG canonical names, not raw NER extraction names
            canonical_map: dict[str, tuple[str, str]] = {}
            new_entities = []
            resolved_count = 0

            # Group extracted entities by type for targeted DB loading
            by_type: dict[str, list[dict]] = defaultdict(list)
            for entity in all_entities:
                by_type[entity["type"]].append(entity)

            for entity_type, entities_of_type in by_type.items():
                same_type = await self._repository.find_fuzzy_candidates(
                    entity_type, org_id
                )
                # Build id→canonical_name lookup from PG candidates
                candidate_names = {
                    str(e.id): e.canonical_name for e in same_type
                }
                for entity in entities_of_type:
                    resolved_id = self._resolver.resolve_tiers_1_2(
                        entity["name"], entity["type"], same_type
                    )
                    if resolved_id:
                        resolved_count += 1
                        name_to_id[(entity["name"], entity["type"])] = resolved_id
                        # Use PG canonical name, not extraction name
                        pg_canonical = candidate_names.get(
                            resolved_id, entity["name"]
                        )
                        canonical_map[resolved_id] = (
                            pg_canonical, entity["type"]
                        )
                    else:
                        new_entities.append(entity)

            _t_resolve = int((time.perf_counter() - _t0) * 1000)

            # Increment counters for all resolved entities
            resolved_ids = list(name_to_id.values())
            if resolved_ids:
                await self._repository.increment_entity_counters(
                    resolved_ids, org_id
                )

            # --- Phase 2: Entity creation (PG) ---
            _t0 = time.perf_counter()
            created_ids = []
            if new_entities:
                entity_dicts = [
                    {
                        "canonical_name": e["name"],
                        "entity_type": e["type"],
                        "aliases": [],
                        "document_count": 1,
                        "mention_count": 1,
                    }
                    for e in new_entities
                ]
                pg_store = self._store_factory.postgres_store
                created_ids = await pg_store.add_entities_batch(
                    entity_dicts, org_id
                )

                # Add newly created IDs to name_to_id + canonical_map
                for cid, e in zip(created_ids, new_entities):
                    name_to_id[(e["name"], e["type"])] = cid
                    canonical_map[cid] = (e["name"], e["type"])

            # Intermediate commit after entity creation
            await self._session.commit()

            # Sync ALL entities to Neo4j (resolved + new, using canonical names)
            neo4j_store = self._store_factory.neo4j_store
            neo4j_entity_sync_ok = False
            if neo4j_sync and neo4j_store is not None and canonical_map:
                try:
                    all_neo4j_entities = [
                        {
                            "id": eid,
                            "canonical_name": cname,
                            "entity_type": etype,
                            "aliases": [],
                        }
                        for eid, (cname, etype) in canonical_map.items()
                    ]
                    await neo4j_store.add_entities_batch(
                        all_neo4j_entities, org_id
                    )
                    neo4j_entity_sync_ok = True
                except Exception as e:
                    logger.error(
                        f"neo4j_entity_sync_failed doc_id={document_id} "
                        f"org_id={org_id} entities={len(canonical_map)} error={e}"
                    )
                    self._store_factory.record_neo4j_failure()

            _t_create = int((time.perf_counter() - _t0) * 1000)

            # --- Phase 3: Entity-document links ---
            _t0 = time.perf_counter()
            links_created = 0
            if name_to_id:
                entity_chunks = self._map_entity_chunks(
                    enrichment_metadata, name_to_id
                )
                link_dicts = [
                    {
                        "entity_id": eid,
                        "document_id": document_id,
                        "mention_count": len(chunks) or 1,
                        "chunk_ids": list(chunks),
                    }
                    for (name, etype), eid in name_to_id.items()
                    for chunks in [entity_chunks.get((name, etype), set())]
                ]
                pg_store = self._store_factory.postgres_store
                await pg_store.add_entity_document_links(link_dicts, org_id)
                links_created = len(link_dicts)

                # Sync Document node + FOUND_IN to Neo4j (skip if entity sync failed)
                if neo4j_sync and neo4j_store is not None and neo4j_entity_sync_ok:
                    try:
                        await neo4j_store.ensure_document_node(
                            document_id, org_id, title=document_title
                        )
                        # Build FOUND_IN links using canonical names
                        neo4j_links = []
                        for (name, etype), eid in name_to_id.items():
                            cname, ctype = canonical_map.get(
                                eid, (name, etype)
                            )
                            chunks = entity_chunks.get(
                                (name, etype), set()
                            )
                            neo4j_links.append({
                                "canonical_name": cname,
                                "entity_type": ctype,
                                "document_id": document_id,
                                "org_id": org_id,
                                "mention_count": len(chunks) or 1,
                            })
                        await neo4j_store.add_found_in_relationships(
                            neo4j_links, org_id
                        )
                    except Exception as e:
                        logger.error(
                            f"neo4j_doc_link_sync_failed doc_id={document_id} "
                            f"org_id={org_id} links={len(neo4j_links)} error={e}"
                        )

            # Intermediate commit after links
            await self._session.commit()

            _t_links = int((time.perf_counter() - _t0) * 1000)

            # --- Phase 4: Co-occurrence edges ---
            _t0 = time.perf_counter()
            edge_count = await self._build_cooccurrence_edges(
                enrichment_metadata, org_id, name_to_id, canonical_map,
                neo4j_entity_sync_ok=neo4j_entity_sync_ok if neo4j_sync else False,
            )
            _t_edges = int((time.perf_counter() - _t0) * 1000)

            # Invalidate cache for this org
            self._cache.invalidate_org(org_id)

            _t_total = int((time.perf_counter() - _t_start) * 1000)

            logger.info(
                f"kg_incremental_update doc_id={document_id} org_id={org_id} "
                f"resolved={resolved_count} new={len(created_ids)} "
                f"links={links_created} edges={edge_count} "
                f"resolve_ms={_t_resolve} create_ms={_t_create} "
                f"links_ms={_t_links} edges_ms={_t_edges} total_ms={_t_total}"
            )

            return {
                "entities_created": len(created_ids),
                "entities_resolved": resolved_count,
                "edges_created": edge_count,
                "links_created": links_created,
                "resolve_ms": _t_resolve,
                "create_ms": _t_create,
                "links_ms": _t_links,
                "edges_ms": _t_edges,
                "total_ms": _t_total,
            }

        except Exception as e:
            logger.error(
                f"kg_incremental_update_failed doc_id={document_id} "
                f"org_id={org_id} error_type={type(e).__name__} error={e}"
            )
            return {
                "entities_created": 0,
                "edges_created": 0,
                "error": str(e),
                "error_type": type(e).__name__,
            }

    async def sync_document_to_neo4j(
        self, document_id: str, org_id: str
    ) -> dict:
        """Project a document's KG data from PG to Neo4j.

        Reads entities, links, and edges from PostgreSQL and syncs them
        to Neo4j using idempotent MERGE operations. Safe to call multiple
        times (retry-safe).

        Args:
            document_id: Document UUID.
            org_id: Organization ID.

        Returns:
            Stats dict with entities_synced, links_synced, edges_synced.
        """
        neo4j_store = self._store_factory.neo4j_store
        if neo4j_store is None:
            return {"entities_synced": 0, "error": "neo4j_store_disabled"}

        # 1. Load entities linked to this document from PG
        entities = await self._repository.list_entities_for_document(
            document_id, org_id
        )
        if not entities:
            return {"entities_synced": 0, "links_synced": 0, "edges_synced": 0}

        entity_ids = [str(e.id) for e in entities]

        # 2. Sync entities to Neo4j (MERGE — idempotent)
        neo4j_entities = [
            {
                "id": str(e.id),
                "canonical_name": e.canonical_name,
                "entity_type": e.entity_type,
                "aliases": e.aliases or [],
            }
            for e in entities
        ]
        await neo4j_store.add_entities_batch(neo4j_entities, org_id)

        # 3. Ensure Document node exists (with title from PG)
        doc_title = await self._repository.get_document_title(
            document_id, org_id
        )
        await neo4j_store.ensure_document_node(
            document_id, org_id, title=doc_title
        )

        # 4. Sync FOUND_IN relationships
        links = await self._repository.list_links_for_document(
            document_id, org_id
        )
        entity_map = {str(e.id): e for e in entities}
        neo4j_links = []
        for link in links:
            entity = entity_map.get(link.entity_id)
            if entity:
                neo4j_links.append({
                    "canonical_name": entity.canonical_name,
                    "entity_type": entity.entity_type,
                    "document_id": document_id,
                    "org_id": org_id,
                    "mention_count": link.mention_count or 1,
                })
        if neo4j_links:
            await neo4j_store.add_found_in_relationships(neo4j_links, org_id)

        # 5. Sync CO_OCCURS edges (OR logic — includes cross-document edges)
        edges = await self._repository.list_edges_for_entities(
            entity_ids, org_id
        )
        edges_synced = 0
        if edges:
            # Load external entities not in this document's entity set
            external_ids = set()
            for edge in edges:
                if edge.source_entity_id not in entity_map:
                    external_ids.add(edge.source_entity_id)
                if edge.target_entity_id not in entity_map:
                    external_ids.add(edge.target_entity_id)

            if external_ids:
                external_entities = await self._repository.get_entities_by_ids(
                    list(external_ids), org_id
                )
                for ext in external_entities:
                    entity_map[str(ext.id)] = ext

            neo4j_edges = []
            for edge in edges:
                src = entity_map.get(edge.source_entity_id)
                tgt = entity_map.get(edge.target_entity_id)
                if src and tgt:
                    neo4j_edges.append({
                        "source_name": src.canonical_name,
                        "source_type": src.entity_type,
                        "target_name": tgt.canonical_name,
                        "target_type": tgt.entity_type,
                        "weight": edge.weight or 1.0,
                        "pmi_weight": edge.pmi_weight or 0.0,
                    })
            if neo4j_edges:
                await neo4j_store.add_edges_batch(neo4j_edges, org_id)
                edges_synced = len(neo4j_edges)

        logger.info(
            f"neo4j_document_sync_completed doc_id={document_id} "
            f"entities={len(neo4j_entities)} links={len(neo4j_links)} "
            f"edges={edges_synced} org_id={org_id}"
        )

        return {
            "entities_synced": len(neo4j_entities),
            "links_synced": len(neo4j_links),
            "edges_synced": edges_synced,
        }

    async def get_entity(self, entity_id: str, org_id: str) -> dict:
        """Get entity detail by ID.

        Args:
            entity_id: Entity UUID string.
            org_id: Organization ID.

        Returns:
            Entity detail dict with edges and documents.

        Raises:
            NodeNotFoundError: If entity not found.
        """
        entity = await self._repository.get_entity_by_id(entity_id, org_id)
        if not entity:
            raise NodeNotFoundError(
                f"Entity {entity_id} not found"
            )

        edges = await self._repository.get_edges_for_entity(
            entity_id, org_id
        )
        docs = await self._repository.get_entity_documents(
            entity_id, org_id
        )

        return {
            "id": entity.id,
            "canonical_name": entity.canonical_name,
            "entity_type": entity.entity_type,
            "aliases": entity.aliases or [],
            "description": entity.description,
            "document_count": entity.document_count,
            "mention_count": entity.mention_count,
            "edges": [
                {
                    "id": e.id,
                    "source_entity_id": e.source_entity_id,
                    "target_entity_id": e.target_entity_id,
                    "relationship_type": e.relationship_type,
                    "weight": e.weight,
                }
                for e in edges
            ],
            "document_ids": [d.document_id for d in docs],
        }

    async def list_entities(
        self,
        org_id: str,
        entity_type: Optional[str] = None,
        document_id: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> dict:
        """List entities with pagination.

        Args:
            org_id: Organization ID.
            entity_type: Optional type filter.
            document_id: Optional document filter — only entities linked to this doc.
            page: Page number.
            page_size: Items per page.

        Returns:
            Paginated result dict.
        """
        items, total = await self._repository.list_entities(
            org_id, entity_type=entity_type, document_id=document_id,
            page=page, page_size=page_size,
        )

        return {
            "items": [
                {
                    "id": e.id,
                    "canonical_name": e.canonical_name,
                    "entity_type": e.entity_type,
                    "aliases": e.aliases or [],
                    "document_count": e.document_count,
                    "mention_count": e.mention_count,
                }
                for e in items
            ],
            "total": total,
            "page": page,
            "page_size": page_size,
        }

    async def get_neighborhood(
        self,
        entity_id: str,
        org_id: str,
        depth: int = 2,
        max_results: int = 20,
        document_id: Optional[str] = None,
    ) -> list:
        """Get entity neighborhood via graph traversal.

        Uses cache first, then Neo4j, then PostgreSQL fallback.

        Args:
            entity_id: Starting entity ID.
            org_id: Organization ID.
            depth: Hop depth.
            max_results: Max results.
            document_id: Optional document ID to scope to.

        Returns:
            List of neighbor dicts.
        """
        # Check cache (skip for doc-scoped queries)
        if not document_id:
            cached = self._cache.get(entity_id, org_id, depth)
            if cached is not None:
                return cached
        else:
            cached = None

        # Query graph store
        query_store = self._store_factory.get_query_store()
        try:
            neighbors = await query_store.get_neighbors(
                entity_id, org_id, depth=depth, max_results=max_results,
                document_id=document_id,
            )
        except Exception as e:
            logger.warning(
                f"graph_query_failed entity_id={entity_id} error={e}"
            )
            self._store_factory.record_neo4j_failure()
            # Fallback to PostgreSQL
            try:
                neighbors = await self._store_factory.postgres_store.get_neighbors(
                    entity_id, org_id, max_results=max_results
                )
            except Exception as fallback_error:
                logger.error(
                    f"pg_fallback_failed entity_id={entity_id} "
                    f"error={fallback_error}"
                )
                return []

        # Cache result
        self._cache.put(entity_id, org_id, depth, neighbors)
        return neighbors

    async def find_entity_by_name(
        self, name: str, entity_type: str, org_id: str
    ) -> Optional[dict]:
        """Look up entity by name for query-time resolution.

        Uses exact match via indexed PG query, then fuzzy against same-type.

        Args:
            name: Entity name from query.
            entity_type: Entity type hint (may be "UNKNOWN").
            org_id: Organization ID.

        Returns:
            Entity dict with id/canonical_name/entity_type, or None.
        """
        # Try exact match first
        entity = await self._repository.find_entity_by_name(
            name, entity_type, org_id
        )
        if entity:
            logger.debug(
                f"entity_resolved_exact name={name} type={entity_type} "
                f"id={entity.id} org_id={org_id}"
            )
            return {
                "id": entity.id,
                "canonical_name": entity.canonical_name,
                "entity_type": entity.entity_type,
            }

        # Fuzzy fallback against same-type entities
        if entity_type and entity_type != "UNKNOWN":
            candidates = await self._repository.find_fuzzy_candidates(
                entity_type, org_id
            )
            fuzzy_id = self._resolver._fuzzy.match(
                name, entity_type, candidates
            )
            if fuzzy_id:
                matched = await self._repository.get_entity_by_id(
                    fuzzy_id, org_id
                )
                if matched:
                    logger.debug(
                        f"entity_resolved_fuzzy name={name} type={entity_type} "
                        f"matched={matched.canonical_name} id={matched.id} "
                        f"candidates={len(candidates)} org_id={org_id}"
                    )
                    return {
                        "id": matched.id,
                        "canonical_name": matched.canonical_name,
                        "entity_type": matched.entity_type,
                    }

        logger.debug(
            f"entity_not_found name={name} type={entity_type} org_id={org_id}"
        )
        return None

    async def get_chunks_for_entities(
        self,
        entity_ids: list[str],
        org_id: str,
        max_chunks: int = 50,
        document_ids: Optional[list[str]] = None,
    ) -> list[dict]:
        """Get chunk content for entities via entity-document-chunk links.

        Args:
            entity_ids: List of entity UUIDs.
            org_id: Organization ID.
            max_chunks: Max chunks to return (prevents context window bloat).
            document_ids: Optional document filter — only chunks from these docs.

        Returns:
            List of chunk dicts with chunk_id, content, metadata.
        """
        chunk_ids = await self._repository.get_chunk_ids_for_entities(
            entity_ids, org_id, document_ids=document_ids
        )
        if not chunk_ids:
            logger.debug(
                f"graph_chunks_empty entity_count={len(entity_ids)} org_id={org_id}"
            )
            return []

        # Cap to prevent context window bloat
        capped_ids = chunk_ids[:max_chunks]
        logger.info(
            f"graph_chunks_retrieved entity_count={len(entity_ids)} "
            f"chunk_count={len(capped_ids)} total_available={len(chunk_ids)} "
            f"org_id={org_id}"
        )
        return [
            {
                "chunk_id": cid,
                "score": 1.0,
                "metadata": {"source": "graph"},
            }
            for cid in capped_ids
        ]

    async def get_sync_status(self, document_id: str, org_id: str) -> dict | None:
        """Get Neo4j sync status for a document.

        Args:
            document_id: Document UUID.
            org_id: Organization ID.

        Returns:
            Sync status dict or None if not found.
        """
        from app.features.knowledge_graph.models import KGSyncStatus

        result = await self._session.execute(
            select(KGSyncStatus).where(
                KGSyncStatus.document_id == document_id,
                KGSyncStatus.org_id == org_id,
                KGSyncStatus.is_deleted == False,  # noqa: E712
            )
        )
        record = result.scalar_one_or_none()
        if record is None:
            return None
        return {
            "document_id": record.document_id,
            "sync_status": record.sync_status,
            "retry_count": record.retry_count,
            "error_message": record.error_message,
            "last_attempt_at": record.last_attempt_at.isoformat() if record.last_attempt_at else None,
        }

    async def get_stats(self, org_id: str) -> dict:
        """Get knowledge graph statistics.

        Args:
            org_id: Organization ID.

        Returns:
            Stats dict with entity/edge counts.
        """
        entity_count = await self._repository.get_entity_count(org_id)
        edge_count = await self._repository.get_edge_count(org_id)
        type_counts = await self._repository.get_entity_type_counts(org_id)

        return {
            "entity_count": entity_count,
            "edge_count": edge_count,
            "entity_type_counts": type_counts,
        }

    def _is_valid_entity_name(self, name: str) -> bool:
        """Check if entity name passes content quality filters.

        Rejects: short names, HTML/CSS junk, pure numeric strings.
        Regex patterns are compiled once at class level.
        """
        stripped = name.strip()
        if len(stripped) < self._entity_min_length:
            return False
        if self._HTML_CSS_RE.search(stripped):
            return False
        if self._PURE_NUMERIC_RE.match(stripped):
            return False
        return True

    def _extract_entities(
        self, enrichment_metadata: list[dict]
    ) -> list[dict]:
        """Extract entities from enrichment metadata.

        Applies entity-type blocklist and content validation filters.

        Args:
            enrichment_metadata: List of chunk metadata dicts.

        Returns:
            Deduplicated list of entity dicts with name and type.
        """
        seen = set()
        entities = []
        blocked_count = 0
        content_filtered_count = 0

        for chunk_meta in enrichment_metadata:
            for key, value in chunk_meta.items():
                if not key.startswith(_ENTITY_KEY_PREFIX):
                    continue
                if not isinstance(value, list):
                    continue
                entity_type = key.removeprefix(_ENTITY_KEY_PREFIX).upper()

                # Phase 2A: Entity type blocklist
                if entity_type in self._entity_type_blocklist:
                    blocked_count += len([v for v in value if v])
                    continue

                for name in value:
                    if not name:
                        continue
                    # Phase 2B: Content-based validation
                    if self._enable_content_filter and not self._is_valid_entity_name(name):
                        content_filtered_count += 1
                        continue
                    if (name, entity_type) not in seen:
                        seen.add((name, entity_type))
                        entities.append(
                            {"name": name, "type": entity_type}
                        )

        if blocked_count > 0 or content_filtered_count > 0:
            logger.info(
                f"kg_entity_filter type_blocked={blocked_count} "
                f"content_filtered={content_filtered_count} "
                f"passed={len(entities)}"
            )

        return entities

    def _map_entity_chunks(
        self,
        enrichment_metadata: list[dict],
        name_to_id: dict[tuple[str, str], str],
    ) -> dict[tuple[str, str], set[str]]:
        """Map each entity to the set of chunk_ids where it appears.

        Args:
            enrichment_metadata: List of chunk metadata dicts.
            name_to_id: Mapping from (name, type) to entity ID.

        Returns:
            Dict mapping (name, type) to set of chunk_ids.
        """
        entity_chunks: dict[tuple[str, str], set[str]] = {}

        for chunk_meta in enrichment_metadata:
            chunk_id = chunk_meta.get("chunk_id")
            if not chunk_id:
                continue
            for key, value in chunk_meta.items():
                if not key.startswith(_ENTITY_KEY_PREFIX):
                    continue
                if not isinstance(value, list):
                    continue
                entity_type = key.removeprefix(_ENTITY_KEY_PREFIX).upper()
                for name in value:
                    if name and (name, entity_type) in name_to_id:
                        entity_chunks.setdefault(
                            (name, entity_type), set()
                        ).add(chunk_id)

        return entity_chunks

    async def _build_cooccurrence_edges(
        self,
        enrichment_metadata: list[dict],
        org_id: str,
        name_to_id: dict[tuple[str, str], str],
        canonical_map: dict[str, tuple[str, str]] | None = None,
        neo4j_entity_sync_ok: bool = False,
    ) -> int:
        """Build and persist co-occurrence edges with PMI weighting.

        Delegates to edge_builder for pure computation, then persists
        results to PostgreSQL and syncs to Neo4j.

        Args:
            enrichment_metadata: Chunk metadata with entities.
            org_id: Organization ID.
            name_to_id: Mapping from (entity_name, entity_type) to entity ID.
            canonical_map: Mapping from entity ID to (canonical_name, type).

        Returns:
            Number of edges created/updated.
        """
        from app.features.knowledge_graph.edge_builder import (
            build_cooccurrence_edges,
        )

        # Get org-level chunk count for accurate PMI denominator
        org_total_chunks = None
        try:
            from app.business.documents.models import DocumentChunk
            count_stmt = select(func.count(DocumentChunk.id)).where(
                DocumentChunk.org_id == org_id
            )
            count_result = await self._session.execute(count_stmt)
            org_total_chunks = count_result.scalar() or None
        except Exception as e:
            logger.error(f"pmi_org_chunk_count_failed org_id={org_id} error={e}")

        # Get org-wide entity frequencies for correct PMI scope
        org_entity_freq = None
        try:
            entity_ids = list(set(name_to_id.values()))
            if entity_ids:
                org_entity_freq = await self._repository.get_org_entity_frequencies(
                    entity_ids, org_id
                )
        except Exception as e:
            logger.error(f"pmi_org_entity_freq_failed org_id={org_id} error={e}")

        edge_dicts = build_cooccurrence_edges(
            enrichment_metadata,
            name_to_id,
            min_count=self._cooccurrence_min_count,
            filter_negative_pmi=self._pmi_filter_negative,
            org_total_chunks=org_total_chunks,
            pmi_floor=self._edge_min_pmi,
            org_entity_freq=org_entity_freq,
        )
        if not edge_dicts:
            return 0

        # Persist to PostgreSQL (upsert increments weight)
        pg_store = self._store_factory.postgres_store
        created_ids = await pg_store.add_edges_batch(edge_dicts, org_id)

        # Commit PG work (entities, links, edges) BEFORE Neo4j sync.
        # Neo4j edge sync can take 120s+ for large docs (6000+ edges).
        # If Neo4j times out (asyncio.TimeoutError), PG data is already safe.
        await self._session.commit()

        # Sync to Neo4j (non-blocking, failure OK — skip if entity sync failed)
        try:
            neo4j_store = self._store_factory.neo4j_store
            if neo4j_store and canonical_map and neo4j_entity_sync_ok:
                # Enrich edges with canonical names for Neo4j MATCH
                neo4j_edges = []
                for edge in edge_dicts:
                    src = canonical_map.get(edge["source_entity_id"])
                    tgt = canonical_map.get(edge["target_entity_id"])
                    if src and tgt:
                        neo4j_edges.append({
                            **edge,
                            "source_name": src[0],
                            "source_type": src[1],
                            "target_name": tgt[0],
                            "target_type": tgt[1],
                        })
                if neo4j_edges:
                    await neo4j_store.add_edges_batch(neo4j_edges, org_id)
        except Exception as e:
            logger.error(
                f"neo4j_edge_sync_failed org_id={org_id} "
                f"edges={len(neo4j_edges) if 'neo4j_edges' in dir() else 0} error={e}"
            )
            self._store_factory.record_neo4j_failure()

        return len(created_ids)
