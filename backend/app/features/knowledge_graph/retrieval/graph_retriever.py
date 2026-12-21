"""GraphRAG retriever — graph expansion for RAG pipeline integration.

Detects entities in queries, resolves them to graph IDs, traverses the
knowledge graph for neighbors, fetches associated chunks via entity-document
links, and returns chunk dicts for merging with vector search results.
Runs parallel with hybrid search via asyncio.gather.

When kg_service is None (default), lazily constructs one per retrieve()
call using get_async_db_context() for session isolation.
"""

import asyncio
import time
from typing import Optional

from app.platform.logging import get_logger

logger = get_logger(__name__)


class GraphRAGRetriever:
    """Graph-based retrieval for RAG pipeline augmentation.

    Attributes:
        _kg_service: Knowledge graph service (None = lazy construct per call).
        _entity_detector: Query entity detector.
        _hop_depth: Max traversal hops.
        _max_results: Max chunks to return.
        _score_discount: Score multiplier for graph chunks.
        _timeout_ms: Timeout for graph expansion.
    """

    def __init__(
        self,
        entity_detector: object,
        kg_service: Optional[object] = None,
        hop_depth: int = 2,
        max_results: int = 20,
        score_discount: float = 0.9,
        timeout_ms: int = 500,
    ) -> None:
        self._kg_service = kg_service
        self._entity_detector = entity_detector
        self._hop_depth = hop_depth
        self._max_results = max_results
        self._score_discount = score_discount
        self._timeout_ms = timeout_ms

    async def retrieve(
        self,
        query: str,
        org_id: str,
        document_ids: Optional[list[str]] = None,
    ) -> list[dict]:
        """Retrieve graph-expanded chunks for a query.

        Detects entities in the query, resolves them to graph entity IDs,
        traverses neighborhoods, and returns associated chunks.
        When kg_service is None, lazily constructs one with its own session.

        Args:
            query: User query string.
            org_id: Organization ID.
            document_ids: Optional document filter — scope graph to these docs.

        Returns:
            List of chunk dicts with score and content.
        """
        _t0 = time.perf_counter()
        try:
            # Detect entities in query
            entities = await self._entity_detector.detect(query)
            if not entities:
                return []

            # Lazy service construction with isolated session
            if self._kg_service is None:
                from app.platform.database.connection import (
                    get_async_db_context,
                )
                from app.features.knowledge_graph.dependencies import (
                    build_kg_service,
                )

                async with get_async_db_context() as session:
                    service = await build_kg_service(session)
                    return await asyncio.wait_for(
                        self._retrieve_with_service(
                            service, entities, org_id, document_ids
                        ),
                        timeout=self._timeout_ms / 1000.0,
                    )

            return await asyncio.wait_for(
                self._retrieve_with_service(
                    self._kg_service, entities, org_id, document_ids
                ),
                timeout=self._timeout_ms / 1000.0,
            )

        except asyncio.TimeoutError:
            elapsed_ms = int((time.perf_counter() - _t0) * 1000)
            logger.warning(
                f"graph_retrieval_timeout timeout_ms={self._timeout_ms} "
                f"elapsed_ms={elapsed_ms} org_id={org_id}"
            )
            return []
        except Exception as e:
            elapsed_ms = int((time.perf_counter() - _t0) * 1000)
            logger.warning(
                f"graph_retrieval_failed query_len={len(query)} "
                f"elapsed_ms={elapsed_ms} org_id={org_id} "
                f"error_type={type(e).__name__} error={e}"
            )
            return []

    async def _retrieve_with_service(
        self,
        service: object,
        entities: list[dict],
        org_id: str,
        document_ids: Optional[list[str]] = None,
    ) -> list[dict]:
        """Execute graph retrieval with a KG service instance.

        Flow: entity name → resolve to UUID → get neighbors → get chunks.

        Args:
            service: KnowledgeGraphService with active session.
            entities: Detected entities from query.
            org_id: Organization ID.
            document_ids: Optional document filter.

        Returns:
            List of chunk dicts from graph neighbors.
        """
        _t0 = time.perf_counter()

        # Deduplicate entities
        seen: set[str] = set()
        unique_entities = []
        for entity in entities:
            key = entity["value"]
            if key not in seen:
                seen.add(key)
                unique_entities.append(entity)

        # Step 1: Resolve entity names to UUIDs
        all_entity_ids: list[str] = []
        for entity in unique_entities:
            found = await service.find_entity_by_name(
                entity["value"],
                entity.get("type", "UNKNOWN"),
                org_id,
            )
            if found:
                all_entity_ids.append(found["id"])

        if not all_entity_ids:
            logger.debug(
                f"graph_retrieval_no_entities_resolved "
                f"detected={len(unique_entities)} org_id={org_id}"
            )
            return []

        # Step 2: Get neighbor entity IDs via graph traversal
        # Single-doc queries scope neighborhood to that document
        doc_scope = document_ids[0] if document_ids and len(document_ids) == 1 else None
        neighbor_ids: set[str] = set()
        for eid in all_entity_ids:
            neighbors = await service.get_neighborhood(
                eid, org_id, depth=self._hop_depth, document_id=doc_scope
            )
            for n in neighbors:
                nid = n.get("id") if isinstance(n, dict) else getattr(n, "id", None)
                if nid:
                    neighbor_ids.add(nid)

        # Include seed entities too
        all_relevant_ids = list(set(all_entity_ids) | neighbor_ids)

        # Step 3: Look up chunks for these entities
        chunks = await service.get_chunks_for_entities(
            all_relevant_ids, org_id, document_ids=document_ids
        )

        # Apply score discount for graph-sourced chunks
        for chunk in chunks:
            chunk["score"] = chunk.get("score", 1.0) * self._score_discount

        elapsed_ms = int((time.perf_counter() - _t0) * 1000)
        logger.info(
            f"graph_retrieval_complete "
            f"entities_found={len(all_entity_ids)} "
            f"neighbors={len(neighbor_ids)} "
            f"chunks={len(chunks)} "
            f"elapsed_ms={elapsed_ms} org_id={org_id}"
        )

        return chunks[: self._max_results]
