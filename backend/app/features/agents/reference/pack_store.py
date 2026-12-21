"""RefPackStore — queries single ref_global Qdrant collection with pack_name filter.

Reference data (ICD-10, FDA drugs, tax codes, etc.) lives in a single Qdrant
collection. Each vector has a pack_name metadata field used for filtering.
This is shared across all organizations — no org_id filtering.

Typical usage:
    store = RefPackStore(qdrant_client, embedding_provider, pack_registry, "ref_global")
    results = await store.search("icd10", "cough diagnosis", "org-1", top_k=10)
"""

import asyncio
import logging
from typing import Any, Optional

from qdrant_client import models

logger = logging.getLogger(__name__)


class RefPackStore:
    """Queries ref_global Qdrant collection with pack_name payload filter.

    All reference packs share a single collection. Search filters by
    pack_name metadata using Qdrant payload filter (indexed via is_tenant
    for optimized per-pack HNSW subgraph search).

    Attributes:
        _qdrant_client: Qdrant async client.
        _embedding_provider: Embedding provider for query vectorization.
        _pack_registry: Pack registry for metadata lookup.
        _collection_name: Qdrant collection name (default "ref_global").
    """

    def __init__(
        self,
        qdrant_client: Any,
        embedding_provider: Any,
        pack_registry: Any,
        collection_name: str = "ref_global",
    ) -> None:
        """Initialize RefPackStore.

        Args:
            qdrant_client: Qdrant async client for search operations.
            embedding_provider: Provider with get_embeddings() method.
            pack_registry: PackRegistry for validating pack names.
            collection_name: Qdrant collection name.
        """
        self._qdrant_client = qdrant_client
        self._embedding_provider = embedding_provider
        self._pack_registry = pack_registry
        self._collection_name = collection_name

    async def search(
        self,
        pack_name: str,
        query: str,
        org_id: str,
        top_k: int = 10,
        min_score: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Search a reference pack for matching entries.

        Args:
            pack_name: Reference pack name (e.g., "icd10").
            query: Search query text.
            org_id: Organization ID (for logging only — ref data is global).
            top_k: Maximum results to return.
            min_score: Minimum similarity score threshold.

        Returns:
            List of result dicts with content, score, and metadata.
        """
        try:
            embeddings = await self._embedding_provider.get_embeddings([query])
            query_vector = embeddings[0]

            # Filter by pack_name only — ref data is global, no org_id filter
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="pack_name",
                        match=models.MatchValue(value=pack_name),
                    )
                ]
            )

            results = await self._qdrant_client.search(
                collection_name=self._collection_name,
                query_vector=query_vector,
                query_filter=query_filter,
                limit=top_k,
            )

            return [
                {
                    "content": r.payload.get("content", ""),
                    "score": r.score,
                    **{k: v for k, v in r.payload.items() if k != "content"},
                }
                for r in results
                if r.score >= min_score
            ]

        except Exception as e:
            logger.warning(f"ref_pack_search_failed pack={pack_name} error={e}")
            return []

    async def search_batch(
        self,
        pack_name: str,
        queries: list[str],
        org_id: str,
        top_k: int = 10,
    ) -> list[list[dict[str, Any]]]:
        """Search a reference pack with multiple queries concurrently.

        Args:
            pack_name: Reference pack name.
            queries: List of search queries.
            org_id: Organization ID (for logging).
            top_k: Maximum results per query.

        Returns:
            List of result lists, one per query.
        """
        if not queries:
            return []

        tasks = [
            self.search(pack_name, q, org_id, top_k=top_k)
            for q in queries
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        # Replace failed results with empty lists
        cleaned = []
        for i, r in enumerate(results):
            if isinstance(r, BaseException):
                logger.warning(f"ref_pack_batch_query_failed index={i} error={r}")
                cleaned.append([])
            else:
                cleaned.append(r)
        return cleaned
