"""Qdrant collection management for ColPali visual embeddings.

Manages the `documents_visual` collection with 128-dim multi-vector COSINE.
One multi-vector point per page — {id: UUID4, vector: {"colpali": [[128]×N_patches]},
payload: {org_id, document_id, page_number}}.
Qdrant native MaxSim scoring: server-side C++ comparator, single query call.

Pattern follows qdrant.py (collection creation) and service.py:_delete_document_vectors() (sync client).
"""

import logging
import uuid
from collections import defaultdict
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Dimension for ColPali/ColQwen2 patch vectors
VISUAL_VECTOR_DIM = 128


class QdrantVisualStore:
    """Manages the Qdrant visual embeddings collection with multi-vector support.

    Uses Qdrant native MaxSim comparator for server-side late interaction scoring.
    One point per page (not per patch) — each point stores all patch vectors
    as a multi-vector under the "colpali" named vector.

    Args:
        collection_name: Qdrant collection name for visual embeddings.
        qdrant_url: Qdrant server URL.
        qdrant_api_key: Optional Qdrant API key.
        timeout: Client timeout in seconds.
    """

    def __init__(
        self,
        collection_name: str = "documents_visual",
        qdrant_url: Optional[str] = None,
        qdrant_api_key: Optional[str] = None,
        timeout: int = 30,
    ):
        self._collection = collection_name
        self._qdrant_url = qdrant_url
        self._qdrant_api_key = qdrant_api_key
        self._timeout = timeout
        self._client = None

    def _get_sync_client(self):
        """Get or create the sync Qdrant client (lazy)."""
        if self._client is None:
            from qdrant_client import QdrantClient

            if self._qdrant_url:
                self._client = QdrantClient(
                    url=self._qdrant_url,
                    api_key=self._qdrant_api_key,
                    timeout=self._timeout,
                )
            else:
                self._client = QdrantClient(location=":memory:", timeout=self._timeout)
        return self._client

    def ensure_collection(self) -> None:
        """Create the visual collection with multi-vector schema if it doesn't exist.

        Uses named vector "colpali" with MultiVectorConfig(MAX_SIM) for native
        server-side MaxSim scoring. Idempotent — skips if collection exists.
        """
        from qdrant_client.models import (
            Distance,
            MultiVectorComparator,
            MultiVectorConfig,
            PayloadSchemaType,
            VectorParams,
        )

        client = self._get_sync_client()
        collections = client.get_collections()
        collection_names = [c.name for c in collections.collections]

        if self._collection not in collection_names:
            client.create_collection(
                collection_name=self._collection,
                vectors_config={
                    "colpali": VectorParams(
                        size=VISUAL_VECTOR_DIM,
                        distance=Distance.COSINE,
                        multivector_config=MultiVectorConfig(
                            comparator=MultiVectorComparator.MAX_SIM
                        ),
                    )
                },
            )
            logger.info(f"visual_collection_created collection={self._collection}")

            indexes = [
                ("org_id", PayloadSchemaType.KEYWORD),
                ("document_id", PayloadSchemaType.KEYWORD),
                ("page_number", PayloadSchemaType.INTEGER),
            ]
            for field_name, field_schema in indexes:
                client.create_payload_index(
                    collection_name=self._collection,
                    field_name=field_name,
                    field_schema=field_schema,
                )
            logger.info(
                f"visual_payload_indexes_created collection={self._collection} count={len(indexes)}"
            )
        else:
            logger.info(f"visual_collection_exists collection={self._collection}")

    def recreate_collection(self) -> None:
        """Delete and recreate collection with current multi-vector schema.

        Used for one-shot schema migration (e.g., single-vector → multi-vector).
        Safe to call even if collection doesn't exist — delete errors are caught.
        Forces creation regardless of prior state (checks collection_exists after delete).
        """
        client = self._get_sync_client()
        try:
            if client.collection_exists(self._collection):
                client.delete_collection(self._collection)
                logger.info(f"visual_collection_deleted collection={self._collection}")
        except Exception as e:
            logger.warning(f"visual_collection_delete_skipped collection={self._collection} error={e}")
        self.ensure_collection()
        logger.info(f"visual_collection_recreated collection={self._collection}")

    def upsert_patches(
        self,
        patches: list[dict[str, Any]],
        document_id: str,
        org_id: str,
    ) -> int:
        """Upsert patch vectors as multi-vector points (one per page).

        Groups patches by page_number and creates one multi-vector point per page.
        Each point stores all patch vectors under the "colpali" named vector.

        Args:
            patches: List of {page_number, patch_index, vector} dicts.
            document_id: Document identifier.
            org_id: Organization identifier.

        Returns:
            Number of points upserted (one per unique page).
        """
        from qdrant_client.models import PointStruct

        if not patches:
            return 0

        # Group patches by page_number
        pages: dict[int, list[list[float]]] = defaultdict(list)
        for patch in patches:
            pages[patch["page_number"]].append(patch["vector"])

        # Create one multi-vector point per page
        client = self._get_sync_client()
        points = []
        for page_number, vectors in sorted(pages.items()):
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector={"colpali": vectors},
                    payload={
                        "org_id": org_id,
                        "document_id": document_id,
                        "page_number": page_number,
                    },
                )
            )

        # Batch upsert in chunks of 100
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            client.upsert(collection_name=self._collection, points=batch)

        logger.info(
            f"visual_patches_upserted doc_id={document_id} "
            f"pages={len(points)} total_patches={len(patches)}"
        )
        return len(points)

    def delete_document(self, document_id: str, org_id: str) -> None:
        """Delete all visual points for a document.

        Args:
            document_id: Document identifier.
            org_id: Organization identifier.
        """
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        client = self._get_sync_client()
        client.delete(
            collection_name=self._collection,
            points_selector=Filter(
                must=[
                    FieldCondition(key="document_id", match=MatchValue(value=document_id)),
                    FieldCondition(key="org_id", match=MatchValue(value=org_id)),
                ]
            ),
        )
        logger.info(f"visual_patches_deleted doc_id={document_id}")

    def close(self) -> None:
        """Close the sync Qdrant client and release resources."""
        if self._client is not None:
            self._client.close()
            self._client = None
            logger.info("visual_qdrant_client_closed")

    def search_maxsim(
        self,
        query_vectors: list[list[float]],
        org_id: str,
        top_k: int = 10,
        document_ids: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        """Search using native Qdrant MaxSim scoring (single call).

        Passes the full list of query token vectors as a multi-vector query.
        Qdrant computes MaxSim in C++ server-side. Results are per-page;
        we aggregate to per-document (max page score per document).

        Args:
            query_vectors: List of query token vectors (N_tokens x 128).
            org_id: Organization identifier.
            top_k: Maximum documents to return.
            document_ids: Optional document ID filter.

        Returns:
            List of {document_id, score, page_numbers} sorted by score desc.
        """
        from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny

        client = self._get_sync_client()

        # Build filter
        must_conditions = [
            FieldCondition(key="org_id", match=MatchValue(value=org_id)),
        ]
        if document_ids:
            must_conditions.append(
                FieldCondition(key="document_id", match=MatchAny(any=document_ids)),
            )
        query_filter = Filter(must=must_conditions)

        # Single native MaxSim query — Qdrant handles late interaction scoring in C++
        per_page_limit = min(top_k * 5, 100)
        response = client.query_points(
            collection_name=self._collection,
            query=query_vectors,
            using="colpali",
            query_filter=query_filter,
            limit=per_page_limit,
        )

        if not response.points:
            return []

        # Aggregate page results to document level (max page score per doc)
        doc_best_score: dict[str, float] = {}
        doc_pages: dict[str, set[int]] = defaultdict(set)

        for hit in response.points:
            doc_id = hit.payload["document_id"]
            score = hit.score
            page_num = hit.payload.get("page_number", 0)

            if doc_id not in doc_best_score or score > doc_best_score[doc_id]:
                doc_best_score[doc_id] = score
            doc_pages[doc_id].add(page_num)

        # Sort by score descending, return top_k
        sorted_docs = sorted(doc_best_score.items(), key=lambda x: x[1], reverse=True)[:top_k]

        return [
            {
                "document_id": doc_id,
                "score": score,
                "page_numbers": sorted(doc_pages[doc_id]),
            }
            for doc_id, score in sorted_docs
        ]
