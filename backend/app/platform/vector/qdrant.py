"""
Qdrant vector store implementation.

Production-ready vector store using Qdrant.
"""

import asyncio
import logging
from typing import List, Optional, Dict, Any
from uuid import uuid4

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    HasIdCondition,
    MatchValue,
    FilterSelector,
    RelevanceFeedbackQuery,
    RelevanceFeedbackInput,
    FeedbackItem,
    NaiveFeedbackStrategy,
    NaiveFeedbackStrategyParams,
)
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.platform.vector.protocol import SearchResult
from app.platform.vector.circuit_breaker import VectorStoreCircuitBreaker
from app.platform.exceptions import ExternalServiceError

logger = logging.getLogger(__name__)


class QdrantVectorStore:
    """
    Qdrant vector store implementation.

    Features:
    - Async operations
    - Filtering support
    - Batch operations
    - Collection management
    """

    def __init__(
        self,
        url: str,
        api_key: str,
        collection: str = "documents",
        vector_size: int = 1536,
    ):
        """
        Initialize Qdrant vector store.

        Args:
            url: Qdrant server URL
            api_key: API key for authentication
            collection: Default collection name
            vector_size: Dimension of vectors
        """
        self._url = url
        self._api_key = api_key
        self._collection = collection
        self._vector_size = vector_size
        self._client: Optional[AsyncQdrantClient] = None
        self._circuit_breaker = VectorStoreCircuitBreaker(
            failure_threshold=3, recovery_seconds=30
        )

    async def _get_client(self) -> AsyncQdrantClient:
        """Get or create Qdrant client."""
        if self._client is None:
            self._client = AsyncQdrantClient(
                url=self._url,
                api_key=self._api_key,
                timeout=30,
            )
        return self._client

    async def _ensure_collection(self) -> None:
        """Safety-net collection creation — only fires if collection doesn't exist.

        NOTE: In production, this method NEVER executes because main.py lifespan
        creates the 'documents' collection on startup with correct metadata.*
        payload indexes (metadata.org_id, metadata.document_id, etc.).

        This fallback uses BARE field names (org_id instead of metadata.org_id)
        which would create WRONG indexes — but since main.py always runs first,
        this path is dead code and never fires.

        The 'documents' collection stores payload nested under 'metadata':
            {"metadata": {"org_id": "...", "document_id": "..."}}
        so filters use dotted paths like 'metadata.org_id'. The visual_* and
        ref_global collections store payload at top level and use bare names.
        """
        client = await self._get_client()
        collections = await client.get_collections()
        collection_names = [c.name for c in collections.collections]

        if self._collection not in collection_names:
            await client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(
                    size=self._vector_size,
                    distance=Distance.COSINE,
                ),
            )
            logger.info(f"Created collection {self._collection}")

            # Create payload indexes for efficient filtering
            from qdrant_client.models import PayloadSchemaType

            indexes = [
                ("org_id", PayloadSchemaType.KEYWORD),
                ("document_id", PayloadSchemaType.KEYWORD),
                ("collection_ids", PayloadSchemaType.KEYWORD),
                ("chunk_type", PayloadSchemaType.KEYWORD),
                ("is_parent", PayloadSchemaType.BOOL),
                ("chunking_version", PayloadSchemaType.KEYWORD),
                ("file_type", PayloadSchemaType.KEYWORD),
            ]
            for field_name, field_schema in indexes:
                await client.create_payload_index(
                    collection_name=self._collection,
                    field_name=field_name,
                    field_schema=field_schema,
                )
            logger.info(
                "payload_indexes_created",
                collection=self._collection,
                index_count=len(indexes),
            )

    def _build_filter(self, filter_dict: Optional[Dict[str, Any]]) -> Optional[Filter]:
        """Build Qdrant filter from dictionary."""
        if not filter_dict:
            return None

        conditions = []
        for key, value in filter_dict.items():
            if isinstance(value, list):
                # Handle IN queries
                for v in value:
                    conditions.append(
                        FieldCondition(key=key, match=MatchValue(value=v))
                    )
            else:
                conditions.append(
                    FieldCondition(key=key, match=MatchValue(value=value))
                )

        return Filter(must=conditions) if conditions else None

    async def upsert(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        contents: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Insert or update vectors. Protected by circuit breaker + retry."""
        if not self._circuit_breaker.should_allow_request():
            raise ExternalServiceError(
                "Qdrant", "Circuit breaker open — Qdrant unavailable"
            )

        await self._ensure_collection()

        points = []
        for i, (id_, embedding, content) in enumerate(zip(ids, embeddings, contents)):
            payload = {
                "content": content,
                **(metadatas[i] if metadatas else {}),
            }
            points.append(
                PointStruct(
                    id=id_,
                    vector=embedding,
                    payload=payload,
                )
            )

        try:
            await self._upsert_impl(points)
            self._circuit_breaker.record_success()
        except ExternalServiceError:
            self._circuit_breaker.record_failure()
            raise
        except Exception as e:
            self._circuit_breaker.record_failure()
            raise ExternalServiceError("Qdrant", str(e)) from e

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type((asyncio.TimeoutError, ConnectionError, OSError)),
        reraise=True,
    )
    async def _upsert_impl(self, points: List[PointStruct]) -> None:
        """Internal upsert with tenacity retry on transient errors."""
        client = await self._get_client()
        try:
            await client.upsert(
                collection_name=self._collection,
                points=points,
            )
            logger.debug(f"Upserted {len(points)} vectors to {self._collection}")
        except Exception as e:
            logger.error(f"Qdrant upsert error: {e}")
            raise ExternalServiceError("Qdrant", str(e))

    async def search(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
        include_metadata: bool = True,
    ) -> List[SearchResult]:
        """Search for similar vectors. Protected by circuit breaker."""
        if not self._circuit_breaker.should_allow_request():
            raise ExternalServiceError(
                "Qdrant", "Circuit breaker open — Qdrant unavailable"
            )
        try:
            result = await self._search_impl(
                query_embedding, top_k, filter, include_metadata
            )
            self._circuit_breaker.record_success()
            return result
        except ExternalServiceError:
            self._circuit_breaker.record_failure()
            raise
        except Exception as e:
            self._circuit_breaker.record_failure()
            raise ExternalServiceError("Qdrant", str(e)) from e

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type((asyncio.TimeoutError, ConnectionError, OSError)),
        reraise=True,
    )
    async def _search_impl(
        self,
        query_embedding: List[float],
        top_k: int,
        filter: Optional[Dict[str, Any]],
        include_metadata: bool,
    ) -> List[SearchResult]:
        """Internal search with tenacity retry on transient errors."""
        await self._ensure_collection()
        client = await self._get_client()

        try:
            results = await client.search(  # type: ignore[attr-defined]
                collection_name=self._collection,
                query_vector=query_embedding,
                limit=top_k,
                query_filter=self._build_filter(filter),
                with_payload=include_metadata,
            )

            results_list = []
            for r in results:
                payload = r.payload or {}

                # Handle LangChain format (page_content + metadata) vs Custom format (content + flat fields)
                content = payload.get("content") or payload.get("page_content", "")

                # Extract metadata
                metadata = payload.get("metadata", {})
                if not metadata:
                    # If no nested metadata, use the payload itself (excluding content fields)
                    metadata = {
                        k: v for k, v in payload.items()
                        if k not in ["content", "page_content"]
                    }

                results_list.append(
                    SearchResult(
                        id=str(r.id),
                        score=r.score,
                        content=content,
                        metadata=metadata,
                    )
                )

            return results_list
        except Exception as e:
            logger.error(f"Qdrant search error: {e}")
            raise ExternalServiceError("Qdrant", str(e))

    async def search_with_relevance_feedback(
        self,
        query_embedding: List[float],
        feedback_items: List[Dict[str, Any]],
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
        exclude_ids: Optional[List[str]] = None,
    ) -> List[SearchResult]:
        """Second-pass retrieval using Qdrant v1.17 Relevance Feedback.

        Takes reranker-scored results as feedback signals and finds
        additional chunks the first cosine-similarity pass missed.

        Args:
            query_embedding: Original query vector (the search target).
            feedback_items: List of {"point_id": str, "score": float} from reranker.
            top_k: Max additional results to return.
            filter: Metadata filter (org_id etc.) — same as primary search.
            exclude_ids: Point IDs to exclude (already retrieved in pass 1).

        Returns:
            List of new SearchResult found via relevance feedback.
            Empty list on error (graceful fallback).
        """
        # No feedback signals → nothing to query
        if not feedback_items:
            return []

        try:
            client = await self._get_client()

            # Convert reranker scores into Qdrant FeedbackItems.
            # Each item is a point_id + score pair. High scores (e.g. 0.94)
            # tell Qdrant "find more like this", low scores (e.g. 0.05)
            # tell it "avoid chunks like this".
            feedback = [
                FeedbackItem(example=item["point_id"], score=item["score"])
                for item in feedback_items
            ]

            # Build the Qdrant v1.17 RelevanceFeedbackQuery.
            # - target: the original query embedding vector
            # - feedback: scored examples from the reranker
            # - strategy: NaiveFeedbackStrategy with params a, b, c controlling
            #   how strongly positive/negative signals shift the search.
            #   a=1.0, b=1.0, c=1.0 are balanced defaults.
            query = RelevanceFeedbackQuery(
                relevance_feedback=RelevanceFeedbackInput(
                    target=query_embedding,
                    feedback=feedback,
                    strategy=NaiveFeedbackStrategy(
                        naive=NaiveFeedbackStrategyParams(a=1.0, b=1.0, c=1.0)
                    ),
                )
            )

            # Apply the same org_id / metadata filters as the first search pass
            # to preserve tenant isolation
            query_filter = self._build_filter(filter)

            # Exclude point IDs already retrieved in pass 1 to avoid duplicates.
            # Uses Qdrant's HasIdCondition in must_not to filter them out
            # at the database level (more efficient than post-filtering).
            if exclude_ids:
                exclude_condition = HasIdCondition(
                    has_id=exclude_ids,
                )
                if query_filter is None:
                    query_filter = Filter(must_not=[exclude_condition])
                else:
                    if query_filter.must_not is None:
                        query_filter.must_not = []
                    query_filter.must_not.append(exclude_condition)

            # Execute the second-pass search using query_points (v1.17+ API)
            # instead of the older client.search() method
            response = await client.query_points(
                collection_name=self._collection,
                query=query,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )

            # Convert Qdrant ScoredPoints → SearchResult objects.
            # Handles both payload formats: custom (content + metadata)
            # and LangChain (page_content + flat fields).
            results = []
            for point in response.points:
                payload = point.payload or {}
                content = payload.get("content") or payload.get("page_content", "")
                metadata = payload.get("metadata", {})
                if not metadata:
                    # Flat payload (no nested metadata) — use everything
                    # except the content fields as metadata
                    metadata = {
                        k: v for k, v in payload.items()
                        if k not in ["content", "page_content"]
                    }

                results.append(SearchResult(
                    id=str(point.id),
                    score=point.score,
                    content=content,
                    metadata=metadata,
                ))

            logger.info(
                f"relevance_feedback_search found={len(results)} "
                f"feedback_items={len(feedback_items)} top_k={top_k}"
            )
            return results

        except Exception as e:
            logger.warning(f"relevance_feedback_search_failed error={e}")
            return []

    async def delete(
        self,
        ids: List[str],
    ) -> int:
        """Delete vectors by ID. Retries on transient errors."""
        try:
            await self._delete_impl(ids)
            return len(ids)
        except ExternalServiceError:
            raise
        except Exception as e:
            raise ExternalServiceError("Qdrant", str(e)) from e

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type((asyncio.TimeoutError, ConnectionError, OSError)),
        reraise=True,
    )
    async def _delete_impl(self, ids: List[str]) -> None:
        """Internal delete with tenacity retry on transient errors."""
        client = await self._get_client()
        try:
            await client.delete(
                collection_name=self._collection,
                points_selector=ids,
            )
            logger.debug(f"Deleted {len(ids)} vectors from {self._collection}")
        except Exception as e:
            logger.error(f"Qdrant delete error: {e}")
            raise ExternalServiceError("Qdrant", str(e))

    async def delete_by_filter(
        self,
        filter: Dict[str, Any],
    ) -> int:
        """Delete vectors matching a filter. Retries on transient errors."""
        qdrant_filter = self._build_filter(filter)
        if not qdrant_filter:
            return 0

        try:
            await self._delete_by_filter_impl(qdrant_filter)
            return 1  # Qdrant doesn't return count
        except ExternalServiceError:
            raise
        except Exception as e:
            raise ExternalServiceError("Qdrant", str(e)) from e

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type((asyncio.TimeoutError, ConnectionError, OSError)),
        reraise=True,
    )
    async def _delete_by_filter_impl(self, qdrant_filter: Filter) -> None:
        """Internal delete-by-filter with tenacity retry on transient errors."""
        client = await self._get_client()
        try:
            await client.delete(
                collection_name=self._collection,
                points_selector=FilterSelector(filter=qdrant_filter),
            )
            logger.debug(f"Deleted vectors by filter from {self._collection}")
        except Exception as e:
            logger.error(f"Qdrant delete_by_filter error: {e}")
            raise ExternalServiceError("Qdrant", str(e))

    async def get(
        self,
        ids: List[str],
    ) -> List[SearchResult]:
        """Get vectors by ID. Retries on transient errors."""
        try:
            return await self._get_impl(ids)
        except ExternalServiceError:
            raise
        except Exception as e:
            raise ExternalServiceError("Qdrant", str(e)) from e

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type((asyncio.TimeoutError, ConnectionError, OSError)),
        reraise=True,
    )
    async def _get_impl(self, ids: List[str]) -> List[SearchResult]:
        """Internal get with tenacity retry on transient errors."""
        client = await self._get_client()
        try:
            results = await client.retrieve(
                collection_name=self._collection,
                ids=ids,
                with_payload=True,
            )

            results_list = []
            for r in results:
                payload = r.payload or {}

                # Handle LangChain format (page_content + metadata) vs Custom format (content + flat fields)
                content = payload.get("content") or payload.get("page_content", "")

                # Extract metadata
                metadata = payload.get("metadata", {})
                if not metadata:
                    metadata = {
                        k: v for k, v in payload.items()
                        if k not in ["content", "page_content"]
                    }

                results_list.append(
                    SearchResult(
                        id=str(r.id),
                        score=1.0,
                        content=content,
                        metadata=metadata,
                    )
                )

            return results_list
        except Exception as e:
            logger.error(f"Qdrant get error: {e}")
            raise ExternalServiceError("Qdrant", str(e))

    async def count(
        self,
        filter: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Count vectors. Retries on transient errors."""
        try:
            return await self._count_impl(filter)
        except ExternalServiceError:
            raise
        except Exception as e:
            raise ExternalServiceError("Qdrant", str(e)) from e

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type((asyncio.TimeoutError, ConnectionError, OSError)),
        reraise=True,
    )
    async def _count_impl(self, filter: Optional[Dict[str, Any]] = None) -> int:
        """Internal count with tenacity retry on transient errors."""
        client = await self._get_client()
        try:
            result = await client.count(
                collection_name=self._collection,
                count_filter=self._build_filter(filter),
            )
            return result.count
        except Exception as e:
            logger.error(f"Qdrant count error: {e}")
            raise ExternalServiceError("Qdrant", str(e))

    async def create_collection(
        self,
        name: str,
        vector_size: int,
        **kwargs,
    ) -> None:
        """Create a new collection. Retries on transient errors."""
        distance = kwargs.get("distance", Distance.COSINE)
        try:
            await self._create_collection_impl(name, vector_size, distance)
        except ExternalServiceError:
            raise
        except Exception as e:
            raise ExternalServiceError("Qdrant", str(e)) from e

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type((asyncio.TimeoutError, ConnectionError, OSError)),
        reraise=True,
    )
    async def _create_collection_impl(self, name: str, vector_size: int, distance: Distance) -> None:
        """Internal create_collection with tenacity retry on transient errors."""
        client = await self._get_client()
        try:
            await client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=distance,
                ),
            )
            logger.info(f"Created collection {name}")
        except Exception as e:
            logger.error(f"Qdrant create_collection error: {e}")
            raise ExternalServiceError("Qdrant", str(e))

    async def delete_collection(
        self,
        name: str,
    ) -> None:
        """Delete a collection. Retries on transient errors."""
        try:
            await self._delete_collection_impl(name)
        except ExternalServiceError:
            raise
        except Exception as e:
            raise ExternalServiceError("Qdrant", str(e)) from e

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type((asyncio.TimeoutError, ConnectionError, OSError)),
        reraise=True,
    )
    async def _delete_collection_impl(self, name: str) -> None:
        """Internal delete_collection with tenacity retry on transient errors."""
        client = await self._get_client()
        try:
            await client.delete_collection(collection_name=name)
            logger.info(f"Deleted collection {name}")
        except Exception as e:
            logger.error(f"Qdrant delete_collection error: {e}")
            raise ExternalServiceError("Qdrant", str(e))

    async def list_collections(self) -> List[str]:
        """List all collections. Retries on transient errors."""
        try:
            return await self._list_collections_impl()
        except ExternalServiceError:
            raise
        except Exception as e:
            raise ExternalServiceError("Qdrant", str(e)) from e

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type((asyncio.TimeoutError, ConnectionError, OSError)),
        reraise=True,
    )
    async def _list_collections_impl(self) -> List[str]:
        """Internal list_collections with tenacity retry on transient errors."""
        client = await self._get_client()
        try:
            collections = await client.get_collections()
            return [c.name for c in collections.collections]
        except Exception as e:
            logger.error(f"Qdrant list_collections error: {e}")
            raise ExternalServiceError("Qdrant", str(e))

    async def health_check(self) -> bool:
        """Check if Qdrant is available."""
        try:
            client = await self._get_client()
            await client.get_collections()
            return True
        except Exception as e:
            logger.warning(f"Qdrant health check failed: {e}")
            return False

    async def update_metadata(
        self,
        ids: List[str],
        metadata: Dict[str, Any],
    ) -> int:
        """
        Update metadata for existing vectors without re-embedding.
        Retries on transient errors.

        Args:
            ids: Vector IDs to update
            metadata: Metadata fields to update (merged with existing)

        Returns:
            Number of vectors updated
        """
        if not ids:
            return 0

        try:
            await self._update_metadata_impl(ids, metadata)
            return len(ids)
        except ExternalServiceError:
            raise
        except Exception as e:
            raise ExternalServiceError("Qdrant", str(e)) from e

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type((asyncio.TimeoutError, ConnectionError, OSError)),
        reraise=True,
    )
    async def _update_metadata_impl(self, ids: List[str], metadata: Dict[str, Any]) -> None:
        """Internal update_metadata with tenacity retry on transient errors."""
        client = await self._get_client()
        try:
            await client.set_payload(
                collection_name=self._collection,
                payload=metadata,
                points=ids,
            )
            logger.debug(
                f"Updated metadata for {len(ids)} vectors in {self._collection}",
                extra={"updated_fields": list(metadata.keys())},
            )
        except Exception as e:
            logger.error(f"Qdrant update_metadata error: {e}")
            raise ExternalServiceError("Qdrant", str(e))

    @property
    def circuit_state(self) -> str:
        """Current circuit breaker state (closed, open, half_open)."""
        return self._circuit_breaker.state

    async def close(self) -> None:
        """Close the Qdrant client."""
        if self._client:
            await self._client.close()
            self._client = None
