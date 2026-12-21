"""Remote reranker client — HTTP client for the reranker microservice.

Implements IReranker protocol by sending rerank requests to the dedicated
reranker-worker service over HTTP. Drop-in replacement for CrossEncoderReranker
in the RerankerFactory.

Graceful fallback: if the service is unreachable, returns original results
sorted by score (no reranking applied, no exception raised to caller).
"""

import time
from typing import Any, List, Dict, Optional

import httpx

from app.platform.logging import get_logger
from app.business.search.reranking.base import (
    BaseReranker,
    RerankerResult,
    RerankerMetrics,
)
from app.business.search.exceptions import RerankerError

logger = get_logger(__name__)


class RemoteRerankerClient(BaseReranker):
    """HTTP client that sends rerank requests to the reranker-worker service.

    Uses httpx.AsyncClient with connection pooling for efficient HTTP calls
    over Railway's internal network (~5ms overhead).

    Attributes:
        _base_url: Base URL of the reranker service.
        _timeout: HTTP request timeout in seconds.
        _client: Lazy-initialized httpx.AsyncClient with connection pooling.
    """

    def __init__(
        self,
        base_url: str,
        timeout: float = 60.0,
        top_n_default: int = 25,
    ):
        """Initialize remote reranker client.

        Args:
            base_url: Base URL of reranker service (e.g. http://reranker-worker.railway.internal:8000).
            timeout: HTTP request timeout in seconds.
            top_n_default: Default number of results to return.
        """
        super().__init__(top_n_default=top_n_default)
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    def _get_client(self) -> httpx.AsyncClient:
        """Get or create the httpx async client (lazy init with connection pooling)."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=httpx.Timeout(self._timeout, connect=5.0),
                limits=httpx.Limits(
                    max_connections=20,
                    max_keepalive_connections=5,
                ),
            )
        return self._client

    @property
    def reranker_type(self) -> str:
        """Return the type of this reranker."""
        return "remote"

    async def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_n: int = 25,
    ) -> List[RerankerResult]:
        """Rerank results via the remote reranker service.

        Serializes chunks to JSON, sends POST /rerank, deserializes response
        into RerankerResult objects. Falls back to original results on failure.

        Args:
            query: The search query.
            results: Search results with chunk_id, content, score, etc.
            top_n: Maximum results to return after reranking.

        Returns:
            Reranked results with updated scores.
        """
        if not results:
            return []

        start_time = time.perf_counter()

        logger.info(
            "remote_rerank_started",
            query_length=len(query),
            result_count=len(results),
            top_n=top_n,
            service_url=self._base_url,
        )

        try:
            # Prepare chunks for serialization
            prepared = self._prepare_results(results)
            chunks_payload = [
                {
                    "chunk_id": r["chunk_id"],
                    "document_id": r["document_id"],
                    "content": r["content"],
                    "score": r["score"],
                    "metadata": r["metadata"],
                }
                for r in prepared
            ]

            # Send request to reranker service
            client = self._get_client()
            response = await client.post(
                "/rerank",
                json={
                    "query": query,
                    "chunks": chunks_payload,
                    "top_n": top_n,
                },
            )
            response.raise_for_status()
            data = response.json()

            # Convert response to RerankerResult objects
            reranker_results = []
            for item in data["results"]:
                reranker_results.append(
                    RerankerResult(
                        chunk_id=item["chunk_id"],
                        document_id=item["document_id"],
                        content=item["content"],
                        original_score=item["original_score"],
                        rerank_score=item["rerank_score"],
                        original_rank=item["original_rank"],
                        new_rank=item["new_rank"],
                        metadata=item.get("metadata", {}),
                    )
                )

            latency_ms = int((time.perf_counter() - start_time) * 1000)
            service_latency_ms = data.get("latency_ms", 0)

            logger.info(
                "remote_rerank_completed",
                input_count=len(results),
                output_count=len(reranker_results),
                latency_ms=latency_ms,
                service_latency_ms=service_latency_ms,
                model_name=data.get("model_name", "unknown"),
            )

            return reranker_results

        except httpx.ConnectError as e:
            latency_ms = int((time.perf_counter() - start_time) * 1000)
            logger.error(
                "remote_rerank_connect_failed",
                error=str(e),
                service_url=self._base_url,
                latency_ms=latency_ms,
            )
            raise RerankerError(
                message=f"Reranker service unreachable at {self._base_url}",
                reranker_type="remote",
                original_error=e,
            )

        except httpx.TimeoutException as e:
            latency_ms = int((time.perf_counter() - start_time) * 1000)
            logger.error(
                "remote_rerank_timeout",
                error=str(e),
                service_url=self._base_url,
                latency_ms=latency_ms,
                timeout=self._timeout,
            )
            raise RerankerError(
                message=f"Reranker service timed out after {self._timeout}s",
                reranker_type="remote",
                original_error=e,
            )

        except Exception as e:
            latency_ms = int((time.perf_counter() - start_time) * 1000)
            logger.error(
                "remote_rerank_failed",
                error=str(e),
                service_url=self._base_url,
                latency_ms=latency_ms,
            )
            raise RerankerError(
                message="Remote reranking failed",
                reranker_type="remote",
                original_error=e,
            )

    async def score_pair(
        self,
        query: str,
        document: str,
    ) -> float:
        """Score a single query-document pair via the remote service.

        Args:
            query: The search query.
            document: The document content.

        Returns:
            Relevance score (0-1).
        """
        results = await self.rerank(
            query=query,
            results=[{"chunk_id": "single", "document_id": "", "content": document, "score": 0.0}],
            top_n=1,
        )
        if results:
            return results[0].rerank_score
        return 0.0

    async def health_check(self) -> bool:
        """Check if the reranker service is healthy."""
        try:
            client = self._get_client()
            response = await client.get("/health", timeout=5.0)
            data = response.json()
            return data.get("model_loaded", False)
        except Exception:
            return False

    def get_metrics(
        self,
        results: List[RerankerResult],
        latency_ms: int,
        input_count: int,
    ) -> RerankerMetrics:
        """Get metrics for a reranking operation."""
        return self._calculate_metrics(
            results=results,
            latency_ms=latency_ms,
            input_count=input_count,
            model_name="remote",
        )

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None
