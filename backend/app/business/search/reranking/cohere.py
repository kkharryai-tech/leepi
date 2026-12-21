"""
Cohere reranker implementation.

Uses the Cohere Rerank API for high-quality relevance scoring.
"""

import asyncio
import time
from typing import Optional, List, Dict, Any

from app.platform.config import get_settings
from app.platform.logging import get_logger
from app.platform.observability import traced
from app.business.search.reranking.base import (
    BaseReranker,
    RerankerResult,
    RerankerMetrics,
)
from app.business.search.exceptions import RerankerError

from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
    retry_if_exception,
)

def _should_retry_cohere(e: BaseException) -> bool:
    if isinstance(e, RerankerError):
        # Check original error for rate limits
        if e.original_error:
            err_type = type(e.original_error).__name__
            err_msg = str(e.original_error)
            if "TooManyRequests" in err_type or "429" in err_msg:
                return True
            if "500" in err_msg or "502" in err_msg or "503" in err_msg:
                return True
    return False

RETRY_DECORATOR = retry(
    wait=wait_random_exponential(multiplier=1, max=60),
    stop=stop_after_attempt(6),
    retry=retry_if_exception(_should_retry_cohere),
    reraise=True,
)

logger = get_logger(__name__)

logger = get_logger(__name__)


class CohereReranker(BaseReranker):
    """
    Cohere API-based reranker.

    Uses Cohere's Rerank endpoint for high-quality relevance scoring.
    Requires a Cohere API key.
    """

    # Available Cohere rerank models
    RERANK_ENGLISH_V2 = "rerank-english-v2.0"
    RERANK_ENGLISH_V3 = "rerank-english-v3.0"
    RERANK_MULTILINGUAL_V2 = "rerank-multilingual-v2.0"
    RERANK_MULTILINGUAL_V3 = "rerank-multilingual-v3.0"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        top_n_default: int = 10,
        max_chunks_per_doc: int = 10,
    ):
        """
        Initialize Cohere reranker.

        Args:
            api_key: Cohere API key (falls back to settings)
            model: Rerank model to use
            top_n_default: Default number of results to return
            max_chunks_per_doc: Maximum chunks per document for long docs
        """
        super().__init__(top_n_default=top_n_default)

        settings = get_settings()
        self._api_key = api_key or getattr(settings, "cohere_api_key", None)
        self._model = model or getattr(settings, "cohere_rerank_model", self.RERANK_ENGLISH_V3)
        self._max_chunks_per_doc = max_chunks_per_doc
        self._client = None
        self._initialized = False

    @property
    def reranker_type(self) -> str:
        """Return the type of this reranker."""
        return "cohere"

    def _ensure_initialized(self) -> None:
        """Lazily initialize the Cohere client."""
        if self._initialized:
            return

        if not self._api_key:
            raise RerankerError(
                message="Cohere API key not configured",
                reranker_type="cohere",
            )

        try:
            import cohere

            self._client = cohere.Client(self._api_key, timeout=30)
            self._initialized = True

            logger.info(
                "cohere_reranker_initialized",
                model=self._model,
            )

        except ImportError:
            raise RerankerError(
                message="cohere library not installed",
                reranker_type="cohere",
            )
        except Exception as e:
            raise RerankerError(
                message=f"Failed to initialize Cohere client: {str(e)}",
                reranker_type="cohere",
                original_error=e,
            )

    @traced("cohere_rerank")
    @RETRY_DECORATOR
    async def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_n: int = 10,
    ) -> List[RerankerResult]:
        """
        Rerank search results using Cohere Rerank API.

        Args:
            query: The original search query
            results: Search results to rerank
            top_n: Maximum number of results to return

        Returns:
            Reranked results with updated scores
        """
        if not results:
            return []

        start_time = time.perf_counter()

        logger.info(
            "cohere_rerank_started",
            query_length=len(query),
            result_count=len(results),
            top_n=top_n,
            model=self._model,
        )

        try:
            self._ensure_initialized()

            # Prepare results
            prepared_results = self._prepare_results(results)

            # Extract documents for Cohere
            documents = [r["content"] for r in prepared_results]

            # Call Cohere Rerank API (sync client — run in executor to avoid blocking event loop)
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self._client.rerank(  # type: ignore[union-attr]
                    query=query,
                    documents=documents,
                    top_n=min(top_n, len(documents)),
                    model=self._model,
                    max_chunks_per_doc=self._max_chunks_per_doc,
                ),
            )

            # Map scores back to results
            scores = [0.0] * len(prepared_results)
            for item in response.results:
                scores[item.index] = item.relevance_score

            # Create reranker results (only top_n from Cohere response)
            reranker_results = []
            for new_rank, item in enumerate(response.results):
                orig_result = prepared_results[item.index]
                reranker_results.append(
                    RerankerResult(
                        chunk_id=orig_result["chunk_id"],
                        document_id=orig_result["document_id"],
                        content=orig_result["content"],
                        original_score=orig_result["score"],
                        rerank_score=item.relevance_score,
                        original_rank=orig_result["original_rank"],
                        new_rank=new_rank,
                        metadata=orig_result["metadata"],
                    )
                )

            latency_ms = int((time.perf_counter() - start_time) * 1000)

            logger.info(
                "cohere_rerank_completed",
                input_count=len(results),
                output_count=len(reranker_results),
                latency_ms=latency_ms,
            )

            return reranker_results

        except Exception as e:
            logger.error(
                "cohere_rerank_failed",
                error=str(e),
            )
            raise RerankerError(
                message="Cohere reranking failed",
                reranker_type="cohere",
                original_error=e,
            )

    @RETRY_DECORATOR
    async def score_pair(
        self,
        query: str,
        document: str,
    ) -> float:
        """
        Score a single query-document pair using Cohere.

        Args:
            query: The search query
            document: The document content

        Returns:
            Relevance score (0-1)
        """
        try:
            self._ensure_initialized()

            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self._client.rerank(  # type: ignore[union-attr]
                    query=query,
                    documents=[document],
                    top_n=1,
                    model=self._model,
                ),
            )

            if response.results:
                return response.results[0].relevance_score
            return 0.0

        except Exception as e:
            raise RerankerError(
                message="Cohere scoring failed",
                reranker_type="cohere",
                original_error=e,
            )

    async def health_check(self) -> bool:
        """Check if the Cohere reranker is healthy."""
        try:
            self._ensure_initialized()
            # Quick test with dummy input (sync client — run in executor)
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self._client.rerank(  # type: ignore[union-attr]
                    query="test",
                    documents=["test document"],
                    top_n=1,
                    model=self._model,
                ),
            )
            return len(response.results) > 0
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
            model_name=self._model,
        )


class MockCohereReranker(BaseReranker):
    """
    Mock Cohere reranker for testing.

    Simulates Cohere API behavior without making actual API calls.
    """

    def __init__(self, top_n_default: int = 10):
        """Initialize mock reranker."""
        super().__init__(top_n_default=top_n_default)

    @property
    def reranker_type(self) -> str:
        """Return the type of this reranker."""
        return "mock_cohere"

    async def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_n: int = 10,
    ) -> List[RerankerResult]:
        """
        Rerank using simple heuristics (mock).

        Simulates Cohere-like behavior:
        - Scores between 0 and 1
        - Higher scores for better matches
        """
        if not results:
            return []

        start_time = time.perf_counter()
        prepared_results = self._prepare_results(results)

        # Simple scoring based on term overlap and original score
        query_terms = set(query.lower().split())
        scores = []

        for result in prepared_results:
            content = result["content"].lower()
            content_terms = set(content.split())

            # Calculate overlap ratio
            if query_terms:
                overlap = len(query_terms & content_terms) / len(query_terms)
            else:
                overlap = 0.0

            # Simulate Cohere-style score (0-1 range)
            # Combine overlap with original score
            combined_score = min(1.0, (overlap * 0.6) + (result["score"] * 0.4))
            scores.append(combined_score)

        reranker_results = self._create_reranker_results(
            prepared_results,
            scores,
            top_n,
        )

        latency_ms = int((time.perf_counter() - start_time) * 1000)

        logger.debug(
            "mock_cohere_rerank_completed",
            input_count=len(results),
            output_count=len(reranker_results),
            latency_ms=latency_ms,
        )

        return reranker_results

    async def score_pair(
        self,
        query: str,
        document: str,
    ) -> float:
        """Score using simple heuristics."""
        query_terms = set(query.lower().split())
        doc_terms = set(document.lower().split())

        if not query_terms:
            return 0.0

        overlap = len(query_terms & doc_terms) / len(query_terms)
        return min(1.0, overlap)

    async def health_check(self) -> bool:
        """Always healthy."""
        return True
