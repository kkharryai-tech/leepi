"""
Mock cross-encoder reranker for testing.

The real CrossEncoderReranker was removed — production uses reranker_type=remote
(dedicated reranker-worker service running jinaai/jina-reranker-v2-base-multilingual).
"""

import time
from typing import List, Dict, Any

from app.platform.logging import get_logger
from app.business.search.reranking.base import (
    BaseReranker,
    RerankerResult,
)

logger = get_logger(__name__)


class MockCrossEncoderReranker(BaseReranker):
    """
    Mock cross-encoder reranker for testing.

    Uses simple heuristics instead of an actual model.
    """

    def __init__(self, top_n_default: int = 10):
        """Initialize mock reranker."""
        super().__init__(top_n_default=top_n_default)

    @property
    def reranker_type(self) -> str:
        """Return the type of this reranker."""
        return "mock_cross_encoder"

    async def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_n: int = 10,
    ) -> List[RerankerResult]:
        """
        Rerank using simple heuristics.

        Scores based on:
        - Query term presence in content
        - Content length (shorter preferred)
        - Original score (weighted)
        """
        if not results:
            return []

        start_time = time.perf_counter()
        prepared_results = self._prepare_results(results)

        # Simple scoring heuristic
        query_terms = set(query.lower().split())
        scores = []

        for result in prepared_results:
            content = result["content"].lower()
            content_terms = set(content.split())

            # Term overlap score (0-1)
            overlap = len(query_terms & content_terms) / max(len(query_terms), 1)

            # Length penalty (prefer shorter, more focused content)
            length_score = min(1.0, 500 / max(len(content), 1))

            # Combine with original score
            combined_score = (
                0.4 * overlap
                + 0.2 * length_score
                + 0.4 * result["score"]
            )
            scores.append(combined_score)

        reranker_results = self._create_reranker_results(
            prepared_results,
            scores,
            top_n,
        )

        latency_ms = int((time.perf_counter() - start_time) * 1000)

        logger.debug(
            "mock_cross_encoder_rerank_completed",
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
        overlap = len(query_terms & doc_terms) / max(len(query_terms), 1)
        return overlap

    async def health_check(self) -> bool:
        """Always healthy."""
        return True
