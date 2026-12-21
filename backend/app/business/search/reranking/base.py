"""
Base interfaces and types for rerankers.

Defines the IReranker protocol that all reranker implementations must follow.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Protocol


@dataclass
class RerankerResult:
    """
    Result from a reranking operation.

    Contains the original item with updated scores from reranking.
    """

    chunk_id: str
    document_id: str
    content: str
    original_score: float
    rerank_score: float
    original_rank: int
    new_rank: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def score_improvement(self) -> float:
        """Calculate score improvement from reranking."""
        return self.rerank_score - self.original_score

    @property
    def rank_change(self) -> int:
        """Calculate rank change (positive = moved up)."""
        return self.original_rank - self.new_rank


@dataclass
class RerankerMetrics:
    """Metrics from a reranking operation."""

    input_count: int = 0
    output_count: int = 0
    latency_ms: int = 0
    model_name: Optional[str] = None
    avg_score: float = 0.0
    max_score: float = 0.0
    min_score: float = 0.0
    smart_k_used: Optional[int] = None


class IReranker(Protocol):
    """
    Protocol for reranker implementations.

    Rerankers take search results and re-score them for better relevance.
    """

    @property
    def reranker_type(self) -> str:
        """Return the type of this reranker."""
        ...

    async def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_n: int = 10,
    ) -> List[RerankerResult]:
        """
        Rerank search results for better relevance.

        Args:
            query: The original search query
            results: List of search results with 'chunk_id', 'document_id',
                    'content', 'score', and optional 'metadata'
            top_n: Maximum number of results to return after reranking

        Returns:
            Reranked results with updated scores
        """
        ...

    async def score_pair(
        self,
        query: str,
        document: str,
    ) -> float:
        """
        Score a single query-document pair.

        Args:
            query: The search query
            document: The document content

        Returns:
            Relevance score (0-1)
        """
        ...

    async def health_check(self) -> bool:
        """Check if the reranker is healthy."""
        ...


class BaseReranker:
    """
    Base class for reranker implementations.

    Provides common functionality for all rerankers.
    """

    def __init__(self, top_n_default: int = 10):
        """
        Initialize base reranker.

        Args:
            top_n_default: Default number of results to return
        """
        self._top_n_default = top_n_default

    @property
    def reranker_type(self) -> str:
        """Return the type of this reranker."""
        return "base"

    def _prepare_results(
        self,
        results: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Prepare results for reranking.

        Ensures all results have required fields.

        Args:
            results: Raw search results

        Returns:
            Normalized results
        """
        prepared = []
        for i, result in enumerate(results):
            prepared.append({
                "chunk_id": result.get("chunk_id", ""),
                "document_id": result.get("document_id", ""),
                "content": result.get("content", ""),
                "score": result.get("score", 0.0),
                "metadata": result.get("metadata", {}),
                "original_rank": i,
            })
        return prepared

    def _create_reranker_results(
        self,
        results: List[Dict[str, Any]],
        scores: List[float],
        top_n: int,
    ) -> List[RerankerResult]:
        """
        Create RerankerResult objects from scored results.

        Args:
            results: Original results with metadata
            scores: New scores from reranking
            top_n: Maximum number of results to return

        Returns:
            Sorted RerankerResult objects
        """
        # Pair results with new scores
        scored_results = list(zip(results, scores))

        # Sort by new score descending
        scored_results.sort(key=lambda x: x[1], reverse=True)

        # Create RerankerResult objects
        reranker_results = []
        for new_rank, (result, score) in enumerate(scored_results[:top_n]):
            reranker_results.append(
                RerankerResult(
                    chunk_id=result["chunk_id"],
                    document_id=result["document_id"],
                    content=result["content"],
                    original_score=result["score"],
                    rerank_score=score,
                    original_rank=result["original_rank"],
                    new_rank=new_rank,
                    metadata=result["metadata"],
                )
            )

        return reranker_results

    def _calculate_metrics(
        self,
        results: List[RerankerResult],
        latency_ms: int,
        input_count: int,
        model_name: Optional[str] = None,
    ) -> RerankerMetrics:
        """
        Calculate metrics for a reranking operation.

        Args:
            results: Reranked results
            latency_ms: Operation latency
            input_count: Number of input results
            model_name: Name of the reranking model

        Returns:
            RerankerMetrics object
        """
        if not results:
            return RerankerMetrics(
                input_count=input_count,
                output_count=0,
                latency_ms=latency_ms,
                model_name=model_name,
            )

        scores = [r.rerank_score for r in results]
        return RerankerMetrics(
            input_count=input_count,
            output_count=len(results),
            latency_ms=latency_ms,
            model_name=model_name,
            avg_score=sum(scores) / len(scores),
            max_score=max(scores),
            min_score=min(scores),
        )
