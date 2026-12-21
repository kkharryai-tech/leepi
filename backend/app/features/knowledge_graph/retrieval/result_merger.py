"""Merge graph + vector search results with deduplication.

Graph-only chunks get a score discount. Duplicates keep the higher score.
Final results sorted by score descending.
"""

from app.platform.logging import get_logger

logger = get_logger(__name__)


class ResultMerger:
    """Merges graph-expanded chunks with vector search results.

    Attributes:
        _score_discount: Multiplier applied to graph-only chunk scores.
    """

    def __init__(self, score_discount: float = 0.9) -> None:
        self._score_discount = score_discount

    def merge(
        self,
        vector_results: list[dict],
        graph_results: list[dict],
    ) -> list[dict]:
        """Merge and deduplicate vector + graph results.

        Args:
            vector_results: Chunks from vector/hybrid search.
            graph_results: Chunks from graph expansion.

        Returns:
            Deduplicated, sorted list of chunk dicts.
        """
        merged: dict[str, dict] = {}

        # Add vector results (full score)
        for chunk in vector_results:
            chunk_id = chunk.get("chunk_id", "")
            merged[chunk_id] = {**chunk, "source": "vector"}

        # Add graph results (discounted score, skip duplicates)
        for chunk in graph_results:
            chunk_id = chunk.get("chunk_id", "")
            discounted_score = chunk.get("score", 0.0) * self._score_discount

            if chunk_id in merged:
                # Keep existing (vector) score if higher
                if discounted_score > merged[chunk_id]["score"]:
                    merged[chunk_id] = {
                        **chunk,
                        "score": discounted_score,
                        "source": "graph",
                    }
            else:
                merged[chunk_id] = {
                    **chunk,
                    "score": discounted_score,
                    "source": "graph",
                }

        # Sort by score descending
        results = sorted(
            merged.values(), key=lambda x: x.get("score", 0), reverse=True
        )

        return results
