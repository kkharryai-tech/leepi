"""
Hybrid search engine implementation.

Combines semantic (vector) and BM25 (keyword) search results
using Reciprocal Rank Fusion (RRF) for optimal retrieval.
"""

import asyncio
import time
from typing import Optional, List, Dict, Any, Tuple

from app.platform.logging import get_logger
from app.business.search.engines.base import (
    ISearchEngine,
    SearchEngineResult,
    SearchEngineMetrics,
)
from app.business.search.engines.semantic import SemanticSearchEngine
from app.business.search.engines.bm25 import BM25SearchEngine

logger = get_logger(__name__)


class HybridSearchEngine:
    """
    Hybrid search engine combining semantic and BM25 search.

    Uses Reciprocal Rank Fusion (RRF) to merge results from both
    search methods, leveraging the strengths of each:
    - Semantic search: Understands meaning and synonyms
    - BM25 search: Precise keyword matching
    """

    def __init__(
        self,
        bm25_engine: BM25SearchEngine,
        semantic_engine: Optional[SemanticSearchEngine] = None,
        visual_engine: Optional[Any] = None,
        rrf_k: int = 60,
        default_semantic_weight: float = 0.6,
        default_bm25_weight: float = 0.4,
        default_visual_weight: float = 0.0,
        fetch_k_cap: int = 100,
    ):
        """
        Initialize hybrid search engine.

        Args:
            semantic_engine: Semantic search engine instance
            bm25_engine: BM25 search engine instance
            visual_engine: Optional ColPali visual search engine
            rrf_k: RRF constant (default 60, higher = more equal weights)
            default_semantic_weight: Default weight for semantic results
            default_bm25_weight: Default weight for BM25 results
            default_visual_weight: Default weight for visual results (0 = disabled)
            fetch_k_cap: Maximum fetch_k cap for sub-engine queries
        """
        self._semantic_engine = semantic_engine
        self._bm25_engine = bm25_engine
        self._visual_engine = visual_engine
        self._rrf_k = rrf_k
        self._default_semantic_weight = default_semantic_weight
        self._default_bm25_weight = default_bm25_weight
        self._default_visual_weight = default_visual_weight
        self._fetch_k_cap = fetch_k_cap

    @property
    def engine_type(self) -> str:
        """Return the type of this search engine."""
        return "hybrid"

    async def search(
        self,
        query: str,
        org_id: str,
        top_k: int = 10,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
        min_score: float = 0.0,
        semantic_weight: Optional[float] = None,
        bm25_weight: Optional[float] = None,
        session=None,
    ) -> Tuple[List[SearchEngineResult], SearchEngineMetrics]:
        """
        Execute a hybrid search combining semantic and BM25.

        Runs both search methods in parallel and merges results using RRF.

        Args:
            query: The search query text
            org_id: Organization ID for tenant isolation
            top_k: Maximum number of results
            document_ids: Optional document ID scope
            collection_ids: Optional collection ID scope
            filters: Optional metadata filters
            min_score: Minimum score threshold
            semantic_weight: Weight for semantic results (0-1)
            bm25_weight: Weight for BM25 results (0-1)

        Returns:
            Tuple of (results, metrics)
        """
        start_time = time.perf_counter()

        # Use default weights if not specified
        sem_weight = semantic_weight if semantic_weight is not None else self._default_semantic_weight
        bm25_wt = bm25_weight if bm25_weight is not None else self._default_bm25_weight
        vis_weight = self._default_visual_weight

        logger.info(
            "hybrid_search_started",
            query_length=len(query),
            org_id=org_id,
            top_k=top_k,
            semantic_weight=sem_weight,
            bm25_weight=bm25_wt,
            visual_weight=vis_weight,
        )

        # Request more results from each engine to ensure good coverage after fusion
        fetch_k = min(top_k * 3, self._fetch_k_cap)

        # Build task list for parallel execution
        tasks = []
        task_labels = []

        # BM25 is always included
        bm25_task = self._bm25_engine.search(
            query=query,
            org_id=org_id,
            top_k=fetch_k,
            document_ids=document_ids,
            collection_ids=collection_ids,
            filters=filters,
            min_score=0.0,
            session=session,
        )
        tasks.append(bm25_task)
        task_labels.append("bm25")

        if self._semantic_engine:
            semantic_task = self._semantic_engine.search(
                query=query,
                org_id=org_id,
                top_k=fetch_k,
                document_ids=document_ids,
                collection_ids=collection_ids,
                filters=filters,
                min_score=0.0,
            )
            tasks.append(semantic_task)
            task_labels.append("semantic")

        if self._visual_engine and vis_weight > 0:
            visual_task = self._visual_engine.search(
                query=query,
                org_id=org_id,
                top_k=fetch_k,
                document_ids=document_ids,
            )
            tasks.append(visual_task)
            task_labels.append("visual")

        # Await all results — return_exceptions prevents one failure from cancelling others
        gather_results = await asyncio.gather(*tasks, return_exceptions=True)

        # Unpack results by label
        engine_results: Dict[str, Any] = {}
        for label, result in zip(task_labels, gather_results):
            engine_results[label] = result

        bm25_result = engine_results.get("bm25")
        semantic_result = engine_results.get("semantic")
        visual_result = engine_results.get("visual")

        bm25_failed = isinstance(bm25_result, BaseException)
        semantic_failed = isinstance(semantic_result, BaseException) if semantic_result is not None else True
        visual_failed = isinstance(visual_result, BaseException) if visual_result is not None else True

        # Log failures
        if bm25_failed:
            logger.warning(f"hybrid_search_bm25_failed error={bm25_result}")
        if semantic_result is not None and semantic_failed:
            logger.warning(f"hybrid_search_semantic_failed error={semantic_result}")
        if visual_result is not None and visual_failed:
            logger.warning(f"hybrid_search_visual_failed error={visual_result}")

        # Extract successful results
        semantic_results = []
        bm25_results = []
        visual_results = []
        embedding_latency = 0

        if not bm25_failed:
            bm25_results, _ = bm25_result
        if not semantic_failed and semantic_result is not None:
            semantic_results, semantic_metrics = semantic_result
            embedding_latency = semantic_metrics.embedding_latency_ms
        if not visual_failed and visual_result is not None:
            visual_results, _ = visual_result

        # Check if all engines failed
        all_failed = bm25_failed and (semantic_result is None or semantic_failed)
        if all_failed:
            logger.error("hybrid_search_all_failed")
            if bm25_failed:
                raise bm25_result

        # Fuse using N-way RRF
        fused_results = self._reciprocal_rank_fusion_n_way(
            semantic_results=semantic_results,
            bm25_results=bm25_results,
            visual_results=visual_results,
            semantic_weight=sem_weight,
            bm25_weight=bm25_wt,
            visual_weight=vis_weight,
        )

        # Apply minimum score filter and limit to top_k
        filtered_results = [r for r in fused_results if r.score >= min_score][:top_k]

        total_latency_ms = int((time.perf_counter() - start_time) * 1000)

        total_candidates = len(semantic_results) + len(bm25_results) + len(visual_results)
        metrics = SearchEngineMetrics(
            total_candidates=total_candidates,
            filtered_count=len(fused_results) - len(filtered_results),
            returned_count=len(filtered_results),
            latency_ms=total_latency_ms,
            embedding_latency_ms=embedding_latency,
            semantic_count=len(semantic_results),
            bm25_count=len(bm25_results),
            visual_count=len(visual_results),
        )

        logger.info(
            "hybrid_search_completed",
            semantic_count=len(semantic_results),
            bm25_count=len(bm25_results),
            visual_count=len(visual_results),
            fused_count=len(fused_results),
            final_count=len(filtered_results),
            latency_ms=total_latency_ms,
        )

        return filtered_results, metrics

    async def search_by_embedding(
        self,
        embedding: List[float],
        org_id: str,
        top_k: int = 10,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
        min_score: float = 0.0,
    ) -> Tuple[List[SearchEngineResult], SearchEngineMetrics]:
        """
        Hybrid search is not directly supported with embeddings.

        Falls back to semantic search only.
        """
        if not self._semantic_engine:
            logger.warning("hybrid_embedding_search_failed", reason="semantic_engine_not_configured")
            return [], SearchEngineMetrics(0, 0, 0, 0, 0)

        logger.warning(
            "hybrid_embedding_search_fallback_to_semantic",
            message="Hybrid search with embedding falls back to semantic only",
        )
        return await self._semantic_engine.search_by_embedding(
            embedding=embedding,
            org_id=org_id,
            top_k=top_k,
            document_ids=document_ids,
            collection_ids=collection_ids,
            filters=filters,
            min_score=min_score,
        )

    async def get_similar(
        self,
        chunk_id: str,
        org_id: str,
        top_k: int = 10,
        exclude_same_document: bool = True,
        min_score: float = 0.0,
    ) -> Tuple[List[SearchEngineResult], SearchEngineMetrics]:
        """
        Find similar chunks using both semantic and keyword similarity.

        Args:
            chunk_id: The source chunk ID
            org_id: Organization ID for tenant isolation
            top_k: Maximum number of results
            exclude_same_document: Exclude chunks from same document
            min_score: Minimum similarity score

        Returns:
            Tuple of (results, metrics)
        """
        start_time = time.perf_counter()
        fetch_k = min(top_k * 3, self._fetch_k_cap)

        # Run similarity searches
        bm25_task = self._bm25_engine.get_similar(
            chunk_id=chunk_id,
            org_id=org_id,
            top_k=fetch_k,
            exclude_same_document=exclude_same_document,
            min_score=0.0,
        )

        if self._semantic_engine:
            semantic_task = self._semantic_engine.get_similar(
                chunk_id=chunk_id,
                org_id=org_id,
                top_k=fetch_k,
                exclude_same_document=exclude_same_document,
                min_score=0.0,
            )
            
            results = await asyncio.gather(
                semantic_task, bm25_task, return_exceptions=True
            )
            semantic_result, bm25_result = results

            semantic_failed = isinstance(semantic_result, BaseException)
            bm25_failed = isinstance(bm25_result, BaseException)

            if semantic_failed and bm25_failed:
                raise semantic_result

            if semantic_failed:
                bm25_results, bm25_metrics = bm25_result
                fused_results = bm25_results
                semantic_results = []
            elif bm25_failed:
                semantic_results, semantic_metrics = semantic_result
                fused_results = semantic_results
                bm25_results = []
            else:
                semantic_results, semantic_metrics = semantic_result
                bm25_results, bm25_metrics = bm25_result

                # Fuse results
                fused_results = self._reciprocal_rank_fusion(
                    semantic_results=semantic_results,
                    bm25_results=bm25_results,
                    semantic_weight=self._default_semantic_weight,
                    bm25_weight=self._default_bm25_weight,
                )
        else:
            bm25_results, bm25_metrics = await bm25_task
            fused_results = bm25_results
            semantic_results = []

        # Filter and limit
        filtered_results = [r for r in fused_results if r.score >= min_score][:top_k]

        total_latency_ms = int((time.perf_counter() - start_time) * 1000)

        return filtered_results, SearchEngineMetrics(
            total_candidates=len(semantic_results) + len(bm25_results),
            filtered_count=len(fused_results) - len(filtered_results),
            returned_count=len(filtered_results),
            latency_ms=total_latency_ms,
        )

    async def health_check(self) -> bool:
        """Check if both search engines are healthy."""
        try:
            bm25_health = await self._bm25_engine.health_check()
            if self._semantic_engine:
                semantic_health = await self._semantic_engine.health_check()
                return semantic_health and bm25_health
            return bm25_health
        except Exception:
            return False

    def _reciprocal_rank_fusion(
        self,
        semantic_results: List[SearchEngineResult],
        bm25_results: List[SearchEngineResult],
        semantic_weight: float,
        bm25_weight: float,
    ) -> List[SearchEngineResult]:
        """Legacy 2-way RRF — delegates to N-way with empty visual results."""
        return self._reciprocal_rank_fusion_n_way(
            semantic_results=semantic_results,
            bm25_results=bm25_results,
            visual_results=[],
            semantic_weight=semantic_weight,
            bm25_weight=bm25_weight,
            visual_weight=0.0,
        )

    def _reciprocal_rank_fusion_n_way(
        self,
        semantic_results: List[SearchEngineResult],
        bm25_results: List[SearchEngineResult],
        visual_results: List[SearchEngineResult],
        semantic_weight: float,
        bm25_weight: float,
        visual_weight: float,
    ) -> List[SearchEngineResult]:
        """N-way Reciprocal Rank Fusion supporting semantic + BM25 + visual.

        RRF formula: score = sum(weight_i / (k + rank_i + 1)) for each engine i.

        Args:
            semantic_results: Results from semantic search.
            bm25_results: Results from BM25 search.
            visual_results: Results from visual (ColPali) search.
            semantic_weight: Weight for semantic results.
            bm25_weight: Weight for BM25 results.
            visual_weight: Weight for visual results.

        Returns:
            Merged and sorted results.
        """
        scores: Dict[str, float] = {}
        result_map: Dict[str, SearchEngineResult] = {}

        # Process semantic results
        for rank, result in enumerate(semantic_results):
            chunk_id = result.chunk_id
            rrf_score = semantic_weight / (self._rrf_k + rank + 1)
            scores[chunk_id] = rrf_score
            result_map[chunk_id] = SearchEngineResult(
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                document_title=result.document_title,
                document_type=result.document_type,
                content=result.content,
                page_number=result.page_number,
                chunk_index=result.chunk_index,
                score=rrf_score,
                semantic_score=result.score,
                metadata=result.metadata,
                highlights=result.highlights,
            )

        # Process BM25 results
        for rank, result in enumerate(bm25_results):
            chunk_id = result.chunk_id
            rrf_score = bm25_weight / (self._rrf_k + rank + 1)
            scores[chunk_id] = scores.get(chunk_id, 0) + rrf_score

            if chunk_id in result_map:
                result_map[chunk_id].score = scores[chunk_id]
                result_map[chunk_id].bm25_score = result.score
                if result.highlights:
                    existing_highlights = result_map[chunk_id].highlights or []
                    result_map[chunk_id].highlights = list(set(existing_highlights + result.highlights))
            else:
                result_map[chunk_id] = SearchEngineResult(
                    chunk_id=result.chunk_id,
                    document_id=result.document_id,
                    document_title=result.document_title,
                    document_type=result.document_type,
                    content=result.content,
                    page_number=result.page_number,
                    chunk_index=result.chunk_index,
                    score=rrf_score,
                    bm25_score=result.score,
                    metadata=result.metadata,
                    highlights=result.highlights,
                )

        # Process visual results
        for rank, result in enumerate(visual_results):
            chunk_id = result.chunk_id
            rrf_score = visual_weight / (self._rrf_k + rank + 1)
            scores[chunk_id] = scores.get(chunk_id, 0) + rrf_score

            if chunk_id in result_map:
                result_map[chunk_id].score = scores[chunk_id]
                result_map[chunk_id].visual_score = result.visual_score or result.score
            else:
                result_map[chunk_id] = SearchEngineResult(
                    chunk_id=result.chunk_id,
                    document_id=result.document_id,
                    document_title=result.document_title,
                    document_type=result.document_type,
                    content=result.content,
                    page_number=result.page_number,
                    chunk_index=result.chunk_index,
                    score=rrf_score,
                    visual_score=result.visual_score or result.score,
                    metadata=result.metadata,
                    highlights=result.highlights,
                )

        # Sort by combined score
        sorted_chunk_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        return [result_map[cid] for cid in sorted_chunk_ids]
