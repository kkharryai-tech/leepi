"""
Retriever component for the RAG pipeline.

Orchestrates context retrieval from the search service.
"""

import asyncio
import re
import time
from typing import Any, Dict, Optional, List, Protocol

from app.platform.logging import get_logger
from app.platform.config import get_settings
from app.platform.observability import traced
from app.observability.logging.log_types import LogType
from app.business.search.schemas import (
    SearchRequest,
    SearchType,
    SearchResult,
)
from app.business.search.service import ISearchService
from app.business.rag.pipeline.base import (
    IRetriever,
    RetrievedChunk,
    RetrievalResult,
)
from app.business.rag.exceptions import RetrievalError

logger = get_logger(__name__)


class IChunkRepository(Protocol):
    """Protocol for chunk repository needed by two-stage retrieval."""

    async def get_by_ids(self, chunk_ids: List[str]) -> List:
        ...


class Retriever:
    """
    Orchestrates context retrieval from the search service.

    Supports two-stage retrieval (V2): search child chunks → deduplicate
    by parent_chunk_id → fetch parent chunks from PostgreSQL → return
    parent content to LLM.
    """

    def __init__(
        self,
        search_service: ISearchService,
        chunk_repo: Optional[IChunkRepository] = None,
        fetch_multiplier: int = 2,
        graph_retriever: Optional[object] = None,
        doc_repo: Optional[object] = None,
        doc_chunk_repo: Optional[object] = None,
    ):
        """
        Initialize the retriever.

        Args:
            search_service: Search service for document retrieval
            chunk_repo: Chunk repository for parent lookup (two-stage retrieval)
            fetch_multiplier: Multiplier for reranking (top_k * this = candidates)
            graph_retriever: Optional GraphRAGRetriever for graph expansion
            doc_repo: Optional DocumentRepository for metadata in positional fallback
            doc_chunk_repo: Optional DocumentChunkRepository for positional fallback
        """
        self._search_service = search_service
        self._chunk_repo = chunk_repo
        self._fetch_multiplier = fetch_multiplier
        self._graph_retriever = graph_retriever
        self._doc_repo = doc_repo
        self._doc_chunk_repo = doc_chunk_repo

    @traced("retrieval")
    async def retrieve(
        self,
        query: str,
        org_id: str,
        top_k: int = 10,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        min_score: float = 0.0,
        rerank: bool = True,
        session=None,
    ) -> RetrievalResult:
        """
        Retrieve relevant context for a query.

        Args:
            query: The user's question
            org_id: Organization context
            top_k: Number of chunks to retrieve
            document_ids: Limit to specific documents
            collection_ids: Limit to specific collections
            min_score: Minimum relevance threshold
            rerank: Whether to rerank results

        Returns:
            RetrievalResult with chunks, scores, and latency

        Raises:
            RetrievalError: If retrieval fails
        """
        start_time = time.perf_counter()

        logger.info(
            LogType.RAG_RETRIEVAL_STARTED,
            query_length=len(query),
            top_k=top_k,
            min_score=min_score,
            rerank=rerank,
            document_count=len(document_ids) if document_ids else 0,
            collection_count=len(collection_ids) if collection_ids else 0,
        )

        try:
            settings = get_settings()

            # ── Metadata query filters ────────────────────────────────
            # When enabled, extract named entities (ORG, PERSON, DATE,
            # GPE) from the user's query using spaCy NER and build
            # Qdrant payload pre-filters. This narrows the search space
            # BEFORE vector similarity, dramatically improving MRR for
            # queries that reference specific sources, people, or dates.
            #
            # Example: "What did TechCrunch report in Oct 2023?"
            #   → NER: {"organization": ["TechCrunch"], "date": ["Oct 2023"]}
            #   → Qdrant filter: entities_organization ∋ "TechCrunch"
            #
            # Uses the same NER_LABEL_MAP as enrichment (shared constant
            # in platform/constants/ner_labels.py) to ensure filter
            # values match the entity values stored in Qdrant payloads.
            search_filters = None
            if settings.enable_metadata_query_filters:
                from app.business.rag.optimization.query_router import extract_metadata_filters
                entity_filters = extract_metadata_filters(query)
                if entity_filters:
                    # Convert {type: [values]} → SearchFilters.metadata dict
                    # Keys use "entities_" prefix to match Qdrant payload fields
                    # set by the enrichment pipeline (e.g., entities_organization).
                    metadata_dict = {}
                    for entity_type, values in entity_filters.items():
                        key = f"entities_{entity_type}"
                        # Use $in operator for MatchAny (any value matches)
                        metadata_dict[key] = {"$in": values}
                    from app.business.search.schemas import SearchFilters
                    search_filters = SearchFilters(metadata=metadata_dict)
                    logger.info(
                        f"metadata_query_filter_applied "
                        f"filter_keys={list(metadata_dict.keys())} "
                        f"filter_values={entity_filters}"
                    )

            # Execute hybrid search
            # When Smart K is enabled, send more candidates to reranker
            # (Smart K decides the cutoff based on score distribution)
            smart_k_active = settings.rag_smart_k_enabled and rerank
            search_request = SearchRequest(
                query=query,
                search_type=SearchType.HYBRID,
                document_ids=document_ids,
                collection_ids=collection_ids,
                top_k=settings.rag_smart_k_max_candidates if smart_k_active else (top_k * self._fetch_multiplier if rerank else top_k),
                rerank=rerank,
                rerank_top_n=settings.rag_smart_k_max_candidates if smart_k_active else top_k,
                min_score=0.0,  # We'll filter after
                include_content=True,
                include_highlights=True,
                filters=search_filters,  # ← NER-extracted metadata pre-filters
            )

            # Run graph expansion in parallel with hybrid search if enabled
            graph_chunks: list = []
            if self._graph_retriever and settings.enable_graph_rag:
                results = await asyncio.gather(
                    self._search_service.search(
                        request=search_request,
                        user_id=None,
                        org_id=org_id,
                        session=session,
                    ),
                    self._graph_retriever.retrieve(query, org_id, document_ids=document_ids),
                    return_exceptions=True,
                )
                search_result, graph_result = results

                # Search failure is fatal — re-raise
                if isinstance(search_result, BaseException):
                    raise search_result

                search_response = search_result

                # Graph failure is non-fatal — log and continue with search-only
                if isinstance(graph_result, BaseException):
                    logger.warning(
                        "graph_retrieval_failed_continuing_without",
                        error=str(graph_result),
                        error_type=type(graph_result).__name__,
                    )
                    graph_chunks = []
                else:
                    graph_chunks = graph_result
            else:
                search_response = await self._search_service.search(
                    request=search_request,
                    user_id=None,
                    org_id=org_id,
                    session=session,
                )

            # Convert to RetrievedChunks
            all_chunks = self._convert_results(search_response.results)

            # Merge graph-expanded chunks if any
            if graph_chunks:
                for gc in graph_chunks:
                    chunk_id = gc.get("chunk_id", "")
                    # Skip duplicates already in vector results
                    if not any(c.chunk_id == chunk_id for c in all_chunks):
                        all_chunks.append(RetrievedChunk(
                            chunk_id=chunk_id,
                            document_id=gc.get("document_id", ""),
                            document_title=gc.get("document_title", ""),
                            content=gc.get("content", ""),
                            score=gc.get("score", 0.0) * settings.kg_graph_score_discount,
                            page_number=gc.get("page_number"),
                            chunk_index=gc.get("chunk_index"),
                            metadata={"source": "graph", **gc.get("metadata", {})},
                        ))

            total_retrieved = len(all_chunks)

            # Filter by minimum score
            filtered_chunks = [c for c in all_chunks if c.score >= min_score]
            total_after_filter = len(filtered_chunks)

            # Safety net: if ALL chunks filtered out but we had results,
            # relax threshold progressively to avoid zero-context generation
            if total_after_filter == 0 and total_retrieved > 0:
                relaxed_score = min_score * 0.5
                filtered_chunks = [c for c in all_chunks if c.score >= relaxed_score]
                if filtered_chunks:
                    total_after_filter = len(filtered_chunks)
                    logger.warning(
                        "retriever_min_score_relaxed",
                        original_min_score=min_score,
                        relaxed_min_score=relaxed_score,
                        recovered_chunks=total_after_filter,
                    )
                else:
                    # Last resort: take top 5 chunks regardless of score
                    sorted_chunks = sorted(
                        all_chunks, key=lambda c: c.score, reverse=True,
                    )
                    filtered_chunks = sorted_chunks[:5]
                    total_after_filter = len(filtered_chunks)
                    logger.warning(
                        "retriever_min_score_bypassed",
                        original_min_score=min_score,
                        top_chunk_score=filtered_chunks[0].score if filtered_chunks else 0,
                        forced_chunks=total_after_filter,
                    )

            _t_search = time.perf_counter()

            # Document-scoped positional fallback: when vector search returns 0
            # results but document_ids are explicitly set, fetch first chunks from PG
            _is_fallback = False
            _doc_metadata_context = None
            if (
                total_after_filter == 0
                and document_ids
                and self._doc_chunk_repo
                and getattr(settings, "rag_document_scoped_fallback", True)
            ):
                fallback_chunks = await self._document_scoped_fallback(
                    document_ids, org_id, top_k,
                )
                if fallback_chunks:
                    _doc_metadata_context = await self._build_document_metadata_context(
                        document_ids, org_id,
                    )
                    filtered_chunks = fallback_chunks
                    total_retrieved = len(fallback_chunks)
                    total_after_filter = len(fallback_chunks)
                    _is_fallback = True
                    logger.info(
                        "document_scoped_positional_fallback",
                        document_count=len(document_ids),
                        fallback_chunks=len(fallback_chunks),
                    )

            if settings.enable_two_stage_retrieval and self._chunk_repo:
                filtered_chunks = await self._resolve_parents(filtered_chunks, top_k)

            _t_two_stage = time.perf_counter()

            # Metadata-based score boosting
            if getattr(settings, "ENABLE_METADATA_BOOST", False):
                query_hints = self._analyze_query_entities(query)
                if any(query_hints.values()):
                    boost_factor = getattr(settings, "METADATA_BOOST_FACTOR", 0.05)
                    filtered_chunks = self._apply_metadata_boost(
                        filtered_chunks, query_hints, boost_factor,
                    )

            _t_boost = time.perf_counter()

            # Enrich chunks with document summaries (for context headers)
            if (
                self._doc_repo
                and getattr(settings, "rag_multi_doc_include_summaries", True)
            ):
                try:
                    await self._enrich_chunks_with_summaries(
                        filtered_chunks, org_id, settings,
                    )
                except Exception as e:
                    logger.warning(
                        f"enrich_chunks_with_summaries_failed error={e}"
                    )

            _t_summary = time.perf_counter()

            # Limit to top_k (Smart K already decided the cutoff in reranker)
            if settings.rag_smart_k_enabled:
                final_chunks = filtered_chunks
            else:
                final_chunks = filtered_chunks[:top_k]

            latency_ms = int((time.perf_counter() - start_time) * 1000)

            # Calculate score statistics
            scores = [c.score for c in final_chunks]
            min_result_score = min(scores) if scores else 0.0
            max_result_score = max(scores) if scores else 0.0
            avg_result_score = sum(scores) / len(scores) if scores else 0.0

            # Log warning if no results found
            if len(final_chunks) == 0:
                logger.warning(
                    LogType.RAG_RETRIEVAL_NO_RESULTS,
                    query=query[:100],  # First 100 chars for debugging
                    total_retrieved=total_retrieved,
                    after_filter=total_after_filter,
                    min_score_threshold=min_score,
                )

            logger.info(
                LogType.RAG_RETRIEVAL_COMPLETED,
                total_retrieved=total_retrieved,
                after_filter=total_after_filter,
                final_count=len(final_chunks),
                latency_ms=latency_ms,
                reranked=rerank,
                min_score=min_result_score,
                max_score=max_result_score,
                avg_score=avg_result_score,
            )

            logger.info(
                "retrieval_trace",
                search_total=total_retrieved,
                graph_chunks=len(graph_chunks),
                graph_enabled=bool(self._graph_retriever and settings.enable_graph_rag),
                reranked=rerank,
                reranker_type=settings.reranker_type if rerank else "none",
                smart_k_active=settings.rag_smart_k_enabled and rerank,
                two_stage_active=bool(settings.enable_two_stage_retrieval and self._chunk_repo),
                metadata_boost_active=bool(getattr(settings, "ENABLE_METADATA_BOOST", False)),
                summary_enrichment_active=bool(self._doc_repo and getattr(settings, "rag_multi_doc_include_summaries", True)),
                is_fallback=_is_fallback,
                final_count=len(final_chunks),
                after_filter=total_after_filter,
                min_score=round(min_result_score, 3),
                max_score=round(max_result_score, 3),
                avg_score=round(avg_result_score, 3),
                search_ms=int((_t_search - start_time) * 1000),
                two_stage_ms=int((_t_two_stage - _t_search) * 1000),
                boost_ms=int((_t_boost - _t_two_stage) * 1000),
                summary_ms=int((_t_summary - _t_boost) * 1000),
                finalize_ms=int((time.perf_counter() - _t_summary) * 1000),
                total_ms=latency_ms,
            )

            # Compute search_metrics from chunk metadata
            _semantic = sum(1 for c in final_chunks if c.metadata.get("semantic_score") is not None)
            _bm25 = sum(1 for c in final_chunks if c.metadata.get("bm25_score") is not None)
            _graph_new = len([c for c in final_chunks if c.metadata.get("source") == "graph"])
            _search_metrics = {
                "semantic_count": _semantic,
                "bm25_count": _bm25,
                "graph_chunks_new": _graph_new,
                "graph_chunks_found": len(graph_chunks),
                "graph_chunks_deduped": len(graph_chunks) - _graph_new,
                "fused_total": total_retrieved,
                "reranked_final": len(final_chunks),
            }

            return RetrievalResult(
                chunks=final_chunks,
                total_retrieved=total_retrieved,
                total_after_filter=total_after_filter,
                latency_ms=latency_ms,
                reranked=rerank,
                min_score=min_result_score,
                max_score=max_result_score,
                avg_score=avg_result_score,
                document_metadata_context=_doc_metadata_context,
                is_fallback=_is_fallback,
                graph_chunks_used=len(graph_chunks),
                search_metrics=_search_metrics,
            )

        except Exception as e:
            latency_ms = int((time.perf_counter() - start_time) * 1000)

            logger.error(
                LogType.RAG_RETRIEVAL_FAILED,
                error=str(e),
                error_type=type(e).__name__,
                latency_ms=latency_ms,
                query_length=len(query),
                exc_info=True,
            )

            raise RetrievalError(
                message=f"Failed to retrieve context: {str(e)}",
                query=query,
                search_type="hybrid",
                original_error=e,
            )

    async def rerank_chunks(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_n: int = 15,
    ) -> List[RetrievedChunk]:
        """Rerank already-retrieved chunks via the search service reranker.

        Used by multi-hop and sub-question strategies for deferred reranking:
        retrieve with rerank=False, merge/dedup, then rerank ONCE here.

        Args:
            query: The original user query.
            chunks: Merged/deduped chunks from parallel retrieval.
            top_n: Max results to return after reranking.

        Returns:
            Reranked list of RetrievedChunk, or original chunks on failure.
        """
        if not chunks:
            return chunks

        from app.business.search.engines.base import SearchEngineResult

        # Convert RetrievedChunk → SearchEngineResult for rerank_results()
        engine_results = [
            SearchEngineResult(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                document_title=c.document_title,
                content=c.content,
                score=c.score,
                page_number=c.page_number,
                chunk_index=c.chunk_index,
                metadata=c.metadata,
            )
            for c in chunks
        ]

        reranked_results, latency_ms, reranker_type = await self._search_service.rerank_results(
            query=query,
            results=engine_results,
            top_n=top_n,
        )

        if latency_ms is None:
            # Reranker unavailable — return original chunks
            return chunks[:top_n]

        logger.info(
            "deferred_rerank_completed",
            input_count=len(chunks),
            output_count=len(reranked_results),
            latency_ms=latency_ms,
            reranker_type=reranker_type,
        )

        # Convert back to RetrievedChunk
        return [
            RetrievedChunk(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                document_title=r.document_title,
                content=r.content,
                score=r.score,
                page_number=r.page_number,
                chunk_index=r.chunk_index,
                metadata=r.metadata,
            )
            for r in reranked_results
        ]

    async def _document_scoped_fallback(
        self,
        document_ids: List[str],
        org_id: str,
        top_k: int,
    ) -> List[RetrievedChunk]:
        """Fetch first chunks per document from PostgreSQL as positional fallback.

        Called when vector search returns 0 results for document-scoped queries.
        Returns chunks with synthetic low scores (0.1) so downstream components
        know these are fallback results.

        Args:
            document_ids: Document IDs to fetch chunks from.
            org_id: Organization ID for tenant isolation.
            top_k: Maximum chunks to return (reuses existing top_k).

        Returns:
            List of RetrievedChunk with positional fallback metadata.
        """
        try:
            db_chunks = await self._doc_chunk_repo.get_top_chunks_by_documents(
                document_ids=document_ids,
                org_id=org_id,
                max_total=top_k,
            )
            return [
                RetrievedChunk(
                    chunk_id=str(c.id),
                    document_id=str(c.document_id),
                    document_title="",
                    content=c.content,
                    score=0.1,
                    page_number=None,
                    chunk_index=c.chunk_index,
                    metadata={"retrieval_type": "positional_fallback"},
                )
                for c in db_chunks
            ]
        except Exception as e:
            logger.warning(
                "document_scoped_fallback_failed",
                error=str(e),
                document_count=len(document_ids),
            )
            return []

    async def _build_document_metadata_context(
        self,
        document_ids: List[str],
        org_id: str,
    ) -> Optional[str]:
        """Build a metadata preamble string from document titles and summaries.

        Args:
            document_ids: Document IDs to fetch metadata for.
            org_id: Organization ID for tenant isolation.

        Returns:
            Formatted string like "Selected Documents:\\n- Title (type): summary..."
            or None if metadata fetch fails.
        """
        if not self._doc_repo:
            return None
        try:
            metadata = await self._doc_repo.get_metadata_by_ids(document_ids, org_id)
            if not metadata:
                return None
            lines = ["Selected Documents:"]
            for doc in metadata:
                title = doc.get("title", "Untitled")
                doc_type = doc.get("document_type") or doc.get("file_type", "")
                summary = doc.get("auto_summary")
                if summary:
                    summary_text = summary[:200] + "..." if len(summary) > 200 else summary
                    lines.append(f"- {title} ({doc_type}): {summary_text}")
                else:
                    lines.append(f"- {title} ({doc_type})")
            return "\n".join(lines)
        except Exception as e:
            logger.warning(
                "document_metadata_context_failed",
                error=str(e),
                document_count=len(document_ids),
            )
            return None

    def _convert_results(
        self,
        results: List[SearchResult],
    ) -> List[RetrievedChunk]:
        """Convert search results to retrieved chunks.

        Applies score_discount from metadata if present (e.g. summary chunks
        use 0.8× discount to rank below content chunks at equal raw scores).
        """
        converted = []
        for r in results:
            score_discount = r.metadata.get("score_discount", 1.0) if r.metadata else 1.0
            converted.append(
                RetrievedChunk(
                    chunk_id=r.chunk_id,
                    document_id=r.document_id,
                    document_title=r.document_title,
                    content=r.content or "",
                    score=r.score * score_discount,
                    page_number=r.page_number,
                    chunk_index=r.chunk_index,
                    metadata={
                        "document_type": r.document_type,
                        "semantic_score": r.semantic_score,
                        "bm25_score": r.bm25_score,
                        "rerank_score": r.rerank_score,
                        "highlights": r.highlights,
                        **r.metadata,
                    },
                )
            )
        return converted

    async def _enrich_chunks_with_summaries(
        self,
        chunks: List[RetrievedChunk],
        org_id: str,
        settings: object,
    ) -> None:
        """Attach document auto_summary to chunk metadata for context headers.

        Batch-fetches summaries from PostgreSQL via doc_repo, then optionally
        validates each summary via NLI model (query-time grounding).

        Modifies chunks in-place (sets metadata["doc_auto_summary"]).

        Args:
            chunks: Retrieved chunks to enrich.
            org_id: Organization ID for DB query.
            settings: Application settings for feature flags.
        """
        if not chunks or not self._doc_repo:
            return

        # Collect unique document IDs
        doc_ids = list({c.document_id for c in chunks})

        # Batch fetch metadata (already includes auto_summary)
        metadata_list = await self._doc_repo.get_metadata_by_ids(doc_ids, org_id)
        if not metadata_list:
            return

        # Build doc_id → auto_summary lookup
        summary_map = {}
        for meta in metadata_list:
            doc_id = meta.get("id") or meta.get("document_id")
            summary = meta.get("auto_summary", "")
            if doc_id and summary:
                summary_map[str(doc_id)] = summary

        # Optional NLI grounding at query time
        nli_enabled = getattr(settings, "rag_nli_grounding_enabled", False)
        if nli_enabled:
            try:
                import asyncio
                from app.features.intelligence.summary_grounding import ground_with_nli

                nli_model = getattr(
                    settings, "rag_nli_grounding_model",
                    "cross-encoder/nli-deberta-v3-xsmall",
                )
                nli_threshold = getattr(
                    settings, "rag_nli_grounding_threshold", 0.7,
                )

                for doc_id, summary in list(summary_map.items()):
                    # Get chunk texts for this document
                    doc_chunks = [c.content for c in chunks if c.document_id == doc_id]
                    if doc_chunks:
                        grounded = await asyncio.to_thread(
                            ground_with_nli,
                            summary=summary,
                            chunk_texts=doc_chunks,
                            model_name=nli_model,
                            threshold=nli_threshold,
                        )
                        summary_map[doc_id] = grounded
            except Exception as e:
                logger.warning(f"nli_grounding_failed error={e}")

        # Set metadata on matching chunks
        for chunk in chunks:
            summary = summary_map.get(chunk.document_id, "")
            if summary:
                chunk.metadata["doc_auto_summary"] = summary

    async def _resolve_parents(
        self,
        child_chunks: List[RetrievedChunk],
        top_k: int,
    ) -> List[RetrievedChunk]:
        """
        Two-stage retrieval: deduplicate by parent_chunk_id, fetch parent content.

        Search returns child chunks (300 chars, precise matching).
        This method:
        1. Deduplicates by parent_chunk_id (keeps highest-scoring child per parent)
        2. Fetches parent chunks from PostgreSQL (1200 chars, complete context)
        3. Returns parent content for LLM synthesis
        """
        # Collect unique parent IDs, preserving order by score (highest first)
        seen_parents: dict = {}  # parent_id -> best child chunk
        no_parent_chunks: List[RetrievedChunk] = []

        for chunk in child_chunks:
            parent_id = chunk.metadata.get("parent_chunk_id")
            if not parent_id:
                # V1 chunks or chunks without parent — pass through
                no_parent_chunks.append(chunk)
                continue

            if parent_id not in seen_parents:
                seen_parents[parent_id] = chunk
            # else: already have a higher-scored child for this parent

            if len(seen_parents) >= top_k:
                break

        if not seen_parents:
            return child_chunks

        # Fetch parent chunks from PostgreSQL
        parent_ids = list(seen_parents.keys())
        try:
            parent_chunks = await self._chunk_repo.get_by_ids(parent_ids)
            parent_map = {str(p.id): p for p in parent_chunks}
        except Exception as e:
            logger.warning(
                "parent_chunk_fetch_failed",
                error=str(e),
                parent_count=len(parent_ids),
            )
            # Fallback: return child content as-is
            return child_chunks

        # Build result: parent content with child's score
        result: List[RetrievedChunk] = []
        for parent_id, child_chunk in seen_parents.items():
            parent = parent_map.get(parent_id)
            if parent:
                result.append(RetrievedChunk(
                    chunk_id=parent_id,
                    document_id=child_chunk.document_id,
                    document_title=child_chunk.document_title,
                    content=parent.content,  # Parent's larger content
                    score=child_chunk.score,  # Child's relevance score
                    page_number=child_chunk.page_number,
                    chunk_index=child_chunk.chunk_index,
                    metadata={
                        **child_chunk.metadata,
                        "is_parent": True,
                        "child_chunk_id": child_chunk.chunk_id,
                        "retrieval_type": "two_stage",
                    },
                ))
            else:
                # Parent not found in DB — use child content
                result.append(child_chunk)

        # Add any non-parent chunks at the end
        result.extend(no_parent_chunks)

        logger.info(
            "two_stage_retrieval_resolved",
            child_count=len(child_chunks),
            unique_parents=len(seen_parents),
            resolved_count=len(result),
        )

        return result

    # ------------------------------------------------------------------ #
    # Metadata-based score boosting
    # ------------------------------------------------------------------ #

    _STOP_WORDS = frozenset({
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "need", "dare", "ought",
        "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
        "about", "into", "through", "during", "before", "after", "above",
        "below", "between", "out", "off", "over", "under", "again", "further",
        "then", "once", "here", "there", "when", "where", "why", "how", "all",
        "each", "every", "both", "few", "more", "most", "other", "some",
        "such", "no", "nor", "not", "only", "own", "same", "so", "than",
        "too", "very", "just", "because", "as", "until", "while", "that",
        "which", "what", "this", "these", "those", "and", "but", "or", "if",
        "me", "my", "myself", "we", "our", "you", "your", "he", "him", "his",
        "she", "her", "it", "its", "they", "them", "their", "who", "whom",
        "tell", "describe", "explain", "discuss", "many",
    })

    _PEOPLE_PATTERNS = re.compile(
        r"\b(who|person|people|researcher|discovered|author|scientist|inventor|founder|ceo)\b",
        re.IGNORECASE,
    )
    _DATE_PATTERNS = re.compile(
        r"\b(when|year|date|century|decade|era|period|timeline|\d{4})\b",
        re.IGNORECASE,
    )
    _MONEY_PATTERNS = re.compile(
        r"\b(cost|price|budget|revenue|salary|profit|expense|worth|dollar|pound|euro)\b|[\$£€]",
        re.IGNORECASE,
    )
    _LOCATION_PATTERNS = re.compile(
        r"\b(where|location|country|city|region|state|province|continent|area|place)\b",
        re.IGNORECASE,
    )
    _ORG_PATTERNS = re.compile(
        r"\b(company|organization|university|corporation|institution|agency|department|firm)\b",
        re.IGNORECASE,
    )

    def _analyze_query_entities(self, query: str) -> Dict[str, Any]:
        """
        Lightweight regex-based query analysis to detect likely entity types.

        No ML models — runs in <1ms. Used to inform soft score boosting.
        """
        query_lower = query.lower()

        # Extract salient keywords (5+ chars, non-stop-words)
        words = re.findall(r"[a-zA-Z]{5,}", query_lower)
        keywords = [w for w in words if w not in self._STOP_WORDS]

        return {
            "likely_has_people": bool(self._PEOPLE_PATTERNS.search(query)),
            "likely_has_dates": bool(self._DATE_PATTERNS.search(query)),
            "likely_has_money": bool(self._MONEY_PATTERNS.search(query)),
            "likely_has_locations": bool(self._LOCATION_PATTERNS.search(query)),
            "likely_has_organizations": bool(self._ORG_PATTERNS.search(query)),
            "query_keywords": keywords[:10],
        }

    def _apply_metadata_boost(
        self,
        chunks: List[RetrievedChunk],
        query_hints: Dict[str, Any],
        boost_factor: float = 0.05,
    ) -> List[RetrievedChunk]:
        """
        Apply soft score boosts based on enrichment metadata.

        Promotes chunks whose metadata matches query entity hints without
        excluding any results. Safe for old and new chunks alike.
        """
        if not chunks:
            return chunks

        hint_to_field = {
            "likely_has_people": "has_people",
            "likely_has_dates": "has_dates",
            "likely_has_money": "has_money",
            "likely_has_locations": "has_locations",
            "likely_has_organizations": "has_organizations",
        }

        query_keywords = set(query_hints.get("query_keywords", []))
        boosted_count = 0

        for chunk in chunks:
            meta = chunk.metadata or {}
            boost = 0.0

            # Entity-type matching
            for hint_key, meta_field in hint_to_field.items():
                if query_hints.get(hint_key) and meta.get(meta_field):
                    boost += boost_factor

            # Keyword overlap
            if query_keywords:
                chunk_keywords = set(
                    kw.lower() for kw in meta.get("meta_keywords", [])
                )
                if chunk_keywords:
                    overlap = len(query_keywords & chunk_keywords)
                    if overlap > 0:
                        boost += min(overlap * boost_factor, boost_factor * 2)

            if boost > 0:
                chunk.score = min(chunk.score + boost, 1.0)
                boosted_count += 1

        # Re-sort by boosted score
        chunks.sort(key=lambda c: c.score, reverse=True)

        if boosted_count > 0:
            logger.info(
                "metadata_boost_applied",
                boosted_count=boosted_count,
                total_chunks=len(chunks),
                boost_factor=boost_factor,
                hints={k: v for k, v in query_hints.items() if k != "query_keywords"},
            )

        return chunks
