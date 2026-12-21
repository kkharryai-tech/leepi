"""A7 Retriever Agent — searches documents via RAG pipeline for relevant context.

Wraps IAgentRetriever (which delegates to the existing Retriever +
ContextBuilder from the RAG pipeline) to find the most relevant chunks
across the user's documents. Supports:
- Single query (from workflow state) or multiple explicit queries
- Multi-query merging via asyncio.gather with dedup by chunk_id
- Configurable scope: document_ids (default) or org_wide
- Step-level top_k, rerank, min_score overrides
- Results stored as _rag_context in state for downstream A2/A5 agents

Does NOT synthesize — only retrieves + builds context. Downstream agents
consume the retrieved context via use_rag_context config flag.

Typical usage:
    retriever = RetrieverAgent(
        agent_retriever=adapter,
        llm_provider=llm,
        circuit_breaker=cb,
    )
    result = await retriever.execute(
        config={"queries": ["medications", "diagnoses"], "top_k": 15},
        state={"query": "Summarize", "document_ids": ["doc-1"]},
        org_id="org-1",
    )
    # result = {"_rag_context": {"text": "...", "chunks": [...], ...}}
"""

import asyncio
import logging
from typing import Any, Optional

from app.features.agents.core.base import BaseAgent

logger = logging.getLogger(__name__)


class RetrieverAgent(BaseAgent):
    """A7 — retrieves relevant document context via RAG pipeline.

    Wraps IAgentRetriever to search for relevant chunks across the
    user's documents using hybrid search + reranking. Results are
    stored in _rag_context for downstream agents.

    Attributes:
        _agent_retriever: IAgentRetriever for search + context building.
        _default_top_k: Default number of chunks to retrieve.
        _default_min_score: Default minimum relevance threshold.
        _default_max_context_tokens: Default token budget for context.
    """

    REQUIRED_CONFIG_KEYS: list[str] = []

    def __init__(
        self,
        agent_retriever: Any,
        llm_provider: Any,
        circuit_breaker: Any,
        prompt_guard: Optional[Any] = None,
        default_top_k: int = 10,
        default_min_score: float = 0.3,
        default_max_context_tokens: int = 4000,
        llm_timeout: int = 30,
        step_timeout: Optional[int] = None,
    ):
        """Initialize A7 Retriever Agent.

        Args:
            agent_retriever: IAgentRetriever for search + context building.
            llm_provider: LLM provider (passed to BaseAgent, not used by A7).
            circuit_breaker: Shared LLM circuit breaker.
            prompt_guard: Optional prompt injection detector.
            default_top_k: Default number of chunks to retrieve.
            default_min_score: Default minimum relevance threshold.
            default_max_context_tokens: Default token budget for context.
            llm_timeout: Timeout for LLM calls (inherited, not used by A7).
            step_timeout: Timeout for the entire step execution.
        """
        super().__init__(
            llm_provider=llm_provider,
            circuit_breaker=circuit_breaker,
            prompt_guard=prompt_guard,
            llm_timeout=llm_timeout,
            step_timeout=step_timeout,
        )
        self._agent_retriever = agent_retriever
        self._default_top_k = default_top_k
        self._default_min_score = default_min_score
        self._default_max_context_tokens = default_max_context_tokens

    @property
    def name(self) -> str:
        """Agent name used for registry lookup and logging."""
        return "retriever"

    async def _execute_impl(
        self,
        config: dict[str, Any],
        state: dict[str, Any],
        org_id: str,
    ) -> dict[str, Any]:
        """Retrieve relevant chunks and build context.

        Supports single query (from state) or multiple explicit queries
        (from config). Multi-query results are merged, deduplicated by
        chunk_id, and re-sorted by score.

        Args:
            config: Step configuration. Optional keys:
                queries: list[str] — Explicit search queries.
                top_k: int — Override default top_k.
                rerank: bool — Override default rerank.
                min_score: float — Override default min_score.
                max_context_tokens: int — Override context token budget.
                scope: str — "document_ids" (default) | "org_wide".
            state: Workflow state with query and document_ids.
            org_id: Organization ID for multi-tenant isolation.

        Returns:
            Dict with _rag_context containing text, chunks, token_count,
            truncated, retrieval_stats, and queries_used.
        """
        # Resolve config with defaults
        top_k = config.get("top_k", self._default_top_k)
        rerank = config.get("rerank", True)
        min_score = config.get("min_score", self._default_min_score)
        max_tokens = config.get("max_context_tokens", self._default_max_context_tokens)
        scope = config.get("scope", "document_ids")

        # Determine document_ids based on scope
        document_ids = state.get("document_ids") if scope == "document_ids" else None

        # Determine queries — explicit or from state
        queries = config.get("queries", [])
        if not queries:
            queries = [state.get("query", "")]
        queries = [q for q in queries if q]

        if not queries:
            logger.warning(f"retriever_no_queries org_id={org_id}")
            return self._empty_context([])

        try:
            if len(queries) == 1:
                # Single query — direct call
                context = await self._agent_retriever.retrieve_context(
                    query=queries[0],
                    org_id=org_id,
                    document_ids=document_ids,
                    top_k=top_k,
                    rerank=rerank,
                    min_score=min_score,
                    max_context_tokens=max_tokens,
                )
            else:
                # Multi-query — concurrent retrieval + merge
                context = await self._multi_query_retrieve(
                    queries=queries,
                    org_id=org_id,
                    document_ids=document_ids,
                    top_k=top_k,
                    rerank=rerank,
                    min_score=min_score,
                    max_context_tokens=max_tokens,
                )

            context["queries_used"] = queries

            logger.info(
                f"retriever_completed org_id={org_id} "
                f"queries={len(queries)} "
                f"chunks={len(context.get('chunks', []))} "
                f"tokens={context.get('token_count', 0)}"
            )

            self._circuit_breaker.record_success()
            return {"_rag_context": context}

        except Exception as e:
            logger.warning(f"retriever_failed org_id={org_id} error={e}")
            self._circuit_breaker.record_failure()
            # Graceful degradation — return empty context, don't crash workflow
            return self._empty_context(queries)

    async def _multi_query_retrieve(
        self,
        queries: list[str],
        org_id: str,
        document_ids: Optional[list[str]],
        top_k: int,
        rerank: bool,
        min_score: float,
        max_context_tokens: int,
    ) -> dict[str, Any]:
        """Run multiple queries concurrently and merge results.

        Deduplicates by chunk_id (keeps highest score), re-sorts by
        score descending, and applies top_k after merge.

        Args:
            queries: List of search queries.
            org_id: Organization ID.
            document_ids: Optional document scope.
            top_k: Max chunks after merge.
            rerank: Reranking toggle.
            min_score: Relevance floor.
            max_context_tokens: Token budget for final context.

        Returns:
            Merged context dict.
        """
        tasks = [
            self._agent_retriever.retrieve_context(
                query=q,
                org_id=org_id,
                document_ids=document_ids,
                top_k=top_k,
                rerank=rerank,
                min_score=min_score,
                max_context_tokens=max_context_tokens,
            )
            for q in queries
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Merge chunks from all successful results, dedup by chunk_id
        seen_chunks: dict[str, dict[str, Any]] = {}
        total_retrieved = 0
        total_after_filter = 0
        total_latency_ms = 0

        for result in results:
            if isinstance(result, Exception):
                logger.warning(f"multi_query_partial_failure error={result}")
                continue

            for chunk in result.get("chunks", []):
                chunk_id = chunk.get("chunk_id", "")
                if chunk_id not in seen_chunks:
                    seen_chunks[chunk_id] = chunk
                elif chunk.get("score", 0) > seen_chunks[chunk_id].get("score", 0):
                    # Keep the higher-scoring duplicate
                    seen_chunks[chunk_id] = chunk

            stats = result.get("retrieval_stats", {})
            total_retrieved += stats.get("total_retrieved", 0)
            total_after_filter += stats.get("total_after_filter", 0)
            total_latency_ms = max(total_latency_ms, stats.get("latency_ms", 0))

        # Sort by score descending, apply top_k
        merged_chunks = sorted(
            seen_chunks.values(),
            key=lambda c: c.get("score", 0),
            reverse=True,
        )[:top_k]

        # Rebuild context text from merged chunks
        context_text = "\n\n".join(
            f"[{c.get('document_title', 'Document')}] {c.get('content', '')}"
            for c in merged_chunks
        )

        return {
            "text": context_text,
            "chunks": merged_chunks,
            "token_count": len(context_text.split()) * 2,  # Rough estimate
            "truncated": len(seen_chunks) > top_k,
            "retrieval_stats": {
                "total_retrieved": total_retrieved,
                "total_after_filter": total_after_filter,
                "reranked": rerank,
                "latency_ms": total_latency_ms,
                "queries_count": len(queries),
                "unique_chunks": len(seen_chunks),
            },
        }

    def _empty_context(self, queries: list[str]) -> dict[str, Any]:
        """Return empty RAG context for graceful degradation.

        Args:
            queries: Queries that were attempted.

        Returns:
            Dict wrapping an empty _rag_context.
        """
        return {
            "_rag_context": {
                "text": "",
                "chunks": [],
                "token_count": 0,
                "truncated": False,
                "retrieval_stats": {
                    "total_retrieved": 0,
                    "total_after_filter": 0,
                    "reranked": False,
                    "latency_ms": 0,
                },
                "queries_used": queries,
            }
        }
