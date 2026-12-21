"""AgentRetrieverAdapter — bridges agent IAgentRetriever to RAG pipeline.

Implements IAgentRetriever by delegating to the existing Retriever +
ContextBuilder from the RAG pipeline. Lives in the agents module but
depends on RAG pipeline Protocols (not concrete classes). Concrete
wiring happens via DI in the router factory.

Keeps the agent layer decoupled: if the RAG pipeline changes internals,
only this adapter needs updating.

Typical usage:
    adapter = AgentRetrieverAdapter(retriever=retriever, context_builder=builder)
    context = await adapter.retrieve_context("medications", "org-1", doc_ids, top_k=15)
"""

import logging
from typing import Any, Optional

from app.features.agents.exceptions import AgentExecutionError

logger = logging.getLogger(__name__)


class AgentRetrieverAdapter:
    """Bridges IAgentRetriever to the RAG pipeline's Retriever + ContextBuilder.

    Calls Retriever.retrieve() for hybrid search + reranking, then
    ContextBuilder.build_context() for token-aware context assembly.
    Serializes RetrievedChunk dataclasses to dicts for workflow state.

    Attributes:
        _retriever: RAG pipeline Retriever (IRetriever protocol).
        _context_builder: RAG pipeline ContextBuilder (IContextBuilder protocol).
    """

    def __init__(
        self,
        retriever: Any,
        context_builder: Any,
    ) -> None:
        """Initialize adapter with RAG pipeline components.

        Args:
            retriever: IRetriever — hybrid search + reranking.
            context_builder: IContextBuilder — token-aware context assembly.
        """
        self._retriever = retriever
        self._context_builder = context_builder

    async def retrieve_context(
        self,
        query: str,
        org_id: str,
        document_ids: Optional[list[str]] = None,
        top_k: int = 10,
        rerank: bool = True,
        min_score: float = 0.3,
        max_context_tokens: int = 4000,
    ) -> dict[str, Any]:
        """Retrieve relevant chunks and build context.

        Calls Retriever.retrieve() then ContextBuilder.build_context().
        Serializes chunks to dicts for JSON-safe workflow state.

        Args:
            query: Search query text.
            org_id: Organization ID for multi-tenant isolation.
            document_ids: Optional document IDs to scope search.
            top_k: Maximum chunks to retrieve.
            rerank: Whether to rerank results.
            min_score: Minimum relevance score threshold.
            max_context_tokens: Token budget for built context.

        Returns:
            Dict with text, chunks (as dicts), token_count, truncated,
            and retrieval_stats.

        Raises:
            AgentExecutionError: If retrieval or context building fails.
        """
        try:
            # Step 1: Retrieve via RAG pipeline (hybrid search + rerank)
            retrieval_result = await self._retriever.retrieve(
                query=query,
                org_id=org_id,
                document_ids=document_ids,
                top_k=top_k,
                rerank=rerank,
                min_score=min_score,
            )

            # Step 2: Build context from retrieved chunks
            built_context = self._context_builder.build_context(
                chunks=retrieval_result.chunks,
                max_tokens=max_context_tokens,
                include_metadata=True,
            )

            # Step 3: Serialize chunks to dicts for workflow state
            serialized_chunks = [
                {
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "document_title": chunk.document_title,
                    "content": chunk.content,
                    "score": chunk.score,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                    "metadata": chunk.metadata,
                }
                for chunk in built_context.chunks
            ]

            return {
                "text": built_context.text,
                "chunks": serialized_chunks,
                "token_count": built_context.token_count,
                "truncated": built_context.truncated,
                "retrieval_stats": {
                    "total_retrieved": retrieval_result.total_retrieved,
                    "total_after_filter": retrieval_result.total_after_filter,
                    "reranked": retrieval_result.reranked,
                    "latency_ms": retrieval_result.latency_ms,
                    "min_score": retrieval_result.min_score,
                    "max_score": retrieval_result.max_score,
                    "avg_score": retrieval_result.avg_score,
                },
            }

        except Exception as e:
            logger.error(f"retriever_adapter_failed query={query[:50]} org_id={org_id} error={e}")
            raise AgentExecutionError(
                f"RAG retrieval failed: {e}"
            ) from e
