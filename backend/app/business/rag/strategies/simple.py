"""
Simple RAG strategy.

Implements the basic retrieve → generate flow.
This is the default and most common RAG approach.
"""

import time
from typing import Optional, List, AsyncIterator

from app.platform.logging import get_logger
from app.business.rag.strategies.base import (
    IRAGStrategy,
    StrategyConfig,
    StrategyResult,
    StreamChunk,
)
from app.business.rag.pipeline import (
    Retriever,
    ContextBuilder,
    Synthesizer,
    CitationExtractor,
    RetrievalResult,
    BuiltContext,
)
from app.business.rag.prompts import PromptTemplateFactory, get_default_template
from app.business.rag.exceptions import NoRelevantContextError

logger = get_logger(__name__)


class SimpleRAGStrategy:
    """
    Simple RAG strategy: Retrieve → Build Context → Generate.

    This is the basic RAG approach suitable for most queries:
    1. Retrieve relevant chunks from documents
    2. Build context from chunks
    3. Generate response using LLM
    4. Extract citations from response

    Best for:
    - Factual questions
    - Single-hop queries
    - Simple document lookups
    """

    def __init__(
        self,
        retriever: Retriever,
        context_builder: ContextBuilder,
        synthesizer: Synthesizer,
        citation_extractor: CitationExtractor,
        prompt_factory: PromptTemplateFactory,
    ):
        """
        Initialize the simple RAG strategy.

        Args:
            retriever: Context retriever
            context_builder: Context builder
            synthesizer: LLM synthesizer
            citation_extractor: Citation extractor
            prompt_factory: Prompt template factory
        """
        self._retriever = retriever
        self._context_builder = context_builder
        self._synthesizer = synthesizer
        self._citation_extractor = citation_extractor
        self._prompt_factory = prompt_factory

    @property
    def name(self) -> str:
        return "simple"

    async def execute(
        self,
        query: str,
        org_id: str,
        config: StrategyConfig,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        template_id: Optional[str] = None,
        session=None,
        **kwargs,
    ) -> StrategyResult:
        """
        Execute the simple RAG strategy.

        Flow:
        1. Retrieve relevant chunks
        2. Build context
        3. Generate response
        4. Extract citations
        5. Return result
        """
        start_time = time.perf_counter()

        logger.info(
            "simple_strategy_started",
            query_length=len(query),
            top_k=config.top_k,
            org_id=org_id,
        )

        # 1. Retrieve relevant chunks
        retrieval_result = await self._retriever.retrieve(
            query=query,
            org_id=org_id,
            top_k=config.top_k,
            document_ids=document_ids,
            collection_ids=collection_ids,
            min_score=config.min_relevance_score,
            rerank=config.rerank,
            session=session,
        )

        # Check if we have any relevant context
        logger.info(
            "simple_strategy_retrieval_done",
            chunks_count=len(retrieval_result.chunks),
            total_retrieved=retrieval_result.total_retrieved,
            total_after_filter=retrieval_result.total_after_filter,
        )
        if not retrieval_result.chunks:
            raise NoRelevantContextError(
                query=query,
                min_score=config.min_relevance_score,
                retrieved_count=retrieval_result.total_retrieved,
            )

        # Log chunk details
        for i, chunk in enumerate(retrieval_result.chunks):
            logger.debug(
                "chunk_detail",
                index=i,
                chunk_id=chunk.chunk_id,
                score=chunk.score,
                content_len=len(chunk.content),
            )

        # 2. Build context from chunks
        context = self._context_builder.build_context(
            chunks=retrieval_result.chunks,
            max_tokens=config.max_context_tokens,
            include_metadata=True,
        )

        # Enrich context with document metadata when using positional fallback
        if retrieval_result.is_fallback and retrieval_result.document_metadata_context:
            context.text = retrieval_result.document_metadata_context + "\n\n" + context.text

        # 3. Get prompt template — use reasoning template for comparison/complex queries
        routing_complexity = kwargs.get("routing_complexity")
        template_type = "qa_reasoning" if routing_complexity in ("comparison", "complex") else "qa"
        template = await self._prompt_factory.get_template(
            template_id=template_id,
            org_id=org_id,
            template_type=template_type,
        )

        # 4. Generate response
        synthesis_result = await self._synthesizer.synthesize(
            query=query,
            context=context,
            system_prompt=template.system_prompt,
            user_prompt_template=template.user_prompt_template,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            include_reasoning=config.include_reasoning,
            chat_history=config.chat_history,
        )

        # 5. Extract citations
        citation_result = self._citation_extractor.extract_citations(
            response=synthesis_result.response,
            chunks=retrieval_result.chunks,
        )

        # Calculate confidence score based on retrieval quality
        confidence_score = self._calculate_confidence(
            retrieval_result=retrieval_result,
            context=context,
            citation_count=len(citation_result.citations),
        )

        total_latency_ms = int((time.perf_counter() - start_time) * 1000)

        logger.info(
            "simple_strategy_completed",
            chunks_retrieved=retrieval_result.total_retrieved,
            chunks_used=len(context.chunks),
            citations=len(citation_result.citations),
            confidence=confidence_score,
            total_latency_ms=total_latency_ms,
        )

        return StrategyResult(
            response=citation_result.formatted_response,
            citations=citation_result.citations,
            confidence_score=confidence_score,
            reasoning=None,  # Simple strategy doesn't include reasoning by default
            retrieval_result=retrieval_result,
            synthesis_result=synthesis_result,
            context=context,
            iterations=1,
            total_tokens=synthesis_result.tokens_input + synthesis_result.tokens_output,
            total_latency_ms=total_latency_ms,
        )

    async def execute_stream(
        self,
        query: str,
        org_id: str,
        config: StrategyConfig,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        template_id: Optional[str] = None,
        session=None,
        **kwargs,
    ) -> AsyncIterator[StreamChunk]:
        """
        Execute with streaming response.

        Yields chunks as they're generated by the LLM.
        """
        start_time = time.perf_counter()

        logger.info(
            "simple_strategy_stream_started",
            query_length=len(query),
            org_id=org_id,
        )

        # 1. Retrieve (same as non-streaming)
        try:
            retrieval_result = await self._retriever.retrieve(
                query=query,
                org_id=org_id,
                top_k=config.top_k,
                document_ids=document_ids,
                collection_ids=collection_ids,
                min_score=config.min_relevance_score,
                rerank=config.rerank,
                session=session,
            )

            if not retrieval_result.chunks:
                yield StreamChunk(
                    type="error",
                    error="No relevant context found for your query.",
                )
                return

            # Yield metadata about retrieval
            yield StreamChunk(
                type="metadata",
                metadata={
                    "chunks_retrieved": retrieval_result.total_retrieved,
                    "chunks_used": len(retrieval_result.chunks),
                    "retrieval_latency_ms": retrieval_result.latency_ms,
                },
            )

        except Exception as e:
            yield StreamChunk(type="error", error=str(e))
            return

        # 2. Build context
        context = self._context_builder.build_context(
            chunks=retrieval_result.chunks,
            max_tokens=config.max_context_tokens,
            include_metadata=True,
        )

        # Enrich context with document metadata when using positional fallback
        if retrieval_result.is_fallback and retrieval_result.document_metadata_context:
            context.text = retrieval_result.document_metadata_context + "\n\n" + context.text

        # 3. Get template — use reasoning template for comparison/complex queries
        routing_complexity = kwargs.get("routing_complexity")
        template_type = "qa_reasoning" if routing_complexity in ("comparison", "complex") else "qa"
        template = await self._prompt_factory.get_template(
            template_id=template_id,
            org_id=org_id,
            template_type=template_type,
        )

        # 4. Stream response
        response_buffer = ""
        tokens_generated = 0

        try:
            async for token in self._synthesizer.synthesize_stream(
                query=query,
                context=context,
                system_prompt=template.system_prompt,
                user_prompt_template=template.user_prompt_template,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
            ):
                response_buffer += token
                tokens_generated += 1
                yield StreamChunk(type="text", content=token)

        except Exception as e:
            yield StreamChunk(type="error", error=f"Generation error: {str(e)}")
            return

        # 5. Extract citations from complete response
        citation_result = self._citation_extractor.extract_citations(
            response=response_buffer,
            chunks=retrieval_result.chunks,
        )

        # Yield citations
        for citation in citation_result.citations:
            yield StreamChunk(type="citation", citation=citation)

        # Calculate final stats
        total_latency_ms = int((time.perf_counter() - start_time) * 1000)

        yield StreamChunk(
            type="done",
            metadata={
                "total_latency_ms": total_latency_ms,
                "tokens_generated": tokens_generated,
                "citations_count": len(citation_result.citations),
                "confidence_score": self._calculate_confidence(
                    retrieval_result=retrieval_result,
                    context=context,
                    citation_count=len(citation_result.citations),
                ),
            },
        )

    def _calculate_confidence(
        self,
        retrieval_result: RetrievalResult,
        context: BuiltContext,
        citation_count: int,
    ) -> float:
        """
        Calculate confidence score based on various factors.

        Factors considered:
        - Retrieval scores (avg and max)
        - Context coverage (used vs available chunks)
        - Citation density
        """
        # Base on retrieval quality (40%)
        retrieval_score = (retrieval_result.avg_score * 0.7 + retrieval_result.max_score * 0.3)

        # Context coverage (30%)
        chunks_used = len(context.chunks)
        chunks_available = retrieval_result.total_after_filter
        coverage = min(1.0, chunks_used / max(1, chunks_available))

        # Citation density (30%)
        # Expect at least one citation per ~200 tokens of response
        expected_citations = max(1, context.token_count // 200)
        citation_score = min(1.0, citation_count / expected_citations)

        # Weighted combination
        confidence = (
            retrieval_score * 0.4 +
            coverage * 0.3 +
            citation_score * 0.3
        )

        # Floor: responses with citations should never be "no results"
        if citation_count > 0:
            confidence = max(confidence, 0.3)

        return round(min(1.0, max(0.0, confidence)), 2)
