"""
Sub-Question Decomposition RAG Strategy.

Decomposes multi-faceted queries into independent sub-questions,
retrieves for each in parallel, deduplicates chunks, and synthesizes
one unified answer.

Best for comparison queries: "Compare X and Y", "Differences between A and B"
"""

from typing import Dict, List, Optional, Any
import asyncio
import json
from app.platform.llm import ILLMProvider, Message
from app.platform.logging import get_logger
from app.platform.observability import traced
from app.business.rag.pipeline import (
    Retriever,
    ContextBuilder,
    Synthesizer,
    CitationExtractor,
    RetrievalResult,
)
from app.business.rag.prompts import PromptTemplateFactory
from app.business.rag.optimization.query_optimizer import QueryOptimizer
from app.business.rag.strategies.base import StrategyResult

logger = get_logger(__name__)


class SubQuestionStrategy:
    """
    Sub-question decomposition RAG strategy.

    Decomposes complex queries into 2-4 independent sub-questions,
    retrieves for each in parallel, merges and deduplicates results,
    then synthesizes one unified answer.

    Example:
        Query: "Compare solar and wind energy"

        Decomposition:
        1. "What are the advantages of solar energy?"
        2. "What are the advantages of wind energy?"
        3. "What are the key differences between solar and wind?"

        Parallel retrieval → Merge & deduplicate → Synthesize
    """

    def __init__(
        self,
        retriever: Retriever,
        context_builder: ContextBuilder,
        synthesizer: Synthesizer,
        citation_extractor: CitationExtractor,
        prompt_factory: PromptTemplateFactory,
        llm_provider: ILLMProvider,
        query_optimizer: Optional[QueryOptimizer] = None,
        optimize_sub_questions: bool = False,
        max_sub_questions: int = 4,
        decompose_max_tokens: int = 300,
        confidence_citation_target: float = 3.0,
    ):
        """
        Initialize sub-question strategy.

        Args:
            retriever: Context retriever
            context_builder: Context builder
            synthesizer: LLM synthesizer
            citation_extractor: Citation extractor
            prompt_factory: Prompt template factory
            llm_provider: LLM provider for decomposition
            query_optimizer: Optional query optimizer (for sub-Q expansion/HyDE)
            optimize_sub_questions: Enable optimization per sub-question (default: False)
            max_sub_questions: Maximum sub-questions to generate (default: 4)
            decompose_max_tokens: Max tokens for decomposition LLM call
            confidence_citation_target: Expected citations per 100 tokens for max score
        """
        self._retriever = retriever
        self._context_builder = context_builder
        self._synthesizer = synthesizer
        self._citation_extractor = citation_extractor
        self._prompt_factory = prompt_factory
        self._llm_provider = llm_provider
        self._query_optimizer = query_optimizer
        self._optimize_sub_questions = optimize_sub_questions
        self._max_sub_questions = max_sub_questions
        self._decompose_max_tokens = decompose_max_tokens
        self._confidence_citation_target = confidence_citation_target

    @property
    def name(self) -> str:
        """Strategy name."""
        return "sub_question"

    @traced("sub_question_execute")
    async def execute(
        self,
        query: str,
        org_id: str,
        config,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        template_id: Optional[str] = None,
        session=None,
        **kwargs,
    ) -> StrategyResult:
        """
        Execute sub-question decomposition strategy.

        Flow:
        1. Decompose query into 2-4 sub-questions
        2. Retrieve for each sub-question in parallel
        3. Merge and deduplicate chunks
        4. Build context
        5. Synthesize answer
        6. Extract citations

        Args:
            query: Original user query
            org_id: Organization ID
            config: Strategy configuration
            document_ids: Optional document scope
            collection_ids: Optional collection scope
            template_id: Optional template ID
            session: Optional async DB session
            **kwargs: Additional arguments (absorbed harmlessly)

        Returns:
            StrategyResult with response, citations, metrics
        """
        start_time = asyncio.get_event_loop().time()

        logger.info(
            "sub_question_started",
            query=query[:100],
            optimize=self._optimize_sub_questions,
            max_sub_questions=self._max_sub_questions,
        )

        # Step 1: Decompose query into sub-questions
        sub_questions = await self._decompose_query(query)

        if len(sub_questions) <= 1:
            # Graceful degradation: behaves like simple strategy
            logger.info(
                "sub_question_degraded_to_simple",
                sub_question_count=len(sub_questions),
                reason="Decomposition returned ≤1 sub-question",
            )

        # Step 2: Parallel retrieval for each sub-question
        # When rag_deferred_rerank=True, skip per-sub-query reranking and
        # rerank ONCE after merge/dedup (reduces N reranker calls to 1).
        from app.platform.config import get_settings
        settings = get_settings()
        deferred_rerank = settings.rag_deferred_rerank

        retrieval_tasks = [
            self._retrieve_for_subquestion(
                sub_q=sub_q,
                org_id=org_id,
                document_ids=document_ids,
                collection_ids=collection_ids,
                top_k=config.top_k // len(sub_questions) if len(sub_questions) > 1 else config.top_k,
                min_score=config.min_relevance_score,
                rerank=False if deferred_rerank else config.rerank,
                session=session,
            )
            for sub_q in sub_questions
        ]

        sub_results = await asyncio.wait_for(
            asyncio.gather(*retrieval_tasks, return_exceptions=True),
            timeout=90,
        )

        # Step 3: Merge and deduplicate chunks
        merged_chunks = self._merge_and_deduplicate(sub_results)

        # Deferred rerank: single reranker call on merged+deduped chunks
        if deferred_rerank and merged_chunks and config.rerank:
            merged_chunks = await self._retriever.rerank_chunks(
                query=query,
                chunks=merged_chunks,
                top_n=config.top_k,
            )

        if not merged_chunks:
            # No relevant context found
            from app.business.rag.exceptions import NoRelevantContextError
            raise NoRelevantContextError(f"No relevant context found for query: {query}")

        # Step 4: Build context
        built_context = self._context_builder.build_context(
            chunks=merged_chunks,
            max_tokens=config.max_context_tokens,
        )

        # Step 5: Get template — use reasoning for comparison/complex queries
        routing_complexity = kwargs.get("routing_complexity")
        template_type = "qa_reasoning" if routing_complexity in ("comparison", "complex") else "qa"
        template = await self._prompt_factory.get_template(
            template_id=template_id,
            org_id=org_id,
            template_type=template_type,
        )

        synthesis_result = await self._synthesizer.synthesize(
            query=query,  # Use ORIGINAL query for synthesis
            context=built_context,
            system_prompt=template.system_prompt,
            user_prompt_template=template.user_prompt_template,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            include_reasoning=False,
            chat_history=config.chat_history,
        )

        # Step 6: Extract citations
        citation_list = []
        if config.include_citations:
            citation_result = self._citation_extractor.extract_citations(
                response=synthesis_result.response,
                chunks=merged_chunks,
            )
            citation_list = citation_result.citations

        # Calculate confidence
        confidence = self._calculate_confidence(
            chunks=merged_chunks,
            context=built_context,
            citation_count=len(citation_list),
        )

        end_time = asyncio.get_event_loop().time()
        total_latency_ms = int((end_time - start_time) * 1000)

        logger.info(
            "sub_question_completed",
            sub_question_count=len(sub_questions),
            chunks_used=len(merged_chunks),
            citations=len(citation_list),
            confidence=confidence,
            total_latency_ms=total_latency_ms,
        )

        # Build synthetic RetrievalResult from merged chunks
        synthetic_retrieval = RetrievalResult(
            chunks=merged_chunks,
            total_retrieved=len(merged_chunks),
            total_after_filter=len(merged_chunks),
            latency_ms=total_latency_ms,
        )

        return StrategyResult(
            response=synthesis_result.response,
            citations=citation_list,
            confidence_score=confidence,
            reasoning=f"Decomposed into {len(sub_questions)} sub-questions, retrieved {len(merged_chunks)} unique chunks",
            retrieval_result=synthetic_retrieval,
            context=built_context,
            synthesis_result=synthesis_result,
            total_tokens=synthesis_result.tokens_input + synthesis_result.tokens_output,
            total_latency_ms=total_latency_ms,
        )

    async def execute_stream(
        self,
        query: str,
        org_id: str,
        config,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        template_id: Optional[str] = None,
        session=None,
    ):
        """
        Execute with streaming response.

        Note: Decomposition and retrieval are non-streaming,
        only synthesis tokens are streamed.
        """
        from app.business.rag.strategies.base import StreamChunk

        # Non-streaming: decompose + retrieve
        sub_questions = await self._decompose_query(query)

        retrieval_tasks = [
            self._retrieve_for_subquestion(
                sub_q=sub_q,
                org_id=org_id,
                document_ids=document_ids,
                collection_ids=collection_ids,
                top_k=config.top_k // len(sub_questions) if len(sub_questions) > 1 else config.top_k,
                min_score=config.min_relevance_score,
                rerank=config.rerank,
                session=session,
            )
            for sub_q in sub_questions
        ]

        sub_results = await asyncio.wait_for(
            asyncio.gather(*retrieval_tasks, return_exceptions=True),
            timeout=90,
        )
        merged_chunks = self._merge_and_deduplicate(sub_results)

        if not merged_chunks:
            from app.business.rag.exceptions import NoRelevantContextError
            raise NoRelevantContextError(f"No relevant context found for query: {query}")

        # Yield metadata
        yield StreamChunk(
            type="metadata",
            metadata={
                "sub_questions": sub_questions,
                "chunks_retrieved": len(merged_chunks),
            },
        )

        # Build context
        built_context = self._context_builder.build_context(
            chunks=merged_chunks,
            max_tokens=config.max_context_tokens,
        )

        # Stream synthesis — use reasoning for comparison/complex queries
        routing_complexity = kwargs.get("routing_complexity")
        stream_template_type = "qa_reasoning" if routing_complexity in ("comparison", "complex") else "qa"
        template = await self._prompt_factory.get_template(
            template_id=template_id,
            org_id=org_id,
            template_type=stream_template_type,
        )

        response_buffer = ""
        async for token in self._synthesizer.synthesize_stream(
            query=query,
            context=built_context,
            system_prompt=template.system_prompt,
            user_prompt_template=template.user_prompt_template,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        ):
            response_buffer += token
            yield StreamChunk(type="token", content=token)

        # Extract citations from complete response
        if config.include_citations:
            citation_result = self._citation_extractor.extract_citations(
                response=response_buffer,
                chunks=merged_chunks,
            )
            for citation in citation_result.citations:
                yield StreamChunk(type="citation", citation=citation)

        # Done
        yield StreamChunk(type="done")

    @traced("sub_question_decomposition")
    async def _decompose_query(self, query: str) -> List[str]:
        """
        Decompose query into 2-4 independent sub-questions.

        Uses LLM to break down multi-faceted queries into focused sub-questions.

        Args:
            query: Original user query

        Returns:
            List of 2-4 sub-questions (or [query] if decomposition fails)
        """
        prompt = f"""Break this query into 2-4 independent sub-questions that, when answered together, fully address the original query.

Rules:
- Each sub-question should be self-contained and answerable independently
- For comparison queries, create separate questions for each aspect
- Keep sub-questions focused and specific
- Return 2-4 sub-questions only (no more, no less)

Original query: "{query}"

Respond with ONLY a JSON array of strings (no markdown, no extra text):
["sub-question 1", "sub-question 2", "sub-question 3"]"""

        try:
            response = await self._llm_provider.generate(
                messages=[Message.user(prompt)],
                max_tokens=self._decompose_max_tokens,
                temperature=0.0,  # Deterministic
            )

            response_text = response.content.strip()

            # Remove markdown code blocks if present
            if response_text.startswith("```"):
                response_text = response_text.split("```")[1]
                if response_text.startswith("json"):
                    response_text = response_text[4:]
                response_text = response_text.strip()

            # Parse JSON array
            sub_questions = json.loads(response_text)

            # Validate and truncate
            if not isinstance(sub_questions, list) or len(sub_questions) < 2:
                logger.warning(
                    "decomposition_invalid",
                    query=query[:100],
                    result=str(sub_questions)[:200],
                    reason="Not a list or <2 questions",
                )
                return [query]  # Fallback to original

            # Truncate to max
            sub_questions = sub_questions[:self._max_sub_questions]

            logger.info(
                "decomposition_completed",
                original_query=query[:100],
                sub_question_count=len(sub_questions),
            )

            return sub_questions

        except Exception as e:
            logger.error(
                "decomposition_failed",
                query=query[:100],
                error=str(e),
                error_type=type(e).__name__,
                exc_info=True,
            )
            # Graceful degradation
            return [query]

    @traced("sub_question_retrieval")
    async def _retrieve_for_subquestion(
        self,
        sub_q: str,
        org_id: str,
        document_ids: Optional[List[str]],
        collection_ids: Optional[List[str]],
        top_k: int,
        min_score: float,
        rerank: bool,
        session,
    ) -> RetrievalResult:
        """
        Retrieve for a single sub-question.

        Args:
            sub_q: Sub-question to retrieve for
            org_id: Organization ID
            document_ids: Optional document scope
            collection_ids: Optional collection scope
            top_k: Number of chunks to retrieve
            min_score: Minimum relevance score
            rerank: Whether to rerank results
            session: Async DB session

        Returns:
            RetrievalResult for this sub-question
        """
        # Each sub-question gets its own session from the asyncpg pool.
        # AsyncSession is NOT safe for concurrent use — asyncio.gather
        # in execute() runs multiple retrievals in parallel on the same
        # request session, causing ResourceClosedError / IllegalStateChangeError.
        from app.platform.database.connection import get_async_db_context

        async with get_async_db_context() as sub_session:
            # Optional: optimize sub-question if enabled
            search_query = sub_q
            if self._optimize_sub_questions and self._query_optimizer:
                optimized = await self._query_optimizer.optimize_for_search(
                    query=sub_q,
                    use_expansion=True,
                    use_hyde=True,
                )
                # Use HyDE if available (best results)
                if optimized.get("hyde"):
                    search_query = optimized["hyde"]

            return await self._retriever.retrieve(
                query=search_query,
                org_id=org_id,
                top_k=top_k,
                document_ids=document_ids,
                collection_ids=collection_ids,
                min_score=min_score,
                rerank=rerank,
                session=sub_session,
            )

    def _merge_and_deduplicate(
        self,
        sub_results: List[Any],
    ) -> List[Any]:
        """
        Merge retrieval results and deduplicate by chunk_id.

        Keeps the chunk with the highest score when duplicates appear
        across multiple sub-question results.

        Args:
            sub_results: List of RetrievalResult objects (or exceptions)

        Returns:
            Deduplicated list of chunks, sorted by score descending
        """
        chunk_map: Dict[str, Any] = {}

        for result in sub_results:
            # Skip exceptions from failed retrievals
            if isinstance(result, Exception):
                logger.warning(
                    "sub_question_retrieval_failed",
                    error=str(result),
                )
                continue

            # Skip if no chunks
            if not hasattr(result, 'chunks') or not result.chunks:
                continue

            for chunk in result.chunks:
                chunk_id = chunk.chunk_id

                # Keep highest score per chunk_id
                if chunk_id not in chunk_map or chunk.score > chunk_map[chunk_id].score:
                    chunk_map[chunk_id] = chunk

        # Sort by score descending
        merged = sorted(chunk_map.values(), key=lambda c: c.score, reverse=True)

        logger.info(
            "chunks_merged_and_deduplicated",
            total_before=sum(len(r.chunks) if hasattr(r, 'chunks') and r.chunks else 0 for r in sub_results if not isinstance(r, Exception)),
            total_after=len(merged),
            duplicates_removed=sum(len(r.chunks) if hasattr(r, 'chunks') and r.chunks else 0 for r in sub_results if not isinstance(r, Exception)) - len(merged),
        )

        return merged

    def _calculate_confidence(
        self,
        chunks: List[Any],
        context,
        citation_count: int,
    ) -> float:
        """
        Calculate confidence score.

        Same formula as SimpleRAGStrategy:
        - Retrieval quality: 40% (average chunk score)
        - Context coverage: 30% (tokens used vs max)
        - Citation density: 30% (citations per 100 tokens)

        Args:
            chunks: Retrieved chunks
            context: Built context
            citation_count: Number of citations

        Returns:
            Confidence score (0.0-1.0)
        """
        # Retrieval quality (40%)
        if chunks:
            avg_score = sum(c.score for c in chunks) / len(chunks)
            retrieval_quality = min(avg_score, 1.0) * 0.4
        else:
            retrieval_quality = 0.0

        # Context coverage (30%)
        if hasattr(context, 'tokens_used') and hasattr(context, 'max_tokens'):
            coverage = min(context.tokens_used / context.max_tokens, 1.0)
            context_coverage = coverage * 0.3
        else:
            context_coverage = 0.0

        # Citation density (30%)
        if hasattr(context, 'tokens_used') and context.tokens_used > 0:
            citations_per_100 = (citation_count / context.tokens_used) * 100
            citation_density = min(citations_per_100 / self._confidence_citation_target, 1.0) * 0.3
        else:
            citation_density = 0.0

        confidence = retrieval_quality + context_coverage + citation_density

        # Floor: responses with citations should never be "no results"
        if citation_count > 0:
            confidence = max(confidence, 0.3)

        return round(confidence, 2)
