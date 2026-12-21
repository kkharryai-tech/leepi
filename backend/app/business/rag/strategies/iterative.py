"""
Iterative RAG strategy.

Implements a multi-step refinement approach for complex queries.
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
from app.business.rag.strategies.simple import SimpleRAGStrategy
from app.business.rag.pipeline import (
    Retriever,
    ContextBuilder,
    Synthesizer,
    CitationExtractor,
    ExtractedCitation,
)
from app.business.rag.prompts import PromptTemplateFactory
from app.business.rag.exceptions import NoRelevantContextError

logger = get_logger(__name__)


class IterativeRAGStrategy:
    """
    Iterative RAG strategy with refinement loops.

    This strategy executes multiple retrieval-generation cycles
    to improve response quality:

    1. Initial retrieval and generation
    2. Analyze response for gaps or uncertainties
    3. Generate follow-up queries if needed
    4. Retrieve additional context
    5. Refine response with expanded context
    6. Repeat until confident or max iterations reached

    Best for:
    - Complex multi-part questions
    - Questions requiring synthesis from multiple documents
    - Queries where initial context might be insufficient
    """

    # Prompt for analyzing response completeness
    ANALYSIS_PROMPT = """Analyze the following response and determine if it fully answers the question.

Question: {query}

Response: {response}

Context used: {context_summary}

Evaluate:
1. Does the response fully answer the question?
2. Are there any gaps or uncertainties?
3. Would additional context help?

If the response is complete and confident, respond with: COMPLETE
If additional context would help, respond with: NEEDS_MORE: [specific topic to search for]"""

    def __init__(
        self,
        retriever: Retriever,
        context_builder: ContextBuilder,
        synthesizer: Synthesizer,
        citation_extractor: CitationExtractor,
        prompt_factory: PromptTemplateFactory,
    ):
        """Initialize the iterative RAG strategy."""
        self._retriever = retriever
        self._context_builder = context_builder
        self._synthesizer = synthesizer
        self._citation_extractor = citation_extractor
        self._prompt_factory = prompt_factory

        # Also create a simple strategy for the base execution
        self._simple_strategy = SimpleRAGStrategy(
            retriever=retriever,
            context_builder=context_builder,
            synthesizer=synthesizer,
            citation_extractor=citation_extractor,
            prompt_factory=prompt_factory,
        )

    @property
    def name(self) -> str:
        return "iterative"

    async def execute(
        self,
        query: str,
        org_id: str,
        config: StrategyConfig,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        template_id: Optional[str] = None,
        **kwargs,
    ) -> StrategyResult:
        """
        Execute the iterative RAG strategy.

        Performs multiple rounds of retrieval and generation
        until the response is satisfactory or max iterations reached.
        """
        start_time = time.perf_counter()
        max_iterations = config.max_iterations
        confidence_threshold = config.confidence_threshold
        session = kwargs.get("session")

        logger.info(
            "iterative_strategy_started",
            query_length=len(query),
            max_iterations=max_iterations,
            confidence_threshold=confidence_threshold,
            org_id=org_id,
        )

        # Track all chunks used across iterations
        all_chunks = []
        all_citations: List[ExtractedCitation] = []
        iteration_responses = []
        total_tokens = 0

        # Track pipeline results from last successful iteration
        last_retrieval_result = None
        last_context = None
        last_synthesis_result = None

        current_query = query

        for iteration in range(max_iterations):
            logger.debug(
                "iteration_started",
                iteration=iteration + 1,
                query=current_query[:100],
            )

            try:
                # Execute simple RAG for this iteration
                result = await self._simple_strategy.execute(
                    query=current_query,
                    org_id=org_id,
                    config=config,
                    document_ids=document_ids,
                    collection_ids=collection_ids,
                    template_id=template_id,
                    session=session,
                )

                # Track results
                if result.retrieval_result:
                    all_chunks.extend(result.retrieval_result.chunks)
                    last_retrieval_result = result.retrieval_result
                if result.context:
                    last_context = result.context
                if result.synthesis_result:
                    last_synthesis_result = result.synthesis_result
                all_citations.extend(result.citations)
                iteration_responses.append(result.response)
                total_tokens += result.total_tokens

                # Check if we should continue
                if result.confidence_score and result.confidence_score >= confidence_threshold:
                    logger.info(
                        "iterative_strategy_confident",
                        iteration=iteration + 1,
                        confidence=result.confidence_score,
                    )
                    break

                # Analyze if we need more context
                if iteration < max_iterations - 1:
                    follow_up = await self._analyze_and_get_followup(
                        original_query=query,
                        response=result.response,
                        context_summary=self._summarize_context(all_chunks),
                    )

                    if follow_up:
                        current_query = follow_up
                        logger.debug(
                            "followup_query_generated",
                            followup=follow_up[:100],
                        )
                    else:
                        # No follow-up needed, we're done
                        break

            except NoRelevantContextError:
                if iteration == 0:
                    # Try rephrasing before giving up entirely
                    follow_up = await self._analyze_and_get_followup(
                        original_query=query,
                        response="No relevant context found in the documents.",
                        context_summary="No context retrieved yet.",
                    )
                    if follow_up:
                        current_query = follow_up
                        logger.info(
                            f"iterative_first_iteration_retry original={query[:100]} followup={follow_up[:100]}"
                        )
                        continue  # retry with rephrased query
                    raise  # truly no relevant context
                # Later iterations can fail, just stop
                logger.warning(
                    f"iteration_no_context iteration={iteration + 1}"
                )
                break

        # Deduplicate citations by chunk_id
        seen_chunk_ids = set()
        unique_citations = []
        for citation in all_citations:
            if citation.chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(citation.chunk_id)
                unique_citations.append(citation)

        # Re-number citations
        for i, citation in enumerate(unique_citations):
            citation.index = i + 1

        # Use the last (most refined) response
        final_response = iteration_responses[-1] if iteration_responses else ""

        # Calculate overall confidence
        final_confidence = self._calculate_iterative_confidence(
            iterations=len(iteration_responses),
            total_chunks=len(set(c.chunk_id for c in all_chunks)),
            unique_citations=len(unique_citations),
        )

        total_latency_ms = int((time.perf_counter() - start_time) * 1000)

        logger.info(
            "iterative_strategy_completed",
            iterations=len(iteration_responses),
            total_chunks=len(all_chunks),
            unique_citations=len(unique_citations),
            confidence=final_confidence,
            total_latency_ms=total_latency_ms,
        )

        return StrategyResult(
            response=final_response,
            citations=unique_citations,
            confidence_score=final_confidence,
            reasoning=f"Completed in {len(iteration_responses)} iteration(s)",
            retrieval_result=last_retrieval_result,
            context=last_context,
            synthesis_result=last_synthesis_result,
            iterations=len(iteration_responses),
            total_tokens=total_tokens,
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
    ) -> AsyncIterator[StreamChunk]:
        """
        Execute iterative strategy with streaming.

        Note: For iterative strategy, we only stream the final
        iteration's response, but include metadata about iterations.
        """
        start_time = time.perf_counter()

        # Yield initial metadata
        yield StreamChunk(
            type="metadata",
            metadata={"strategy": "iterative", "phase": "starting"},
        )

        # Execute non-streaming first to get refined response
        try:
            result = await self.execute(
                query=query,
                org_id=org_id,
                config=config,
                document_ids=document_ids,
                collection_ids=collection_ids,
                template_id=template_id,
            )

            # Stream the final response character by character
            # (In practice, you'd want to stream from the LLM directly)
            for char in result.response:
                yield StreamChunk(type="text", content=char)

            # Yield citations
            for citation in result.citations:
                yield StreamChunk(type="citation", citation=citation)

            # Final metadata
            yield StreamChunk(
                type="done",
                metadata={
                    "iterations": result.iterations,
                    "confidence_score": result.confidence_score,
                    "total_tokens": result.total_tokens,
                    "total_latency_ms": result.total_latency_ms,
                },
            )

        except Exception as e:
            yield StreamChunk(type="error", error=str(e))

    async def _analyze_and_get_followup(
        self,
        original_query: str,
        response: str,
        context_summary: str,
    ) -> Optional[str]:
        """
        Analyze response and determine if follow-up retrieval is needed.

        Returns a follow-up query if more context would help, None otherwise.
        """
        # Build analysis prompt
        analysis_prompt = self.ANALYSIS_PROMPT.format(
            query=original_query,
            response=response[:500],  # Truncate for efficiency
            context_summary=context_summary[:300],
        )

        # Get analysis from LLM
        from app.business.rag.pipeline.base import BuiltContext
        from app.business.rag.prompts import get_default_template

        template = get_default_template("qa")

        # Create a minimal context for the analysis call
        dummy_context = BuiltContext(
            text=analysis_prompt,
            chunks=[],
            token_count=len(analysis_prompt.split()),
        )

        result = await self._synthesizer.synthesize(
            query="Analyze the response",
            context=dummy_context,
            system_prompt="You are an analysis assistant. Be concise.",
            user_prompt_template="{context}\n\n{query}",
            temperature=0.3,  # Lower temperature for analysis
            max_tokens=100,
        )

        analysis = result.response.strip()

        # Parse the analysis
        if analysis.startswith("COMPLETE"):
            return None
        elif analysis.startswith("NEEDS_MORE:"):
            follow_up = analysis[len("NEEDS_MORE:"):].strip()
            # Combine with original query for context
            return f"{original_query} Specifically: {follow_up}"

        # Default to no follow-up if parsing fails
        return None

    def _summarize_context(self, chunks) -> str:
        """Create a brief summary of the context chunks."""
        if not chunks:
            return "No context used"

        doc_titles = set(c.document_title for c in chunks)
        return f"Context from {len(doc_titles)} document(s): {', '.join(list(doc_titles)[:3])}"

    def _calculate_iterative_confidence(
        self,
        iterations: int,
        total_chunks: int,
        unique_citations: int,
    ) -> float:
        """Calculate confidence score for iterative strategy."""
        # More iterations can indicate a more thorough search
        iteration_factor = min(1.0, iterations * 0.3)

        # More chunks used = more comprehensive
        chunk_factor = min(1.0, total_chunks / 10)

        # Citation coverage
        citation_factor = min(1.0, unique_citations / max(1, iterations * 2))

        # Weighted combination
        confidence = (
            iteration_factor * 0.3 +
            chunk_factor * 0.4 +
            citation_factor * 0.3
        )

        return round(min(1.0, max(0.0, confidence)), 2)
