"""
Multi-Hop RAG Strategy.

Iterative retrieval with sufficiency checking and follow-up queries.
Uses query optimization (expansion/HyDE) per hop.
"""

import asyncio
import time
from typing import Any, Dict, List, Optional

from typing import TYPE_CHECKING

from app.business.rag.optimization.query_optimizer import QueryOptimizer
from app.business.rag.optimization.sufficiency_checker import (
    SufficiencyChecker,
)
from app.business.rag.pipeline import (
    CitationExtractor,
    ContextBuilder,
    Retriever,
    Synthesizer,
)
from app.business.rag.pipeline.base import RetrievalResult
from app.business.rag.strategies.base import StrategyResult
from app.business.rag.prompts import PromptTemplateFactory
from app.platform.llm import ILLMProvider, Message

if TYPE_CHECKING:
    from app.business.rag.pipeline.reflection import ReflectionService
from app.platform.logging import get_logger
from app.platform.observability import traced

logger = get_logger(__name__)


class MultiHopStrategy:
    """
    Multi-hop RAG with iterative retrieval and query optimization.

    Flow:
    1. Optimize initial query (expansion/HyDE based on router recommendation)
    2. Retrieve chunks with all optimized queries
    3. Check sufficiency of retrieved context
    4. If insufficient: Generate follow-up → optimize → retrieve → check
    5. Repeat until sufficient or max hops reached
    6. Final synthesis with all accumulated context

    Example:
        strategy = MultiHopStrategy(
            retriever=retriever,
            context_builder=context_builder,
            synthesizer=synthesizer,
            citation_extractor=citation_extractor,
            llm_provider=llm_provider,
            query_optimizer=query_optimizer,
            max_hops=3,
        )

        result = await strategy.execute(
            query=(
                "How did San Jose transform from "
                "agriculture to tech hub?"
            ),
            document_ids=[doc1, doc2],
            enable_expansion=True,
            enable_hyde=False,
        )

        # Result:
        # {
        #     "response": "San Jose transformed...",
        #     "citations": [...],
        #     "chunks": [...],
        #     "metadata": {
        #         "strategy": "multi_hop",
        #         "hops": 3,
        #         "query_history": ["original", "followup1", "followup2"],
        #     }
        # }
    """

    def __init__(
        self,
        retriever: Retriever,
        context_builder: ContextBuilder,
        synthesizer: Synthesizer,
        citation_extractor: CitationExtractor,
        llm_provider: ILLMProvider,
        query_optimizer: QueryOptimizer,
        prompt_factory: PromptTemplateFactory,
        max_hops: int = 3,
        use_expansion_per_hop: bool = True,
        use_hyde_per_hop: bool = False,
        per_query_top_k: int = 10,
        followup_temperature: float = 0.3,
        context_preview_chars: int = 1000,
        followup_max_tokens: int = 100,
        early_stop_confidence: float = 1.0,
        use_reflection: bool = False,
        reflection_service: Optional["ReflectionService"] = None,
    ):
        """
        Initialize multi-hop strategy.

        Args:
            retriever: Retriever instance
            context_builder: Context builder instance
            synthesizer: Synthesizer instance
            citation_extractor: Citation extractor instance
            llm_provider: LLM provider for follow-up generation
            query_optimizer: Query optimizer (expansion/HyDE)
            prompt_factory: Prompt template factory for QA templates
            max_hops: Maximum number of retrieval hops (default: 3)
            use_expansion_per_hop: Enable expansion by default
            use_hyde_per_hop: Enable HyDE by default
            per_query_top_k: Results per search query per hop
            followup_temperature: Temperature for follow-up generation
            context_preview_chars: Context truncation chars for follow-up prompt
            followup_max_tokens: Max tokens for follow-up LLM call
            early_stop_confidence: Stop hopping when confidence >= this threshold,
                even if is_sufficient=False. Set to 1.0 to disable. (default: 1.0)
            use_reflection: Use LLM summary instead of truncation for follow-ups
            reflection_service: ReflectionService instance (required if use_reflection=True)
        """
        self.retriever = retriever
        self.context_builder = context_builder
        self.synthesizer = synthesizer
        self.citation_extractor = citation_extractor
        self.llm_provider = llm_provider
        self.query_optimizer = query_optimizer
        self.prompt_factory = prompt_factory
        self.sufficiency_checker = SufficiencyChecker(llm_provider)
        self.max_hops = max_hops
        self.use_expansion_per_hop = use_expansion_per_hop
        self.use_hyde_per_hop = use_hyde_per_hop
        self._per_query_top_k = per_query_top_k
        self._followup_temperature = followup_temperature
        self._context_preview_chars = context_preview_chars
        self._followup_max_tokens = followup_max_tokens
        self._early_stop_confidence = early_stop_confidence
        self._use_reflection = use_reflection
        self._reflection_service = reflection_service

    @traced("multi_hop_execute")
    async def execute(
        self,
        query: str,
        org_id: str,
        document_ids: Optional[List[str]] = None,
        session=None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Execute multi-hop RAG with query optimization.

        Args:
            query: User question
            org_id: Organization ID for context filtering
            document_ids: Optional document filter
            **kwargs: Additional parameters
                - enable_expansion: Override expansion setting
                - enable_hyde: Override HyDE setting
                - max_hops: Override max hops

        Returns:
            RAG result with response, citations, metadata
        """
        start_time = time.time()

        # Extract parameters
        enable_expansion = kwargs.get("enable_expansion", self.use_expansion_per_hop)
        enable_hyde = kwargs.get("enable_hyde", self.use_hyde_per_hop)
        max_hops = kwargs.get("max_hops", self.max_hops)
        config = kwargs.get("config")
        chat_history = getattr(config, "chat_history", None) if config else None

        all_chunks = []
        query_history = [query]
        current_query = query
        total_retrieval_ms = 0
        total_retrieved_count = 0
        was_reranked = False

        logger.info(
            "multihop_started",
            query=query[:100],
            max_hops=max_hops,
            expansion=enable_expansion,
            hyde=enable_hyde,
        )

        # Multi-hop loop
        for hop in range(1, max_hops + 1):
            logger.info(
                "multihop_hop_started",
                hop=hop,
                query=current_query[:100],
            )

            # STEP 1: Optimize query using QueryOptimizer
            optimized = await self.query_optimizer.optimize_for_search(
                query=current_query,
                use_expansion=enable_expansion,
                use_hyde=enable_hyde,
            )

            # STEP 2: Collect all search queries
            search_queries = [optimized["original"]]

            if optimized["expanded"]:
                search_queries.extend(optimized["expanded"])
                logger.info(
                    "multihop_using_expansion",
                    hop=hop,
                    count=len(optimized["expanded"]),
                )

            if optimized["hyde"]:
                search_queries.append(optimized["hyde"])
                logger.info("multihop_using_hyde", hop=hop)

            # STEP 3: Run all search queries concurrently
            # Each task gets its own DB session — AsyncSession is NOT safe for
            # concurrent use (same fix as SubQuestionStrategy).
            # When rag_deferred_rerank=True, skip per-sub-query reranking and
            # rerank ONCE after merge/dedup (reduces 3-9 reranker calls to 1).
            from app.platform.config import get_settings
            settings = get_settings()
            deferred_rerank = settings.rag_deferred_rerank

            async def _retrieve_isolated(search_query: str):
                from app.platform.database.connection import get_async_db_context
                async with get_async_db_context() as sub_session:
                    return await self.retriever.retrieve(
                        query=search_query,
                        org_id=org_id,
                        top_k=self._per_query_top_k,
                        document_ids=document_ids,
                        session=sub_session,
                        rerank=not deferred_rerank,
                    )

            tasks = [_retrieve_isolated(sq) for sq in search_queries]
            retrieval_results = await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=90,
            )

            hop_chunks = []
            for retrieval_result in retrieval_results:
                if isinstance(retrieval_result, Exception):
                    logger.warning(f"multihop_retrieval_task_failed error={retrieval_result}")
                    continue
                hop_chunks.extend(retrieval_result.chunks)
                total_retrieval_ms += retrieval_result.latency_ms
                total_retrieved_count += retrieval_result.total_retrieved
                if retrieval_result.reranked:
                    was_reranked = True

            # Deduplicate by chunk_id
            unique_chunks = {chunk.chunk_id: chunk for chunk in hop_chunks}
            hop_chunks = list(unique_chunks.values())

            # Deferred rerank: single reranker call on merged+deduped chunks
            if deferred_rerank and hop_chunks:
                hop_chunks = await self.retriever.rerank_chunks(
                    query=current_query,
                    chunks=hop_chunks,
                    top_n=self._per_query_top_k * len(search_queries),
                )
                was_reranked = True

            all_chunks.extend(hop_chunks)

            logger.info(
                "multihop_hop_retrieved",
                hop=hop,
                chunks_this_hop=len(hop_chunks),
                total_chunks=len(all_chunks),
            )

            # STEP 4: Build context and check sufficiency
            context = self.context_builder.build_context(
                chunks=all_chunks,
            )

            sufficiency = await self.sufficiency_checker.check_sufficiency(
                query=query,
                context=context.text,  # Extract text from BuiltContext
                previous_queries=query_history[1:],  # Exclude original
            )

            logger.info(
                "multihop_sufficiency_check",
                hop=hop,
                is_sufficient=sufficiency["is_sufficient"],
                confidence=sufficiency["confidence"],
            )

            # STEP 5: If sufficient, stop hopping
            if sufficiency["is_sufficient"]:
                logger.info("multihop_sufficient", hop=hop, total_hops=hop)
                break

            # STEP 5b: Early stop if confidence is high enough
            if sufficiency["confidence"] >= self._early_stop_confidence:
                logger.info(
                    "multihop_early_stop",
                    hop=hop,
                    confidence=sufficiency["confidence"],
                    threshold=self._early_stop_confidence,
                )
                break

            # STEP 6: Generate follow-up query for next hop
            if hop < max_hops:
                followup = await self._generate_followup(
                    original_query=query,
                    current_context=context.text,  # Extract text from BuiltContext
                    missing_info=sufficiency.get("missing_info", []),
                    chunks=all_chunks,
                )
                current_query = followup
                query_history.append(followup)
                logger.info(
                    "multihop_followup_generated",
                    hop=hop,
                    followup=followup[:100],
                )

        # FINAL SYNTHESIS: Synthesize with all accumulated chunks
        final_context = self.context_builder.build_context(
            chunks=all_chunks,
        )

        # Use reasoning template for comparison/complex queries, strict for factual
        template_id = kwargs.get("template_id")
        routing_complexity = kwargs.get("routing_complexity")
        template_type = "qa_reasoning" if routing_complexity in ("comparison", "complex") else "qa"
        template = await self.prompt_factory.get_template(
            template_id=template_id,
            org_id=org_id,
            template_type=template_type,
        )

        synthesis_result = await self.synthesizer.synthesize(
            query=query,
            context=final_context,
            system_prompt=template.system_prompt,
            user_prompt_template=template.user_prompt_template,
            temperature=0.7,
            max_tokens=1000,
            chat_history=chat_history,
        )

        # Extract citations (extract_citations is synchronous, not async)
        citation_result = self.citation_extractor.extract_citations(
            response=synthesis_result.response,  # Extract response string from SynthesisResult
            chunks=all_chunks,
        )

        logger.info(
            "multihop_completed",
            query=query[:100],
            total_hops=len(query_history),
            total_chunks=len(all_chunks),
            citations=len(citation_result.citations),
        )

        total_latency_ms = int((time.time() - start_time) * 1000)

        # Build aggregated retrieval result from all hops
        scores = [c.score for c in all_chunks if c.score > 0]
        aggregated_retrieval = RetrievalResult(
            chunks=all_chunks,
            total_retrieved=total_retrieved_count,
            total_after_filter=len(all_chunks),
            latency_ms=total_retrieval_ms,
            reranked=was_reranked,
            min_score=min(scores) if scores else 0.0,
            max_score=max(scores) if scores else 0.0,
            avg_score=sum(scores) / len(scores) if scores else 0.0,
        )

        # Return StrategyResult object (not dict)
        return StrategyResult(
            response=synthesis_result.response,
            citations=citation_result.citations,
            confidence_score=0.7,  # Reasonable default for multi-hop
            reasoning=None,
            retrieval_result=aggregated_retrieval,
            synthesis_result=synthesis_result,
            context=final_context,
            iterations=len(query_history),  # Number of hops
            total_tokens=synthesis_result.tokens_input + synthesis_result.tokens_output,
            total_latency_ms=total_latency_ms,
            guardrail_results=[],
            suggested_questions=[],
        )

    async def _generate_followup(
        self,
        original_query: str,
        current_context: str,
        missing_info: List[str],
        chunks: Optional[List] = None,
    ) -> str:
        """
        Generate follow-up query to fill information gaps.

        Args:
            original_query: Original user question
            current_context: Retrieved context so far
            missing_info: List of missing information
            chunks: Retrieved chunks (used for reflection if enabled)

        Returns:
            Follow-up query
        """
        # Use reflection (dense LLM summary) or truncation
        if self._use_reflection and self._reflection_service and chunks:
            try:
                context_preview = await self._reflection_service.reflect_context(
                    chunks=chunks,
                    original_query=original_query,
                )
            except Exception as e:
                logger.error(f"reflection_in_followup_failed error={e} — using truncation")
                context_preview = current_context[:self._context_preview_chars]
                if len(current_context) > self._context_preview_chars:
                    context_preview += "\n... [truncated] ..."
        else:
            context_preview = current_context[:self._context_preview_chars]
            if len(current_context) > self._context_preview_chars:
                context_preview += "\n... [truncated] ..."

        # Build missing info section
        missing_section = ""
        if missing_info:
            missing_section = "\n\nMissing Information:\n"
            for item in missing_info:
                missing_section += f"- {item}\n"

        prompt = (
            "Generate a focused follow-up question to retrieve "
            f"missing information.\n\n"
            f'Original Question: "{original_query}"\n\n'
            f"Current Context (retrieved so far):\n"
            f"{context_preview}{missing_section}\n\n"
            "Generate ONE specific follow-up question that will "
            "help retrieve the missing information.\n\n"
            "Requirements:\n"
            "- Keep it short and focused (1 sentence, <15 words)\n"
            "- Make it searchable (use specific terms from the "
            "original question)\n"
            "- Don't repeat information already retrieved\n"
            "- Focus on the most critical missing piece\n\n"
            "Follow-up question:"
        )

        try:
            # Slight creativity for diverse follow-ups
            response = await self.llm_provider.generate(
                messages=[Message.user(prompt)],
                max_tokens=self._followup_max_tokens,
                temperature=self._followup_temperature,
            )

            followup = response.content.strip()

            # Remove quotes if present
            followup = followup.strip('"').strip("'")

            # Remove "Follow-up question:" prefix if LLM added it
            if followup.lower().startswith("follow-up"):
                followup = followup.split(":", 1)[-1].strip()

            return followup

        except Exception as e:
            logger.error(
                "followup_generation_failed",
                original_query=original_query[:100],
                error=str(e),
                error_type=type(e).__name__,
                exc_info=True,
            )

            # Fallback: return original query
            # (will retrieve same results, but safe)
            return original_query
