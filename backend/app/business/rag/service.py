"""
RAG service implementation.

The RAG service is the main orchestration layer that coordinates:
- Document retrieval via search
- Context building with token management
- LLM-based response generation
- Citation extraction and validation
- Response validation via guardrails
- Query tracking and analytics
"""

import re
import time
import hashlib
from typing import Optional, List, Dict, Any, Protocol, AsyncIterator, runtime_checkable
from datetime import datetime, timedelta, timezone

from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.logging import get_logger
from app.platform.events import event_bus as default_event_bus, EventBus
from app.platform.cache import get_cache, ICache
from app.platform.llm import ILLMProvider
from app.platform.observability import traced, trace_metadata
from app.business.search import ISearchService

# Type alias for compatibility
IEventBus = EventBus

def get_event_bus() -> EventBus:
    """Get the default event bus instance."""
    return default_event_bus

from app.business.rag.exceptions import (
    RAGError,
    NoRelevantContextError,
    SynthesisError,
    GuardrailBlockedError,
    TemplateNotFoundError,
    ConfigurationError,
)
from app.business.rag.events import (
    RAGQueryStarted,
    RAGQueryCompleted,
    RAGQueryFailed,
    RAGGuardrailTriggered,
    RAGResponseCached,
    RAGCacheHit,
)
from app.business.rag.schemas import (
    RAGQueryRequest,
    RAGResponse,
    RAGStreamChunk,
    Citation,
    RAGQuerySummary,
    RAGQueryHistoryResponse,
    RAGQueryDetailResponse,
    PromptTemplateCreateRequest,
    PromptTemplateUpdateRequest,
    PromptTemplateResponse,
    RAGConfigUpdateRequest,
    RAGConfigResponse,
    RAGStatsResponse,
    SuggestedQuestion,
    GuardrailResult,
)
from app.business.rag.models import RAGQuery, PromptTemplate, RAGConfig
from app.business.rag.repository import (
    RAGQueryRepository,
    PromptTemplateRepository,
    RAGConfigRepository,
    RAGCacheRepository,
)
from app.business.rag.pipeline import (
    Retriever,
    ContextBuilder,
    AdaptiveContextBuilder,
    Synthesizer,
    CitationExtractor,
    EnhancedCitationExtractor,
    RetrievedChunk,
)
from app.business.rag.strategies import (
    StrategyFactory,
    StrategyType,
    StrategyConfig,
    StrategyResult,
    StreamChunk,
    get_strategy_factory,
    initialize_strategy_factory,
)
from app.business.rag.guardrails import (
    GuardrailChain,
    GuardrailChainBuilder,
    ChainResult,
    ChainExecutionMode,
    GuardrailAction,
    create_default_chain,
)
from app.business.rag.prompts import (
    get_prompt_factory,
    get_default_template,
    PromptTemplateFactory,
)
from app.business.rag.cache import SemanticCache
from app.business.rag.optimization import QueryOptimizer
from app.business.rag.optimization.query_router import QueryRouter
import numpy as np

logger = get_logger(__name__)


@runtime_checkable
class IRAGService(Protocol):
    """Protocol for RAG service implementations."""

    async def query(
        self,
        request: RAGQueryRequest,
        org_id: str,
        user_id: str,
    ) -> RAGResponse:
        """Execute a RAG query and return the response."""
        ...

    async def query_stream(
        self,
        request: RAGQueryRequest,
        org_id: str,
        user_id: str,
    ) -> AsyncIterator[RAGStreamChunk]:
        """Execute a RAG query with streaming response."""
        ...

    async def get_query_history(
        self,
        org_id: str,
        user_id: str,
        session_id: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> RAGQueryHistoryResponse:
        """Get query history for a user."""
        ...

    async def get_query_detail(
        self,
        query_id: str,
        org_id: str,
    ) -> RAGQueryDetailResponse:
        """Get detailed information about a specific query."""
        ...

    async def get_stats(
        self,
        org_id: str,
        days: int = 30,
    ) -> RAGStatsResponse:
        """Get RAG usage statistics."""
        ...


def _strip_trailing_references(response: str) -> str:
    """Remove LLM-generated reference sections — citations are sent as structured data."""
    pattern = r'\n\s*(?:References|Sources)\s*:\s*\n.*'
    cleaned = re.sub(pattern, '', response, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.rstrip()


class RAGService(IRAGService):
    """
    Main RAG service implementation.

    Orchestrates the complete RAG pipeline:
    1. Query validation and preprocessing
    2. Cache check for identical queries
    3. Document retrieval via search service
    4. Context building with token management
    5. Response generation via LLM
    6. Citation extraction and linking
    7. Response validation via guardrails
    8. Result caching and analytics
    """

    def __init__(
        self,
        db: AsyncSession,
        search_service: ISearchService,
        llm_provider: ILLMProvider,
        fast_llm_provider: Optional[ILLMProvider] = None,
        embedding_provider: Optional[ILLMProvider] = None,
        semantic_cache: Optional["SemanticCache"] = None,
        query_router: Optional["QueryRouter"] = None,
        query_rewriter: Optional["QueryRewriter"] = None,
        query_spell_corrector: Optional["QuerySpellCorrector"] = None,
        event_bus: Optional[IEventBus] = None,
        cache: Optional[ICache] = None,
        enable_caching: bool = True,
        cache_ttl_hours: int = 24,
        enable_semantic_cache: bool = True,
        semantic_cache_threshold: float = 0.95,
        semantic_cache_max_entries: int = 1000,
        enable_auto_optimize: bool = False,
    ):
        """
        Initialize the RAG service.

        Args:
            db: Database session
            search_service: Search service for retrieval
            llm_provider: LLM provider for generation
            fast_llm_provider: Optional Fast Tier LLM provider (defaults to llm_provider if not set)
            embedding_provider: Optional separate provider for embeddings (defaults to llm_provider)
            semantic_cache: Optional singleton semantic cache instance (recommended for production)
            query_router: Optional query router for automatic strategy selection
            query_spell_corrector: Optional spell corrector (pyspellchecker, ~10ms, no LLM)
            event_bus: Event bus for domain events
            cache: Cache for response caching
            enable_caching: Whether to enable response caching
            cache_ttl_hours: Cache TTL in hours
            enable_semantic_cache: Whether to enable semantic caching
            semantic_cache_threshold: Similarity threshold for semantic cache (0.90-0.98)
            semantic_cache_max_entries: Maximum entries in semantic cache
            enable_auto_optimize: Enable automatic query routing and optimization (default: False)
        """
        self._db = db
        self._search_service = search_service
        self._llm_provider = llm_provider
        # Fallback to smart provider if fast is not set (legacy/compat)
        self._fast_llm_provider = fast_llm_provider or llm_provider
        self._embedding_provider = embedding_provider or llm_provider  # Use separate embedding provider if provided
        self._event_bus = event_bus or get_event_bus()
        self._cache = cache or get_cache()
        self._enable_caching = enable_caching
        self._cache_ttl_hours = cache_ttl_hours
        self._enable_semantic_cache = enable_semantic_cache

        # Initialize repositories
        self._query_repo = RAGQueryRepository(db)
        self._template_repo = PromptTemplateRepository(db)
        self._config_repo = RAGConfigRepository(db)
        self._cache_repo = RAGCacheRepository(db)

        # Initialize pipeline components
        from app.platform.config import get_settings
        _settings = get_settings()
        self._retriever = Retriever(search_service)
        self._context_builder = AdaptiveContextBuilder(
            enable_multi_doc_grouping=_settings.rag_multi_document_grouping,
            max_token_share=_settings.rag_multi_doc_max_token_share,
        )
        self._synthesizer = Synthesizer(llm_provider)
        self._citation_extractor = EnhancedCitationExtractor()

        # Initialize strategy factory
        self._strategy_factory: Optional[StrategyFactory] = None

        # Initialize prompt factory
        self._prompt_factory = get_prompt_factory()

        # Initialize semantic cache (use singleton if provided, otherwise create new)
        if semantic_cache is not None:
            self._semantic_cache = semantic_cache
            logger.debug("Using provided singleton semantic cache")
        else:
            self._semantic_cache = SemanticCache(
                similarity_threshold=semantic_cache_threshold,
                max_entries=semantic_cache_max_entries,
                ttl_hours=cache_ttl_hours,
            )
            logger.debug("Created new semantic cache instance (not recommended for production)")

        # Initialize query optimizer
        self._query_optimizer = QueryOptimizer(
            llm_provider=llm_provider,
            enable_expansion=True,
            enable_hyde=True,
            expansion_count=2,
        )

        # Initialize query rewriter (for multi-turn conversation support)
        self._query_rewriter = query_rewriter

        # Initialize spell corrector (pyspellchecker, ~10ms, no LLM)
        self._query_spell_corrector = query_spell_corrector

        # Initialize query router (optional, for auto-optimization)
        self._query_router = query_router
        self._enable_auto_optimize = enable_auto_optimize

        if self._enable_auto_optimize and self._query_router is None:
            logger.warning(
                "auto_optimize_enabled_without_router",
                message="Auto-optimization enabled but no query router provided. Creating default router."
            )
            self._query_router = QueryRouter(
                llm_provider=llm_provider,
                use_llm_fallback=True,
                confidence_threshold=0.9,
            )

    async def _get_strategy_factory(self) -> StrategyFactory:
        """Get or create strategy factory."""
        if self._strategy_factory is None:
            from app.platform.config import get_settings
            _settings = get_settings()

            # Create graph retriever if enabled (runs in parallel with hybrid search)
            graph_retriever = None
            if _settings.enable_graph_rag:
                try:
                    from app.features.knowledge_graph.retrieval.graph_retriever import GraphRAGRetriever
                    from app.features.knowledge_graph.retrieval.query_entity_detector import QueryEntityDetector

                    nlp = None
                    try:
                        import spacy
                        nlp = spacy.load("en_core_web_sm")
                    except Exception:
                        pass
                    entity_detector = QueryEntityDetector(nlp=nlp)
                    graph_retriever = GraphRAGRetriever(
                        entity_detector=entity_detector,
                        hop_depth=_settings.kg_graph_hop_depth,
                        max_results=_settings.kg_graph_max_results,
                        score_discount=_settings.kg_graph_score_discount,
                        timeout_ms=_settings.kg_graph_expansion_timeout_ms,
                    )
                except Exception as e:
                    logger.warning(f"graph_retriever_init_failed error={e}")

            # Create pipeline components
            from app.business.documents.repository import DocumentRepository, DocumentChunkRepository
            retriever = Retriever(
                self._search_service,
                graph_retriever=graph_retriever,
                doc_repo=DocumentRepository(self._db),
                doc_chunk_repo=DocumentChunkRepository(self._db),
            )
            context_builder = AdaptiveContextBuilder(
                enable_multi_doc_grouping=_settings.rag_multi_document_grouping,
                max_token_share=_settings.rag_multi_doc_max_token_share,
            )
            synthesizer = Synthesizer(self._llm_provider)
            citation_extractor = EnhancedCitationExtractor()

            self._strategy_factory = initialize_strategy_factory(
                retriever=retriever,
                context_builder=context_builder,
                synthesizer=synthesizer,
                citation_extractor=citation_extractor,
                prompt_factory=self._prompt_factory,
                llm_provider=self._llm_provider,
                fast_llm_provider=self._fast_llm_provider,
                query_optimizer=self._query_optimizer,
                max_hops=3,
            )
        return self._strategy_factory

    async def _get_config(self, org_id: str) -> RAGConfig:
        """Get RAG configuration for an organization."""
        config = await self._config_repo.get_or_create(org_id)
        return config

    async def _get_guardrail_chain(self, config: RAGConfig) -> GuardrailChain:
        """Build guardrail chain based on configuration."""
        builder = GuardrailChainBuilder()

        if config.hallucination_check_enabled:
            builder.with_hallucination_check()

        if config.relevance_check_enabled:
            builder.with_relevance_check()

        if config.toxicity_check_enabled:
            builder.with_toxicity_check()

        return builder.build()

    def _generate_cache_key(
        self,
        query: str,
        org_id: str,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
    ) -> str:
        """Generate a cache key for a query."""
        key_parts = [
            org_id,
            query.lower().strip(),
            ",".join(sorted(document_ids or [])),
            ",".join(sorted(collection_ids or [])),
        ]
        key_string = "|".join(key_parts)
        return hashlib.sha256(key_string.encode()).hexdigest()

    async def _check_cache(
        self,
        cache_key: str,
        org_id: str,
    ) -> Optional[Dict[str, Any]]:
        """Check if a response is cached."""
        if not self._enable_caching:
            return None

        cached = await self._cache_repo.get_by_hash(cache_key, org_id)
        if cached and not cached.is_expired():
            cached.increment_hit()
            await self._db.commit()

            await self._event_bus.publish_async(
                RAGCacheHit(
                    org_id=org_id,
                    query_hash=cache_key,
                )
            )

            return {
                "response": cached.response_text,
                "citations": cached.citations,
                "confidence_score": cached.confidence_score,
                "model_used": cached.model_used,
            }

        return None

    async def _cache_response(
        self,
        cache_key: str,
        org_id: str,
        query: str,
        response: str,
        citations: List[Dict[str, Any]],
        confidence_score: float,
        model_used: str,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
    ) -> None:
        """Cache a response."""
        if not self._enable_caching:
            return

        expires_at = datetime.now(timezone.utc) + timedelta(hours=self._cache_ttl_hours)

        try:
            await self._cache_repo.create(
                query_hash=cache_key,
                org_id=org_id,
                query_text=query,
                response_text=response,
                citations=citations,
                confidence_score=confidence_score,
                model_used=model_used,
                document_ids=document_ids,
                collection_ids=collection_ids,
                expires_at=expires_at,
            )

            await self._event_bus.publish_async(
                RAGResponseCached(
                    org_id=org_id,
                    query_hash=cache_key,
                    cache_key=cache_key,
                    ttl_seconds=self._cache_ttl_hours * 3600,
                )
            )
        except Exception as e:
            # Log warning but don't fail the request
            # This can happen if there's a race condition or duplicate key
            logger.warning(
                f"rag_cache_failed query_hash={cache_key} error={str(e)}"
            )
            # Ensure session is rolled back if needed
            try:
                await self._db.rollback()
            except Exception:
                pass

    async def _multi_query_search(
        self,
        queries: List[str],
        org_id: str,
        top_k: int = 5,
        min_relevance_score: Optional[float] = None,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
    ) -> List[RetrievedChunk]:
        """
        Execute search with multiple query variations and merge results.

        Deduplicates by chunk_id and combines relevance scores.

        Args:
            queries: List of query variations (original + expanded + HyDE)
            org_id: Organization ID
            top_k: Number of top results to return
            min_relevance_score: Minimum relevance threshold
            document_ids: Filter to specific documents
            collection_ids: Filter to specific collections

        Returns:
            Deduplicated and merged list of retrieved chunks
        """
        from collections import defaultdict

        # Store results by chunk_id for deduplication
        chunk_results = defaultdict(lambda: {
            "chunk": None,
            "scores": [],
            "max_score": 0.0,
        })

        # Search with each query variation
        for query_text in queries:
            try:
                # Use retriever to search
                retrieval_result = await self._retriever.retrieve(
                    query=query_text,
                    org_id=org_id,
                    top_k=top_k * 2,  # Get more results per query for better merging
                    min_score=min_relevance_score,
                    document_ids=document_ids,
                    collection_ids=collection_ids,
                    session=self._db,
                )

                # Merge results
                for chunk in retrieval_result.chunks:
                    chunk_id = chunk.chunk_id
                    score = chunk.score

                    # Store chunk if not seen before
                    if chunk_results[chunk_id]["chunk"] is None:
                        chunk_results[chunk_id]["chunk"] = chunk

                    # Track all scores
                    chunk_results[chunk_id]["scores"].append(score)

                    # Update max score
                    if score > chunk_results[chunk_id]["max_score"]:
                        chunk_results[chunk_id]["max_score"] = score

            except Exception as e:
                logger.warning(
                    f"multi_query_search_failed query={query_text} error={str(e)}"
                )
                continue

        # Combine results using maximum score
        merged_chunks = []
        for chunk_id, data in chunk_results.items():
            chunk = data["chunk"]
            if chunk is not None:
                # Update chunk score to max score seen across all queries
                chunk.score = data["max_score"]
                merged_chunks.append(chunk)

        # Sort by score descending
        merged_chunks.sort(key=lambda c: c.score, reverse=True)

        # Return top_k results
        return merged_chunks[:top_k]

    @traced("rag_query")
    async def query(
        self,
        request: RAGQueryRequest,
        org_id: str,
        user_id: str,
    ) -> RAGResponse:
        """
        Execute a RAG query and return the response.

        Steps:
        1. Load configuration and create query record
        2. Check cache for identical queries
        3. Retrieve relevant documents
        4. Build context with token limits
        5. Generate response via selected strategy
        6. Extract and validate citations
        7. Run guardrails on response
        8. Cache and return result

        Args:
            request: RAG query request
            org_id: Organization ID
            user_id: User ID

        Returns:
            RAG response with answer, citations, and metadata

        Raises:
            NoRelevantContextError: No relevant documents found
            SynthesisError: Failed to generate response
            GuardrailBlockedError: Response blocked by guardrails
        """
        # Set trace metadata for org/user/session tracking
        trace_metadata(
            org_id=org_id,
            user_id=user_id,
            session_id=request.session_id,
        )

        start_time = time.time()
        _t0 = time.perf_counter()

        # Load configuration
        config = await self._get_config(org_id)

        # Determine effective settings
        model = request.model or self._llm_provider.model_name
        temperature = request.temperature
        max_tokens = request.max_tokens
        top_k = request.top_k
        strategy_type = StrategyType(request.strategy.value)

        # Steps 0–0b: Preprocessing (injection → spell → rewrite → route)
        # Skipped when QueryOrchestrator already ran them (skip_preprocessing=True)
        _t_guard = time.perf_counter()
        _t_spell = _t_guard
        _t_rewrite = _t_guard

        routing_decision = None
        if request.skip_preprocessing:
            # Orchestrator already preprocessed — use its results directly
            effective_query = request.query
            if request.pre_routing:
                routing_decision = request.pre_routing
                if routing_decision.get("strategy"):
                    strategy_type = StrategyType(routing_decision["strategy"])
            _t_guard = _t_spell = _t_rewrite = time.perf_counter()
        else:
            # Step 0: Prompt injection detection (fast regex check)
            from app.security.prompt_protection import get_injection_detector
            injection_result = get_injection_detector().detect(request.query)
            if injection_result.should_block:
                logger.warning(
                    f"prompt_injection_blocked org_id={org_id} "
                    f"patterns={injection_result.detected_patterns}"
                )
                raise ValueError("Your query could not be processed. Please rephrase your question.")
            _t_guard = time.perf_counter()

            # Step 0a: Spell correction (fast, ~10ms, no LLM)
            effective_query = request.query
            if self._query_spell_corrector:
                try:
                    spell_result = self._query_spell_corrector.correct_with_metadata(request.query)
                    effective_query = spell_result["corrected"]
                    if spell_result["corrections"]:
                        logger.info(f"spell_correction_applied corrections={len(spell_result['corrections'])}")
                except Exception as e:
                    logger.warning(f"spell_correction_failed error={e}")
            _t_spell = time.perf_counter()

            # Step 0b: Query rewriting (always runs — typo fix + pronoun resolution)
            if self._query_rewriter:
                try:
                    effective_query = await self._query_rewriter.rewrite(
                        query=effective_query,
                        chat_history=request.chat_history or [],
                    )
                except Exception as e:
                    logger.warning(f"query_rewrite_failed error={e} using_original=true")
            _t_rewrite = time.perf_counter()

            # Use query router for automatic strategy selection if enabled
            # Only auto-optimize if the user didn't explicitly request a complex strategy
            if self._enable_auto_optimize and self._query_router is not None and strategy_type == StrategyType.SIMPLE:
                routing_decision = await self._query_router.route(effective_query)
                strategy_type = StrategyType(routing_decision["strategy"])
                logger.info(
                    "query_routed",
                    original_strategy=request.strategy.value,
                    routed_strategy=strategy_type.value,
                    complexity=routing_decision["complexity"],
                    confidence=routing_decision["confidence"],
                    reasoning=routing_decision.get("reasoning"),
                )

        # Auto-escalate to SUB_QUESTION for multi-document queries
        # Simple strategy does a single retrieval pass — bad for cross-doc synthesis
        if request.document_ids and len(request.document_ids) > 1 and strategy_type == StrategyType.SIMPLE:
            strategy_type = StrategyType.SUB_QUESTION
            logger.info(
                f"multi_doc_strategy_escalation doc_count={len(request.document_ids)} "
                f"strategy=sub_question"
            )

        _t_route = time.perf_counter()

        logger.info(
            "rag_query_started",
            org_id=org_id,
            user_id=user_id,
            query_length=len(request.query),
            strategy=strategy_type.value,
            model=model,
        )

        # Create query record
        query_record = await self._query_repo.create(
            org_id=org_id,
            user_id=user_id,
            query_text=request.query,
            session_id=request.session_id,
            strategy=strategy_type.value,
            model_name=model,
            temperature=temperature,
            max_tokens=max_tokens,
            document_ids=request.document_ids,
            collection_ids=request.collection_ids,
        )
        query_id = query_record.id

        await self._event_bus.publish_async(
            RAGQueryStarted(
                org_id=org_id,
                user_id=user_id,
                query_id=query_id,
                session_id=request.session_id,
            )
        )

        try:
            # Check cache: exact match first (O(1), no embedding), then semantic similarity
            query_embedding = None
            semantic_cached = None
            if self._enable_semantic_cache:
                # Fast path: exact query+org+docs match (skip embedding generation)
                exact_cache_id = self._semantic_cache._generate_cache_id(
                    request.query, org_id=org_id, document_ids=request.document_ids,
                )
                exact_entry = self._semantic_cache.cache.get(exact_cache_id)
                if exact_entry and not exact_entry.is_expired(self._semantic_cache.ttl):
                    semantic_cached = {
                        "answer": exact_entry.answer,
                        "sources": exact_entry.sources,
                        "confidence": exact_entry.confidence,
                        "cache_similarity": 1.0,
                        "original_query": exact_entry.query,
                    }
                    # Move to end for LRU freshness
                    self._semantic_cache.cache.move_to_end(exact_cache_id)
                    self._semantic_cache.stats["hits"] += 1
                else:
                    # Slow path: generate embedding for semantic similarity check
                    embeddings = await self._embedding_provider.get_embeddings([request.query])
                    query_embedding = np.array(embeddings[0])

                    semantic_cached = await self._semantic_cache.get(
                        request.query,
                        query_embedding,
                        document_ids=request.document_ids,
                        org_id=org_id,
                    )

                if semantic_cached:
                    # Semantic cache hit!
                    total_latency = int((time.time() - start_time) * 1000)

                    await self._query_repo.update_status(
                        query_id=query_id,
                        org_id=org_id,
                        status="completed",
                    )

                    logger.info(
                        "semantic_cache_hit",
                        org_id=org_id,
                        query_id=query_id,
                        similarity=semantic_cached.get("cache_similarity"),
                        original_query=semantic_cached.get("original_query"),
                    )

                    await self._event_bus.publish_async(
                        RAGCacheHit(
                            org_id=org_id,
                            query_hash=f"semantic_{query_id}",
                        )
                    )

                    return RAGResponse(
                        query_id=query_id,
                        query=request.query,
                        response=semantic_cached["answer"],
                        citations=[
                            Citation(**c) for c in semantic_cached["sources"]
                        ],
                        confidence_score=semantic_cached["confidence"],
                        model_used=model,
                        strategy_used=strategy_type.value,
                        chunks_retrieved=0,
                        chunks_used=0,
                        retrieval_latency_ms=0,
                        generation_latency_ms=0,
                        total_latency_ms=total_latency,
                        tokens_used=0,
                    )

            # Check exact cache (fallback if semantic cache misses)
            cache_key = self._generate_cache_key(
                query=request.query,
                org_id=org_id,
                document_ids=request.document_ids,
                collection_ids=request.collection_ids,
            )
            cached_response = await self._check_cache(cache_key, org_id)

            if cached_response:
                # Return cached response
                total_latency = int((time.time() - start_time) * 1000)

                await self._query_repo.update_status(
                    query_id=query_id,
                    org_id=org_id,
                    status="completed",
                )

                return RAGResponse(
                    query_id=query_id,
                    query=request.query,
                    response=cached_response["response"],
                    citations=[
                        Citation(**c) for c in cached_response["citations"]
                    ],
                    confidence_score=cached_response["confidence_score"],
                    model_used=cached_response["model_used"],
                    strategy_used=strategy_type.value,
                    chunks_retrieved=0,
                    chunks_used=0,
                    retrieval_latency_ms=0,
                    generation_latency_ms=0,
                    total_latency_ms=total_latency,
                    tokens_used=0,
                )

            _t_cache = time.perf_counter()

            # Query optimization (HyDE and/or query expansion)
            # IMPORTANT: We ALWAYS keep the original query and ADD transformed queries
            # This prevents the Context Recall drop caused by replacing the original
            # Use effective_query (rewritten for multi-turn) instead of raw request.query
            optimized_query = effective_query  # Use rewritten query for strategy
            query_variants = [effective_query]  # Always include effective query
            optimization_used = []
            optimization_latency = 0

            if self._query_optimizer and (request.enable_hyde or request.enable_expansion):
                optimization_start = time.time()

                # Run HyDE and expansion in parallel when both enabled
                if request.enable_hyde and request.enable_expansion:
                    logger.info(
                        "generating_hyde_and_expansion_parallel",
                        org_id=org_id,
                        query_id=query_id,
                    )
                    hyde_task = self._query_optimizer.generate_hyde(effective_query)
                    expansion_task = self._query_optimizer.expand_query(effective_query)
                    hyde_result, expansion_result = await asyncio.gather(
                        hyde_task, expansion_task, return_exceptions=True,
                    )

                    if not isinstance(hyde_result, Exception):
                        query_variants.append(hyde_result)
                        optimization_used.append("hyde")
                    else:
                        logger.warning(f"hyde_failed_in_parallel error={hyde_result}")

                    if not isinstance(expansion_result, Exception):
                        query_variants.extend(expansion_result[:2])
                        optimization_used.append(f"expansion_{len(expansion_result)}")
                    else:
                        logger.warning(f"expansion_failed_in_parallel error={expansion_result}")

                elif request.enable_hyde:
                    hyde_answer = await self._query_optimizer.generate_hyde(effective_query)
                    query_variants.append(hyde_answer)
                    optimization_used.append("hyde")

                elif request.enable_expansion:
                    expanded_queries = await self._query_optimizer.expand_query(effective_query)
                    query_variants.extend(expanded_queries[:2])
                    optimization_used.append(f"expansion_{len(expanded_queries)}")

                optimization_latency = int((time.time() - optimization_start) * 1000)
                logger.info(
                    "query_optimization_completed",
                    org_id=org_id,
                    query_id=query_id,
                    optimization_used=optimization_used,
                    optimization_latency_ms=optimization_latency,
                    total_query_variants=len(query_variants),
                )

            # Execute strategy
            strategy_factory = await self._get_strategy_factory()
            strategy = strategy_factory.get_strategy(strategy_type)

            strategy_config = StrategyConfig(
                top_k=top_k,
                rerank=request.rerank,
                min_relevance_score=request.min_relevance_score,
                temperature=temperature,
                max_tokens=max_tokens,
                include_citations=request.include_citations,
                include_reasoning=request.include_reasoning,
                max_context_tokens=config.max_context_tokens,
                chat_history=request.chat_history,
            )

            # Get template
            template = None
            if request.template_id:
                template_record = await self._template_repo.get_by_id(
                    request.template_id, org_id
                )
                if template_record:
                    # Convert to prompt template
                    from app.business.rag.prompts import BasePromptTemplate

                    template = BasePromptTemplate(
                        name=template_record.name,
                        template_type=template_record.template_type,
                        system_prompt=template_record.system_prompt,
                        user_prompt_template=template_record.user_prompt_template,
                    )

            if not template:
                template = get_default_template("qa")

            # Build kwargs from routing decision
            routing_kwargs = {}
            if routing_decision:
                routing_kwargs["routing_complexity"] = routing_decision.get("complexity")
                if strategy_type == StrategyType.MULTI_HOP:
                    routing_kwargs["enable_expansion"] = routing_decision.get("enable_expansion", False)
                    routing_kwargs["enable_hyde"] = routing_decision.get("enable_hyde", False)

            try:
                result: StrategyResult = await strategy.execute(
                    query=optimized_query,  # Use optimized query instead of original
                    org_id=org_id,
                    config=strategy_config,
                    document_ids=request.document_ids,
                    collection_ids=request.collection_ids,
                    template_id=request.template_id,
                    session=self._db,
                    **routing_kwargs,
                )
            except NoRelevantContextError:
                # Document-scoped retry: simple found nothing → retry with multi_hop
                if request.document_ids and strategy_type == StrategyType.SIMPLE:
                    logger.info(
                        "document_scoped_strategy_retry",
                        original_strategy="simple",
                        retry_strategy="multi_hop",
                        document_count=len(request.document_ids),
                    )
                    strategy_type = StrategyType.MULTI_HOP
                    strategy = strategy_factory.get_strategy(strategy_type)
                    result = await strategy.execute(
                        query=optimized_query,
                        org_id=org_id,
                        config=strategy_config,
                        document_ids=request.document_ids,
                        collection_ids=request.collection_ids,
                        template_id=request.template_id,
                        session=self._db,
                        enable_expansion=True,
                        enable_hyde=True,
                    )
                else:
                    raise

            _t_strategy = time.perf_counter()

            # Strip LLM-generated "References:"/"Sources:" sections — citations are structured data
            result.response = _strip_trailing_references(result.response)

            # Extract metrics from nested result objects
            retrieval_result = result.retrieval_result
            synthesis_result = result.synthesis_result
            context = result.context

            # Compute derived values safely
            chunks_retrieved = retrieval_result.total_retrieved if retrieval_result else 0
            chunks_used = len(context.chunks) if context else 0
            graph_chunks_used = retrieval_result.graph_chunks_used if retrieval_result else 0
            retrieval_breakdown = retrieval_result.search_metrics if retrieval_result else None
            retrieval_latency_ms = retrieval_result.latency_ms if retrieval_result else 0
            generation_latency_ms = synthesis_result.latency_ms if synthesis_result else 0
            tokens_input = synthesis_result.tokens_input if synthesis_result else 0
            tokens_output = synthesis_result.tokens_output if synthesis_result else 0
            context_text = context.text if context else ""

            # Check for no context (allow results where strategy produced a response internally)
            if not result.response and chunks_used == 0:
                raise NoRelevantContextError(
                    query=request.query,
                    min_score=request.min_relevance_score,
                )

            # Run guardrails
            guardrail_chain = await self._get_guardrail_chain(config)
            guardrail_result = await guardrail_chain.check(
                query=request.query,
                response=result.response,
                context=context_text,
                citations=result.citations,
            )

            # Handle guardrail results
            guardrail_results = [
                GuardrailResult(
                    guardrail_type=r.guardrail_type,
                    passed=r.passed,
                    action=r.action,
                    details=r.details,
                    message=r.message,
                )
                for r in guardrail_result.results
            ]

            if guardrail_result.action == GuardrailAction.BLOCK:
                await self._event_bus.publish_async(
                    RAGGuardrailTriggered(
                        org_id=org_id,
                        query_id=query_id,
                        guardrail_type=guardrail_result.blocked_by or "unknown",
                        action="blocked",
                        severity=guardrail_result.overall_severity.value,
                    )
                )
                raise GuardrailBlockedError(
                    guardrail_type=guardrail_result.blocked_by or "unknown",
                    message="; ".join(guardrail_result.warnings) if guardrail_result.warnings else "Response blocked",
                )
            _t_guardrail = time.perf_counter()

            # Convert citations
            citations = [
                Citation(
                    index=c.index,
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    document_title=c.document_title,
                    text=c.text,
                    page_number=c.page_number,
                    relevance_score=c.relevance_score,
                    highlight_color=c.highlight_color,
                )
                for c in (result.citations or [])
            ]
            _t_citation = time.perf_counter()

            total_latency = int((time.time() - start_time) * 1000)

            # Update query record
            await self._query_repo.update_generation_results(
                query_id=query_id,
                org_id=org_id,
                response_text=result.response,
                citations=[c.model_dump() for c in citations],
                confidence_score=result.confidence_score,
                reasoning=result.reasoning,
                retrieval_latency_ms=retrieval_latency_ms,
                generation_latency_ms=generation_latency_ms,
                total_latency_ms=total_latency,
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                chunks_retrieved=chunks_retrieved,
                chunks_used=chunks_used,
            )

            await self._query_repo.update_status(
                query_id=query_id,
                org_id=org_id,
                status="completed",
            )

            # Determine actual model used from synthesis result
            final_model = synthesis_result.model if synthesis_result else model

            # Cache response (exact cache)
            await self._cache_response(
                cache_key=cache_key,
                org_id=org_id,
                query=request.query,
                response=result.response,
                citations=[c.model_dump() for c in citations],
                confidence_score=result.confidence_score or 0.0,
                model_used=final_model,
                document_ids=request.document_ids,
                collection_ids=request.collection_ids,
            )

            # Store in semantic cache (uses embeddings for fuzzy matching)
            if self._enable_semantic_cache and query_embedding is not None:
                await self._semantic_cache.set(
                    query=request.query,
                    query_embedding=query_embedding,
                    answer=result.response,
                    sources=[c.model_dump() for c in citations],
                    confidence=result.confidence_score or 0.0,
                    document_ids=request.document_ids,
                    org_id=org_id,
                )

                logger.info(
                    "semantic_cache_stored",
                    org_id=org_id,
                    query_id=query_id,
                    cache_size=len(self._semantic_cache.cache),
                )

            # Generate suggested questions
            suggested_questions = await self._generate_suggestions(
                query=request.query,
                response=result.response,
                context=context_text,
            )

            await self._event_bus.publish_async(
                RAGQueryCompleted(
                    org_id=org_id,
                    query_id=query_id,
                    user_id=user_id,
                    chunks_used=chunks_used,
                    tokens_used=result.total_tokens,
                    total_latency_ms=total_latency,
                    retrieval_latency_ms=retrieval_latency_ms,
                    generation_latency_ms=generation_latency_ms,
                )
            )

            logger.info(
                "rag_query_completed",
                query_id=query_id,
                chunks_used=chunks_used,
                tokens_used=result.total_tokens,
                latency_ms=total_latency,
                model=final_model,
            )

            logger.info(
                "rag_pipeline_trace",
                query_id=query_id,
                query_length=len(request.query),
                effective_query_length=len(effective_query),
                document_scope=len(request.document_ids) if request.document_ids else 0,
                spell_corrected=effective_query != request.query,
                strategy_requested=request.strategy.value,
                strategy_used=strategy_type.value,
                routing_complexity=routing_decision["complexity"] if routing_decision else None,
                routing_confidence=routing_decision["confidence"] if routing_decision else None,
                query_variants=len(query_variants),
                optimization_used=optimization_used,
                chunks_retrieved=chunks_retrieved,
                chunks_after_filter=retrieval_result.total_after_filter if retrieval_result else 0,
                chunks_used=chunks_used,
                retrieval_reranked=retrieval_result.reranked if retrieval_result else False,
                retrieval_is_fallback=retrieval_result.is_fallback if retrieval_result else False,
                retrieval_min_score=round(retrieval_result.min_score, 3) if retrieval_result else 0,
                retrieval_max_score=round(retrieval_result.max_score, 3) if retrieval_result else 0,
                retrieval_avg_score=round(retrieval_result.avg_score, 3) if retrieval_result else 0,
                context_tokens=context.token_count if context else 0,
                context_truncated=context.truncated if context else False,
                context_chunks=len(context.chunks) if context else 0,
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                model=final_model,
                finish_reason=synthesis_result.finish_reason if synthesis_result else None,
                citations_count=len(citations),
                guardrail_passed=guardrail_result.action != GuardrailAction.BLOCK,
                guardrail_warnings=len(guardrail_result.warnings) if guardrail_result.warnings else 0,
                guard_ms=int((_t_guard - _t0) * 1000),
                spell_ms=int((_t_spell - _t_guard) * 1000),
                rewrite_ms=int((_t_rewrite - _t_spell) * 1000),
                route_ms=int((_t_route - _t_rewrite) * 1000),
                cache_ms=int((_t_cache - _t_route) * 1000),
                optimization_ms=optimization_latency,
                strategy_ms=int((_t_strategy - _t_cache) * 1000),
                retrieval_ms=retrieval_latency_ms,
                synthesis_ms=generation_latency_ms,
                guardrail_ms=int((_t_guardrail - _t_strategy) * 1000),
                citation_ms=int((_t_citation - _t_guardrail) * 1000),
                total_ms=total_latency,
            )

            # Build debug trace (opt-in, zero extra computation)
            debug_trace = None
            if request.include_debug:
                debug_trace = {
                    "routing_complexity": routing_decision["complexity"] if routing_decision else None,
                    "routing_confidence": routing_decision["confidence"] if routing_decision else None,
                    "strategy_requested": request.strategy.value,
                    "spell_corrected": effective_query != request.query,
                    "effective_query": effective_query,
                    "query_variants_count": len(query_variants),
                    "optimization_used": optimization_used,
                    "chunks_after_filter": retrieval_result.total_after_filter if retrieval_result else 0,
                    "retrieval_reranked": retrieval_result.reranked if retrieval_result else False,
                    "retrieval_is_fallback": retrieval_result.is_fallback if retrieval_result else False,
                    "retrieval_min_score": round(retrieval_result.min_score, 4) if retrieval_result else 0,
                    "retrieval_max_score": round(retrieval_result.max_score, 4) if retrieval_result else 0,
                    "retrieval_avg_score": round(retrieval_result.avg_score, 4) if retrieval_result else 0,
                    "context_tokens": context.token_count if context else 0,
                    "context_truncated": context.truncated if context else False,
                    "context_chunks_count": len(context.chunks) if context else 0,
                    "tokens_input": tokens_input,
                    "tokens_output": tokens_output,
                    "finish_reason": synthesis_result.finish_reason if synthesis_result else None,
                    "citations_count": len(citations),
                    "guardrail_passed": guardrail_result.action != GuardrailAction.BLOCK,
                    "chunks_detail": [
                        {
                            "chunk_id": chunk.chunk_id,
                            "document_id": chunk.document_id,
                            "document_title": chunk.document_title,
                            "score": round(chunk.score, 4),
                            "semantic_score": chunk.metadata.get("semantic_score"),
                            "bm25_score": chunk.metadata.get("bm25_score"),
                            "rerank_score": chunk.metadata.get("rerank_score"),
                            "page_number": chunk.page_number,
                            "chunk_index": chunk.chunk_index,
                            "content_length": len(chunk.content),
                        }
                        for chunk in (retrieval_result.chunks if retrieval_result else [])
                    ],
                    "guard_ms": int((_t_guard - _t0) * 1000),
                    "spell_ms": int((_t_spell - _t_guard) * 1000),
                    "rewrite_ms": int((_t_rewrite - _t_spell) * 1000),
                    "route_ms": int((_t_route - _t_rewrite) * 1000),
                    "cache_ms": int((_t_cache - _t_route) * 1000),
                    "optimization_ms": optimization_latency,
                    "strategy_ms": int((_t_strategy - _t_cache) * 1000),
                    "retrieval_ms": retrieval_latency_ms,
                    "synthesis_ms": generation_latency_ms,
                    "guardrail_ms": int((_t_guardrail - _t_strategy) * 1000),
                    "citation_ms": int((_t_citation - _t_guardrail) * 1000),
                    "total_ms": total_latency,
                }

            # SmartCards structured output (async, non-blocking — fails silently)
            structured_sections = None
            format_hint = routing_decision.get("format_hint") if routing_decision else None
            from app.platform.config import get_settings as _get_sc_settings
            _sc_settings = _get_sc_settings()
            if _sc_settings.ENABLE_RAG_SMART_CARDS and format_hint and result.response:
                try:
                    from app.business.rag.pipeline.smart_cards import generate_smart_cards
                    structured_sections = await generate_smart_cards(
                        query=request.query,
                        response_text=result.response,
                        format_hint=format_hint,
                        llm_provider=self._llm_provider,
                        max_tokens=_sc_settings.RAG_SMART_CARDS_MAX_TOKENS,
                    )
                except Exception as e:
                    logger.warning(f"smart_cards_generation_failed error={type(e).__name__}: {e}")

            return RAGResponse(
                query_id=query_id,
                query=request.query,
                response=result.response,
                citations=citations,
                retrieved_contexts=[
                    chunk.content for chunk in (retrieval_result.chunks if retrieval_result else [])
                ],
                confidence_score=result.confidence_score,
                reasoning=result.reasoning if request.include_reasoning else None,
                model_used=final_model,
                strategy_used=strategy_type.value,
                chunks_retrieved=chunks_retrieved,
                chunks_used=chunks_used,
                retrieval_latency_ms=retrieval_latency_ms,
                generation_latency_ms=generation_latency_ms,
                total_latency_ms=total_latency,
                tokens_used=result.total_tokens,
                suggested_questions=suggested_questions,
                guardrail_results=guardrail_results if guardrail_result.warnings else None,
                debug=debug_trace,
                structured_sections=structured_sections,
                graph_chunks_used=graph_chunks_used,
                retrieval_breakdown=retrieval_breakdown,
            )

        except (NoRelevantContextError, GuardrailBlockedError) as e:
            await self._query_repo.update_status(
                query_id=query_id,
                org_id=org_id,
                status="failed",
                error_message=str(e),
            )
            raise

        except Exception as e:
            logger.error(
                "rag_query_failed",
                query_id=query_id,
                error=str(e),
                exc_info=True,
            )

            await self._query_repo.update_status(
                query_id=query_id,
                org_id=org_id,
                status="failed",
                error_message=str(e),
                error_type=type(e).__name__,
            )

            await self._event_bus.publish_async(
                RAGQueryFailed(
                    org_id=org_id,
                    query_id=query_id,
                    error_type=type(e).__name__,
                    error=str(e),
                )
            )

            raise SynthesisError(
                message=f"Failed to generate response: {str(e)}",
            ) from e

    @traced("rag_query_stream")
    async def query_stream(
        self,
        request: RAGQueryRequest,
        org_id: str,
        user_id: str,
    ) -> AsyncIterator[RAGStreamChunk]:
        """
        Execute a RAG query with streaming response.

        Yields chunks of the response as they are generated,
        allowing for real-time display in the UI.

        Args:
            request: RAG query request
            org_id: Organization ID
            user_id: User ID

        Yields:
            RAG stream chunks (text, citations, metadata, done)
        """
        # Set trace metadata for org/user/session tracking
        trace_metadata(
            org_id=org_id,
            user_id=user_id,
            session_id=request.session_id,
        )

        start_time = time.time()

        # Load configuration
        config = await self._get_config(org_id)
        model = request.model or self._llm_provider.model_name
        strategy_type = StrategyType(request.strategy.value)

        # Steps 0–0b: Preprocessing (injection → spell → rewrite → route)
        # Skipped when QueryOrchestrator already ran them (skip_preprocessing=True)
        routing_decision = None
        if request.skip_preprocessing:
            # Orchestrator already preprocessed — use its results directly
            effective_query = request.query
            if request.pre_routing:
                routing_decision = request.pre_routing
                if routing_decision.get("strategy"):
                    strategy_type = StrategyType(routing_decision["strategy"])
        else:
            # Step 0: Prompt injection detection (fast regex check)
            from app.security.prompt_protection import get_injection_detector
            injection_result = get_injection_detector().detect(request.query)
            if injection_result.should_block:
                logger.warning(
                    f"prompt_injection_blocked_stream org_id={org_id} "
                    f"patterns={injection_result.detected_patterns}"
                )
                raise ValueError("Your query could not be processed. Please rephrase your question.")

            # Step 0a: Spell correction (fast, ~10ms, no LLM)
            effective_query = request.query
            if self._query_spell_corrector:
                try:
                    spell_result = self._query_spell_corrector.correct_with_metadata(request.query)
                    effective_query = spell_result["corrected"]
                    if spell_result["corrections"]:
                        logger.info(f"spell_correction_applied_stream corrections={len(spell_result['corrections'])}")
                except Exception as e:
                    logger.warning(f"spell_correction_failed_stream error={e}")

            # Step 0b: Query rewriting (always runs — typo fix + pronoun resolution)
            if self._query_rewriter:
                try:
                    effective_query = await self._query_rewriter.rewrite(
                        query=effective_query,
                        chat_history=request.chat_history or [],
                    )
                except Exception as e:
                    logger.warning(f"query_rewrite_failed_stream error={e}")

            # Use query router for automatic strategy selection if enabled
            if self._enable_auto_optimize and self._query_router is not None:
                routing_decision = await self._query_router.route(effective_query)
                strategy_type = StrategyType(routing_decision["strategy"])
                logger.info(
                    "query_routed_stream",
                    original_strategy=request.strategy.value,
                    routed_strategy=strategy_type.value,
                    complexity=routing_decision["complexity"],
                    confidence=routing_decision["confidence"],
                    reasoning=routing_decision.get("reasoning"),
                )

        # Auto-escalate to SUB_QUESTION for multi-document queries
        if request.document_ids and len(request.document_ids) > 1 and strategy_type == StrategyType.SIMPLE:
            strategy_type = StrategyType.SUB_QUESTION
            logger.info(
                f"multi_doc_strategy_escalation_stream doc_count={len(request.document_ids)} "
                f"strategy=sub_question"
            )

        logger.info(
            "rag_stream_started",
            org_id=org_id,
            user_id=user_id,
            query_length=len(request.query),
        )

        # Create query record
        query_record = await self._query_repo.create(
            org_id=org_id,
            user_id=user_id,
            query_text=request.query,
            session_id=request.session_id,
            strategy=strategy_type.value,
            model_name=model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            document_ids=request.document_ids,
            collection_ids=request.collection_ids,
        )

        await self._event_bus.publish_async(
            RAGQueryStarted(
                org_id=org_id,
                user_id=user_id,
                query_id=query_record.id,
                session_id=request.session_id,
            )
        )

        try:
            # Get strategy
            strategy_factory = await self._get_strategy_factory()
            strategy = strategy_factory.get_strategy(strategy_type)

            strategy_config = StrategyConfig(
                top_k=request.top_k,
                rerank=request.rerank,
                min_relevance_score=request.min_relevance_score,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                include_citations=request.include_citations,
                include_reasoning=request.include_reasoning,
                max_context_tokens=config.max_context_tokens,
            )

            accumulated_response = ""
            citations = []
            tokens_total = 0

            # Build kwargs from routing decision
            routing_kwargs = {}
            if routing_decision:
                routing_kwargs["routing_complexity"] = routing_decision.get("complexity")
                if strategy_type == StrategyType.MULTI_HOP:
                    routing_kwargs["enable_expansion"] = routing_decision.get("enable_expansion", False)
                    routing_kwargs["enable_hyde"] = routing_decision.get("enable_hyde", False)

            # Emit format_hint as metadata for WS SmartCards generation
            format_hint = routing_decision.get("format_hint") if routing_decision else None
            if format_hint:
                yield RAGStreamChunk(type="metadata", metadata={"format_hint": format_hint})

            # Document-scoped streaming retry: if simple yields error + doc_ids, retry multi_hop
            _stream_error_retry = False

            async for chunk in strategy.execute_stream(
                query=effective_query,
                org_id=org_id,
                config=strategy_config,
                template_id=request.template_id,
                document_ids=request.document_ids,
                collection_ids=request.collection_ids,
                session=self._db,
                **routing_kwargs,
            ):
                if chunk.type == "error" and request.document_ids and strategy_type == StrategyType.SIMPLE:
                    logger.info(
                        "document_scoped_stream_retry",
                        original_strategy="simple",
                        retry_strategy="multi_hop",
                        document_count=len(request.document_ids),
                    )
                    _stream_error_retry = True
                    break

                if chunk.type == "text":
                    accumulated_response += chunk.content or ""
                    yield RAGStreamChunk(
                        type="text",
                        content=chunk.content,
                    )

                elif chunk.type == "citation":
                    if chunk.citation:
                        citations.append(chunk.citation)
                        yield RAGStreamChunk(
                            type="citation",
                            citation=Citation(
                                index=chunk.citation.index,
                                chunk_id=chunk.citation.chunk_id,
                                document_id=chunk.citation.document_id,
                                document_title=chunk.citation.document_title,
                                text=chunk.citation.text,
                                page_number=chunk.citation.page_number,
                                relevance_score=chunk.citation.relevance_score,
                                highlight_color=chunk.citation.highlight_color,
                            ),
                        )

                elif chunk.type == "metadata":
                    yield RAGStreamChunk(
                        type="metadata",
                        metadata=chunk.metadata,
                    )

                elif chunk.type == "done":
                    tokens_total = chunk.metadata.get("tokens_generated", 0) if chunk.metadata else 0

            # Retry with multi_hop if simple yielded error on document-scoped query
            if _stream_error_retry:
                strategy = strategy_factory.get_strategy(StrategyType.MULTI_HOP)
                async for chunk in strategy.execute_stream(
                    query=effective_query,
                    org_id=org_id,
                    config=strategy_config,
                    template_id=request.template_id,
                    document_ids=request.document_ids,
                    collection_ids=request.collection_ids,
                    session=self._db,
                    enable_expansion=True,
                    enable_hyde=True,
                ):
                    if chunk.type == "text":
                        accumulated_response += chunk.content or ""
                        yield RAGStreamChunk(type="text", content=chunk.content)
                    elif chunk.type == "citation":
                        if chunk.citation:
                            citations.append(chunk.citation)
                            yield RAGStreamChunk(
                                type="citation",
                                citation=Citation(
                                    index=chunk.citation.index,
                                    chunk_id=chunk.citation.chunk_id,
                                    document_id=chunk.citation.document_id,
                                    document_title=chunk.citation.document_title,
                                    text=chunk.citation.text,
                                    page_number=chunk.citation.page_number,
                                    relevance_score=chunk.citation.relevance_score,
                                    highlight_color=chunk.citation.highlight_color,
                                ),
                            )
                    elif chunk.type == "metadata":
                        yield RAGStreamChunk(type="metadata", metadata=chunk.metadata)
                    elif chunk.type == "done":
                        tokens_total = chunk.metadata.get("tokens_generated", 0) if chunk.metadata else 0

            total_latency = int((time.time() - start_time) * 1000)

            # Update query record
            await self._query_repo.update_generation_results(
                query_id=query_record.id,
                org_id=org_id,
                response_text=accumulated_response,
                citations=[c.model_dump() for c in citations] if citations else [],
                confidence_score=None,
                reasoning=None,
                retrieval_latency_ms=0,
                generation_latency_ms=total_latency,
                total_latency_ms=total_latency,
                tokens_input=0,
                tokens_output=tokens_total,
                chunks_retrieved=len(citations),
                chunks_used=len(citations),
            )

            await self._query_repo.update_status(
                query_id=query_record.id,
                org_id=org_id,
                status="completed",
            )

            # Send done chunk
            yield RAGStreamChunk(
                type="done",
                total_tokens=tokens_total,
                total_latency_ms=total_latency,
            )

            await self._event_bus.publish_async(
                RAGQueryCompleted(
                    org_id=org_id,
                    query_id=query_record.id,
                    user_id=user_id,
                    chunks_used=len(citations),
                    tokens_used=tokens_total,
                    total_latency_ms=total_latency,
                )
            )

        except Exception as e:
            logger.error(
                f"rag_stream_failed query_id={query_record.id} error={str(e)}",
                exc_info=True,
            )

            await self._query_repo.update_status(
                query_id=query_record.id,
                org_id=org_id,
                status="failed",
                error_message=str(e),
                error_type=type(e).__name__,
            )

            yield RAGStreamChunk(
                type="error",
                error=str(e),
            )

    async def _generate_suggestions(
        self,
        query: str,
        response: str,
        context: str,
    ) -> List[SuggestedQuestion]:
        """Generate follow-up question suggestions."""
        # Simple heuristic-based suggestions
        # In production, use LLM for better suggestions
        suggestions = []

        # Extract key terms from query
        query_words = set(query.lower().split())
        response_lower = response.lower()

        # Generate contextual suggestions
        if "how" in query_words:
            suggestions.append(
                SuggestedQuestion(
                    text="Can you provide more details?",
                    relevance=0.8,
                )
            )

        if "what" in query_words:
            suggestions.append(
                SuggestedQuestion(
                    text="Why is this important?",
                    relevance=0.7,
                )
            )

        if len(response) > 500:
            suggestions.append(
                SuggestedQuestion(
                    text="Can you summarize the key points?",
                    relevance=0.9,
                )
            )

        # Add generic helpful suggestions
        if not suggestions:
            suggestions = [
                SuggestedQuestion(
                    text="Can you elaborate on this?",
                    relevance=0.6,
                ),
                SuggestedQuestion(
                    text="What are the implications?",
                    relevance=0.5,
                ),
            ]

        return suggestions[:3]  # Return top 3

    async def get_query_history(
        self,
        org_id: str,
        user_id: str,
        session_id: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> RAGQueryHistoryResponse:
        """Get query history for a user."""
        queries, total = await self._query_repo.get_user_history(
            org_id=org_id,
            user_id=user_id,
            session_id=session_id,
            page=page,
            page_size=page_size,
        )

        items = [
            RAGQuerySummary(
                id=q.id,
                query=q.query_text,
                response_preview=(
                    q.response_text[:200] + "..."
                    if q.response_text and len(q.response_text) > 200
                    else q.response_text or ""
                ),
                confidence_score=q.confidence_score,
                citation_count=len(q.citations) if q.citations else 0,
                total_latency_ms=q.total_latency_ms or 0,
                created_at=q.created_at,
            )
            for q in queries
        ]

        return RAGQueryHistoryResponse(
            items=items,
            total=total,
            page=page,
            page_size=page_size,
        )

    async def get_query_detail(
        self,
        query_id: str,
        org_id: str,
    ) -> RAGQueryDetailResponse:
        """Get detailed information about a specific query."""
        query = await self._query_repo.get_by_id(query_id, org_id)
        if not query:
            raise RAGError(
                message=f"Query not found: {query_id}",
                code="QUERY_NOT_FOUND",
            )

        citations = [
            Citation(**c) for c in (query.citations or [])
        ]

        return RAGQueryDetailResponse(
            id=query.id,
            query=query.query_text,
            response=query.response_text or "",
            citations=citations,
            confidence_score=query.confidence_score,
            reasoning=query.reasoning,
            strategy=query.strategy,
            model=query.model_name,
            temperature=query.temperature,
            max_tokens=query.max_tokens,
            document_ids=query.document_ids,
            collection_ids=query.collection_ids,
            chunks_retrieved=query.chunks_retrieved,
            chunks_used=query.chunks_used,
            retrieval_latency_ms=query.retrieval_latency_ms or 0,
            generation_latency_ms=query.generation_latency_ms or 0,
            total_latency_ms=query.total_latency_ms or 0,
            tokens_used=query.tokens_total or 0,
            estimated_cost=query.estimated_cost,
            status=query.status,
            error_message=query.error_message,
            guardrail_results=query.guardrail_results,
            created_at=query.created_at,
            session_id=query.session_id,
        )

    async def get_stats(
        self,
        org_id: str,
        days: int = 30,
    ) -> RAGStatsResponse:
        """Get RAG usage statistics."""
        stats = await self._query_repo.get_stats(org_id, days)

        return RAGStatsResponse(
            total_queries=stats.get("total_queries", 0),
            queries_today=stats.get("queries_today", 0),
            successful_queries=stats.get("successful_queries", 0),
            failed_queries=stats.get("failed_queries", 0),
            avg_latency_ms=stats.get("avg_latency_ms", 0),
            avg_retrieval_latency_ms=stats.get("avg_retrieval_latency_ms", 0),
            avg_generation_latency_ms=stats.get("avg_generation_latency_ms", 0),
            p95_latency_ms=stats.get("p95_latency_ms", 0),
            avg_confidence_score=stats.get("avg_confidence_score", 0),
            avg_citations_per_query=stats.get("avg_citations_per_query", 0),
            avg_chunks_used=stats.get("avg_chunks_used", 0),
            total_tokens_used=stats.get("total_tokens_used", 0),
            estimated_cost_usd=stats.get("estimated_cost_usd", 0),
            queries_by_strategy=stats.get("queries_by_strategy", []),
            queries_by_model=stats.get("queries_by_model", []),
            guardrail_failures=stats.get("guardrail_failures", []),
            period_days=days,
        )

    async def get_semantic_cache_stats(self) -> Dict[str, Any]:
        """
        Get semantic cache statistics.

        Returns:
            Dict with hit rate, size, evictions, etc.
        """
        return self._semantic_cache.get_stats()

    async def clear_semantic_cache(self, org_id: Optional[str] = None) -> bool:
        """
        Clear all cache entries — both in-memory semantic cache and DB cache.

        Args:
            org_id: Organization ID for DB cache invalidation. If None, only
                    clears in-memory semantic cache.

        Returns:
            True if successful
        """
        await self._semantic_cache.clear()
        if org_id:
            deleted = await self._cache_repo.invalidate(org_id)
            logger.info(f"cache_cleared semantic=all db_rows={deleted} org_id={org_id}")
        return True

    async def get_semantic_cache_recent_queries(self, limit: int = 10) -> List[Dict]:
        """
        Get most recently accessed queries from semantic cache.

        Args:
            limit: Number of queries to return

        Returns:
            List of query metadata dicts
        """
        return self._semantic_cache.get_recent_queries(limit)

    async def get_semantic_cache_top_queries(self, limit: int = 10) -> List[Dict]:
        """
        Get most frequently accessed queries from semantic cache.

        Args:
            limit: Number of queries to return

        Returns:
            List of query metadata dicts
        """
        return self._semantic_cache.get_top_queries(limit)

    # ==========================================================================
    # Prompt Template Management
    # ==========================================================================

    async def create_template(
        self,
        request: PromptTemplateCreateRequest,
        org_id: str,
        user_id: str,
    ) -> PromptTemplateResponse:
        """Create a new prompt template."""
        template = await self._template_repo.create(
            org_id=org_id,
            user_id=user_id,
            data=request,
        )

        return PromptTemplateResponse.model_validate(template)

    async def update_template(
        self,
        template_id: str,
        request: PromptTemplateUpdateRequest,
        org_id: str,
    ) -> PromptTemplateResponse:
        """Update an existing prompt template."""
        template = await self._template_repo.get_by_id(template_id, org_id)
        if not template:
            raise TemplateNotFoundError(template_id=template_id)

        updated = await self._template_repo.update(
            template_id=template_id,
            org_id=org_id,
            data=request,
        )

        return PromptTemplateResponse.model_validate(updated)

    async def delete_template(
        self,
        template_id: str,
        org_id: str,
        user_id: str,
    ) -> bool:
        """Delete a prompt template."""
        return await self._template_repo.delete(template_id, user_id, org_id)

    async def get_template(
        self,
        template_id: str,
        org_id: str,
    ) -> PromptTemplateResponse:
        """Get a prompt template by ID."""
        template = await self._template_repo.get_by_id(template_id, org_id)
        if not template:
            raise TemplateNotFoundError(template_id=template_id)

        return PromptTemplateResponse.model_validate(template)

    async def list_templates(
        self,
        org_id: str,
        template_type: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> List[PromptTemplateResponse]:
        """List prompt templates for an organization."""
        templates = await self._template_repo.list_by_org(
            org_id=org_id,
            template_type=template_type,
        )

        return [PromptTemplateResponse.model_validate(t) for t in templates]

    # ==========================================================================
    # Configuration Management
    # ==========================================================================

    async def get_config(
        self,
        org_id: str,
    ) -> RAGConfigResponse:
        """Get RAG configuration for an organization."""
        config = await self._get_config(org_id)
        return RAGConfigResponse.model_validate(config)

    async def update_config(
        self,
        request: RAGConfigUpdateRequest,
        org_id: str,
    ) -> RAGConfigResponse:
        """Update RAG configuration for an organization."""
        # Repository's update() method handles get_or_create internally
        config = await self._config_repo.update(
            org_id=org_id,
            data=request,
        )

        return RAGConfigResponse.model_validate(config)
