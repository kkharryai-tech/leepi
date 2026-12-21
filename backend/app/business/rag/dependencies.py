"""
FastAPI dependency injection for the RAG module.

Provides dependency functions for injecting RAG-related
services and components into API endpoints.
"""

from typing import Optional

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.cache import ICache, get_cache
from app.platform.database import get_db
from app.platform.events import EventBus
from app.platform.events import event_bus as default_event_bus
from app.platform.llm import ILLMProvider
from app.platform.llm import get_llm_provider as _get_llm_provider
from app.platform.logging import get_logger

logger = get_logger(__name__)


def get_llm_provider_dep() -> ILLMProvider:
    """Wrapper for get_llm_provider to work with FastAPI Depends."""
    # Defaults to smart mode unless specified otherwise in factory
    return _get_llm_provider()


def get_fast_llm_dep() -> ILLMProvider:
    """Get Fast Tier LLM provider dependency."""
    from app.platform.llm.factory import get_fast_llm_provider
    return get_fast_llm_provider()


def get_smart_llm_dep() -> ILLMProvider:
    """Get Smart Tier LLM provider dependency."""
    from app.platform.llm.factory import get_smart_llm_provider
    return get_smart_llm_provider()


def get_embedding_provider_dep() -> ILLMProvider:
    """
    Get embedding provider (separate from LLM provider).

    Always returns OpenAI provider for embeddings (model from settings).
    This allows using OpenAI for embeddings while using Groq for LLM generation.
    """
    logger.debug(f"Creating embedding provider provider=openai")

    return _get_llm_provider(provider="openai")


# =============================================================================
# Semantic Cache Singleton
# =============================================================================

_semantic_cache_instance: Optional["SemanticCache"] = None


def get_semantic_cache() -> "SemanticCache":
    """
    Get singleton semantic cache instance.

    The semantic cache must be shared across all requests to actually work.
    Creating a new cache per request defeats the purpose of caching!
    """
    global _semantic_cache_instance

    if _semantic_cache_instance is None:
        from app.business.rag.cache import SemanticCache
        from app.platform.config import get_settings

        settings = get_settings()
        _semantic_cache_instance = SemanticCache(
            similarity_threshold=settings.rag_semantic_cache_threshold,
            max_entries=settings.rag_semantic_cache_max_entries,
            ttl_hours=settings.rag_semantic_cache_ttl_hours,
        )
        logger.info("Initialized singleton semantic cache")

    return _semantic_cache_instance


from app.business.search import ISearchService
from app.business.search.dependencies import get_search_service

# Type alias for compatibility
IEventBus = EventBus

def get_event_bus() -> EventBus:
    """Get the default event bus instance."""
    return default_event_bus

from app.business.rag.service import RAGService, IRAGService
from app.business.rag.repository import (
    RAGQueryRepository,
    PromptTemplateRepository,
    RAGConfigRepository,
    RAGCacheRepository,
)
from app.business.rag.pipeline import (
    AdaptiveContextBuilder,
    CitationExtractor,
    ContextBuilder,
    EnhancedCitationExtractor,
    Retriever,
    Synthesizer,
)
from app.business.rag.strategies import (
    StrategyFactory,
    initialize_strategy_factory,
)
from app.business.rag.guardrails import (
    GuardrailChain,
    GuardrailChainBuilder,
    create_default_chain,
)
from app.business.rag.prompts import (
    PromptTemplateFactory,
    get_prompt_factory,
)
from app.business.rag.optimization.query_router import QueryRouter
from app.business.rag.optimization.query_optimizer import QueryOptimizer
from app.business.rag.optimization.query_rewriter import QueryRewriter

logger = get_logger(__name__)


# =============================================================================
# Session History Buffer Singleton
# =============================================================================

_session_buffer_instance: Optional["SessionHistoryBuffer"] = None


def get_session_history_buffer() -> "SessionHistoryBuffer":
    """Get singleton session history buffer instance.

    The buffer must be shared across all requests so that conversation
    history persists in memory between messages. Creating a new buffer
    per request defeats the purpose of in-memory caching.
    """
    global _session_buffer_instance

    if _session_buffer_instance is None:
        from app.business.chat.history.buffer import SessionHistoryBuffer
        from app.platform.config import get_settings

        settings = get_settings()

        _session_buffer_instance = SessionHistoryBuffer(
            max_messages=settings.chat_history_buffer_max_messages,
            max_sessions=settings.chat_history_buffer_max_sessions,
            session_ttl=settings.chat_history_buffer_session_ttl,
        )
        logger.info("Initialized singleton session history buffer")

    return _session_buffer_instance


# =============================================================================
# Repository Dependencies
# =============================================================================


async def get_rag_query_repository(
    db: AsyncSession = Depends(get_db),
) -> RAGQueryRepository:
    """Get RAG query repository instance."""
    return RAGQueryRepository(db)


async def get_prompt_template_repository(
    db: AsyncSession = Depends(get_db),
) -> PromptTemplateRepository:
    """Get prompt template repository instance."""
    return PromptTemplateRepository(db)


async def get_rag_config_repository(
    db: AsyncSession = Depends(get_db),
) -> RAGConfigRepository:
    """Get RAG config repository instance."""
    return RAGConfigRepository(db)


async def get_rag_cache_repository(
    db: AsyncSession = Depends(get_db),
) -> RAGCacheRepository:
    """Get RAG cache repository instance."""
    return RAGCacheRepository(db)


# =============================================================================
# Pipeline Component Dependencies
# =============================================================================


async def get_retriever(
    search_service: ISearchService = Depends(get_search_service),
    db: AsyncSession = Depends(get_db),
) -> Retriever:
    """Get retriever instance with optional graph expansion.

    When enable_graph_rag is True, creates a GraphRAGRetriever that runs
    in parallel with hybrid search via asyncio.gather.
    """
    from app.platform.config import get_settings
    from app.business.documents.repository import DocumentRepository, DocumentChunkRepository

    settings = get_settings()
    graph_retriever = None

    if settings.enable_graph_rag:
        try:
            from app.features.knowledge_graph.retrieval.graph_retriever import GraphRAGRetriever
            from app.features.knowledge_graph.retrieval.query_entity_detector import QueryEntityDetector

            # Reuse spaCy model already loaded for query router (13MB, startup warmup)
            nlp = None
            try:
                import spacy
                nlp = spacy.load("en_core_web_sm")
            except Exception:
                pass
            entity_detector = QueryEntityDetector(nlp=nlp)
            graph_retriever = GraphRAGRetriever(
                entity_detector=entity_detector,
                hop_depth=settings.kg_graph_hop_depth,
                max_results=settings.kg_graph_max_results,
                score_discount=settings.kg_graph_score_discount,
                timeout_ms=settings.kg_graph_expansion_timeout_ms,
            )
        except Exception as e:
            logger.warning(f"graph_retriever_init_failed error={e}")

    return Retriever(
        search_service,
        graph_retriever=graph_retriever,
        doc_repo=DocumentRepository(db),
        doc_chunk_repo=DocumentChunkRepository(db),
    )


async def get_context_builder(
    max_tokens: int = 4000,
) -> ContextBuilder:
    """Get context builder instance."""
    return ContextBuilder(max_tokens=max_tokens)


async def get_adaptive_context_builder() -> AdaptiveContextBuilder:
    """Get adaptive context builder with settings from config."""
    from app.platform.config import get_settings
    settings = get_settings()

    return AdaptiveContextBuilder(
        max_tokens=settings.rag_context_max_tokens,
        diversity_threshold=settings.rag_context_diversity_threshold,
        enable_multi_doc_grouping=settings.rag_multi_document_grouping,
        max_token_share=settings.rag_multi_doc_max_token_share,
        summary_max_display_chars=settings.rag_summary_max_display_chars,
    )


async def get_synthesizer(
    llm_provider: ILLMProvider = Depends(get_llm_provider_dep),
) -> Synthesizer:
    """Get synthesizer instance."""
    from app.platform.config import get_settings
    settings = get_settings()
    return Synthesizer(
        llm_provider,
        slow_llm_threshold_ms=settings.rag_slow_llm_threshold_ms,
    )


async def get_citation_extractor() -> CitationExtractor:
    """Get citation extractor instance."""
    return CitationExtractor()


async def get_enhanced_citation_extractor() -> EnhancedCitationExtractor:
    """Get enhanced citation extractor instance."""
    return EnhancedCitationExtractor()


# =============================================================================
# Strategy Dependencies
# =============================================================================


async def get_initialized_strategy_factory(
    search_service: ISearchService = Depends(get_search_service),
    llm_provider: ILLMProvider = Depends(get_llm_provider_dep),
    db: AsyncSession = Depends(get_db),
) -> StrategyFactory:
    """
    Get initialized strategy factory with all components.

    Creates all necessary pipeline components and initializes the factory
    with support for all strategies including multi-hop.
    """
    from app.platform.config import get_settings
    settings = get_settings()

    # Create graph retriever if enabled
    graph_retriever = None
    if settings.enable_graph_rag:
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
                hop_depth=settings.kg_graph_hop_depth,
                max_results=settings.kg_graph_max_results,
                score_discount=settings.kg_graph_score_discount,
                timeout_ms=settings.kg_graph_expansion_timeout_ms,
            )
        except Exception as e:
            logger.warning(f"graph_retriever_strategy_init_failed error={e}")

    # Create pipeline components
    from app.business.documents.repository import DocumentRepository, DocumentChunkRepository
    retriever = Retriever(
        search_service,
        fetch_multiplier=settings.rag_retriever_fetch_multiplier,
        graph_retriever=graph_retriever,
        doc_repo=DocumentRepository(db),
        doc_chunk_repo=DocumentChunkRepository(db),
    )
    context_builder = AdaptiveContextBuilder(
        max_tokens=settings.rag_context_max_tokens,
        diversity_threshold=settings.rag_context_diversity_threshold,
        enable_multi_doc_grouping=settings.rag_multi_document_grouping,
        max_token_share=settings.rag_multi_doc_max_token_share,
        summary_max_display_chars=settings.rag_summary_max_display_chars,
    )
    synthesizer = Synthesizer(
        llm_provider,
        slow_llm_threshold_ms=settings.rag_slow_llm_threshold_ms,
    )
    citation_extractor = EnhancedCitationExtractor()
    prompt_factory = get_prompt_factory()

    # Create optimization components for multi-hop support
    query_optimizer = QueryOptimizer(
        llm_provider=llm_provider,
        enable_expansion=True,
        enable_hyde=True,
        expansion_count=settings.rag_query_expansion_count,
        expansion_max_tokens=settings.rag_query_expansion_max_tokens,
        expansion_temperature=settings.rag_query_expansion_temperature,
        hyde_max_tokens=settings.rag_hyde_max_tokens,
        hyde_temperature=settings.rag_hyde_temperature,
    )

    # Initialize factory with all components
    return initialize_strategy_factory(
        retriever=retriever,
        context_builder=context_builder,
        synthesizer=synthesizer,
        citation_extractor=citation_extractor,
        prompt_factory=prompt_factory,
        llm_provider=llm_provider,
        query_optimizer=query_optimizer,
        max_hops=settings.rag_max_hops,
        multi_hop_per_query_top_k=settings.rag_multi_hop_per_query_top_k,
        multi_hop_followup_temperature=settings.rag_multi_hop_followup_temperature,
        multi_hop_context_preview_chars=settings.rag_multi_hop_context_preview_chars,
        multi_hop_followup_max_tokens=settings.rag_multi_hop_followup_max_tokens,
        multi_hop_early_stop_confidence=settings.rag_multi_hop_early_stop_confidence,
        multi_hop_use_reflection=settings.rag_multi_hop_use_reflection,
        multi_hop_reflection_max_tokens=settings.rag_multi_hop_reflection_max_tokens,
        sub_question_decompose_max_tokens=settings.rag_sub_question_decompose_max_tokens,
        sub_question_confidence_citation_target=settings.rag_sub_question_confidence_citation_target,
    )


# =============================================================================
# Guardrail Dependencies
# =============================================================================


def get_default_guardrail_chain(
    llm_provider: ILLMProvider = Depends(get_fast_llm_dep),
    enable_hallucination: bool = True,
    enable_relevance: bool = True,
    enable_toxicity: bool = True,
) -> GuardrailChain:
    """Get default guardrail chain."""
    return create_default_chain(
        llm_provider=llm_provider,
        enable_hallucination=enable_hallucination,
        enable_relevance=enable_relevance,
        enable_toxicity=enable_toxicity,
    )


def get_guardrail_chain_builder() -> GuardrailChainBuilder:
    """Get guardrail chain builder for custom configuration."""
    return GuardrailChainBuilder()


# =============================================================================
# Prompt Dependencies
# =============================================================================


def get_prompt_template_factory() -> PromptTemplateFactory:
    """Get prompt template factory."""
    return get_prompt_factory()


# =============================================================================
# Optimization Dependencies (Query Router, QueryOptimizer)
# =============================================================================


async def get_query_optimizer(
    llm_provider: ILLMProvider = Depends(get_fast_llm_dep),
) -> QueryOptimizer:
    """
    Get query optimizer instance.

    Provides query expansion and HyDE generation for improving retrieval.
    Uses the LLM provider for query transformations.
    """
    from app.platform.config import get_settings
    settings = get_settings()

    return QueryOptimizer(
        llm_provider=llm_provider,
        enable_expansion=True,
        enable_hyde=True,
        expansion_count=settings.rag_query_expansion_count,
        expansion_max_tokens=settings.rag_query_expansion_max_tokens,
        expansion_temperature=settings.rag_query_expansion_temperature,
        hyde_max_tokens=settings.rag_hyde_max_tokens,
        hyde_temperature=settings.rag_hyde_temperature,
    )


async def get_query_router(
    llm_provider: ILLMProvider = Depends(get_llm_provider_dep),
) -> QueryRouter:
    """
    Get query router instance.

    Automatically determines optimal RAG strategy based on query
    complexity. Uses hybrid approach: rule-based classification
    (80% queries) + LLM fallback (20%).

    Returns routing decisions with recommended strategy and
    optimizations.
    """
    from app.platform.config import get_settings
    settings = get_settings()

    return QueryRouter(
        llm_provider=llm_provider,
        use_llm_fallback=settings.rag_query_router_use_llm,
        confidence_threshold=settings.rag_router_confidence_threshold,
        vague_word_threshold=settings.rag_router_vague_word_threshold,
        simple_word_threshold=settings.rag_router_simple_word_threshold,
        classify_max_tokens=settings.rag_router_classify_max_tokens,
    )


async def get_query_rewriter(
    llm_provider: ILLMProvider = Depends(get_fast_llm_dep),
) -> QueryRewriter:
    """Get query rewriter for multi-turn conversation support.

    Uses fast-tier LLM to rewrite conversational follow-ups into
    standalone search queries (~100ms on Groq 8B).
    """
    from app.platform.config import get_settings
    settings = get_settings()

    return QueryRewriter(
        llm_provider=llm_provider,
        max_rewrite_length=settings.rag_rewriter_max_length,
        max_turns=settings.rag_rewriter_max_turns,
        rewrite_max_tokens=settings.rag_rewriter_max_tokens,
    )


def get_query_spell_corrector() -> Optional["QuerySpellCorrector"]:
    """Get spell corrector if enabled. Returns None when disabled.

    Uses pyspellchecker (120K word dictionary, Levenshtein+transpositions)
    to correct typos before routing/retrieval (~10ms per query).

    When rag_spell_corrector_medical_terms is True, loads ~4K medical
    domain terms (drug names, diseases, lab terms) to prevent
    miscorrection (e.g. "metformin" should not become "metaphor").
    """
    from app.business.rag.optimization.query_spell_corrector import QuerySpellCorrector
    from app.platform.config import get_settings

    settings = get_settings()
    if not settings.rag_spell_corrector_enabled:
        return None

    domain_terms: set[str] = set()
    if getattr(settings, "rag_spell_corrector_medical_terms", False):
        from app.business.rag.optimization.domain_terms_medical import get_medical_domain_terms
        domain_terms.update(get_medical_domain_terms())

    return QuerySpellCorrector(
        distance=settings.rag_spell_corrector_distance,
        domain_terms=domain_terms if domain_terms else None,
    )


# =============================================================================
# Service Dependencies
# =============================================================================


async def get_rag_service(
    db: AsyncSession = Depends(get_db),
    search_service: ISearchService = Depends(get_search_service),
    llm_provider: ILLMProvider = Depends(get_llm_provider_dep),
    fast_llm_provider: ILLMProvider = Depends(get_fast_llm_dep),
    embedding_provider: ILLMProvider = Depends(get_embedding_provider_dep),
    event_bus: IEventBus = Depends(get_event_bus),
    cache: ICache = Depends(get_cache),
) -> IRAGService:
    """
    Get RAG service instance.

    This is the main dependency for RAG operations in API endpoints.
    It provides the full RAG service with all components wired together.
    Uses separate providers for LLM generation and embeddings to allow
    using Groq for text generation while using OpenAI for embeddings.

    Uses singleton semantic cache to persist cache across requests.

    QueryRouter is automatically created by RAGService when
    enable_auto_optimize=True.
    """
    from app.platform.config import get_settings

    settings = get_settings()

    logger.info(f"get_rag_service: llm_provider={llm_provider.model_name} id={id(llm_provider)}")
    logger.info(f"get_rag_service: fast_llm_provider={fast_llm_provider.model_name} id={id(fast_llm_provider)}")

    # Create query rewriter for multi-turn conversation support
    query_rewriter = QueryRewriter(llm_provider=fast_llm_provider)

    # Create spell corrector (pyspellchecker, ~10ms, no LLM cost)
    query_spell_corrector = get_query_spell_corrector()

    return RAGService(
        db=db,
        search_service=search_service,
        llm_provider=llm_provider,
        fast_llm_provider=fast_llm_provider,
        embedding_provider=embedding_provider,
        semantic_cache=get_semantic_cache(),  # Use singleton
        event_bus=event_bus,
        cache=cache,
        query_router=None,  # Let RAGService create router
        query_rewriter=query_rewriter,
        query_spell_corrector=query_spell_corrector,
        enable_auto_optimize=settings.rag_auto_optimize_enabled,
    )


# =============================================================================
# Utility Dependencies
# =============================================================================


class RAGDependencies:
    """
    Container for RAG dependencies.

    Provides a way to access all RAG-related dependencies
    from a single object, useful for testing and configuration.
    """

    def __init__(
        self,
        db: AsyncSession,
        search_service: ISearchService,
        llm_provider: ILLMProvider,
        fast_llm_provider: Optional[ILLMProvider] = None,
        embedding_provider: Optional[ILLMProvider] = None,
        event_bus: Optional[IEventBus] = None,
        cache: Optional[ICache] = None,
    ):
        """
        Initialize RAG dependencies container.

        Args:
            db: Database session
            search_service: Search service for retrieval
            llm_provider: LLM provider for generation
            embedding_provider: Optional separate provider for embeddings
            event_bus: Event bus for domain events
            cache: Cache for response caching
        """
        self.db = db
        self.search_service = search_service
        self.llm_provider = llm_provider
        self.fast_llm_provider = fast_llm_provider or llm_provider
        self.embedding_provider = embedding_provider or llm_provider
        self.event_bus = event_bus or get_event_bus()
        self.cache = cache or get_cache()

        # Initialize repositories
        self.query_repo = RAGQueryRepository(db)
        self.template_repo = PromptTemplateRepository(db)
        self.config_repo = RAGConfigRepository(db)
        self.cache_repo = RAGCacheRepository(db)

        # Initialize pipeline components
        from app.business.documents.repository import DocumentRepository, DocumentChunkRepository
        self.retriever = Retriever(
            search_service,
            doc_repo=DocumentRepository(db),
            doc_chunk_repo=DocumentChunkRepository(db),
        )
        from app.platform.config import get_settings
        _settings = get_settings()
        self.context_builder = AdaptiveContextBuilder(
            enable_multi_doc_grouping=_settings.rag_multi_document_grouping,
            max_token_share=_settings.rag_multi_doc_max_token_share,
            summary_max_display_chars=_settings.rag_summary_max_display_chars,
        )
        self.synthesizer = Synthesizer(llm_provider)
        self.citation_extractor = EnhancedCitationExtractor()

        # Initialize helpers
        self.prompt_factory = get_prompt_factory()
        self.guardrail_chain = create_default_chain()

    def get_service(self) -> RAGService:
        """Create and return a RAG service instance."""
        return RAGService(
            db=self.db,
            search_service=self.search_service,
            llm_provider=self.llm_provider,
            fast_llm_provider=self.fast_llm_provider,
            embedding_provider=self.embedding_provider,
            semantic_cache=get_semantic_cache(),  # Use singleton
            event_bus=self.event_bus,
            cache=self.cache,
        )


async def get_rag_dependencies(
    db: AsyncSession = Depends(get_db),
    search_service: ISearchService = Depends(get_search_service),
    llm_provider: ILLMProvider = Depends(get_llm_provider_dep),
    fast_llm_provider: ILLMProvider = Depends(get_fast_llm_dep),
    embedding_provider: ILLMProvider = Depends(get_embedding_provider_dep),
) -> RAGDependencies:
    """
    Get RAG dependencies container.

    Useful when you need access to multiple RAG components
    in a single endpoint handler.
    """
    return RAGDependencies(
        db=db,
        search_service=search_service,
        llm_provider=llm_provider,
        fast_llm_provider=fast_llm_provider,
        embedding_provider=embedding_provider,
    )
