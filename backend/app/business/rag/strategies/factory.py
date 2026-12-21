"""
Strategy factory for RAG execution.

Provides centralized creation and selection of RAG strategies.
"""

from typing import Optional, Dict, Type
from enum import Enum

from app.platform.logging import get_logger
from app.platform.llm import ILLMProvider
from app.business.rag.strategies.base import IRAGStrategy, StrategyConfig
from app.business.rag.strategies.simple import SimpleRAGStrategy
from app.business.rag.strategies.iterative import IterativeRAGStrategy
from app.business.rag.strategies.multi_hop import MultiHopStrategy
from app.business.rag.strategies.sub_question import SubQuestionStrategy
from app.business.rag.pipeline import (
    Retriever,
    ContextBuilder,
    Synthesizer,
    CitationExtractor,
)
from app.business.rag.prompts import PromptTemplateFactory
from app.business.rag.optimization.query_optimizer import QueryOptimizer
from app.business.rag.pipeline.reflection import ReflectionService

logger = get_logger(__name__)


class StrategyType(str, Enum):
    """
    Available RAG strategy types for internal factory use.

    CRITICAL: This enum MUST stay in sync with RAGStrategy in schemas.py.
    - StrategyType (this enum): Used for internal factory creation
    - RAGStrategy (schemas.py): Used for API validation (Pydantic)

    When adding a new strategy:
    1. Add enum value HERE (internal name)
    2. Add matching value to RAGStrategy in schemas.py (API name)
    3. Add creation branch in _create_strategy() below
    4. Add to list_available_strategies() for documentation

    Sync verification:
    - SIMPLE ✅
    - ITERATIVE ✅
    - MULTI_HOP ✅
    - SUB_QUESTION ✅ (new)
    - TREE_OF_THOUGHTS ✅
    """
    SIMPLE = "simple"
    ITERATIVE = "iterative"
    MULTI_HOP = "multi_hop"
    SUB_QUESTION = "sub_question"        # ← ADD: Sub-question decomposition strategy
    TREE_OF_THOUGHTS = "tree_of_thoughts"


class StrategyFactory:
    """
    Factory for creating RAG strategies.

    Supports:
    - Simple (retrieve → generate)
    - Iterative (multi-round refinement)
    - Tree of Thoughts (multiple reasoning paths) [future]
    """

    def __init__(
        self,
        retriever: Retriever,
        context_builder: ContextBuilder,
        synthesizer: Synthesizer,
        citation_extractor: CitationExtractor,
        prompt_factory: PromptTemplateFactory,
        llm_provider: Optional[ILLMProvider] = None,
        fast_llm_provider: Optional[ILLMProvider] = None,
        query_optimizer: Optional[QueryOptimizer] = None,
        max_hops: int = 3,
        multi_hop_per_query_top_k: int = 10,
        multi_hop_followup_temperature: float = 0.3,
        multi_hop_context_preview_chars: int = 1000,
        multi_hop_followup_max_tokens: int = 100,
        multi_hop_early_stop_confidence: float = 1.0,
        multi_hop_use_reflection: bool = False,
        multi_hop_reflection_max_tokens: int = 500,
        sub_question_decompose_max_tokens: int = 300,
        sub_question_confidence_citation_target: float = 3.0,
    ):
        """
        Initialize the strategy factory.

        Args:
            retriever: Context retriever
            context_builder: Context builder
            synthesizer: LLM synthesizer
            citation_extractor: Citation extractor
            prompt_factory: Prompt template factory
            llm_provider: Optional LLM provider for multi-hop strategy
            query_optimizer: Optional query optimizer for multi-hop strategy
            max_hops: Maximum hops for multi-hop strategy (default: 3)
            multi_hop_per_query_top_k: Top-k per query for multi-hop retrieval
            multi_hop_followup_temperature: Temperature for follow-up generation
            multi_hop_context_preview_chars: Context chars for follow-up prompt
            multi_hop_followup_max_tokens: Max tokens for follow-up generation
            sub_question_decompose_max_tokens: Max tokens for decomposition LLM call
            sub_question_confidence_citation_target: Citation target for confidence
        """
        self._retriever = retriever
        self._context_builder = context_builder
        self._synthesizer = synthesizer
        self._citation_extractor = citation_extractor
        self._prompt_factory = prompt_factory
        self._llm_provider = llm_provider
        # Fallback to smart provider if fast is not provided (legacy/compat)
        self._fast_llm_provider = fast_llm_provider or llm_provider
        self._fast_llm_provider = fast_llm_provider or llm_provider

        if llm_provider:
             logger.info(f"StrategyFactory_init: llm={llm_provider.model_name} id={id(llm_provider)}")
        if fast_llm_provider:
             logger.info(f"StrategyFactory_init: fast={fast_llm_provider.model_name} id={id(fast_llm_provider)}")

        self._query_optimizer = query_optimizer
        self._max_hops = max_hops
        self._multi_hop_per_query_top_k = multi_hop_per_query_top_k
        self._multi_hop_followup_temperature = multi_hop_followup_temperature
        self._multi_hop_context_preview_chars = multi_hop_context_preview_chars
        self._multi_hop_followup_max_tokens = multi_hop_followup_max_tokens
        self._multi_hop_early_stop_confidence = multi_hop_early_stop_confidence
        self._multi_hop_use_reflection = multi_hop_use_reflection
        self._multi_hop_reflection_max_tokens = multi_hop_reflection_max_tokens
        self._sub_question_decompose_max_tokens = sub_question_decompose_max_tokens
        self._sub_question_confidence_citation_target = sub_question_confidence_citation_target

        # Cache created strategies
        self._strategies: Dict[str, IRAGStrategy] = {}

    def get_strategy(
        self,
        strategy_type: str = "simple",
    ) -> IRAGStrategy:
        """
        Get a RAG strategy by type.

        Args:
            strategy_type: Strategy type (simple, iterative, tree_of_thoughts)

        Returns:
            RAG strategy instance

        Raises:
            ValueError: If strategy type is not supported
        """
        # Normalize type
        strategy_type = strategy_type.lower()

        # Check cache
        if strategy_type in self._strategies:
            return self._strategies[strategy_type]

        # Create strategy
        strategy = self._create_strategy(strategy_type)
        self._strategies[strategy_type] = strategy

        return strategy

    def _create_strategy(self, strategy_type: str) -> IRAGStrategy:
        """Create a new strategy instance."""
        if strategy_type == StrategyType.SIMPLE.value:
            # All strategies use Smart Tier (70B) for consistent quality
            return SimpleRAGStrategy(
                retriever=self._retriever,
                context_builder=self._context_builder,
                synthesizer=self._synthesizer,
                citation_extractor=self._citation_extractor,
                prompt_factory=self._prompt_factory,
            )

        elif strategy_type == StrategyType.ITERATIVE.value:
            return IterativeRAGStrategy(
                retriever=self._retriever,
                context_builder=self._context_builder,
                synthesizer=self._synthesizer,
                citation_extractor=self._citation_extractor,
                prompt_factory=self._prompt_factory,
            )

        elif strategy_type == StrategyType.MULTI_HOP.value:
            if not self._llm_provider or not self._query_optimizer:
                logger.warning(
                    "multi_hop_missing_dependencies",
                    fallback="iterative",
                    message="LLM provider and query optimizer required for multi-hop",
                )
                # Fall back to iterative
                return IterativeRAGStrategy(
                    retriever=self._retriever,
                    context_builder=self._context_builder,
                    synthesizer=self._synthesizer,
                    citation_extractor=self._citation_extractor,
                    prompt_factory=self._prompt_factory,
                )

            # Build reflection service if enabled
            reflection_service = None
            if self._multi_hop_use_reflection and self._fast_llm_provider:
                reflection_service = ReflectionService(
                    llm_provider=self._fast_llm_provider,
                    max_tokens=self._multi_hop_reflection_max_tokens,
                )

            return MultiHopStrategy(
                retriever=self._retriever,
                context_builder=self._context_builder,
                synthesizer=self._synthesizer,
                citation_extractor=self._citation_extractor,
                llm_provider=self._llm_provider,
                query_optimizer=self._query_optimizer,
                prompt_factory=self._prompt_factory,
                max_hops=self._max_hops,
                per_query_top_k=self._multi_hop_per_query_top_k,
                followup_temperature=self._multi_hop_followup_temperature,
                context_preview_chars=self._multi_hop_context_preview_chars,
                followup_max_tokens=self._multi_hop_followup_max_tokens,
                early_stop_confidence=self._multi_hop_early_stop_confidence,
                use_reflection=self._multi_hop_use_reflection,
                reflection_service=reflection_service,
            )

        elif strategy_type == StrategyType.SUB_QUESTION.value:
            if not self._llm_provider:
                logger.warning(
                    "sub_question_missing_dependencies",
                    fallback="simple",
                    message="LLM provider required for sub-question decomposition",
                )
                # Fall back to simple strategy for comparison queries
                return SimpleRAGStrategy(
                    retriever=self._retriever,
                    context_builder=self._context_builder,
                    synthesizer=self._synthesizer,
                    citation_extractor=self._citation_extractor,
                    prompt_factory=self._prompt_factory,
                )

            return SubQuestionStrategy(
                retriever=self._retriever,
                context_builder=self._context_builder,
                synthesizer=self._synthesizer,
                citation_extractor=self._citation_extractor,
                prompt_factory=self._prompt_factory,
                llm_provider=self._llm_provider,
                query_optimizer=self._query_optimizer,  # Pass through (unused unless optimize_sub_questions=True)
                decompose_max_tokens=self._sub_question_decompose_max_tokens,
                confidence_citation_target=self._sub_question_confidence_citation_target,
            )

        elif strategy_type == StrategyType.TREE_OF_THOUGHTS.value:
            # Fall back to iterative for now
            logger.warning(
                "tree_of_thoughts_not_implemented",
                fallback="iterative",
            )
            return IterativeRAGStrategy(
                retriever=self._retriever,
                context_builder=self._context_builder,
                synthesizer=self._synthesizer,
                citation_extractor=self._citation_extractor,
                prompt_factory=self._prompt_factory,
            )

        else:
            raise ValueError(f"Unknown strategy type: {strategy_type}")

    def list_available_strategies(self) -> Dict[str, dict]:
        """
        List all available strategies.

        Returns:
            Dict of strategy type -> info
        """
        return {
            StrategyType.SIMPLE.value: {
                "name": "Simple",
                "description": "Basic retrieve → generate flow. Best for simple factual queries.",
                "supports_streaming": True,
            },
            StrategyType.ITERATIVE.value: {
                "name": "Iterative",
                "description": "Multi-round refinement for complex queries. Best for multi-hop questions.",
                "supports_streaming": True,
            },
            StrategyType.MULTI_HOP.value: {
                "name": "Multi-Hop",
                "description": "Iterative retrieval with sufficiency checking. Best for complex causal/analytical queries requiring multiple reasoning steps.",
                "supports_streaming": False,
                "features": ["query_optimization", "sufficiency_checking", "follow_up_generation"],
            },
            StrategyType.SUB_QUESTION.value: {
                "name": "Sub-Question",
                "description": "Decomposes complex queries into sub-questions, retrieves in parallel, merges results. Best for comparison and multi-faceted queries.",
                "supports_streaming": True,
                "features": ["query_decomposition", "parallel_retrieval", "chunk_deduplication"],
            },
            StrategyType.TREE_OF_THOUGHTS.value: {
                "name": "Tree of Thoughts",
                "description": "Explores multiple reasoning paths. Best for analytical questions.",
                "supports_streaming": False,
                "status": "coming_soon",
            },
        }


# Default factory instance
_default_factory: Optional[StrategyFactory] = None


def get_strategy_factory(
    retriever: Optional[Retriever] = None,
    context_builder: Optional[ContextBuilder] = None,
    synthesizer: Optional[Synthesizer] = None,
    citation_extractor: Optional[CitationExtractor] = None,
    prompt_factory: Optional[PromptTemplateFactory] = None,
    llm_provider: Optional[ILLMProvider] = None,
    fast_llm_provider: Optional[ILLMProvider] = None,
    query_optimizer: Optional[QueryOptimizer] = None,
    max_hops: int = 3,
) -> StrategyFactory:
    """
    Get or create the strategy factory.

    If all components are provided, creates a new factory.
    Otherwise returns the cached default factory.
    """
    global _default_factory

    if all([retriever, context_builder, synthesizer, citation_extractor, prompt_factory]):
        return StrategyFactory(
            retriever=retriever,
            context_builder=context_builder,
            synthesizer=synthesizer,
            citation_extractor=citation_extractor,
            prompt_factory=prompt_factory,
            llm_provider=llm_provider,
            fast_llm_provider=fast_llm_provider,
            query_optimizer=query_optimizer,
            max_hops=max_hops,
        )

    if _default_factory is None:
        raise ValueError(
            "Strategy factory not initialized. "
            "Provide all components on first call."
        )

    return _default_factory


def initialize_strategy_factory(
    retriever: Retriever,
    context_builder: ContextBuilder,
    synthesizer: Synthesizer,
    citation_extractor: CitationExtractor,
    prompt_factory: PromptTemplateFactory,
    llm_provider: Optional[ILLMProvider] = None,
    fast_llm_provider: Optional[ILLMProvider] = None,
    query_optimizer: Optional[QueryOptimizer] = None,
    max_hops: int = 3,
    multi_hop_per_query_top_k: int = 10,
    multi_hop_followup_temperature: float = 0.3,
    multi_hop_context_preview_chars: int = 1000,
    multi_hop_followup_max_tokens: int = 100,
    sub_question_decompose_max_tokens: int = 300,
    sub_question_confidence_citation_target: float = 3.0,
) -> StrategyFactory:
    """
    Initialize the default strategy factory.

    Should be called once during application startup.

    Args:
        llm_provider: Optional LLM provider for multi-hop strategy
        query_optimizer: Optional query optimizer for multi-hop strategy
        max_hops: Maximum hops for multi-hop strategy (default: 3)
        multi_hop_per_query_top_k: Top-k per query for multi-hop retrieval
        multi_hop_followup_temperature: Temperature for follow-up generation
        multi_hop_context_preview_chars: Context chars for follow-up prompt
        multi_hop_followup_max_tokens: Max tokens for follow-up generation
        sub_question_decompose_max_tokens: Max tokens for decomposition LLM call
        sub_question_confidence_citation_target: Citation target for confidence
    """
    global _default_factory

    _default_factory = StrategyFactory(
        retriever=retriever,
        context_builder=context_builder,
        synthesizer=synthesizer,
        citation_extractor=citation_extractor,
        prompt_factory=prompt_factory,
        llm_provider=llm_provider,
        fast_llm_provider=fast_llm_provider,
        query_optimizer=query_optimizer,
        max_hops=max_hops,
        multi_hop_per_query_top_k=multi_hop_per_query_top_k,
        multi_hop_followup_temperature=multi_hop_followup_temperature,
        multi_hop_context_preview_chars=multi_hop_context_preview_chars,
        multi_hop_followup_max_tokens=multi_hop_followup_max_tokens,
        sub_question_decompose_max_tokens=sub_question_decompose_max_tokens,
        sub_question_confidence_citation_target=sub_question_confidence_citation_target,
    )

    logger.info("strategy_factory_initialized", supports_multi_hop=llm_provider is not None)

    return _default_factory
