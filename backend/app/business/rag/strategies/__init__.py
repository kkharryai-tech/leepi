"""
RAG strategies for different query types.

Provides:
- SimpleRAGStrategy: Basic retrieve → generate
- IterativeRAGStrategy: Multi-round refinement
- MultiHopStrategy: Iterative retrieval with sufficiency checking
- SubQuestionStrategy: Sub-question decomposition with parallel retrieval
- StrategyFactory: Strategy creation and selection
"""

from app.business.rag.strategies.base import (
    IRAGStrategy,
    StrategyConfig,
    StrategyResult,
    StreamChunk,
)
from app.business.rag.strategies.simple import SimpleRAGStrategy
from app.business.rag.strategies.iterative import IterativeRAGStrategy
from app.business.rag.strategies.multi_hop import MultiHopStrategy
from app.business.rag.strategies.sub_question import SubQuestionStrategy
from app.business.rag.strategies.factory import (
    StrategyType,
    StrategyFactory,
    get_strategy_factory,
    initialize_strategy_factory,
)

__all__ = [
    # Base
    "IRAGStrategy",
    "StrategyConfig",
    "StrategyResult",
    "StreamChunk",
    # Strategies
    "SimpleRAGStrategy",
    "IterativeRAGStrategy",
    "MultiHopStrategy",
    "SubQuestionStrategy",
    # Factory
    "StrategyType",
    "StrategyFactory",
    "get_strategy_factory",
    "initialize_strategy_factory",
]
