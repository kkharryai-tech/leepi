"""
Base classes for RAG strategies.

Defines the interface for different RAG execution strategies.
"""

from typing import Protocol, Optional, List, Dict, Any, AsyncIterator
from dataclasses import dataclass, field

from app.business.rag.pipeline.base import (
    RetrievalResult,
    BuiltContext,
    SynthesisResult,
    ExtractedCitation,
    GuardrailCheckResult,
)


@dataclass
class StrategyConfig:
    """Configuration for a RAG strategy."""

    # Retrieval settings
    top_k: int = 10
    min_relevance_score: float = 0.0  # Default 0.0 to work with RRF scores from hybrid search
    rerank: bool = True

    # Generation settings
    temperature: float = 0.7
    max_tokens: int = 1000
    max_context_tokens: int = 4000

    # Strategy-specific
    max_iterations: int = 3  # For iterative strategies
    confidence_threshold: float = 0.8  # For decision-making

    # Features
    include_citations: bool = True
    include_reasoning: bool = False

    # Conversation context
    chat_history: Optional[List[Dict[str, str]]] = None


@dataclass
class StrategyResult:
    """Result from executing a RAG strategy."""

    # Response
    response: str
    citations: List[ExtractedCitation] = field(default_factory=list)
    confidence_score: Optional[float] = None
    reasoning: Optional[str] = None

    # Metrics
    retrieval_result: Optional[RetrievalResult] = None
    synthesis_result: Optional[SynthesisResult] = None
    context: Optional[BuiltContext] = None

    # Performance
    iterations: int = 1
    total_tokens: int = 0
    total_latency_ms: int = 0

    # Guardrails
    guardrail_results: List[GuardrailCheckResult] = field(default_factory=list)

    # Suggestions
    suggested_questions: List[str] = field(default_factory=list)


@dataclass
class StreamChunk:
    """A chunk from streaming strategy execution."""

    type: str  # text, citation, metadata, done, error
    content: Optional[str] = None
    citation: Optional[ExtractedCitation] = None
    metadata: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class IRAGStrategy(Protocol):
    """Protocol for RAG execution strategies."""

    @property
    def name(self) -> str:
        """Strategy name."""
        ...

    async def execute(
        self,
        query: str,
        org_id: str,
        config: StrategyConfig,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        template_id: Optional[str] = None,
        session=None,
    ) -> StrategyResult:
        """
        Execute the RAG strategy.

        Args:
            query: User's question
            org_id: Organization context
            config: Strategy configuration
            document_ids: Optional document scope
            collection_ids: Optional collection scope
            template_id: Optional prompt template ID
            session: Optional async DB session to avoid greenlet conflicts

        Returns:
            StrategyResult with response and metrics
        """
        ...

    async def execute_stream(
        self,
        query: str,
        org_id: str,
        config: StrategyConfig,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        template_id: Optional[str] = None,
        session=None,
    ) -> AsyncIterator[StreamChunk]:
        """
        Execute the strategy with streaming response.

        Args:
            query: User's question
            org_id: Organization context
            config: Strategy configuration
            document_ids: Optional document scope
            collection_ids: Optional collection scope
            template_id: Optional prompt template ID

        Yields:
            StreamChunk objects
        """
        ...
