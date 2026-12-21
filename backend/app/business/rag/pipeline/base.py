"""
Base classes and protocols for the RAG pipeline.

Defines the interfaces for pipeline components.
"""

from typing import Protocol, List, Dict, Any, Optional, AsyncIterator
from dataclasses import dataclass, field


@dataclass
class RetrievedChunk:
    """A chunk retrieved from search."""

    chunk_id: str
    document_id: str
    document_title: str
    content: str
    score: float
    page_number: Optional[int] = None
    chunk_index: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """Result from the retrieval phase."""

    chunks: List[RetrievedChunk]
    total_retrieved: int
    total_after_filter: int
    latency_ms: int
    reranked: bool = False
    min_score: float = 0.0
    max_score: float = 0.0
    avg_score: float = 0.0
    document_metadata_context: Optional[str] = None
    is_fallback: bool = False
    graph_chunks_used: int = 0
    search_metrics: Optional[dict] = None


@dataclass
class BuiltContext:
    """Context built from retrieved chunks."""

    text: str
    chunks: List[RetrievedChunk]
    token_count: int
    truncated: bool = False


@dataclass
class SynthesisResult:
    """Result from the synthesis (LLM generation) phase."""

    response: str
    tokens_input: int
    tokens_output: int
    latency_ms: int
    model: str
    finish_reason: str = "stop"


@dataclass
class ExtractedCitation:
    """A citation extracted from the response."""

    index: int  # [1], [2], etc.
    chunk_id: str
    document_id: str
    document_title: str
    text: str  # Cited text snippet
    page_number: Optional[int] = None
    relevance_score: float = 0.0
    highlight_color: str = "#3B82F6"


@dataclass
class CitationExtractionResult:
    """Result from citation extraction."""

    formatted_response: str
    citations: List[ExtractedCitation]
    unique_documents: int
    coverage_score: float  # How much of response is cited


@dataclass
class GuardrailCheckResult:
    """Result from a guardrail check."""

    guardrail_type: str
    passed: bool
    action: str  # pass, blocked, modified, warned
    severity: str = "low"  # low, medium, high
    details: Dict[str, Any] = field(default_factory=dict)
    message: Optional[str] = None
    modified_response: Optional[str] = None


class IRetriever(Protocol):
    """Protocol for context retrieval."""

    async def retrieve(
        self,
        query: str,
        org_id: str,
        top_k: int = 10,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        min_score: float = 0.5,
        rerank: bool = True,
        session=None,
    ) -> RetrievalResult:
        """Retrieve relevant context for a query."""
        ...


class IContextBuilder(Protocol):
    """Protocol for building context from chunks."""

    def build_context(
        self,
        chunks: List[RetrievedChunk],
        max_tokens: int = 4000,
        include_metadata: bool = True,
    ) -> BuiltContext:
        """Build context string from chunks."""
        ...


class ISynthesizer(Protocol):
    """Protocol for response synthesis."""

    async def synthesize(
        self,
        query: str,
        context: BuiltContext,
        system_prompt: str,
        user_prompt_template: str,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        include_reasoning: bool = False,
    ) -> SynthesisResult:
        """Generate response using LLM with context."""
        ...

    async def synthesize_stream(
        self,
        query: str,
        context: BuiltContext,
        system_prompt: str,
        user_prompt_template: str,
        temperature: float = 0.7,
        max_tokens: int = 1000,
    ) -> AsyncIterator[str]:
        """Stream response tokens."""
        ...


class ICitationExtractor(Protocol):
    """Protocol for extracting citations from response."""

    def extract_citations(
        self,
        response: str,
        chunks: List[RetrievedChunk],
    ) -> CitationExtractionResult:
        """Extract and format citations from response."""
        ...


class IGuardrail(Protocol):
    """Protocol for guardrail checks."""

    async def check(
        self,
        query: str,
        response: str,
        context: str,
        citations: List[ExtractedCitation],
    ) -> GuardrailCheckResult:
        """Check response against guardrail rules."""
        ...


class IRAGPipeline(Protocol):
    """Protocol for the complete RAG pipeline."""

    async def execute(
        self,
        query: str,
        org_id: str,
        user_id: str,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        top_k: int = 10,
        min_relevance_score: float = 0.5,
        rerank: bool = True,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        include_citations: bool = True,
        include_reasoning: bool = False,
        template_id: Optional[str] = None,
    ) -> "PipelineResult":
        """Execute the complete RAG pipeline."""
        ...

    async def execute_stream(
        self,
        query: str,
        org_id: str,
        user_id: str,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        top_k: int = 10,
        min_relevance_score: float = 0.5,
        rerank: bool = True,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        template_id: Optional[str] = None,
    ) -> AsyncIterator["PipelineStreamChunk"]:
        """Execute pipeline with streaming response."""
        ...


@dataclass
class PipelineResult:
    """Complete result from the RAG pipeline."""

    query_id: str
    query: str
    response: str
    citations: List[ExtractedCitation]
    confidence_score: Optional[float]
    reasoning: Optional[str]

    # Metadata
    model_used: str
    strategy_used: str
    chunks_retrieved: int
    chunks_used: int

    # Performance
    retrieval_latency_ms: int
    generation_latency_ms: int
    total_latency_ms: int
    tokens_input: int
    tokens_output: int
    tokens_total: int

    # Guardrail results
    guardrail_results: List[GuardrailCheckResult] = field(default_factory=list)

    # Suggested follow-ups
    suggested_questions: List[str] = field(default_factory=list)


@dataclass
class PipelineStreamChunk:
    """A chunk in a streaming pipeline response."""

    type: str  # text, citation, metadata, done, error
    content: Optional[str] = None
    citation: Optional[ExtractedCitation] = None
    metadata: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    # Final stats (for done type)
    total_tokens: Optional[int] = None
    total_latency_ms: Optional[int] = None
