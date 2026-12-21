"""
Domain events for the RAG module.

Events are emitted during RAG operations for:
- Cross-module communication
- Analytics tracking
- Audit logging
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

from app.platform.events import DomainEvent


@dataclass
class RAGQueryStarted(DomainEvent):
    """
    Emitted when a RAG query starts processing.

    Used for:
    - Real-time monitoring
    - Query queue tracking
    - Performance analytics
    """

    query_id: str = ""
    query_text: str = ""
    strategy: str = ""  # simple, iterative, tree_of_thoughts
    model: str = ""
    session_id: Optional[str] = None
    document_scope: Optional[List[str]] = None
    collection_scope: Optional[List[str]] = None

    @property
    def event_type(self) -> str:
        return "rag.query_started"


@dataclass
class RAGQueryCompleted(DomainEvent):
    """
    Emitted when a RAG query completes successfully.

    Used for:
    - Performance analytics
    - Cost tracking
    - Quality monitoring
    """

    query_id: str = ""
    chunks_retrieved: int = 0
    chunks_used: int = 0
    citation_count: int = 0
    confidence_score: float = 0.0
    total_latency_ms: int = 0
    retrieval_latency_ms: int = 0
    generation_latency_ms: int = 0
    tokens_used: int = 0
    estimated_cost_usd: float = 0.0
    model_used: str = ""
    strategy_used: str = ""

    @property
    def event_type(self) -> str:
        return "rag.query_completed"


@dataclass
class RAGQueryFailed(DomainEvent):
    """
    Emitted when a RAG query fails.

    Used for:
    - Error monitoring
    - Alerting
    - Debugging
    """

    query_id: str = ""
    error: str = ""
    error_type: str = ""  # retrieval, synthesis, guardrail, timeout
    stage: str = ""  # retrieval, context_building, synthesis, guardrail
    latency_ms: int = 0
    partial_response: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "rag.query_failed"


@dataclass
class RAGGuardrailTriggered(DomainEvent):
    """
    Emitted when a guardrail blocks or modifies a response.

    Used for:
    - Safety monitoring
    - Quality assurance
    - Policy compliance tracking
    """

    query_id: str = ""
    guardrail_type: str = ""  # hallucination, relevance, toxicity
    action: str = ""  # blocked, modified, warned
    severity: str = ""  # low, medium, high
    details: Dict[str, Any] = field(default_factory=dict)
    original_response_preview: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "rag.guardrail_triggered"


@dataclass
class RAGTemplateCreated(DomainEvent):
    """
    Emitted when a prompt template is created.

    Used for:
    - Template usage tracking
    - Audit logging
    """

    template_id: str = ""
    name: str = ""
    template_type: str = ""  # qa, summary, extraction, custom

    @property
    def event_type(self) -> str:
        return "rag.template_created"


@dataclass
class RAGTemplateUpdated(DomainEvent):
    """
    Emitted when a prompt template is updated.
    """

    template_id: str = ""
    name: str = ""
    changes: Dict[str, Any] = field(default_factory=dict)

    @property
    def event_type(self) -> str:
        return "rag.template_updated"


@dataclass
class RAGTemplateDeleted(DomainEvent):
    """
    Emitted when a prompt template is deleted.
    """

    template_id: str = ""
    name: str = ""

    @property
    def event_type(self) -> str:
        return "rag.template_deleted"


@dataclass
class RAGConfigUpdated(DomainEvent):
    """
    Emitted when RAG configuration is updated.

    Used for:
    - Configuration change tracking
    - Audit logging
    """

    changes: Dict[str, Any] = field(default_factory=dict)
    previous_values: Dict[str, Any] = field(default_factory=dict)

    @property
    def event_type(self) -> str:
        return "rag.config_updated"


@dataclass
class RAGContextBuilt(DomainEvent):
    """
    Emitted when context is built from retrieved chunks.

    Used for:
    - Context quality monitoring
    - Token usage tracking
    """

    query_id: str = ""
    chunks_used: int = 0
    total_tokens: int = 0
    max_tokens: int = 0
    truncated: bool = False

    @property
    def event_type(self) -> str:
        return "rag.context_built"


@dataclass
class RAGRetrievalCompleted(DomainEvent):
    """
    Emitted when retrieval phase completes.

    Used for:
    - Retrieval quality monitoring
    - Search performance analytics
    """

    query_id: str = ""
    chunks_retrieved: int = 0
    chunks_after_filter: int = 0
    reranked: bool = False
    latency_ms: int = 0
    min_score: float = 0.0
    max_score: float = 0.0
    avg_score: float = 0.0

    @property
    def event_type(self) -> str:
        return "rag.retrieval_completed"


@dataclass
class RAGSynthesisCompleted(DomainEvent):
    """
    Emitted when synthesis (LLM generation) completes.

    Used for:
    - Generation quality monitoring
    - Cost tracking
    """

    query_id: str = ""
    model: str = ""
    tokens_input: int = 0
    tokens_output: int = 0
    latency_ms: int = 0
    finish_reason: str = ""

    @property
    def event_type(self) -> str:
        return "rag.synthesis_completed"


@dataclass
class RAGCitationsExtracted(DomainEvent):
    """
    Emitted when citations are extracted from response.

    Used for:
    - Citation quality monitoring
    - Source attribution tracking
    """

    query_id: str = ""
    citation_count: int = 0
    unique_documents: int = 0
    coverage_score: float = 0.0  # How much of response is cited

    @property
    def event_type(self) -> str:
        return "rag.citations_extracted"


@dataclass
class RAGStreamingStarted(DomainEvent):
    """
    Emitted when streaming response begins.
    """

    query_id: str = ""
    model: str = ""

    @property
    def event_type(self) -> str:
        return "rag.streaming_started"


@dataclass
class RAGStreamingCompleted(DomainEvent):
    """
    Emitted when streaming response completes.
    """

    query_id: str = ""
    chunks_sent: int = 0
    total_latency_ms: int = 0
    tokens_generated: int = 0

    @property
    def event_type(self) -> str:
        return "rag.streaming_completed"


@dataclass
class RAGCacheHit(DomainEvent):
    """
    Emitted when a RAG response is served from cache.
    """

    query_hash: str = ""
    cache_age_seconds: int = 0

    @property
    def event_type(self) -> str:
        return "rag.cache_hit"


@dataclass
class RAGCacheMiss(DomainEvent):
    """
    Emitted when RAG cache misses.
    """

    query_hash: str = ""

    @property
    def event_type(self) -> str:
        return "rag.cache_miss"


@dataclass
class RAGResponseCached(DomainEvent):
    """
    Emitted when a RAG response is stored in cache.

    Used for:
    - Cache utilization monitoring
    - Response persistence tracking
    """

    query_id: str = ""
    query_hash: str = ""
    cache_key: str = ""
    ttl_seconds: int = 0
    response_size_bytes: int = 0

    @property
    def event_type(self) -> str:
        return "rag.response_cached"
