"""
Pydantic schemas for the RAG module.

Provides request/response validation and serialization for:
- RAG query operations
- Prompt templates
- RAG configuration
- Statistics and analytics
"""

from datetime import datetime
from typing import Optional, List, Dict, Any
from enum import Enum

from pydantic import BaseModel, Field, field_validator, model_validator


class RAGStrategy(str, Enum):
    """
    RAG strategy selection for API requests.

    CRITICAL: This enum MUST stay in sync with StrategyType in factory.py.
    - RAGStrategy (this enum): Used for API validation (Pydantic)
    - StrategyType (factory.py): Used for internal factory creation

    If you add a strategy to factory.py, you MUST add it here too, otherwise
    users cannot explicitly request it via the API.

    Current values must match:
    - SIMPLE ✅
    - ITERATIVE ✅
    - MULTI_HOP ✅
    - SUB_QUESTION ✅
    - TREE_OF_THOUGHTS ✅
    """
    SIMPLE = "simple"
    ITERATIVE = "iterative"
    MULTI_HOP = "multi_hop"              # ← FIX BUG: Was missing, multi-hop exists but wasn't requestable
    SUB_QUESTION = "sub_question"        # ← ADD NEW: Sub-question decomposition strategy
    TREE_OF_THOUGHTS = "tree_of_thoughts"


class TemplateType(str, Enum):
    """Types of prompt templates."""

    QA = "qa"
    SUMMARY = "summary"
    EXTRACTION = "extraction"
    CUSTOM = "custom"


class GuardrailType(str, Enum):
    """Types of guardrails."""

    HALLUCINATION = "hallucination"
    RELEVANCE = "relevance"
    TOXICITY = "toxicity"


class GuardrailAction(str, Enum):
    """Actions taken by guardrails."""

    PASS = "pass"
    WARN = "warn"  # Match guardrails/base.py enum
    MODIFY = "modify"  # Match guardrails/base.py enum
    BLOCK = "block"  # Match guardrails/base.py enum


# ============================================================================
# Template Variable Schema
# ============================================================================


class TemplateVariable(BaseModel):
    """A variable in a prompt template."""

    name: str = Field(..., min_length=1, max_length=50)
    description: str = Field(..., max_length=255)
    required: bool = Field(True)
    default: Optional[str] = Field(None, max_length=500)


# ============================================================================
# Citation Schema
# ============================================================================


class Citation(BaseModel):
    """A citation to source material."""

    index: int = Field(..., ge=1, description="Citation number [1], [2], etc.")
    chunk_id: str = Field(..., description="ID of the cited chunk")
    document_id: str = Field(..., description="ID of the source document")
    document_title: str = Field(..., description="Title of the source document")
    text: str = Field(..., description="Cited text snippet")
    page_number: Optional[int] = Field(None, ge=1, description="Page number if applicable")
    relevance_score: float = Field(..., ge=0, le=1, description="Relevance score")
    highlight_color: str = Field(..., description="Color for UI highlighting")

    model_config = {"from_attributes": True}


# ============================================================================
# RAG Query Request Schemas
# ============================================================================


class RAGQueryRequest(BaseModel):
    """RAG query request."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User's question",
        examples=["What are the main features of this product?"],
    )

    # Session context
    session_id: Optional[str] = Field(
        None,
        description="Chat session ID for conversation context",
    )

    # Document scope
    document_ids: Optional[List[str]] = Field(
        None,
        max_length=100,
        description="Limit to specific documents",
    )
    collection_ids: Optional[List[str]] = Field(
        None,
        max_length=50,
        description="Limit to specific collections",
    )

    # Retrieval options
    top_k: int = Field(
        10,
        ge=1,
        le=50,
        description="Number of chunks to retrieve",
    )
    rerank: bool = Field(
        True,
        description="Whether to rerank results",
    )
    min_relevance_score: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="Minimum relevance threshold (default 0.0 for RRF scores)",
    )

    # Query optimization
    enable_hyde: bool = Field(
        False,
        description="Enable HyDE (Hypothetical Document Embeddings) for improved retrieval accuracy (+15% on complex queries)",
    )
    enable_expansion: bool = Field(
        False,
        description="Enable query expansion with alternative phrasings for improved recall (+10% on synonym-heavy queries)",
    )

    # Generation options
    model: Optional[str] = Field(
        None,
        description="LLM model to use (defaults to org config)",
    )
    temperature: float = Field(
        0.7,
        ge=0.0,
        le=2.0,
        description="Generation temperature",
    )
    max_tokens: int = Field(
        1000,
        ge=100,
        le=4000,
        description="Maximum response tokens",
    )
    strategy: RAGStrategy = Field(
        RAGStrategy.SIMPLE,
        description="RAG strategy to use",
    )

    # Output options
    include_citations: bool = Field(
        True,
        description="Include source citations",
    )
    include_confidence: bool = Field(
        True,
        description="Include confidence score",
    )
    include_reasoning: bool = Field(
        False,
        description="Include chain of thought reasoning",
    )
    stream: bool = Field(
        False,
        description="Stream response",
    )

    # Conversation context
    chat_history: Optional[List[Dict[str, str]]] = Field(
        None,
        description="Recent conversation history for multi-turn support",
    )

    # Template
    template_id: Optional[str] = Field(
        None,
        description="Custom prompt template ID",
    )

    # Debug
    include_debug: bool = Field(
        False,
        description="Include pipeline debug trace in response (for benchmarking)",
    )

    # Orchestrator integration
    skip_preprocessing: bool = Field(
        False,
        description="Set by QueryOrchestrator — skip internal injection/spell/rewrite/route (already done upstream)",
    )
    pre_routing: Optional[Dict[str, Any]] = Field(
        None,
        description="Pre-computed routing decision from QueryOrchestrator — used when skip_preprocessing=True",
    )

    @field_validator("query")
    @classmethod
    def validate_query_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Query cannot be empty or whitespace only")
        return v.strip()


class RAGStreamRequest(RAGQueryRequest):
    """RAG streaming request - always streams."""

    stream: bool = Field(True, description="Always true for streaming")

    @model_validator(mode="after")
    def ensure_streaming(self):
        self.stream = True
        return self


# ============================================================================
# RAG Query Response Schemas
# ============================================================================


class SuggestedQuestion(BaseModel):
    """A suggested follow-up question."""

    text: str = Field(..., description="The suggested question")
    relevance: float = Field(..., ge=0, le=1, description="Relevance to current context")


class GuardrailResult(BaseModel):
    """Result from a guardrail check."""

    guardrail_type: str = Field(..., description="Type of guardrail")
    passed: bool = Field(..., description="Whether the check passed")
    action: GuardrailAction = Field(..., description="Action taken")
    details: Dict[str, Any] = Field(default_factory=dict, description="Additional details")
    message: Optional[str] = Field(None, description="Human-readable message")


class RAGResponse(BaseModel):
    """RAG query response."""

    query_id: str = Field(..., description="Unique query ID")
    query: str = Field(..., description="The original query")

    # Response
    response: str = Field(..., description="Generated response")
    citations: List[Citation] = Field(default_factory=list, description="Source citations")
    retrieved_contexts: List[str] = Field(
        default_factory=list,
        description="Full text of all retrieved chunks (for evaluation, not truncated)",
    )
    confidence_score: Optional[float] = Field(
        None,
        ge=0,
        le=1,
        description="Confidence score (0-1)",
    )
    reasoning: Optional[str] = Field(
        default=None,
        description="Chain of thought reasoning",
    )

    # Metadata
    model_used: str = Field(..., description="LLM model used")
    strategy_used: str = Field(..., description="RAG strategy used")
    chunks_retrieved: int = Field(..., ge=0, description="Total chunks retrieved")
    chunks_used: int = Field(..., ge=0, description="Chunks used in context")
    graph_chunks_used: int = Field(default=0, ge=0, description="Chunks added via GraphRAG expansion")
    retrieval_breakdown: Optional[dict] = Field(
        default=None,
        description="Chunk source distribution: semantic, bm25, visual, graph, fused_total, reranked_final",
    )

    # Performance
    retrieval_latency_ms: int = Field(..., ge=0, description="Retrieval latency")
    generation_latency_ms: int = Field(..., ge=0, description="Generation latency")
    total_latency_ms: int = Field(..., ge=0, description="Total latency")
    tokens_used: int = Field(..., ge=0, description="Total tokens used")

    # Suggestions
    suggested_questions: List[SuggestedQuestion] = Field(
        default_factory=list,
        description="Suggested follow-up questions",
    )

    # Guardrail results
    guardrail_results: Optional[List[GuardrailResult]] = Field(
        default=None,
        description="Results from guardrail checks",
    )

    # Debug trace (opt-in via include_debug=True)
    debug: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Pipeline debug trace for benchmarking (opt-in)",
    )

    # SmartCards structured sections (when format_hint detected)
    structured_sections: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="SmartCard structured sections for chat UI rendering",
    )

    model_config = {"from_attributes": True}


class RAGStreamChunk(BaseModel):
    """A chunk in a streaming response."""

    type: str = Field(
        ...,
        pattern="^(text|citation|metadata|done|error)$",
        description="Chunk type",
    )
    content: Optional[str] = Field(default=None, description="Text content (for text type)")
    citation: Optional[Citation] = Field(default=None, description="Citation (for citation type)")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Metadata (for metadata type)")
    error: Optional[str] = Field(default=None, description="Error message (for error type)")

    # Final stats (for done type)
    total_tokens: Optional[int] = Field(default=None, description="Total tokens generated")
    total_latency_ms: Optional[int] = Field(default=None, description="Total latency")


# ============================================================================
# Query History Schemas
# ============================================================================


class RAGQuerySummary(BaseModel):
    """Summary of a RAG query for history listings."""

    id: str = Field(..., description="Query ID")
    query: str = Field(..., description="The query text")
    response_preview: str = Field(..., description="First 200 chars of response")
    confidence_score: Optional[float] = Field(None, description="Confidence score")
    citation_count: int = Field(..., ge=0, description="Number of citations")
    total_latency_ms: int = Field(..., ge=0, description="Total latency")
    created_at: datetime = Field(..., description="When query was made")

    model_config = {"from_attributes": True}


class RAGQueryHistoryResponse(BaseModel):
    """Paginated query history response."""

    items: List[RAGQuerySummary] = Field(..., description="History items")
    total: int = Field(..., ge=0, description="Total count")
    page: int = Field(..., ge=1, description="Current page")
    page_size: int = Field(..., ge=1, description="Page size")


class RAGQueryDetailResponse(BaseModel):
    """Detailed RAG query response for viewing past queries."""

    id: str
    query: str
    response: str
    citations: List[Citation]
    confidence_score: Optional[float]
    reasoning: Optional[str]

    # Configuration used
    strategy: str
    model: str
    temperature: float
    max_tokens: int

    # Scope
    document_ids: Optional[List[str]]
    collection_ids: Optional[List[str]]

    # Metrics
    chunks_retrieved: int
    chunks_used: int
    retrieval_latency_ms: int
    generation_latency_ms: int
    total_latency_ms: int
    tokens_used: int
    estimated_cost: Optional[float]

    # Status
    status: str
    error_message: Optional[str]
    guardrail_results: Optional[Dict[str, Any]]

    # Timestamps
    created_at: datetime
    session_id: Optional[str]

    model_config = {"from_attributes": True}


# ============================================================================
# Prompt Template Schemas
# ============================================================================


class PromptTemplateCreateRequest(BaseModel):
    """Request to create a prompt template."""

    name: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="Template name",
    )
    description: Optional[str] = Field(
        None,
        max_length=1000,
        description="Template description",
    )
    system_prompt: str = Field(
        ...,
        min_length=10,
        max_length=10000,
        description="System prompt text",
    )
    user_prompt_template: str = Field(
        ...,
        min_length=10,
        max_length=10000,
        description="User prompt template with {query}, {context} placeholders",
    )
    template_type: TemplateType = Field(
        TemplateType.QA,
        description="Type of template",
    )
    variables: List[TemplateVariable] = Field(
        default_factory=list,
        description="Template variables",
    )

    @field_validator("user_prompt_template")
    @classmethod
    def validate_placeholders(cls, v: str) -> str:
        if "{context}" not in v:
            raise ValueError("User prompt template must contain {context} placeholder")
        if "{query}" not in v:
            raise ValueError("User prompt template must contain {query} placeholder")
        return v


class PromptTemplateUpdateRequest(BaseModel):
    """Request to update a prompt template."""

    name: Optional[str] = Field(None, min_length=1, max_length=255)
    description: Optional[str] = Field(None, max_length=1000)
    system_prompt: Optional[str] = Field(None, min_length=10, max_length=10000)
    user_prompt_template: Optional[str] = Field(None, min_length=10, max_length=10000)
    template_type: Optional[TemplateType] = None
    variables: Optional[List[TemplateVariable]] = None

    @field_validator("user_prompt_template")
    @classmethod
    def validate_placeholders(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            if "{context}" not in v:
                raise ValueError("User prompt template must contain {context} placeholder")
            if "{query}" not in v:
                raise ValueError("User prompt template must contain {query} placeholder")
        return v


class PromptTemplateResponse(BaseModel):
    """Prompt template response."""

    id: str
    name: str
    description: Optional[str]
    system_prompt: str
    user_prompt_template: str
    template_type: str
    variables: List[TemplateVariable]
    is_default: bool
    created_at: datetime
    updated_at: Optional[datetime]

    model_config = {"from_attributes": True}


# ============================================================================
# RAG Configuration Schemas
# ============================================================================


class RAGConfigUpdateRequest(BaseModel):
    """Request to update RAG configuration."""

    # Retrieval settings
    default_top_k: Optional[int] = Field(None, ge=1, le=50)
    rerank_enabled: Optional[bool] = None
    min_relevance_score: Optional[float] = Field(None, ge=0, le=1)

    # Generation settings
    default_model: Optional[str] = Field(None, max_length=100)
    default_temperature: Optional[float] = Field(None, ge=0, le=2)
    default_max_tokens: Optional[int] = Field(None, ge=100, le=4000)
    default_strategy: Optional[RAGStrategy] = None

    # Guardrails
    hallucination_check_enabled: Optional[bool] = None
    relevance_check_enabled: Optional[bool] = None
    toxicity_check_enabled: Optional[bool] = None

    # Context settings
    max_context_tokens: Optional[int] = Field(None, ge=1000, le=16000)
    include_metadata: Optional[bool] = None

    # Query expansion settings
    query_expansion_enabled: Optional[bool] = None
    query_expansion_use_llm: Optional[bool] = None
    query_expansion_variations: Optional[int] = Field(None, ge=1, le=5)
    
    # Dynamic k settings
    dynamic_k_enabled: Optional[bool] = None
    min_k: Optional[int] = Field(None, ge=1, le=50)
    max_k: Optional[int] = Field(None, ge=1, le=50)

    # Default template
    default_template_id: Optional[str] = None


class RAGConfigResponse(BaseModel):
    """RAG configuration response."""

    # Retrieval settings
    default_top_k: int
    rerank_enabled: bool
    min_relevance_score: float

    # Generation settings
    default_model: str
    default_temperature: float
    default_max_tokens: int
    default_strategy: str

    # Guardrails
    hallucination_check_enabled: bool
    relevance_check_enabled: bool
    toxicity_check_enabled: bool

    # Context settings
    max_context_tokens: int
    include_metadata: bool

    # Query expansion settings
    query_expansion_enabled: bool
    query_expansion_use_llm: bool
    query_expansion_variations: int
    
    # Dynamic k settings
    dynamic_k_enabled: bool
    min_k: int
    max_k: int

    # Default template
    default_template_id: Optional[str]

    model_config = {"from_attributes": True}


# ============================================================================
# RAG Statistics Schemas
# ============================================================================


class QueriesByStrategyItem(BaseModel):
    """Queries count by strategy."""

    strategy: str
    count: int


class QueriesByModelItem(BaseModel):
    """Queries count by model."""

    model: str
    count: int


class GuardrailFailureItem(BaseModel):
    """Guardrail failure count."""

    guardrail_type: str
    count: int


class RAGStatsResponse(BaseModel):
    """RAG usage statistics response."""

    # Query counts
    total_queries: int = Field(..., ge=0)
    queries_today: int = Field(..., ge=0)
    successful_queries: int = Field(..., ge=0)
    failed_queries: int = Field(..., ge=0)

    # Latency stats
    avg_latency_ms: float = Field(..., ge=0)
    avg_retrieval_latency_ms: float = Field(..., ge=0)
    avg_generation_latency_ms: float = Field(..., ge=0)
    p95_latency_ms: float = Field(..., ge=0)

    # Quality metrics
    avg_confidence_score: float = Field(..., ge=0, le=1)
    avg_citations_per_query: float = Field(..., ge=0)
    avg_chunks_used: float = Field(..., ge=0)

    # Cost metrics
    total_tokens_used: int = Field(..., ge=0)
    estimated_cost_usd: float = Field(..., ge=0)

    # Distribution
    queries_by_strategy: List[QueriesByStrategyItem]
    queries_by_model: List[QueriesByModelItem]
    guardrail_failures: List[GuardrailFailureItem]

    # Time range
    period_days: int = Field(..., ge=1)


