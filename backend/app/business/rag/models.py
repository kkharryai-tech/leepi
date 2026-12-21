"""
SQLAlchemy models for the RAG module.

Models for tracking RAG queries, prompt templates, and configuration.
"""

from datetime import datetime, timezone
from typing import Optional, List, Dict, Any

from sqlalchemy import (
    String,
    Text,
    Integer,
    Float,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    JSON,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship, backref, Mapped, mapped_column

from app.platform.database.base_model import (
    BaseModel,
    TenantBaseModel,
    TenantAwareMixin,
    SoftDeleteMixin,
    TimestampMixin,
)
from app.platform.database.connection import Base


class RAGQuery(BaseModel, TenantAwareMixin):
    """
    Tracks RAG queries for analytics and debugging.

    Stores the complete lifecycle of a RAG query including
    retrieval results, generation output, and performance metrics.
    """

    __tablename__ = "rag_queries"

    # Query details
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    query_embedding_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    # Session context
    session_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("chat_sessions.id", ondelete="SET NULL"),
        nullable=True,
    )
    parent_query_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("rag_queries.id", ondelete="SET NULL"),
        nullable=True,
    )

    # Configuration used
    strategy: Mapped[str] = mapped_column(String(50), nullable=False, default="simple")
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    temperature: Mapped[float] = mapped_column(Float, default=0.7)
    max_tokens: Mapped[int] = mapped_column(Integer, default=1000)
    template_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("prompt_templates.id", ondelete="SET NULL"),
        nullable=True,
    )

    # Document scope
    document_ids: Mapped[Optional[List[Any]]] = mapped_column(JSON, nullable=True, default=list)
    collection_ids: Mapped[Optional[List[Any]]] = mapped_column(JSON, nullable=True, default=list)

    # Retrieval results
    chunks_retrieved: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    chunks_used: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    retrieval_scores: Mapped[List[Any]] = mapped_column(JSON, default=list)  # [{chunk_id, score}]
    rerank_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    min_relevance_score: Mapped[float] = mapped_column(Float, default=0.5)

    # Response
    response_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    citations: Mapped[List[Any]] = mapped_column(JSON, default=list)  # [{index, chunk_id, document_id, text}]
    confidence_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    reasoning: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Performance metrics
    retrieval_latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    generation_latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    total_latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    tokens_input: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    tokens_output: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    tokens_total: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    estimated_cost: Mapped[Optional[float]] = mapped_column(Float, nullable=True)  # USD

    # Status
    status: Mapped[str] = mapped_column(
        String(50),
        default="pending",
    )  # pending, processing, completed, failed
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    error_type: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    # Guardrail results
    guardrail_results: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)

    # User feedback
    feedback_rating: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)  # -1, 1, or 1-5
    feedback_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    feedback_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Relationships
    children = relationship(
        "RAGQuery",
        backref=backref("parent", remote_side="RAGQuery.id"),
        foreign_keys="RAGQuery.parent_query_id",
    )

    __table_args__ = (
        Index("idx_rag_queries_org_session", "org_id", "session_id"),
        Index("idx_rag_queries_org_created", "org_id", "created_at"),
        Index("idx_rag_queries_model", "model_name"),
    )

    def to_summary_dict(self) -> Dict[str, Any]:
        """Convert to summary dictionary for history listings."""
        return {
            "id": self.id,
            "query": self.query_text,
            "response_preview": (
                self.response_text[:200] + "..."
                if self.response_text and len(self.response_text) > 200
                else self.response_text or ""
            ),
            "confidence_score": self.confidence_score,
            "citation_count": len(self.citations) if self.citations else 0,
            "total_latency_ms": self.total_latency_ms or 0,
            "created_at": self.created_at,
        }


class PromptTemplate(TenantBaseModel):
    """
    Custom prompt templates for RAG queries.

    Templates can be created at the organization level and shared
    or kept private to specific users.
    """

    __tablename__ = "prompt_templates"

    # Template identification
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Template content
    system_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    user_prompt_template: Mapped[str] = mapped_column(Text, nullable=False)  # With {query}, {context} placeholders

    # Settings
    template_type: Mapped[str] = mapped_column(String(50), default="qa")  # qa, summary, extraction, custom
    is_default: Mapped[bool] = mapped_column(Boolean, default=False)

    # Variables
    variables: Mapped[List[Any]] = mapped_column(JSON, default=list)  # [{name, description, required, default}]

    __table_args__ = (
        UniqueConstraint("org_id", "name", name="uq_prompt_template_name"),
        Index("idx_prompt_templates_org_type", "org_id", "template_type"),
        Index("idx_prompt_templates_default", "org_id", "is_default"),
    )

    def render(self, query: str, context: str, **kwargs) -> str:
        """
        Render the user prompt with variables.

        Args:
            query: The user's question
            context: The retrieved context
            **kwargs: Additional template variables

        Returns:
            Rendered prompt string
        """
        template = self.user_prompt_template
        template = template.replace("{query}", query)
        template = template.replace("{context}", context)

        # Apply custom variables
        for var in self.variables or []:
            var_name = var.get("name", "")
            var_value = kwargs.get(var_name, var.get("default", ""))
            template = template.replace(f"{{{var_name}}}", str(var_value))

        return template


def _get_default_model() -> str:
    """Resolve default LLM model from settings at insert time."""
    from app.platform.config import get_settings
    s = get_settings()
    return {"groq": s.groq_model, "openai": s.openai_model, "anthropic": s.anthropic_model}.get(
        s.llm_provider, s.groq_model
    )


class RAGConfig(BaseModel, TenantAwareMixin):
    """
    Per-tenant RAG configuration.

    Stores organization-level defaults for RAG operations.
    """

    __tablename__ = "rag_configs"

    # Retrieval settings
    default_top_k: Mapped[int] = mapped_column(Integer, default=15)  # Increased for better context recall
    rerank_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    min_relevance_score: Mapped[float] = mapped_column(Float, default=0.0)  # 0.0 to work with RRF scores

    # Generation settings
    default_model: Mapped[str] = mapped_column(String(100), default=lambda: _get_default_model())
    default_temperature: Mapped[float] = mapped_column(Float, default=0.7)
    default_max_tokens: Mapped[int] = mapped_column(Integer, default=1000)
    default_strategy: Mapped[str] = mapped_column(String(50), default="simple")

    # Guardrails
    hallucination_check_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    relevance_check_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    toxicity_check_enabled: Mapped[bool] = mapped_column(Boolean, default=True)

    # Feature flags for A/B testing and gradual rollout
    enable_strict_citations: Mapped[bool] = mapped_column(Boolean, default=False)  # Stricter citation requirements
    citation_threshold: Mapped[float] = mapped_column(Float, default=0.3)  # Min citation coverage (0.0-1.0)
    enable_relevance_filter: Mapped[bool] = mapped_column(Boolean, default=False)  # Filter low-relevance chunks
    relevance_threshold: Mapped[float] = mapped_column(Float, default=0.7)  # Min relevance score to keep chunk (0.0-1.0)
    use_strict_prompts: Mapped[bool] = mapped_column(Boolean, default=False)  # Use stricter prompt templates

    # Query expansion settings
    query_expansion_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    query_expansion_use_llm: Mapped[bool] = mapped_column(Boolean, default=False)  # Heuristic by default
    query_expansion_variations: Mapped[int] = mapped_column(Integer, default=2)
    
    # Dynamic k settings
    dynamic_k_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    min_k: Mapped[int] = mapped_column(Integer, default=3)
    max_k: Mapped[int] = mapped_column(Integer, default=20)

    # Context settings
    max_context_tokens: Mapped[int] = mapped_column(Integer, default=4000)
    include_metadata: Mapped[bool] = mapped_column(Boolean, default=True)

    # Default template
    default_template_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("prompt_templates.id", ondelete="SET NULL"),
        nullable=True,
    )

    __table_args__ = (
        UniqueConstraint("org_id", name="uq_rag_config_org"),
    )

    @classmethod
    def get_default_config(cls, org_id: str) -> "RAGConfig":
        """Create a default configuration for an organization."""
        from app.platform.config import get_settings
        s = get_settings()
        provider_model_map = {
            "groq": s.groq_model,
            "openai": s.openai_model,
            "anthropic": s.anthropic_model,
        }
        default_model = provider_model_map.get(s.llm_provider, s.groq_model)

        return cls(
            org_id=org_id,
            default_top_k=15,  # Increased for better context recall
            rerank_enabled=True,
            min_relevance_score=0.0,  # 0.0 to work with RRF scores from hybrid search
            default_model=default_model,
            default_temperature=0.7,
            default_max_tokens=1000,
            default_strategy="simple",
            hallucination_check_enabled=True,
            relevance_check_enabled=True,
            toxicity_check_enabled=True,
            # Feature flags (all OFF by default for safe deployment)
            enable_strict_citations=False,
            citation_threshold=0.3,
            enable_relevance_filter=False,
            relevance_threshold=0.7,
            use_strict_prompts=False,
            query_expansion_enabled=True,
            query_expansion_use_llm=False,  # Heuristic by default (faster)
            query_expansion_variations=2,
            dynamic_k_enabled=True,
            min_k=3,
            max_k=20,
            max_context_tokens=4000,
            include_metadata=True,
        )


class RAGCache(BaseModel):
    """
    Cache for RAG responses.

    Stores cached responses for identical or similar queries
    to improve response time and reduce costs.
    """

    __tablename__ = "rag_cache"

    # Cache key
    query_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    org_id: Mapped[str] = mapped_column(String(36), nullable=False)

    # Cache value
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    response_text: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[List[Any]] = mapped_column(JSON, default=list)
    confidence_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    model_used: Mapped[str] = mapped_column(String(100), nullable=False)

    # Document scope (part of cache key)
    document_ids: Mapped[Optional[List[Any]]] = mapped_column(JSON, nullable=True)
    collection_ids: Mapped[Optional[List[Any]]] = mapped_column(JSON, nullable=True)

    # Cache metadata
    hit_count: Mapped[int] = mapped_column(Integer, default=0)
    last_hit_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("idx_rag_cache_org_expires", "org_id", "expires_at"),
    )

    def increment_hit(self) -> None:
        """Record a cache hit."""
        self.hit_count += 1
        self.last_hit_at = datetime.now(timezone.utc)

    def is_expired(self) -> bool:
        """Check if cache entry has expired."""
        if self.expires_at is None:
            return False
        return datetime.now(timezone.utc) > self.expires_at
