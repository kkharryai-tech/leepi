"""
SQLAlchemy models for the research module.

Models:
- ResearchSession: Research session entity with document scoping
- ResearchMessage: Individual research messages (user/assistant) with source attribution
- WebSearchResult: Cached web search results from DuckDuckGo
- ResearchReport: Generated PDF reports with charts
"""

from datetime import datetime
from typing import Optional, List, Dict, Any

from sqlalchemy import (
    String,
    Text,
    Integer,
    Float,
    Boolean,
    DateTime,
    BigInteger,
    ForeignKey,
    Index,
    JSON,
)
from sqlalchemy.orm import relationship, Mapped, mapped_column

from app.platform.database.base_model import (
    BaseModel,
    TenantAwareMixin,
    SoftDeleteMixin,
    AuditMixin,
)


class SessionStatus:
    """Research session status constants."""
    ACTIVE = "active"
    COMPLETED = "completed"
    ARCHIVED = "archived"


class MessageRole:
    """Message role constants."""
    USER = "user"
    ASSISTANT = "assistant"


class ResearchSession(BaseModel, TenantAwareMixin, SoftDeleteMixin, AuditMixin):
    """
    Research session model.

    Represents a multi-turn research conversation with document scoping
    and optional web search integration.

    Attributes:
        title: Session display name
        description: Optional session description
        document_ids: List of document IDs scoped to this session
        collection_ids: List of collection IDs scoped to this session
        web_search_enabled: Whether web search is enabled
        web_search_weight: Weight for web results (0.0-1.0)
        status: Session status (active, completed, archived)
        message_count: Number of messages
        total_tokens_used: Total tokens consumed
        report_requested: Whether report generation was requested
        report_generated_at: When report was generated
        report_file_path: Path to generated report file
    """

    __tablename__ = "research_sessions"

    # Session metadata
    title: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Document scope
    document_ids: Mapped[List[Any]] = mapped_column(JSON, default=list, nullable=False)
    collection_ids: Mapped[List[Any]] = mapped_column(JSON, default=list, nullable=False)

    # Web search settings
    web_search_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    web_search_weight: Mapped[float] = mapped_column(Float, default=0.3, nullable=False)

    # Status
    status: Mapped[str] = mapped_column(
        String(50), default=SessionStatus.ACTIVE, nullable=False
    )

    # Stats
    message_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_tokens_used: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    # Report metadata
    report_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    report_generated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    report_file_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Relationships
    messages: Mapped[List["ResearchMessage"]] = relationship(
        "ResearchMessage",
        back_populates="session",
        cascade="all, delete-orphan",
        lazy="select",
    )
    reports: Mapped[List["ResearchReport"]] = relationship(
        "ResearchReport",
        back_populates="session",
        cascade="all, delete-orphan",
        lazy="select",
    )

    # Indexes
    __table_args__ = (
        Index("idx_research_sessions_org_status", "org_id", "status"),
        Index("idx_research_sessions_created_by", "created_by_id"),
        Index("idx_research_sessions_org_created", "org_id", "created_at"),
    )

    # Helper methods
    @property
    def is_active(self) -> bool:
        """Check if session is active."""
        return self.status == SessionStatus.ACTIVE

    @property
    def is_completed(self) -> bool:
        """Check if session is completed."""
        return self.status == SessionStatus.COMPLETED

    @property
    def is_archived(self) -> bool:
        """Check if session is archived."""
        return self.status == SessionStatus.ARCHIVED

    def complete(self) -> None:
        """Mark session as completed."""
        self.status = SessionStatus.COMPLETED

    def archive(self) -> None:
        """Archive the session."""
        self.status = SessionStatus.ARCHIVED

    def increment_message_count(self, tokens: int = 0) -> None:
        """Increment message count and token usage."""
        self.message_count += 1
        self.total_tokens_used += tokens


class ResearchMessage(BaseModel, TenantAwareMixin):
    """
    Research message model.

    Represents individual messages in a research session with
    source attribution (documents + web results).

    Attributes:
        session_id: Foreign key to research session
        role: Message role (user/assistant)
        query: User query text (for user messages)
        response: Assistant response text (for assistant messages)
        sources: List of sources (type: document/web, title, url, snippet)
        rag_citations: RAG citations from documents
        confidence_score: Response confidence score
        web_results: Web search results
        web_query_used: Actual web search query used
        chart_requested: Whether chart was requested
        chart_spec: Chart specification JSON
        chart_image_path: Path to generated chart image
        tokens_used: Tokens consumed by this message
        latency_ms: Query latency in milliseconds
    """

    __tablename__ = "research_messages"

    # Foreign keys
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Message content
    role: Mapped[str] = mapped_column(String(50), nullable=False)
    query: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    response: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Source attribution
    sources: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)

    # RAG metadata
    rag_citations: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    confidence_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Web search metadata
    web_results: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    web_query_used: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Chart request
    chart_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    chart_spec: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    chart_image_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Stats
    tokens_used: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Relationships
    session: Mapped["ResearchSession"] = relationship(
        "ResearchSession",
        back_populates="messages",
    )
    web_search_result: Mapped[Optional["WebSearchResult"]] = relationship(
        "WebSearchResult",
        back_populates="message",
        uselist=False,
        cascade="all, delete-orphan",
    )

    # Indexes
    __table_args__ = (
        Index("idx_research_messages_session", "session_id", "created_at"),
        Index("idx_research_messages_org_session", "org_id", "session_id"),
    )

    # Helper methods
    @property
    def is_user_message(self) -> bool:
        """Check if this is a user message."""
        return self.role == MessageRole.USER

    @property
    def is_assistant_message(self) -> bool:
        """Check if this is an assistant message."""
        return self.role == MessageRole.ASSISTANT

    @property
    def has_web_results(self) -> bool:
        """Check if message has web search results."""
        return len(self.web_results) > 0

    @property
    def has_chart(self) -> bool:
        """Check if message has a chart."""
        return self.chart_image_path is not None


class WebSearchResult(BaseModel, TenantAwareMixin):
    """
    Web search result cache model.

    Stores cached DuckDuckGo search results to avoid redundant queries.

    Attributes:
        message_id: Foreign key to research message
        query: Original search query
        query_hash: SHA256 hash for caching
        results: List of search results (title, url, snippet, position)
        total_results: Number of results returned
        search_engine: Search engine used (duckduckgo)
        latency_ms: Search latency in milliseconds
    """

    __tablename__ = "web_search_results"

    # Foreign keys
    message_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("research_messages.id", ondelete="CASCADE"),
        nullable=True,
    )

    # Query
    query: Mapped[str] = mapped_column(Text, nullable=False)
    query_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)

    # Results
    results: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, nullable=False)
    total_results: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    # Metadata
    search_engine: Mapped[str] = mapped_column(String(50), default="duckduckgo", nullable=False)
    latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Relationships
    message: Mapped[Optional["ResearchMessage"]] = relationship(
        "ResearchMessage",
        back_populates="web_search_result",
    )

    # Indexes
    __table_args__ = (
        Index("idx_web_search_results_org_created", "org_id", "created_at"),
    )


class ResearchReport(BaseModel, TenantAwareMixin):
    """
    Research report model.

    Represents a generated PDF report for a research session.

    Attributes:
        session_id: Foreign key to research session
        title: Report title
        format: Report format (pdf, html)
        summary: Executive summary
        total_messages: Number of messages in report
        total_charts: Number of charts in report
        file_path: Path to report file (S3/R2)
        file_size_bytes: File size in bytes
        generation_time_ms: Report generation time in milliseconds
    """

    __tablename__ = "research_reports"

    # Foreign keys
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Report metadata
    title: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    format: Mapped[str] = mapped_column(String(50), default="pdf", nullable=False)

    # Content
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    total_messages: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_charts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    # File storage
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    file_size_bytes: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)

    # Generation stats
    generation_time_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Relationships
    session: Mapped["ResearchSession"] = relationship(
        "ResearchSession",
        back_populates="reports",
    )

    # Indexes
    __table_args__ = (
        Index("idx_research_reports_org_created", "org_id", "created_at"),
    )
