"""
SQLAlchemy models for the chat module.

Models:
- ChatSession: Chat session/conversation entity
- ChatMessage: Individual chat messages
- ActiveConnection: WebSocket connection tracking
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
    ForeignKey,
    Index,
    JSON,
)
from sqlalchemy.orm import relationship, Mapped, mapped_column
from sqlalchemy.sql import func

from app.platform.database.base_model import (
    BaseModel,
    TenantAwareMixin,
    SoftDeleteMixin,
    AuditMixin,
    TimestampMixin,
)
from app.platform.database.connection import Base


class SessionStatus:
    """Session status constants."""
    ACTIVE = "active"
    ARCHIVED = "archived"
    DELETED = "deleted"


class MessageRole:
    """Message role constants."""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class MessageStatus:
    """Message status constants."""
    SENT = "sent"
    DELIVERED = "delivered"
    READ = "read"
    FAILED = "failed"


class ConnectionStatus:
    """Connection status constants."""
    CONNECTED = "connected"
    IDLE = "idle"
    DISCONNECTED = "disconnected"


class ChatSession(BaseModel, TenantAwareMixin, SoftDeleteMixin, AuditMixin):
    """
    Chat session/conversation model.

    Represents a conversation between a user and the AI assistant,
    optionally scoped to specific documents or collections.

    Attributes:
        title: Display title for the session (auto-generated or user-set)
        document_ids: List of document IDs this session is scoped to
        collection_ids: List of collection IDs this session is scoped to
        status: Session status (active, archived, deleted)
        message_count: Number of messages in the session
        total_tokens_used: Total tokens consumed in this session
        context_summary: Summarized context for long conversations
        last_message_at: Timestamp of the last message
        settings_json: Per-session settings overrides
        is_pinned: Whether the session is pinned/favorited
        expires_at: When the session expires (based on tier retention)
    """

    __tablename__ = "chat_sessions"

    # Session info
    title: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)

    # Document scope
    document_ids: Mapped[List[Any]] = mapped_column(JSON, default=list, nullable=False)
    collection_ids: Mapped[List[Any]] = mapped_column(JSON, default=list, nullable=False)

    # Status
    status: Mapped[str] = mapped_column(String(50), default=SessionStatus.ACTIVE, nullable=False)

    # Stats
    message_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_tokens_used: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    # Context
    context_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    last_message_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Settings
    settings_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    # Pinned/favorites
    is_pinned: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # Expiration (for tier-based retention)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Relationships
    messages: Mapped[List["ChatMessage"]] = relationship(
        "ChatMessage",
        back_populates="session",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    __table_args__ = (
        Index("idx_chat_sessions_org_user", "org_id", "created_by_id"),
        Index("idx_chat_sessions_last_message", "last_message_at"),
        Index("idx_chat_sessions_org_status", "org_id", "status"),
    )

    @property
    def is_active(self) -> bool:
        """Check if session is active."""
        return self.status == SessionStatus.ACTIVE

    @property
    def is_archived(self) -> bool:
        """Check if session is archived."""
        return self.status == SessionStatus.ARCHIVED

    @property
    def is_expired(self) -> bool:
        """Check if session has expired."""
        if self.expires_at is None:
            return False
        return datetime.utcnow() > self.expires_at

    def archive(self) -> None:
        """Archive this session."""
        self.status = SessionStatus.ARCHIVED

    def increment_message_count(self, tokens: int = 0) -> None:
        """Increment message count and update stats."""
        self.message_count += 1
        self.total_tokens_used += tokens
        self.last_message_at = datetime.utcnow()

    def update_context_summary(self, summary: str) -> None:
        """Update the context summary for long conversations."""
        self.context_summary = summary


class ChatMessage(BaseModel, TenantAwareMixin):
    """
    Individual chat message model.

    Represents a single message in a chat session, which can be
    from the user, assistant, or system.

    Attributes:
        session_id: Reference to parent session
        role: Message role (user, assistant, system)
        content: Text content of the message
        citations: List of source citations for assistant messages
        confidence_score: Confidence score for assistant responses
        reasoning: Chain-of-thought reasoning (if enabled)
        suggested_questions: Follow-up question suggestions
        attachments: User-attached files
        status: Message delivery status
        error_message: Error message if failed
        tokens_used: Tokens consumed by this message
        feedback_rating: User feedback rating (1-5)
        feedback_text: User feedback text
        metadata_json: Additional metadata
    """

    __tablename__ = "chat_messages"

    # Parent reference
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Message content
    role: Mapped[str] = mapped_column(String(50), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)

    # For assistant messages - sources and reasoning
    rag_query_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    citations: Mapped[List[Any]] = mapped_column(JSON, default=list, nullable=False)
    confidence_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    reasoning: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    suggested_questions: Mapped[List[Any]] = mapped_column(JSON, default=list, nullable=False)

    # For user messages - attachments
    attachments: Mapped[List[Any]] = mapped_column(JSON, default=list, nullable=False)

    # Status
    status: Mapped[str] = mapped_column(String(50), default=MessageStatus.SENT, nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Tokens
    tokens_used: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    # Feedback
    feedback_rating: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    feedback_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # SmartCards structured sections (RAG chat)
    structured_sections: Mapped[Optional[List[Any]]] = mapped_column(JSON, nullable=True)

    # Metadata
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    # Relationships
    session: Mapped["ChatSession"] = relationship(
        "ChatSession",
        back_populates="messages",
    )

    __table_args__ = (
        Index("idx_chat_messages_session", "session_id", "created_at"),
        Index("idx_chat_messages_org_session", "org_id", "session_id"),
    )

    @property
    def is_user_message(self) -> bool:
        """Check if this is a user message."""
        return self.role == MessageRole.USER

    @property
    def is_assistant_message(self) -> bool:
        """Check if this is an assistant message."""
        return self.role == MessageRole.ASSISTANT

    @property
    def is_failed(self) -> bool:
        """Check if this message failed."""
        return self.status == MessageStatus.FAILED

    @property
    def has_citations(self) -> bool:
        """Check if message has citations."""
        return len(self.citations) > 0 if self.citations else False

    @property
    def has_attachments(self) -> bool:
        """Check if message has attachments."""
        return len(self.attachments) > 0 if self.attachments else False

    def submit_feedback(self, rating: int, text: Optional[str] = None) -> None:
        """Submit feedback on this message."""
        self.feedback_rating = rating
        self.feedback_text = text


class ChatSessionShare(BaseModel, TenantAwareMixin, SoftDeleteMixin):
    """Shareable link for a chat session.

    Token-based public access to chat conversation history.
    Anyone with the token can view messages without authentication.
    Share captures messages up to shared_at timestamp — new messages
    added after sharing are NOT included in the public view.

    Attributes:
        share_token: Unique URL-safe token (32 chars, 192-bit entropy).
        session_id: FK to the chat session being shared.
        expires_at: Optional expiry timestamp (None = never expires).
        access_count: Number of times the shared link has been accessed.
        is_active: Whether the share is active (False = revoked).
        shared_at: Snapshot timestamp — only messages before this are public.
    """

    __tablename__ = "chat_session_shares"

    share_token: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True
    )
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
    )
    expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    access_count: Mapped[int] = mapped_column(Integer, default=0)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    shared_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=datetime.utcnow, nullable=False
    )

    __table_args__ = (
        Index("ix_chat_session_shares_session", "session_id"),
        Index("ix_chat_session_shares_org", "org_id"),
    )

    def __init__(self, **kwargs):
        """Initialize with Python-level defaults."""
        kwargs.setdefault("access_count", 0)
        kwargs.setdefault("is_active", True)
        kwargs.setdefault("is_deleted", False)
        if "shared_at" not in kwargs:
            kwargs["shared_at"] = datetime.utcnow()
        super().__init__(**kwargs)


class ActiveConnection(BaseModel):
    """
    Tracks active WebSocket connections.

    Used for real-time features like typing indicators,
    presence, and connection management.

    Attributes:
        user_id: User who owns this connection
        org_id: Organization context
        session_id: Currently subscribed session (if any)
        connection_id: Unique connection identifier
        client_info: Browser/device information
        ip_address: Client IP address
        status: Connection status
        last_ping_at: Last heartbeat timestamp
        is_typing: Whether user is currently typing
        typing_started_at: When typing started
    """

    __tablename__ = "active_connections"

    # User/Org
    user_id: Mapped[str] = mapped_column(String(36), nullable=False)
    org_id: Mapped[str] = mapped_column(String(36), nullable=False)

    # Session subscription
    session_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("chat_sessions.id", ondelete="SET NULL"),
        nullable=True,
    )

    # Connection info
    connection_id: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    client_info: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    ip_address: Mapped[Optional[str]] = mapped_column(String(45), nullable=True)

    # Status
    status: Mapped[str] = mapped_column(String(50), default=ConnectionStatus.CONNECTED, nullable=False)
    last_ping_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=func.now(), nullable=False)

    # Typing indicator
    is_typing: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    typing_started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("idx_active_conn_user", "user_id", "status"),
        Index("idx_active_conn_org", "org_id", "status"),
        Index("idx_active_conn_session", "session_id"),
    )

    @property
    def is_subscribed_to_session(self) -> bool:
        """Check if connection is subscribed to a session."""
        return self.session_id is not None

    def update_last_ping(self) -> None:
        """Update the last ping timestamp."""
        self.last_ping_at = datetime.utcnow()

    def set_typing(self, typing: bool) -> None:
        """Set typing indicator."""
        self.is_typing = typing
        if typing:
            self.typing_started_at = datetime.utcnow()
        else:
            self.typing_started_at = None

    def disconnect(self) -> None:
        """Mark connection as disconnected."""
        self.status = ConnectionStatus.DISCONNECTED

    def mark_idle(self) -> None:
        """Mark connection as idle."""
        self.status = ConnectionStatus.IDLE

    def is_stale(self, timeout_seconds: int = 120) -> bool:
        """Check if connection is stale (no ping for timeout_seconds)."""
        if self.last_ping_at is None:
            return True
        elapsed = (datetime.utcnow() - self.last_ping_at).total_seconds()
        return elapsed > timeout_seconds
