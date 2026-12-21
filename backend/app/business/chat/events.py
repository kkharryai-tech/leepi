"""
Domain events for the chat module.

Events for session lifecycle, messages, and WebSocket connections.
Following patterns from platform/events/base.py and business/documents/events.py.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Any, List, Optional
from uuid import uuid4


@dataclass
class DomainEvent:
    """Base class for domain events."""
    
    org_id: str
    user_id: str
    event_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(default_factory=datetime.utcnow)
    correlation_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def event_name(self) -> str:
        """Return the event name. Override in subclasses."""
        return "domain.event"
    
    def _get_payload(self) -> Dict[str, Any]:
        """Get event-specific payload fields."""
        base_fields = {
            "event_id", "timestamp", "org_id", "user_id",
            "correlation_id", "metadata"
        }
        payload = {}
        for field_name in self.__dataclass_fields__:
            if field_name not in base_fields:
                payload[field_name] = getattr(self, field_name)
        return payload
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize event to dictionary."""
        return {
            "event_id": self.event_id,
            "event_name": self.event_name,
            "timestamp": self.timestamp.isoformat() if isinstance(self.timestamp, datetime) else self.timestamp,
            "org_id": self.org_id,
            "user_id": self.user_id,
            "correlation_id": self.correlation_id,
            "metadata": self.metadata,
            "payload": self._get_payload(),
        }


# =============================================================================
# Session Events
# =============================================================================

@dataclass
class SessionCreated(DomainEvent):
    """Event emitted when a new chat session is created."""
    
    session_id: str = ""
    title: Optional[str] = None
    document_ids: List[str] = field(default_factory=list)
    collection_ids: List[str] = field(default_factory=list)
    
    @property
    def event_name(self) -> str:
        return "chat.session.created"


@dataclass
class SessionArchived(DomainEvent):
    """Event emitted when a session is archived."""
    
    session_id: str = ""
    message_count: int = 0
    total_tokens_used: int = 0
    
    @property
    def event_name(self) -> str:
        return "chat.session.archived"


@dataclass
class SessionDeleted(DomainEvent):
    """Event emitted when a session is deleted."""
    
    session_id: str = ""
    message_count: int = 0
    total_tokens_used: int = 0
    
    @property
    def event_name(self) -> str:
        return "chat.session.deleted"


# =============================================================================
# Message Events
# =============================================================================

@dataclass
class MessageSent(DomainEvent):
    """Event emitted when a message is sent (user or assistant)."""
    
    session_id: str = ""
    message_id: str = ""
    role: str = ""  # user, assistant, system
    content_length: int = 0
    tokens_used: int = 0
    has_citations: bool = False
    confidence_score: Optional[float] = None
    models: Optional[List[str]] = None
    
    @property
    def event_name(self) -> str:
        return "chat.message.sent"


@dataclass
class MessageStreamed(DomainEvent):
    """Event emitted when a streaming message completes."""
    
    session_id: str = ""
    message_id: str = ""
    total_chunks: int = 0
    total_tokens: int = 0
    duration_ms: int = 0
    
    @property
    def event_name(self) -> str:
        return "chat.message.streamed"


# =============================================================================
# Feedback Events
# =============================================================================

@dataclass
class FeedbackReceived(DomainEvent):
    """Event emitted when user submits feedback on a message."""
    
    message_id: str = ""
    rating: int = 0
    has_text: bool = False
    
    @property
    def event_name(self) -> str:
        return "chat.feedback.received"


# =============================================================================
# Connection Events
# =============================================================================

@dataclass
class UserConnected(DomainEvent):
    """Event emitted when a user connects via WebSocket."""
    
    connection_id: str = ""
    session_id: Optional[str] = None
    client_info: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def event_name(self) -> str:
        return "chat.user.connected"


@dataclass
class UserDisconnected(DomainEvent):
    """Event emitted when a user disconnects from WebSocket."""
    
    connection_id: str = ""
    session_id: Optional[str] = None
    session_duration_ms: int = 0
    messages_sent: int = 0
    
    @property
    def event_name(self) -> str:
        return "chat.user.disconnected"


# =============================================================================
# Typing Events
# =============================================================================

@dataclass
class TypingStarted(DomainEvent):
    """Event emitted when a user starts typing."""
    
    session_id: str = ""
    connection_id: str = ""
    
    @property
    def event_name(self) -> str:
        return "chat.typing.started"


@dataclass
class TypingStopped(DomainEvent):
    """Event emitted when a user stops typing."""
    
    session_id: str = ""
    connection_id: str = ""
    
    @property
    def event_name(self) -> str:
        return "chat.typing.stopped"
