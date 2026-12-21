"""
Base domain event class.

All domain events should inherit from DomainEvent.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any
from uuid import uuid4


@dataclass
class DomainEvent:
    """
    Base class for all domain events.

    Domain events represent something that happened in the domain
    that domain experts care about. They are immutable records of
    facts that have occurred.

    Attributes:
        event_id: Unique identifier for this event instance
        event_type: Type name of the event (auto-populated from class name)
        timestamp: When the event occurred
        org_id: Organization context (for multi-tenant events)
        user_id: User who triggered the event (if applicable)
        correlation_id: For tracing related events across services
        metadata: Additional context for the event
    """

    event_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(default_factory=datetime.utcnow)
    org_id: Optional[str] = None
    user_id: Optional[str] = None
    correlation_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def event_type(self) -> str:
        """Get the event type name from the class name."""
        return self.__class__.__name__

    def to_dict(self) -> Dict[str, Any]:
        """Convert event to dictionary for serialization."""
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp.isoformat(),
            "org_id": self.org_id,
            "user_id": self.user_id,
            "correlation_id": self.correlation_id,
            "metadata": self.metadata,
            **self._get_payload(),
        }

    def _get_payload(self) -> Dict[str, Any]:
        """
        Get event-specific payload fields.

        Override in subclasses to include additional fields.
        """
        # Get all fields except the base DomainEvent fields
        base_fields = {
            "event_id", "timestamp", "org_id", "user_id",
            "correlation_id", "metadata"
        }
        payload = {}
        for field_name in self.__dataclass_fields__:
            if field_name not in base_fields:
                payload[field_name] = getattr(self, field_name)
        return payload


# Common domain events that can be used across the application


@dataclass
class UserRegistered(DomainEvent):
    """Emitted when a new user registers."""
    email: str = ""
    auth_provider: str = "email"


@dataclass
class UserLoggedIn(DomainEvent):
    """Emitted when a user logs in."""
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None


@dataclass
class DocumentUploaded(DomainEvent):
    """Emitted when a document is uploaded."""
    document_id: str = ""
    filename: str = ""
    file_type: str = ""
    file_size: int = 0


@dataclass
class DocumentProcessed(DomainEvent):
    """Emitted when document processing completes."""
    document_id: str = ""
    chunk_count: int = 0
    processing_time_ms: int = 0
    success: bool = True
    error_message: Optional[str] = None


@dataclass
class QueryExecuted(DomainEvent):
    """Emitted when a RAG query is executed."""
    session_id: str = ""
    query_id: str = ""
    query_text: str = ""
    tokens_used: int = 0
    latency_ms: int = 0
    sources_count: int = 0


@dataclass
class FeedbackReceived(DomainEvent):
    """Emitted when user provides feedback on a response."""
    query_id: str = ""
    rating: int = 0  # 1-5 or thumbs up/down
    feedback_type: str = ""  # "rating", "thumbs", "comment"
    comment: Optional[str] = None


@dataclass
class SubscriptionChanged(DomainEvent):
    """Emitted when a user's subscription changes."""
    old_tier: str = ""
    new_tier: str = ""
    reason: str = ""  # "upgrade", "downgrade", "cancel", "expire"


@dataclass
class QuotaExceeded(DomainEvent):
    """Emitted when a user exceeds their quota."""
    quota_type: str = ""  # "queries", "documents", "storage"
    current_usage: int = 0
    limit: int = 0
