"""
Domain events for the research module.

Events for research session lifecycle, query execution, web search, and reports.
Following patterns from business/chat/events.py.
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
            "event_id",
            "timestamp",
            "org_id",
            "user_id",
            "correlation_id",
            "metadata",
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
            "timestamp": self.timestamp.isoformat()
            if isinstance(self.timestamp, datetime)
            else self.timestamp,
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
class ResearchSessionCreated(DomainEvent):
    """Event emitted when a new research session is created."""

    session_id: str = ""
    title: Optional[str] = None
    document_ids: List[str] = field(default_factory=list)
    collection_ids: List[str] = field(default_factory=list)
    web_search_enabled: bool = True

    @property
    def event_name(self) -> str:
        return "research.session.created"


@dataclass
class ResearchSessionCompleted(DomainEvent):
    """Event emitted when a research session is marked as completed."""

    session_id: str = ""
    message_count: int = 0
    total_tokens_used: int = 0

    @property
    def event_name(self) -> str:
        return "research.session.completed"


@dataclass
class ResearchSessionArchived(DomainEvent):
    """Event emitted when a research session is archived."""

    session_id: str = ""
    message_count: int = 0
    total_tokens_used: int = 0

    @property
    def event_name(self) -> str:
        return "research.session.archived"


# =============================================================================
# Query Events
# =============================================================================


@dataclass
class ResearchQueryExecuted(DomainEvent):
    """Event emitted when a research query is executed."""

    session_id: str = ""
    query: str = ""
    sources_used: int = 0
    rag_sources: int = 0
    web_sources: int = 0
    tokens_used: int = 0
    latency_ms: int = 0
    confidence_score: Optional[float] = None

    @property
    def event_name(self) -> str:
        return "research.query.executed"


@dataclass
class WebSearchExecuted(DomainEvent):
    """Event emitted when web search is executed."""

    query: str = ""
    results_count: int = 0
    latency_ms: int = 0
    cached: bool = False

    @property
    def event_name(self) -> str:
        return "research.web_search.executed"


@dataclass
class ResultsFused(DomainEvent):
    """Event emitted when RAG and web results are fused."""

    session_id: str = ""
    rag_count: int = 0
    web_count: int = 0
    final_count: int = 0
    rag_weight: float = 0.7
    web_weight: float = 0.3

    @property
    def event_name(self) -> str:
        return "research.results.fused"


# =============================================================================
# Chart Events
# =============================================================================


@dataclass
class ChartRequested(DomainEvent):
    """Event emitted when a user requests a chart."""

    session_id: str = ""
    message_id: str = ""
    chart_type: str = ""  # bar, line, pie, scatter

    @property
    def event_name(self) -> str:
        return "research.chart.requested"


@dataclass
class ChartGenerated(DomainEvent):
    """Event emitted when a chart is successfully generated."""

    session_id: str = ""
    chart_id: str = ""
    chart_type: str = ""
    file_path: str = ""
    generation_time_ms: int = 0

    @property
    def event_name(self) -> str:
        return "research.chart.generated"


# =============================================================================
# Report Events
# =============================================================================


@dataclass
class ReportGenerationStarted(DomainEvent):
    """Event emitted when report generation starts."""

    session_id: str = ""
    include_charts: bool = True

    @property
    def event_name(self) -> str:
        return "research.report.generation_started"


@dataclass
class ReportGenerationCompleted(DomainEvent):
    """Event emitted when report generation completes."""

    session_id: str = ""
    report_id: str = ""
    file_path: str = ""
    file_size_bytes: int = 0
    generation_time_ms: int = 0
    total_messages: int = 0
    total_charts: int = 0

    @property
    def event_name(self) -> str:
        return "research.report.generation_completed"


@dataclass
class ReportDownloaded(DomainEvent):
    """Event emitted when a report is downloaded."""

    session_id: str = ""
    report_id: str = ""
    file_path: str = ""

    @property
    def event_name(self) -> str:
        return "research.report.downloaded"


# =============================================================================
# Persistence Events
# =============================================================================


@dataclass
class QAPairsSaved(DomainEvent):
    """Event emitted when Q&A pairs are saved to vector DB."""

    session_id: str = ""
    pairs_count: int = 0
    vector_ids: List[str] = field(default_factory=list)
    embedding_model: str = ""

    @property
    def event_name(self) -> str:
        return "research.qa_pairs.saved"
