"""
Analytics domain events and event handlers.

Defines analytics-specific events and handlers that listen to
domain events from other modules to track usage.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from app.platform.events.base import (
    DomainEvent,
    DocumentUploaded,
    DocumentProcessed,
)
from app.business.rag.events import (
    RAGQueryCompleted,
)
from app.business.chat.events import (
    FeedbackReceived,
)
from app.platform.events.bus import EventBus
from app.observability.analytics.collectors import UsageCollector, CostCollector


# =============================================================================
# Analytics Domain Events
# =============================================================================


@dataclass
class AnalyticsAggregated(DomainEvent):
    """Emitted when analytics have been aggregated for a period."""

    period_type: str = ""
    period_start: Optional[datetime] = None
    period_end: Optional[datetime] = None
    total_events: int = 0


@dataclass
class DashboardSnapshotCreated(DomainEvent):
    """Emitted when a dashboard snapshot is created/updated."""

    dashboard_type: str = ""
    valid_until: Optional[datetime] = None


@dataclass
class BudgetThresholdExceeded(DomainEvent):
    """Emitted when an organization exceeds their budget threshold."""

    current_spend: float = 0.0
    budget: float = 0.0
    percent_used: float = 0.0


@dataclass
class CostAnomalyDetected(DomainEvent):
    """Emitted when a cost anomaly is detected."""

    date: Optional[datetime] = None
    cost: float = 0.0
    average: float = 0.0
    multiplier: float = 0.0


@dataclass
class ExportCompleted(DomainEvent):
    """Emitted when an analytics export is completed."""

    export_format: str = ""
    record_count: int = 0
    file_size_bytes: int = 0


# =============================================================================
# Analytics Event Handler
# =============================================================================


class AnalyticsEventHandler:
    """
    Event handler that listens to domain events and tracks analytics.

    Subscribes to events from other modules (documents, chat, search)
    and records usage metrics via the collectors.
    """

    def __init__(self, session_factory):
        self.session_factory = session_factory
        self._registered_handlers = []

    def register(self, bus: EventBus) -> None:
        """
        Register event handlers with the event bus.

        Args:
            bus: The event bus to register handlers with
        """
        handlers = [
            (DocumentUploaded, self.handle_document_uploaded),
            (DocumentProcessed, self.handle_document_processed),
            (RAGQueryCompleted, self.handle_rag_query_completed),
            (FeedbackReceived, self.handle_feedback_received),
        ]

        for event_type, handler in handlers:
            bus.subscribe(event_type, handler)
            self._registered_handlers.append((event_type, handler))

    def unregister(self, bus: EventBus) -> None:
        """
        Unregister event handlers from the event bus.

        Args:
            bus: The event bus to unregister handlers from
        """
        for event_type, handler in self._registered_handlers:
            bus.unsubscribe(event_type, handler)
        self._registered_handlers.clear()

    async def handle_document_uploaded(self, event: DocumentUploaded) -> None:
        """Handle document uploaded event."""
        from app.observability.analytics.repository import UsageEventRepository
        from app.observability.analytics.collectors import UsageCollector

        async with self.session_factory() as db:
            from app.platform.logging import get_logger
            logger = get_logger(__name__)
            logger.info("analytics_handling_document_uploaded", document_id=event.document_id, org_id=event.org_id)
            event_repo = UsageEventRepository(db)
            usage_collector = UsageCollector(event_repo=event_repo)
            await usage_collector.track_document_uploaded(
                org_id=event.org_id,
                user_id=event.user_id,
                document_id=event.document_id,
                filename=event.filename,
                file_size=event.file_size,
                file_type=event.file_type,
            )

    async def handle_document_processed(self, event: DocumentProcessed) -> None:
        """Handle document processed event."""
        from app.observability.analytics.repository import UsageEventRepository
        from app.observability.analytics.collectors import UsageCollector

        async with self.session_factory() as db:
            from app.platform.logging import get_logger
            logger = get_logger(__name__)
            logger.info("analytics_handling_document_processed", document_id=event.document_id, org_id=event.org_id)
            event_repo = UsageEventRepository(db)
            usage_collector = UsageCollector(event_repo=event_repo)
            await usage_collector.track_document_processed(
                org_id=event.org_id,
                user_id=event.user_id,
                document_id=event.document_id,
                chunk_count=event.chunk_count,
                processing_time_ms=event.processing_time_ms,
            )

    async def handle_rag_query_completed(self, event: RAGQueryCompleted) -> None:
        """Handle RAG query completed event."""
        from app.observability.analytics.repository import UsageEventRepository
        from app.observability.analytics.collectors import UsageCollector

        async with self.session_factory() as db:
            from app.platform.logging import get_logger
            logger = get_logger(__name__)
            logger.info("analytics_handling_rag_query_completed", query_id=event.query_id, org_id=event.org_id)
            event_repo = UsageEventRepository(db)
            usage_collector = UsageCollector(event_repo=event_repo)
            await usage_collector.track_query_executed(
                org_id=event.org_id,
                user_id=event.user_id,
                query_id=event.query_id,
                tokens_used=event.tokens_used,
                latency_ms=event.total_latency_ms,
                model=event.model_used,
                chunks_used=event.chunks_used,
                estimated_cost=event.estimated_cost_usd,
            )

    async def handle_feedback_received(self, event: FeedbackReceived) -> None:
        """Handle feedback received event."""
        from app.observability.analytics.repository import UsageEventRepository
        from app.observability.analytics.collectors import UsageCollector

        async with self.session_factory() as db:
            from app.platform.logging import get_logger
            logger = get_logger(__name__)
            logger.info(f"analytics_handling_feedback_received message_id={event.message_id} org_id={event.org_id} rating={event.rating}")
            event_repo = UsageEventRepository(db)
            usage_collector = UsageCollector(event_repo=event_repo)
            await usage_collector.track_feedback_submitted(
                org_id=event.org_id,
                user_id=event.user_id,
                message_id=event.message_id,
                rating=event.rating,
                has_comment=event.has_text,
            )


# =============================================================================
# Module Initialization
# =============================================================================


def register_analytics_handlers() -> None:
    """
    Register all analytics event handlers.

    Registers handlers with the global event bus to automatically
    track usage events when domain events occur.
    """
    from app.platform.events import event_bus
    from app.platform.database.connection import get_async_db_context

    handler = AnalyticsEventHandler(session_factory=get_async_db_context)
    handler.register(event_bus)

    from app.platform.logging import get_logger
    logger = get_logger(__name__)
    logger.info("Analytics event handlers registered")
