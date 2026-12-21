"""
Tests for analytics event handlers.

TDD: These tests are written FIRST, before implementation.
"""

import pytest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch
from dataclasses import dataclass

from app.platform.events.base import (
    DomainEvent,
    DocumentUploaded,
    DocumentProcessed,
    QueryExecuted,
    FeedbackReceived,
)


@pytest.fixture
def mock_usage_collector():
    """Create a mock usage collector."""
    collector = AsyncMock()
    collector.track_document_uploaded.return_value = MagicMock()
    collector.track_document_processed.return_value = MagicMock()
    collector.track_query_executed.return_value = MagicMock()
    collector.track_feedback_submitted.return_value = MagicMock()
    collector.track_search_executed.return_value = MagicMock()
    collector.track_chat_message.return_value = MagicMock()
    return collector


@pytest.fixture
def mock_cost_collector():
    """Create a mock cost collector."""
    return AsyncMock()


class TestAnalyticsEventHandlers:
    """Tests for event handlers that track analytics."""

    @pytest.mark.asyncio
    async def test_handle_document_uploaded_event(self, mock_usage_collector):
        """Test handling document upload event."""
        from app.observability.analytics.events import AnalyticsEventHandler

        handler = AnalyticsEventHandler(usage_collector=mock_usage_collector)

        event = DocumentUploaded(
            org_id="org-123",
            user_id="user-456",
            document_id="doc-789",
            filename="test.pdf",
            file_type="application/pdf",
            file_size=10000,
        )

        await handler.handle_document_uploaded(event)

        mock_usage_collector.track_document_uploaded.assert_called_once_with(
            org_id="org-123",
            user_id="user-456",
            document_id="doc-789",
            filename="test.pdf",
            file_size=10000,
            file_type="application/pdf",
        )

    @pytest.mark.asyncio
    async def test_handle_document_processed_event(self, mock_usage_collector):
        """Test handling document processed event."""
        from app.observability.analytics.events import AnalyticsEventHandler

        handler = AnalyticsEventHandler(usage_collector=mock_usage_collector)

        event = DocumentProcessed(
            org_id="org-123",
            user_id="user-456",
            document_id="doc-789",
            chunk_count=50,
            processing_time_ms=1500,
            success=True,
        )

        await handler.handle_document_processed(event)

        mock_usage_collector.track_document_processed.assert_called_once_with(
            org_id="org-123",
            user_id="user-456",
            document_id="doc-789",
            chunk_count=50,
            processing_time_ms=1500,
        )

    @pytest.mark.asyncio
    async def test_handle_query_executed_event(
        self, mock_usage_collector, mock_cost_collector
    ):
        """Test handling query executed event."""
        from app.observability.analytics.events import AnalyticsEventHandler

        handler = AnalyticsEventHandler(
            usage_collector=mock_usage_collector,
            cost_collector=mock_cost_collector,
        )

        event = QueryExecuted(
            org_id="org-123",
            user_id="user-456",
            session_id="session-abc",
            query_id="query-xyz",
            query_text="What is RAG?",
            tokens_used=500,
            latency_ms=200,
            sources_count=3,
            metadata={"model": "gpt-4"},
        )

        await handler.handle_query_executed(event)

        mock_usage_collector.track_query_executed.assert_called_once()

    @pytest.mark.asyncio
    async def test_handle_feedback_received_event(self, mock_usage_collector):
        """Test handling feedback received event."""
        from app.observability.analytics.events import AnalyticsEventHandler

        handler = AnalyticsEventHandler(usage_collector=mock_usage_collector)

        event = FeedbackReceived(
            org_id="org-123",
            user_id="user-456",
            query_id="query-xyz",
            rating=5,
            feedback_type="rating",
            comment="Great response!",
        )

        await handler.handle_feedback_received(event)

        mock_usage_collector.track_feedback_submitted.assert_called_once()

    @pytest.mark.asyncio
    async def test_handle_failed_document_processing(self, mock_usage_collector):
        """Test that failed processing is not tracked (or tracked differently)."""
        from app.observability.analytics.events import AnalyticsEventHandler

        handler = AnalyticsEventHandler(usage_collector=mock_usage_collector)

        event = DocumentProcessed(
            org_id="org-123",
            user_id="user-456",
            document_id="doc-789",
            chunk_count=0,
            processing_time_ms=500,
            success=False,
            error_message="Processing failed",
        )

        await handler.handle_document_processed(event)

        # Should still be called, tracking the failure
        mock_usage_collector.track_document_processed.assert_called_once()


class TestAnalyticsEventRegistration:
    """Tests for event registration with the event bus."""

    def test_register_handlers(self, mock_usage_collector):
        """Test registering handlers with the event bus."""
        from app.observability.analytics.events import AnalyticsEventHandler
        from app.platform.events.bus import EventBus

        bus = EventBus()
        handler = AnalyticsEventHandler(usage_collector=mock_usage_collector)

        handler.register(bus)

        # Check that handlers are registered
        assert len(bus.get_handlers(DocumentUploaded)) > 0
        assert len(bus.get_handlers(DocumentProcessed)) > 0
        assert len(bus.get_handlers(QueryExecuted)) > 0
        assert len(bus.get_handlers(FeedbackReceived)) > 0

    def test_unregister_handlers(self, mock_usage_collector):
        """Test unregistering handlers from the event bus."""
        from app.observability.analytics.events import AnalyticsEventHandler
        from app.platform.events.bus import EventBus

        bus = EventBus()
        handler = AnalyticsEventHandler(usage_collector=mock_usage_collector)

        handler.register(bus)
        handler.unregister(bus)

        # Handlers should be removed
        assert len(bus.get_handlers(DocumentUploaded)) == 0


class TestAnalyticsEvents:
    """Tests for custom analytics domain events."""

    def test_analytics_aggregated_event(self):
        """Test AnalyticsAggregated event creation."""
        from app.observability.analytics.events import AnalyticsAggregated

        event = AnalyticsAggregated(
            org_id="org-123",
            period_type="daily",
            period_start=datetime(2024, 1, 15, 0, 0, 0),
            period_end=datetime(2024, 1, 16, 0, 0, 0),
            total_events=100,
        )

        assert event.org_id == "org-123"
        assert event.period_type == "daily"
        assert event.total_events == 100

    def test_dashboard_snapshot_created_event(self):
        """Test DashboardSnapshotCreated event creation."""
        from app.observability.analytics.events import DashboardSnapshotCreated

        event = DashboardSnapshotCreated(
            org_id="org-123",
            dashboard_type="usage_overview",
            valid_until=datetime(2024, 1, 15, 12, 15, 0),
        )

        assert event.org_id == "org-123"
        assert event.dashboard_type == "usage_overview"

    def test_budget_threshold_exceeded_event(self):
        """Test BudgetThresholdExceeded event creation."""
        from app.observability.analytics.events import BudgetThresholdExceeded

        event = BudgetThresholdExceeded(
            org_id="org-123",
            current_spend=120.00,
            budget=100.00,
            percent_used=120.0,
        )

        assert event.org_id == "org-123"
        assert event.current_spend == 120.00
        assert event.budget == 100.00


class TestEventSerialization:
    """Tests for event serialization."""

    def test_analytics_event_to_dict(self):
        """Test converting analytics event to dictionary."""
        from app.observability.analytics.events import AnalyticsAggregated

        event = AnalyticsAggregated(
            org_id="org-123",
            period_type="daily",
            period_start=datetime(2024, 1, 15, 0, 0, 0),
            period_end=datetime(2024, 1, 16, 0, 0, 0),
            total_events=100,
        )

        data = event.to_dict()

        assert data["org_id"] == "org-123"
        assert data["event_type"] == "AnalyticsAggregated"
        assert "event_id" in data
        assert "timestamp" in data
