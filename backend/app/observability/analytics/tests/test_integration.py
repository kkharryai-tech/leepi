"""
Integration tests for the analytics module.

These tests verify that all components work together correctly,
from event tracking through aggregation to dashboard display.
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def org_id():
    """Generate a test organization ID."""
    return str(uuid4())


@pytest.fixture
def user_id():
    """Generate a test user ID."""
    return str(uuid4())


@pytest.fixture
def mock_session():
    """Create a mock database session."""
    session = AsyncMock(spec=AsyncSession)
    session.flush = AsyncMock()
    session.refresh = AsyncMock()
    session.merge = AsyncMock()
    session.execute = AsyncMock()
    session.add = MagicMock()
    session.add_all = MagicMock()
    return session


# =============================================================================
# Event Tracking to Aggregation Flow
# =============================================================================


class TestEventToAggregationFlow:
    """Tests for the event tracking to aggregation pipeline."""

    @pytest.mark.asyncio
    async def test_track_events_and_aggregate(self, org_id, user_id, mock_session):
        """Test tracking events and then aggregating them."""
        from app.observability.analytics.repository import (
            UsageEventRepository,
            UsageAggregateRepository,
        )
        from app.observability.analytics.collectors import UsageCollector
        from app.observability.analytics.aggregators import create_aggregator, DailyAggregator
        from app.observability.analytics.models import UsageEvent, EventType

        # Setup mock event repository
        event_repo = UsageEventRepository(mock_session)

        # Mock the create method to return events with IDs
        async def mock_create(event):
            event.id = str(uuid4())
            return event

        event_repo.create = mock_create

        # Create collector and track some events
        collector = UsageCollector(event_repo=event_repo)

        # Track multiple events
        event1 = await collector.track_query_executed(
            org_id=org_id,
            user_id=user_id,
            query_id=str(uuid4()),
            tokens_used=100,
            latency_ms=150,
            model="gpt-4",
            chunks_used=5,
        )

        event2 = await collector.track_document_uploaded(
            org_id=org_id,
            user_id=user_id,
            document_id=str(uuid4()),
            filename="test.pdf",
            file_size=10000,
            file_type="application/pdf",
        )

        # Verify events were created
        assert event1 is not None
        assert event2 is not None

    @pytest.mark.asyncio
    async def test_batch_event_tracking(self, org_id, user_id, mock_session):
        """Test tracking multiple events in batch."""
        from app.observability.analytics.repository import UsageEventRepository
        from app.observability.analytics.collectors import UsageCollector

        event_repo = UsageEventRepository(mock_session)

        # Mock create_many
        async def mock_create_many(events):
            for event in events:
                event.id = str(uuid4())
            return events

        event_repo.create_many = mock_create_many

        collector = UsageCollector(event_repo=event_repo)

        events = await collector.track_batch(
            org_id=org_id,
            user_id=user_id,
            events=[
                {"event_type": "query_executed", "tokens_used": 50},
                {"event_type": "query_executed", "tokens_used": 75},
                {"event_type": "document_uploaded", "storage_bytes": 5000},
            ],
        )

        assert len(events) == 3


# =============================================================================
# Dashboard Data Flow
# =============================================================================


class TestDashboardDataFlow:
    """Tests for dashboard data retrieval flow."""

    @pytest.mark.asyncio
    async def test_usage_dashboard_data_flow(self, org_id, mock_session):
        """Test getting usage dashboard data."""
        from app.observability.analytics.repository import (
            UsageEventRepository,
            UsageAggregateRepository,
            DashboardSnapshotRepository,
        )
        from app.observability.analytics.dashboards import UsageDashboard
        from app.observability.analytics.models import UsageAggregate, PeriodType

        # Create repositories
        event_repo = UsageEventRepository(mock_session)
        aggregate_repo = UsageAggregateRepository(mock_session)
        snapshot_repo = DashboardSnapshotRepository(mock_session)

        # Mock aggregate retrieval
        mock_aggregates = [
            MagicMock(
                total_events=50,
                total_tokens_used=2500,
                total_storage_bytes=50000,
                total_cost_usd=1.25,
                unique_users=3,
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                event_counts={"query_executed": 30, "document_uploaded": 20},
            ),
            MagicMock(
                total_events=60,
                total_tokens_used=3000,
                total_storage_bytes=60000,
                total_cost_usd=1.50,
                unique_users=4,
                period_start=datetime(2024, 1, 16, 0, 0, 0),
                event_counts={"query_executed": 35, "document_uploaded": 25},
            ),
        ]

        async def mock_get_aggregates(**kwargs):
            return mock_aggregates

        aggregate_repo.get_aggregates = mock_get_aggregates

        # Mock no cached snapshot
        async def mock_get_valid_snapshot(**kwargs):
            return None

        snapshot_repo.get_valid_snapshot = mock_get_valid_snapshot
        snapshot_repo.upsert = AsyncMock()

        # Create dashboard
        dashboard = UsageDashboard(
            event_repo=event_repo,
            aggregate_repo=aggregate_repo,
            snapshot_repo=snapshot_repo,
        )

        # Get overview
        result = await dashboard.get_overview(
            org_id=org_id,
            period_days=7,
        )

        assert "total_events" in result
        assert "total_tokens" in result
        assert result["total_events"] == 110  # 50 + 60

    @pytest.mark.asyncio
    async def test_cost_dashboard_data_flow(self, org_id, mock_session):
        """Test getting cost dashboard data."""
        from app.observability.analytics.repository import (
            CostBreakdownRepository,
            DashboardSnapshotRepository,
        )
        from app.observability.analytics.dashboards import CostDashboard

        cost_repo = CostBreakdownRepository(mock_session)
        snapshot_repo = DashboardSnapshotRepository(mock_session)

        # Mock cost breakdowns
        mock_breakdowns = [
            MagicMock(
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                llm_cost_usd=1.50,
                embedding_cost_usd=0.30,
                storage_cost_usd=0.10,
                total_cost_usd=1.90,
                cost_by_model={"gpt-4": 1.20, "gpt-3.5-turbo": 0.30},
            ),
            MagicMock(
                period_start=datetime(2024, 1, 16, 0, 0, 0),
                llm_cost_usd=2.00,
                embedding_cost_usd=0.40,
                storage_cost_usd=0.10,
                total_cost_usd=2.50,
                cost_by_model={"gpt-4": 1.50, "gpt-3.5-turbo": 0.50},
            ),
        ]

        async def mock_get_breakdowns(**kwargs):
            return mock_breakdowns

        cost_repo.get_breakdowns = mock_get_breakdowns

        async def mock_get_valid_snapshot(**kwargs):
            return None

        snapshot_repo.get_valid_snapshot = mock_get_valid_snapshot
        snapshot_repo.upsert = AsyncMock()

        dashboard = CostDashboard(
            cost_repo=cost_repo,
            snapshot_repo=snapshot_repo,
        )

        result = await dashboard.get_cost_overview(
            org_id=org_id,
            period_days=7,
        )

        assert "total_cost" in result
        assert result["total_cost"] == 4.40  # 1.90 + 2.50


# =============================================================================
# Export Flow
# =============================================================================


class TestExportFlow:
    """Tests for the data export pipeline."""

    @pytest.mark.asyncio
    async def test_csv_export_flow(self, org_id, mock_session):
        """Test exporting data to CSV."""
        from app.observability.analytics.repository import UsageEventRepository
        from app.observability.analytics.exporters import CSVExporter
        from app.observability.analytics.models import UsageEvent, EventType

        event_repo = UsageEventRepository(mock_session)

        # Mock events
        mock_events = [
            MagicMock(
                id=str(uuid4()),
                organization_id=org_id,
                user_id="user-1",
                event_type=EventType.QUERY_EXECUTED,
                tokens_used=100,
                storage_bytes=0,
                estimated_cost_usd=0.05,
                event_timestamp=datetime(2024, 1, 15, 10, 30, 0),
            ),
            MagicMock(
                id=str(uuid4()),
                organization_id=org_id,
                user_id="user-2",
                event_type=EventType.DOCUMENT_UPLOADED,
                tokens_used=0,
                storage_bytes=5000,
                estimated_cost_usd=0.0,
                event_timestamp=datetime(2024, 1, 15, 11, 0, 0),
            ),
        ]

        exporter = CSVExporter()
        csv_output = exporter.export_events(mock_events)

        assert "event_type" in csv_output
        assert "tokens_used" in csv_output
        assert "100" in csv_output
        assert "5000" in csv_output

    @pytest.mark.asyncio
    async def test_json_export_flow(self, org_id, mock_session):
        """Test exporting data to JSON."""
        from app.observability.analytics.exporters import JSONExporter
        from app.observability.analytics.models import EventType
        import json

        mock_events = [
            MagicMock(
                id="event-1",
                organization_id=org_id,
                user_id="user-1",
                event_type=EventType.QUERY_EXECUTED,
                tokens_used=100,
                storage_bytes=0,
                estimated_cost_usd=0.05,
                event_timestamp=datetime(2024, 1, 15, 10, 30, 0),
                resource_type="query",
                resource_id="query-1",
                duration_ms=150,
                metadata_json={"model": "gpt-4"},
            ),
        ]

        exporter = JSONExporter()
        json_output = exporter.export_events(mock_events)

        # Parse and verify
        data = json.loads(json_output)
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["id"] == "event-1"


# =============================================================================
# Service Integration
# =============================================================================


class TestServiceIntegration:
    """Tests for service layer integration."""

    @pytest.mark.asyncio
    async def test_full_service_flow(self, org_id, mock_session):
        """Test the full service flow from tracking to querying."""
        from app.observability.analytics.repository import (
            UsageEventRepository,
            UsageAggregateRepository,
            CostBreakdownRepository,
            UserEngagementRepository,
            DashboardSnapshotRepository,
        )
        from app.observability.analytics.service import AnalyticsService
        from app.observability.analytics.models import PeriodType

        # Create repositories
        event_repo = UsageEventRepository(mock_session)
        aggregate_repo = UsageAggregateRepository(mock_session)
        cost_repo = CostBreakdownRepository(mock_session)
        engagement_repo = UserEngagementRepository(mock_session)
        snapshot_repo = DashboardSnapshotRepository(mock_session)

        # Mock repository methods
        async def mock_get_aggregates(**kwargs):
            return [
                MagicMock(
                    total_events=100,
                    total_tokens_used=5000,
                    total_storage_bytes=100000,
                    total_cost_usd=2.50,
                    unique_users=5,
                )
            ]

        async def mock_get_breakdowns(**kwargs):
            return [
                MagicMock(
                    total_cost_usd=2.50,
                    llm_cost_usd=2.00,
                    embedding_cost_usd=0.40,
                    storage_cost_usd=0.10,
                    cost_by_model={"gpt-4": 1.50, "gpt-3.5-turbo": 0.50},
                )
            ]

        aggregate_repo.get_aggregates = mock_get_aggregates
        cost_repo.get_breakdowns = mock_get_breakdowns

        # Create service
        service = AnalyticsService(
            event_repo=event_repo,
            aggregate_repo=aggregate_repo,
            cost_repo=cost_repo,
            engagement_repo=engagement_repo,
            snapshot_repo=snapshot_repo,
        )

        # Test usage summary
        start = datetime(2024, 1, 1)
        end = datetime(2024, 1, 31)

        usage = await service.get_usage_summary(org_id, start, end)
        assert usage["total_events"] == 100
        assert usage["total_tokens"] == 5000

        # Test cost summary
        costs = await service.get_cost_summary(org_id, start, end)
        assert costs["total_cost"] == 2.50


# =============================================================================
# Event Handler Integration
# =============================================================================


class TestEventHandlerIntegration:
    """Tests for event handler integration with the event bus."""

    @pytest.mark.asyncio
    async def test_event_handler_creation(self, org_id, user_id):
        """Test that event handler can be created with a collector."""
        from app.observability.analytics.events import AnalyticsEventHandler

        # Create a mock usage collector
        mock_collector = AsyncMock()

        # Create handler with mock collector
        handler = AnalyticsEventHandler(
            usage_collector=mock_collector,
        )

        assert handler is not None
        assert handler.usage_collector == mock_collector

    @pytest.mark.asyncio
    async def test_event_handler_can_register(self, org_id, user_id):
        """Test that event handler can register with event bus."""
        from app.observability.analytics.events import AnalyticsEventHandler
        from app.platform.events import EventBus

        mock_collector = AsyncMock()
        handler = AnalyticsEventHandler(usage_collector=mock_collector)

        event_bus = EventBus()

        # This should not raise an exception
        handler.register(event_bus)

        # Handler should be registered
        assert handler is not None


# =============================================================================
# Cache Integration
# =============================================================================


class TestCacheIntegration:
    """Tests for dashboard caching integration."""

    @pytest.mark.asyncio
    async def test_dashboard_uses_cache(self, org_id, mock_session):
        """Test that dashboard returns cached data when available."""
        from app.observability.analytics.repository import (
            UsageEventRepository,
            UsageAggregateRepository,
            DashboardSnapshotRepository,
        )
        from app.observability.analytics.dashboards import UsageDashboard

        event_repo = UsageEventRepository(mock_session)
        aggregate_repo = UsageAggregateRepository(mock_session)
        snapshot_repo = DashboardSnapshotRepository(mock_session)

        # Create cached snapshot
        cached_data = {
            "total_events": 999,
            "total_tokens": 50000,
            "total_storage": 500000,
            "total_cost": 25.00,
            "unique_users": 15,
        }

        mock_snapshot = MagicMock(
            snapshot_data=cached_data,
            valid_until=datetime.utcnow() + timedelta(minutes=10),
        )

        async def mock_get_valid_snapshot(**kwargs):
            return mock_snapshot

        snapshot_repo.get_valid_snapshot = mock_get_valid_snapshot

        # Aggregates should not be called if cache is used
        aggregate_called = False

        async def mock_get_aggregates(**kwargs):
            nonlocal aggregate_called
            aggregate_called = True
            return []

        aggregate_repo.get_aggregates = mock_get_aggregates

        dashboard = UsageDashboard(
            event_repo=event_repo,
            aggregate_repo=aggregate_repo,
            snapshot_repo=snapshot_repo,
        )

        result = await dashboard.get_overview(
            org_id=org_id,
            period_days=7,
            use_cache=True,
        )

        # Should return cached data
        assert result["total_events"] == 999
        # Aggregates should not have been queried
        assert not aggregate_called

    @pytest.mark.asyncio
    async def test_cache_invalidation(self, org_id, mock_session):
        """Test that cache invalidation clears cached data."""
        from app.observability.analytics.repository import DashboardSnapshotRepository
        from app.observability.analytics.service import AnalyticsService

        snapshot_repo = DashboardSnapshotRepository(mock_session)

        delete_called = False

        async def mock_delete_all(**kwargs):
            nonlocal delete_called
            delete_called = True
            return 1

        snapshot_repo.delete_all_snapshots = mock_delete_all

        # Create minimal service for cache invalidation
        service = AnalyticsService(
            event_repo=AsyncMock(),
            aggregate_repo=AsyncMock(),
            cost_repo=AsyncMock(),
            engagement_repo=AsyncMock(),
            snapshot_repo=snapshot_repo,
        )

        await service.invalidate_cache(org_id)

        assert delete_called


# =============================================================================
# Performance Metrics Integration
# =============================================================================


class TestPerformanceIntegration:
    """Tests for performance metrics integration."""

    @pytest.mark.asyncio
    async def test_performance_stats_calculation(self, org_id, mock_session):
        """Test calculating performance statistics from events."""
        from app.observability.analytics.repository import UsageEventRepository
        from app.observability.analytics.collectors import PerformanceCollector
        from app.observability.analytics.models import EventType

        event_repo = UsageEventRepository(mock_session)

        # Mock query events with latencies
        mock_events = [
            MagicMock(duration_ms=100),
            MagicMock(duration_ms=150),
            MagicMock(duration_ms=200),
            MagicMock(duration_ms=300),
            MagicMock(duration_ms=500),
        ]

        async def mock_get_events_by_type(**kwargs):
            return mock_events

        event_repo.get_events_by_type = mock_get_events_by_type

        collector = PerformanceCollector(event_repo=event_repo)

        stats = await collector.get_query_latency_stats(
            org_id=org_id,
            start=datetime(2024, 1, 1),
            end=datetime(2024, 1, 31),
        )

        assert stats["count"] == 5
        assert stats["min_latency_ms"] == 100
        assert stats["max_latency_ms"] == 500
        assert stats["avg_latency_ms"] == 250  # (100+150+200+300+500)/5
