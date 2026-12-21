"""
Tests for analytics repositories.

TDD: These tests are written FIRST, before implementation.
All tests should FAIL initially until repository.py is implemented.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime, date, timedelta
from uuid import uuid4

from app.observability.analytics.models import (
    UsageEvent,
    UsageAggregate,
    CostBreakdown,
    UserEngagement,
    DashboardSnapshot,
    PeriodType,
    EventType,
)
from app.observability.analytics.repository import (
    IUsageEventRepository,
    IUsageAggregateRepository,
    ICostBreakdownRepository,
    IUserEngagementRepository,
    IDashboardSnapshotRepository,
    UsageEventRepository,
    UsageAggregateRepository,
    CostBreakdownRepository,
    UserEngagementRepository,
    DashboardSnapshotRepository,
)


class TestIUsageEventRepository:
    """Test IUsageEventRepository protocol definition."""

    def test_protocol_has_create_method(self):
        """Test that IUsageEventRepository defines create method."""
        assert hasattr(IUsageEventRepository, "create")

    def test_protocol_has_create_many_method(self):
        """Test that IUsageEventRepository defines create_many method."""
        assert hasattr(IUsageEventRepository, "create_many")

    def test_protocol_has_get_events_method(self):
        """Test that IUsageEventRepository defines get_events method."""
        assert hasattr(IUsageEventRepository, "get_events")

    def test_protocol_has_get_events_by_type_method(self):
        """Test that IUsageEventRepository defines get_events_by_type method."""
        assert hasattr(IUsageEventRepository, "get_events_by_type")

    def test_protocol_has_count_events_method(self):
        """Test that IUsageEventRepository defines count_events method."""
        assert hasattr(IUsageEventRepository, "count_events")

    def test_protocol_has_delete_old_events_method(self):
        """Test that IUsageEventRepository defines delete_old_events method."""
        assert hasattr(IUsageEventRepository, "delete_old_events")


class TestIUsageAggregateRepository:
    """Test IUsageAggregateRepository protocol definition."""

    def test_protocol_has_upsert_method(self):
        """Test that IUsageAggregateRepository defines upsert method."""
        assert hasattr(IUsageAggregateRepository, "upsert")

    def test_protocol_has_get_aggregates_method(self):
        """Test that IUsageAggregateRepository defines get_aggregates method."""
        assert hasattr(IUsageAggregateRepository, "get_aggregates")

    def test_protocol_has_get_latest_aggregate_method(self):
        """Test that IUsageAggregateRepository defines get_latest_aggregate method."""
        assert hasattr(IUsageAggregateRepository, "get_latest_aggregate")


class TestUsageEventRepository:
    """Test UsageEventRepository implementation."""

    @pytest.fixture
    def mock_session(self):
        """Create a mock database session."""
        session = AsyncMock()
        session.add = MagicMock()
        session.add_all = MagicMock()
        session.flush = AsyncMock()
        session.refresh = AsyncMock()
        session.execute = AsyncMock()
        return session

    @pytest.fixture
    def repository(self, mock_session):
        """Create a UsageEventRepository with mocked session."""
        return UsageEventRepository(mock_session)

    @pytest.mark.asyncio
    async def test_create_usage_event(self, repository, mock_session, sample_usage_event):
        """Test creating a usage event."""
        mock_session.refresh = AsyncMock(side_effect=lambda x: None)

        result = await repository.create(sample_usage_event)

        mock_session.add.assert_called_once_with(sample_usage_event)
        mock_session.flush.assert_called_once()
        assert result == sample_usage_event

    @pytest.mark.asyncio
    async def test_create_many_usage_events(self, repository, mock_session, sample_usage_events):
        """Test creating multiple usage events."""
        mock_session.refresh = AsyncMock(side_effect=lambda x: None)

        result = await repository.create_many(sample_usage_events)

        mock_session.add_all.assert_called_once()
        assert len(result) == len(sample_usage_events)

    @pytest.mark.asyncio
    async def test_get_events(self, repository, mock_session, org_id, sample_usage_events):
        """Test getting events for an organization."""
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = sample_usage_events
        mock_session.execute.return_value = mock_result

        now = datetime.utcnow()
        result = await repository.get_events(
            org_id=org_id,
            start=now - timedelta(days=1),
            end=now,
        )

        assert len(result) == len(sample_usage_events)
        mock_session.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_events_by_type(self, repository, mock_session, org_id, sample_usage_events):
        """Test getting events filtered by type."""
        upload_events = [e for e in sample_usage_events if e.event_type == EventType.DOCUMENT_UPLOADED]
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = upload_events
        mock_session.execute.return_value = mock_result

        now = datetime.utcnow()
        result = await repository.get_events_by_type(
            org_id=org_id,
            event_type=EventType.DOCUMENT_UPLOADED,
            start=now - timedelta(days=1),
            end=now,
        )

        assert all(e.event_type == EventType.DOCUMENT_UPLOADED for e in result)

    @pytest.mark.asyncio
    async def test_count_events(self, repository, mock_session, org_id):
        """Test counting events."""
        mock_result = MagicMock()
        mock_result.scalar.return_value = 50
        mock_session.execute.return_value = mock_result

        now = datetime.utcnow()
        result = await repository.count_events(
            org_id=org_id,
            start=now - timedelta(days=1),
            end=now,
        )

        assert result == 50

    @pytest.mark.asyncio
    async def test_delete_old_events(self, repository, mock_session, org_id):
        """Test deleting old events."""
        mock_result = MagicMock()
        mock_result.rowcount = 100
        mock_session.execute.return_value = mock_result

        cutoff = datetime.utcnow() - timedelta(days=90)
        result = await repository.delete_old_events(org_id=org_id, before=cutoff)

        assert result == 100

    @pytest.mark.asyncio
    async def test_get_events_with_user_filter(self, repository, mock_session, org_id, user_id, sample_usage_events):
        """Test getting events filtered by user."""
        user_events = [e for e in sample_usage_events if e.user_id == user_id]
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = user_events
        mock_session.execute.return_value = mock_result

        now = datetime.utcnow()
        result = await repository.get_events(
            org_id=org_id,
            start=now - timedelta(days=1),
            end=now,
            user_id=user_id,
        )

        assert all(e.user_id == user_id for e in result)


class TestUsageAggregateRepository:
    """Test UsageAggregateRepository implementation."""

    @pytest.fixture
    def mock_session(self):
        """Create a mock database session."""
        session = AsyncMock()
        session.add = MagicMock()
        session.flush = AsyncMock()
        session.refresh = AsyncMock()
        session.execute = AsyncMock()
        session.merge = AsyncMock()
        return session

    @pytest.fixture
    def repository(self, mock_session):
        """Create a UsageAggregateRepository with mocked session."""
        return UsageAggregateRepository(mock_session)

    @pytest.mark.asyncio
    async def test_upsert_aggregate(self, repository, mock_session, sample_usage_aggregate):
        """Test upserting a usage aggregate."""
        mock_session.merge.return_value = sample_usage_aggregate

        result = await repository.upsert(sample_usage_aggregate)

        mock_session.merge.assert_called_once()
        mock_session.flush.assert_called_once()
        assert result == sample_usage_aggregate

    @pytest.mark.asyncio
    async def test_get_aggregates(self, repository, mock_session, org_id, sample_usage_aggregate):
        """Test getting aggregates for an organization."""
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = [sample_usage_aggregate]
        mock_session.execute.return_value = mock_result

        now = datetime.utcnow()
        result = await repository.get_aggregates(
            org_id=org_id,
            period_type=PeriodType.DAILY,
            start=now - timedelta(days=30),
            end=now,
        )

        assert len(result) == 1
        assert result[0].period_type == PeriodType.DAILY

    @pytest.mark.asyncio
    async def test_get_latest_aggregate(self, repository, mock_session, org_id, sample_usage_aggregate):
        """Test getting the latest aggregate."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_usage_aggregate
        mock_session.execute.return_value = mock_result

        result = await repository.get_latest_aggregate(
            org_id=org_id,
            period_type=PeriodType.DAILY,
        )

        assert result == sample_usage_aggregate

    @pytest.mark.asyncio
    async def test_get_aggregates_with_multiple_periods(self, repository, mock_session, org_id):
        """Test getting aggregates for multiple periods."""
        aggregates = [
            UsageAggregate(
                id=str(uuid4()),
                organization_id=org_id,
                period_type=PeriodType.DAILY,
                period_start=datetime.utcnow() - timedelta(days=i),
                period_end=datetime.utcnow() - timedelta(days=i - 1),
            )
            for i in range(7)
        ]
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = aggregates
        mock_session.execute.return_value = mock_result

        now = datetime.utcnow()
        result = await repository.get_aggregates(
            org_id=org_id,
            period_type=PeriodType.DAILY,
            start=now - timedelta(days=7),
            end=now,
        )

        assert len(result) == 7


class TestCostBreakdownRepository:
    """Test CostBreakdownRepository implementation."""

    @pytest.fixture
    def mock_session(self):
        """Create a mock database session."""
        session = AsyncMock()
        session.add = MagicMock()
        session.flush = AsyncMock()
        session.refresh = AsyncMock()
        session.execute = AsyncMock()
        session.merge = AsyncMock()
        return session

    @pytest.fixture
    def repository(self, mock_session):
        """Create a CostBreakdownRepository with mocked session."""
        return CostBreakdownRepository(mock_session)

    @pytest.mark.asyncio
    async def test_upsert_cost_breakdown(self, repository, mock_session, sample_cost_breakdown):
        """Test upserting a cost breakdown."""
        mock_session.merge.return_value = sample_cost_breakdown

        result = await repository.upsert(sample_cost_breakdown)

        mock_session.merge.assert_called_once()
        assert result == sample_cost_breakdown

    @pytest.mark.asyncio
    async def test_get_breakdown(self, repository, mock_session, org_id, sample_cost_breakdown):
        """Test getting a cost breakdown."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_cost_breakdown
        mock_session.execute.return_value = mock_result

        result = await repository.get_breakdown(
            org_id=org_id,
            period_type=PeriodType.DAILY,
            period_start=datetime.utcnow(),
        )

        assert result == sample_cost_breakdown

    @pytest.mark.asyncio
    async def test_get_breakdowns_range(self, repository, mock_session, org_id, sample_cost_breakdown):
        """Test getting cost breakdowns for a date range."""
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = [sample_cost_breakdown]
        mock_session.execute.return_value = mock_result

        now = datetime.utcnow()
        result = await repository.get_breakdowns(
            org_id=org_id,
            period_type=PeriodType.DAILY,
            start=now - timedelta(days=30),
            end=now,
        )

        assert len(result) == 1


class TestUserEngagementRepository:
    """Test UserEngagementRepository implementation."""

    @pytest.fixture
    def mock_session(self):
        """Create a mock database session."""
        session = AsyncMock()
        session.add = MagicMock()
        session.flush = AsyncMock()
        session.refresh = AsyncMock()
        session.execute = AsyncMock()
        session.merge = AsyncMock()
        return session

    @pytest.fixture
    def repository(self, mock_session):
        """Create a UserEngagementRepository with mocked session."""
        return UserEngagementRepository(mock_session)

    @pytest.mark.asyncio
    async def test_upsert_engagement(self, repository, mock_session, sample_user_engagement):
        """Test upserting user engagement."""
        mock_session.merge.return_value = sample_user_engagement

        result = await repository.upsert(sample_user_engagement)

        mock_session.merge.assert_called_once()
        assert result == sample_user_engagement

    @pytest.mark.asyncio
    async def test_get_user_engagement(self, repository, mock_session, org_id, user_id, sample_user_engagement):
        """Test getting user engagement for a user."""
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = [sample_user_engagement]
        mock_session.execute.return_value = mock_result

        result = await repository.get_user_engagement(
            org_id=org_id,
            user_id=user_id,
            days=30,
        )

        assert len(result) == 1
        assert result[0].user_id == user_id

    @pytest.mark.asyncio
    async def test_get_engagement_by_date(self, repository, mock_session, org_id, sample_user_engagement):
        """Test getting engagement for a specific date."""
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = [sample_user_engagement]
        mock_session.execute.return_value = mock_result

        result = await repository.get_engagement_by_date(
            org_id=org_id,
            date=date.today(),
        )

        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_get_top_engaged_users(self, repository, mock_session, org_id, sample_user_engagement):
        """Test getting top engaged users."""
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = [sample_user_engagement]
        mock_session.execute.return_value = mock_result

        result = await repository.get_top_engaged_users(
            org_id=org_id,
            days=30,
            limit=10,
        )

        assert len(result) <= 10

    @pytest.mark.asyncio
    async def test_get_active_user_count(self, repository, mock_session, org_id):
        """Test getting active user count."""
        mock_result = MagicMock()
        mock_result.scalar.return_value = 25
        mock_session.execute.return_value = mock_result

        result = await repository.get_active_user_count(
            org_id=org_id,
            days=30,
        )

        assert result == 25


class TestDashboardSnapshotRepository:
    """Test DashboardSnapshotRepository implementation."""

    @pytest.fixture
    def mock_session(self):
        """Create a mock database session."""
        session = AsyncMock()
        session.add = MagicMock()
        session.flush = AsyncMock()
        session.refresh = AsyncMock()
        session.execute = AsyncMock()
        session.merge = AsyncMock()
        return session

    @pytest.fixture
    def repository(self, mock_session):
        """Create a DashboardSnapshotRepository with mocked session."""
        return DashboardSnapshotRepository(mock_session)

    @pytest.mark.asyncio
    async def test_upsert_snapshot(self, repository, mock_session, sample_dashboard_snapshot):
        """Test upserting a dashboard snapshot."""
        mock_session.merge.return_value = sample_dashboard_snapshot

        result = await repository.upsert(sample_dashboard_snapshot)

        mock_session.merge.assert_called_once()
        assert result == sample_dashboard_snapshot

    @pytest.mark.asyncio
    async def test_get_valid_snapshot(self, repository, mock_session, org_id, sample_dashboard_snapshot):
        """Test getting a valid snapshot."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_dashboard_snapshot
        mock_session.execute.return_value = mock_result

        result = await repository.get_valid_snapshot(
            org_id=org_id,
            dashboard_type="overview",
        )

        assert result == sample_dashboard_snapshot

    @pytest.mark.asyncio
    async def test_get_valid_snapshot_returns_none_for_expired(self, repository, mock_session, org_id):
        """Test that expired snapshots are not returned."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        result = await repository.get_valid_snapshot(
            org_id=org_id,
            dashboard_type="overview",
        )

        assert result is None

    @pytest.mark.asyncio
    async def test_delete_snapshot(self, repository, mock_session, org_id):
        """Test deleting a snapshot."""
        mock_result = MagicMock()
        mock_result.rowcount = 1
        mock_session.execute.return_value = mock_result

        result = await repository.delete_snapshot(
            org_id=org_id,
            dashboard_type="overview",
        )

        assert result is True

    @pytest.mark.asyncio
    async def test_delete_all_snapshots(self, repository, mock_session, org_id):
        """Test deleting all snapshots for an organization."""
        mock_result = MagicMock()
        mock_result.rowcount = 4
        mock_session.execute.return_value = mock_result

        result = await repository.delete_all_snapshots(org_id=org_id)

        assert result == 4
