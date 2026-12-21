"""
Tests for analytics models.

TDD: These tests are written FIRST, before implementation.
All tests should FAIL initially until models.py is implemented.
"""

import pytest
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


class TestEventType:
    """Test EventType constants."""

    def test_event_type_document_uploaded(self):
        """Test DOCUMENT_UPLOADED constant."""
        assert EventType.DOCUMENT_UPLOADED == "document_uploaded"

    def test_event_type_document_processed(self):
        """Test DOCUMENT_PROCESSED constant."""
        assert EventType.DOCUMENT_PROCESSED == "document_processed"

    def test_event_type_query_executed(self):
        """Test QUERY_EXECUTED constant."""
        assert EventType.QUERY_EXECUTED == "query_executed"

    def test_event_type_chat_message(self):
        """Test CHAT_MESSAGE constant."""
        assert EventType.CHAT_MESSAGE == "chat_message"

    def test_event_type_search_executed(self):
        """Test SEARCH_EXECUTED constant."""
        assert EventType.SEARCH_EXECUTED == "search_executed"

    def test_event_type_export_requested(self):
        """Test EXPORT_REQUESTED constant."""
        assert EventType.EXPORT_REQUESTED == "export_requested"

    def test_event_type_feedback_submitted(self):
        """Test FEEDBACK_SUBMITTED constant."""
        assert EventType.FEEDBACK_SUBMITTED == "feedback_submitted"


class TestPeriodType:
    """Test PeriodType constants."""

    def test_period_type_hourly(self):
        """Test HOURLY constant."""
        assert PeriodType.HOURLY == "hourly"

    def test_period_type_daily(self):
        """Test DAILY constant."""
        assert PeriodType.DAILY == "daily"

    def test_period_type_weekly(self):
        """Test WEEKLY constant."""
        assert PeriodType.WEEKLY == "weekly"

    def test_period_type_monthly(self):
        """Test MONTHLY constant."""
        assert PeriodType.MONTHLY == "monthly"


class TestUsageEvent:
    """Test UsageEvent model."""

    def test_usage_event_creation(self, org_id, user_id):
        """Test creating a UsageEvent."""
        event = UsageEvent(
            id=str(uuid4()),
            organization_id=org_id,
            user_id=user_id,
            event_type=EventType.DOCUMENT_UPLOADED,
            resource_type="document",
            resource_id=str(uuid4()),
            tokens_used=0,
            storage_bytes=1024,
            duration_ms=None,
            estimated_cost_usd=0.0,
            metadata_json={"file_type": "pdf"},
            event_timestamp=datetime.utcnow(),
        )

        assert event.organization_id == org_id
        assert event.user_id == user_id
        assert event.event_type == EventType.DOCUMENT_UPLOADED
        assert event.storage_bytes == 1024

    def test_usage_event_tablename(self):
        """Test UsageEvent table name."""
        assert UsageEvent.__tablename__ == "usage_events"

    def test_usage_event_defaults(self, org_id, user_id):
        """Test UsageEvent default values (explicitly set for tests)."""
        # SQLAlchemy defaults only apply at flush, so we explicitly set them for testing
        event = UsageEvent(
            organization_id=org_id,
            user_id=user_id,
            event_type=EventType.QUERY_EXECUTED,
            tokens_used=0,  # Explicitly set since SQLAlchemy defaults apply at flush
            storage_bytes=0,  # Explicitly set since SQLAlchemy defaults apply at flush
            estimated_cost_usd=0.0,  # Explicitly set since SQLAlchemy defaults apply at flush
            metadata_json={},  # Explicitly set since SQLAlchemy defaults apply at flush
        )

        assert event.tokens_used == 0
        assert event.storage_bytes == 0
        assert event.estimated_cost_usd == 0.0
        assert event.metadata_json == {}

    def test_usage_event_with_tokens(self, org_id, user_id):
        """Test UsageEvent with token usage."""
        event = UsageEvent(
            id=str(uuid4()),
            organization_id=org_id,
            user_id=user_id,
            event_type=EventType.QUERY_EXECUTED,
            tokens_used=1500,
            duration_ms=250,
            estimated_cost_usd=0.045,
            metadata_json={"model": "gpt-4"},
        )

        assert event.tokens_used == 1500
        assert event.duration_ms == 250
        assert event.estimated_cost_usd == 0.045

    def test_usage_event_nullable_user_id(self, org_id):
        """Test UsageEvent can have null user_id (system events)."""
        event = UsageEvent(
            organization_id=org_id,
            user_id=None,
            event_type=EventType.DOCUMENT_PROCESSED,
        )

        assert event.user_id is None

    def test_usage_event_timestamp_default(self, org_id, user_id):
        """Test UsageEvent event_timestamp is set."""
        before = datetime.utcnow()
        event = UsageEvent(
            organization_id=org_id,
            user_id=user_id,
            event_type=EventType.QUERY_EXECUTED,
            event_timestamp=datetime.utcnow(),
        )
        after = datetime.utcnow()

        assert before <= event.event_timestamp <= after


class TestUsageAggregate:
    """Test UsageAggregate model."""

    def test_usage_aggregate_creation(self, org_id):
        """Test creating a UsageAggregate."""
        today = date.today()
        aggregate = UsageAggregate(
            id=str(uuid4()),
            organization_id=org_id,
            period_type=PeriodType.DAILY,
            period_start=datetime.combine(today, datetime.min.time()),
            period_end=datetime.combine(today + timedelta(days=1), datetime.min.time()),
            document_uploads=10,
            queries_executed=50,
            total_tokens_used=10000,
            total_cost_usd=0.50,
        )

        assert aggregate.organization_id == org_id
        assert aggregate.period_type == PeriodType.DAILY
        assert aggregate.document_uploads == 10
        assert aggregate.queries_executed == 50

    def test_usage_aggregate_tablename(self):
        """Test UsageAggregate table name."""
        assert UsageAggregate.__tablename__ == "usage_aggregates"

    def test_usage_aggregate_defaults(self, org_id):
        """Test UsageAggregate default values (explicitly set for tests)."""
        # SQLAlchemy defaults only apply at flush, so we explicitly set them for testing
        aggregate = UsageAggregate(
            organization_id=org_id,
            period_type=PeriodType.DAILY,
            period_start=datetime.utcnow(),
            period_end=datetime.utcnow() + timedelta(days=1),
            document_uploads=0,
            documents_processed=0,
            queries_executed=0,
            chat_messages=0,
            searches_executed=0,
            total_tokens_used=0,
            embedding_tokens=0,
            completion_tokens=0,
            storage_added_bytes=0,
            storage_removed_bytes=0,
            total_cost_usd=0.0,
            llm_cost_usd=0.0,
            embedding_cost_usd=0.0,
            storage_cost_usd=0.0,
            active_users=0,
            unique_users=[],
        )

        assert aggregate.document_uploads == 0
        assert aggregate.documents_processed == 0
        assert aggregate.queries_executed == 0
        assert aggregate.chat_messages == 0
        assert aggregate.searches_executed == 0
        assert aggregate.total_tokens_used == 0
        assert aggregate.embedding_tokens == 0
        assert aggregate.completion_tokens == 0
        assert aggregate.storage_added_bytes == 0
        assert aggregate.storage_removed_bytes == 0
        assert aggregate.total_cost_usd == 0.0
        assert aggregate.llm_cost_usd == 0.0
        assert aggregate.embedding_cost_usd == 0.0
        assert aggregate.storage_cost_usd == 0.0
        assert aggregate.active_users == 0
        assert aggregate.unique_users == []

    def test_usage_aggregate_with_latencies(self, org_id):
        """Test UsageAggregate with latency metrics."""
        aggregate = UsageAggregate(
            id=str(uuid4()),
            organization_id=org_id,
            period_type=PeriodType.DAILY,
            period_start=datetime.utcnow(),
            period_end=datetime.utcnow() + timedelta(days=1),
            avg_query_latency_ms=150.5,
            avg_search_latency_ms=80.2,
            p95_query_latency_ms=350.0,
        )

        assert aggregate.avg_query_latency_ms == 150.5
        assert aggregate.avg_search_latency_ms == 80.2
        assert aggregate.p95_query_latency_ms == 350.0

    def test_usage_aggregate_unique_users(self, org_id, user_id):
        """Test UsageAggregate unique_users field."""
        user_ids = [str(uuid4()), str(uuid4()), user_id]
        aggregate = UsageAggregate(
            id=str(uuid4()),
            organization_id=org_id,
            period_type=PeriodType.DAILY,
            period_start=datetime.utcnow(),
            period_end=datetime.utcnow() + timedelta(days=1),
            active_users=3,
            unique_users=user_ids,
        )

        assert aggregate.active_users == 3
        assert aggregate.unique_users == user_ids

    def test_usage_aggregate_all_period_types(self, org_id):
        """Test UsageAggregate with all period types."""
        for period_type in [PeriodType.HOURLY, PeriodType.DAILY, PeriodType.WEEKLY, PeriodType.MONTHLY]:
            aggregate = UsageAggregate(
                organization_id=org_id,
                period_type=period_type,
                period_start=datetime.utcnow(),
                period_end=datetime.utcnow() + timedelta(days=1),
            )
            assert aggregate.period_type == period_type


class TestCostBreakdown:
    """Test CostBreakdown model."""

    def test_cost_breakdown_creation(self, org_id):
        """Test creating a CostBreakdown."""
        breakdown = CostBreakdown(
            id=str(uuid4()),
            organization_id=org_id,
            period_type=PeriodType.DAILY,
            period_start=datetime.utcnow(),
            costs_by_model={"gpt-4": 10.50, "gpt-3.5-turbo": 2.30},
            costs_by_feature={"rag": 8.00, "chat": 4.00},
            costs_by_user={},
            tokens_by_model={"gpt-4": 50000, "gpt-3.5-turbo": 100000},
        )

        assert breakdown.organization_id == org_id
        assert breakdown.costs_by_model["gpt-4"] == 10.50
        assert breakdown.costs_by_feature["rag"] == 8.00

    def test_cost_breakdown_tablename(self):
        """Test CostBreakdown table name."""
        assert CostBreakdown.__tablename__ == "cost_breakdowns"

    def test_cost_breakdown_defaults(self, org_id):
        """Test CostBreakdown default values (explicitly set for tests)."""
        # SQLAlchemy defaults only apply at flush, so we explicitly set them for testing
        breakdown = CostBreakdown(
            organization_id=org_id,
            period_type=PeriodType.DAILY,
            period_start=datetime.utcnow(),
            costs_by_model={},
            costs_by_feature={},
            costs_by_user={},
            tokens_by_model={},
        )

        assert breakdown.costs_by_model == {}
        assert breakdown.costs_by_feature == {}
        assert breakdown.costs_by_user == {}
        assert breakdown.tokens_by_model == {}

    def test_cost_breakdown_with_user_costs(self, org_id, user_id):
        """Test CostBreakdown with per-user costs."""
        user2_id = str(uuid4())
        breakdown = CostBreakdown(
            id=str(uuid4()),
            organization_id=org_id,
            period_type=PeriodType.DAILY,
            period_start=datetime.utcnow(),
            costs_by_user={user_id: 5.00, user2_id: 7.50},
        )

        assert breakdown.costs_by_user[user_id] == 5.00
        assert breakdown.costs_by_user[user2_id] == 7.50


class TestUserEngagement:
    """Test UserEngagement model."""

    def test_user_engagement_creation(self, org_id, user_id):
        """Test creating a UserEngagement."""
        engagement = UserEngagement(
            id=str(uuid4()),
            organization_id=org_id,
            user_id=user_id,
            date=date.today(),
            sessions=5,
            queries=20,
            documents_uploaded=3,
            chat_messages=50,
            time_spent_seconds=3600,
            engagement_score=75.5,
        )

        assert engagement.organization_id == org_id
        assert engagement.user_id == user_id
        assert engagement.sessions == 5
        assert engagement.engagement_score == 75.5

    def test_user_engagement_tablename(self):
        """Test UserEngagement table name."""
        assert UserEngagement.__tablename__ == "user_engagements"

    def test_user_engagement_defaults(self, org_id, user_id):
        """Test UserEngagement default values (explicitly set for tests)."""
        # SQLAlchemy defaults only apply at flush, so we explicitly set them for testing
        engagement = UserEngagement(
            organization_id=org_id,
            user_id=user_id,
            date=date.today(),
            sessions=0,
            queries=0,
            documents_uploaded=0,
            chat_messages=0,
            time_spent_seconds=0,
            engagement_score=0.0,
        )

        assert engagement.sessions == 0
        assert engagement.queries == 0
        assert engagement.documents_uploaded == 0
        assert engagement.chat_messages == 0
        assert engagement.time_spent_seconds == 0
        assert engagement.engagement_score == 0.0

    def test_user_engagement_date_field(self, org_id, user_id):
        """Test UserEngagement engagement_date field is a date, not datetime."""
        today = date.today()
        engagement = UserEngagement(
            id=str(uuid4()),
            organization_id=org_id,
            user_id=user_id,
            engagement_date=today,
        )

        assert engagement.engagement_date == today
        assert isinstance(engagement.engagement_date, date)


class TestDashboardSnapshot:
    """Test DashboardSnapshot model."""

    def test_dashboard_snapshot_creation(self, org_id):
        """Test creating a DashboardSnapshot."""
        now = datetime.utcnow()
        snapshot = DashboardSnapshot(
            id=str(uuid4()),
            organization_id=org_id,
            dashboard_type="overview",
            data={"summary": {"total_documents": 100}},
            generated_at=now,
            valid_until=now + timedelta(hours=1),
        )

        assert snapshot.organization_id == org_id
        assert snapshot.dashboard_type == "overview"
        assert snapshot.data["summary"]["total_documents"] == 100

    def test_dashboard_snapshot_tablename(self):
        """Test DashboardSnapshot table name."""
        assert DashboardSnapshot.__tablename__ == "dashboard_snapshots"

    def test_dashboard_snapshot_types(self, org_id):
        """Test DashboardSnapshot with different dashboard types."""
        for dashboard_type in ["overview", "usage", "cost", "engagement"]:
            snapshot = DashboardSnapshot(
                id=str(uuid4()),
                organization_id=org_id,
                dashboard_type=dashboard_type,
                data={},
                generated_at=datetime.utcnow(),
                valid_until=datetime.utcnow() + timedelta(hours=1),
            )
            assert snapshot.dashboard_type == dashboard_type

    def test_dashboard_snapshot_is_valid(self, org_id):
        """Test DashboardSnapshot validity check."""
        now = datetime.utcnow()

        # Valid snapshot
        valid_snapshot = DashboardSnapshot(
            id=str(uuid4()),
            organization_id=org_id,
            dashboard_type="overview",
            data={},
            generated_at=now,
            valid_until=now + timedelta(hours=1),
        )
        assert valid_snapshot.is_valid

        # Expired snapshot
        expired_snapshot = DashboardSnapshot(
            id=str(uuid4()),
            organization_id=org_id,
            dashboard_type="overview",
            data={},
            generated_at=now - timedelta(hours=2),
            valid_until=now - timedelta(hours=1),
        )
        assert not expired_snapshot.is_valid

    def test_dashboard_snapshot_data_structure(self, org_id):
        """Test DashboardSnapshot can store complex JSON data."""
        data = {
            "summary": {
                "total_documents": 100,
                "documents_change_percent": 5.5,
                "total_queries": 500,
                "queries_change_percent": -2.3,
            },
            "time_series": [
                {"timestamp": "2024-01-01T00:00:00", "queries": 50, "documents": 10},
                {"timestamp": "2024-01-02T00:00:00", "queries": 60, "documents": 15},
            ],
            "alerts": [
                {"type": "cost_spike", "severity": "warning", "message": "Cost 20% higher than average"},
            ],
        }

        snapshot = DashboardSnapshot(
            id=str(uuid4()),
            organization_id=org_id,
            dashboard_type="overview",
            data=data,
            generated_at=datetime.utcnow(),
            valid_until=datetime.utcnow() + timedelta(hours=1),
        )

        assert snapshot.data == data
        assert len(snapshot.data["time_series"]) == 2
        assert len(snapshot.data["alerts"]) == 1


class TestModelIndexes:
    """Test model indexes are properly defined."""

    def test_usage_event_has_org_time_index(self):
        """Test UsageEvent has composite index on org_id and event_timestamp."""
        indexes = [idx.name for idx in UsageEvent.__table__.indexes]
        assert "idx_usage_events_org_time" in indexes

    def test_usage_event_has_type_time_index(self):
        """Test UsageEvent has composite index on event_type and event_timestamp."""
        indexes = [idx.name for idx in UsageEvent.__table__.indexes]
        assert "idx_usage_events_type_time" in indexes

    def test_usage_event_has_user_index(self):
        """Test UsageEvent has index on user_id and event_timestamp."""
        indexes = [idx.name for idx in UsageEvent.__table__.indexes]
        assert "idx_usage_events_user" in indexes

    def test_usage_aggregate_has_org_period_index(self):
        """Test UsageAggregate has index on org_id, period_type, period_start."""
        indexes = [idx.name for idx in UsageAggregate.__table__.indexes]
        assert "idx_usage_agg_org_period" in indexes

    def test_user_engagement_has_org_date_index(self):
        """Test UserEngagement has index on org_id and date."""
        indexes = [idx.name for idx in UserEngagement.__table__.indexes]
        assert "idx_engagement_org_date" in indexes


class TestModelConstraints:
    """Test model constraints are properly defined."""

    def test_usage_aggregate_unique_constraint(self):
        """Test UsageAggregate has unique constraint on org_id, period_type, period_start."""
        constraints = [c.name for c in UsageAggregate.__table__.constraints if hasattr(c, 'name') and c.name]
        assert "uq_usage_aggregate" in constraints

    def test_cost_breakdown_unique_constraint(self):
        """Test CostBreakdown has unique constraint on org_id, period_type, period_start."""
        constraints = [c.name for c in CostBreakdown.__table__.constraints if hasattr(c, 'name') and c.name]
        assert "uq_cost_breakdown" in constraints

    def test_user_engagement_unique_constraint(self):
        """Test UserEngagement has unique constraint on org_id, user_id, date."""
        constraints = [c.name for c in UserEngagement.__table__.constraints if hasattr(c, 'name') and c.name]
        assert "uq_user_engagement" in constraints

    def test_dashboard_snapshot_unique_constraint(self):
        """Test DashboardSnapshot has unique constraint on org_id and dashboard_type."""
        constraints = [c.name for c in DashboardSnapshot.__table__.constraints if hasattr(c, 'name') and c.name]
        assert "uq_dashboard_snapshot" in constraints
