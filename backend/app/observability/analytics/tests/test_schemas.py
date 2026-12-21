"""
Tests for analytics schemas.

TDD: These tests are written FIRST, before implementation.
All tests should FAIL initially until schemas.py is implemented.
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4
from pydantic import ValidationError as PydanticValidationError

from app.observability.analytics.schemas import (
    # Request schemas
    TrackEventRequest,
    TrackEventBatchRequest,
    UsageQueryRequest,
    CostQueryRequest,
    ExportRequest,
    DashboardRequest,
    # Response schemas
    UsageDataPoint,
    UserUsageStats,
    UsageStatsResponse,
    CostDataPoint,
    UserCostStats,
    CostStatsResponse,
    EngagementDataPoint,
    UserEngagementStats,
    EngagementStatsResponse,
    DashboardSummary,
    RecentDocument,
    RecentQuery,
    AnalyticsAlert,
    OverviewDashboardResponse,
    UsageDashboardResponse,
    CostDashboardResponse,
    EngagementDashboardResponse,
    ExportResponse,
    # Enums
    GranularityEnum,
    BreakdownByEnum,
    ExportFormatEnum,
    ReportTypeEnum,
    DashboardTypeEnum,
    TimeRangeEnum,
    AlertTypeEnum,
    AlertSeverityEnum,
)


class TestGranularityEnum:
    """Test GranularityEnum values."""

    def test_granularity_hourly(self):
        """Test hourly granularity."""
        assert GranularityEnum.HOURLY == "hourly"

    def test_granularity_daily(self):
        """Test daily granularity."""
        assert GranularityEnum.DAILY == "daily"

    def test_granularity_weekly(self):
        """Test weekly granularity."""
        assert GranularityEnum.WEEKLY == "weekly"

    def test_granularity_monthly(self):
        """Test monthly granularity."""
        assert GranularityEnum.MONTHLY == "monthly"


class TestTrackEventRequest:
    """Test TrackEventRequest schema."""

    def test_track_event_request_valid(self):
        """Test valid TrackEventRequest."""
        request = TrackEventRequest(
            event_type="document_uploaded",
            resource_type="document",
            resource_id=str(uuid4()),
            tokens_used=0,
            storage_bytes=1024,
            metadata={"file_type": "pdf"},
        )

        assert request.event_type == "document_uploaded"
        assert request.storage_bytes == 1024

    def test_track_event_request_defaults(self):
        """Test TrackEventRequest defaults."""
        request = TrackEventRequest(event_type="query_executed")

        assert request.resource_type is None
        assert request.resource_id is None
        assert request.tokens_used == 0
        assert request.storage_bytes == 0
        assert request.duration_ms is None
        assert request.metadata == {}

    def test_track_event_request_event_type_required(self):
        """Test that event_type is required."""
        with pytest.raises(PydanticValidationError):
            TrackEventRequest()

    def test_track_event_request_event_type_min_length(self):
        """Test that event_type has minimum length."""
        with pytest.raises(PydanticValidationError):
            TrackEventRequest(event_type="")

    def test_track_event_request_event_type_max_length(self):
        """Test that event_type has maximum length."""
        with pytest.raises(PydanticValidationError):
            TrackEventRequest(event_type="x" * 101)


class TestTrackEventBatchRequest:
    """Test TrackEventBatchRequest schema."""

    def test_track_event_batch_valid(self):
        """Test valid TrackEventBatchRequest."""
        events = [
            TrackEventRequest(event_type="document_uploaded"),
            TrackEventRequest(event_type="query_executed", tokens_used=500),
        ]
        request = TrackEventBatchRequest(events=events)

        assert len(request.events) == 2

    def test_track_event_batch_empty(self):
        """Test that empty batch is rejected."""
        with pytest.raises(PydanticValidationError):
            TrackEventBatchRequest(events=[])


class TestUsageQueryRequest:
    """Test UsageQueryRequest schema."""

    def test_usage_query_request_valid(self):
        """Test valid UsageQueryRequest."""
        now = datetime.utcnow()
        request = UsageQueryRequest(
            start_date=now - timedelta(days=7),
            end_date=now,
            granularity=GranularityEnum.DAILY,
        )

        assert request.granularity == GranularityEnum.DAILY

    def test_usage_query_request_defaults(self):
        """Test UsageQueryRequest defaults."""
        now = datetime.utcnow()
        request = UsageQueryRequest(
            start_date=now - timedelta(days=7),
            end_date=now,
        )

        assert request.granularity == GranularityEnum.DAILY
        assert request.event_types is None
        assert request.user_ids is None
        assert request.group_by is None

    def test_usage_query_request_with_filters(self):
        """Test UsageQueryRequest with filters."""
        now = datetime.utcnow()
        user_ids = [str(uuid4()), str(uuid4())]
        request = UsageQueryRequest(
            start_date=now - timedelta(days=7),
            end_date=now,
            granularity=GranularityEnum.HOURLY,
            event_types=["document_uploaded", "query_executed"],
            user_ids=user_ids,
            group_by=["user", "event_type"],
        )

        assert len(request.event_types) == 2
        assert len(request.user_ids) == 2
        assert "user" in request.group_by

    def test_usage_query_request_invalid_date_range(self):
        """Test that end_date must be after start_date."""
        now = datetime.utcnow()
        with pytest.raises(PydanticValidationError):
            UsageQueryRequest(
                start_date=now,
                end_date=now - timedelta(days=7),
            )


class TestCostQueryRequest:
    """Test CostQueryRequest schema."""

    def test_cost_query_request_valid(self):
        """Test valid CostQueryRequest."""
        now = datetime.utcnow()
        request = CostQueryRequest(
            start_date=now - timedelta(days=30),
            end_date=now,
            granularity=GranularityEnum.DAILY,
            breakdown_by=BreakdownByEnum.MODEL,
        )

        assert request.breakdown_by == BreakdownByEnum.MODEL

    def test_cost_query_request_defaults(self):
        """Test CostQueryRequest defaults."""
        now = datetime.utcnow()
        request = CostQueryRequest(
            start_date=now - timedelta(days=30),
            end_date=now,
        )

        assert request.granularity == GranularityEnum.DAILY
        assert request.breakdown_by is None

    def test_cost_query_request_breakdown_options(self):
        """Test CostQueryRequest breakdown options."""
        now = datetime.utcnow()

        for breakdown in [BreakdownByEnum.MODEL, BreakdownByEnum.FEATURE, BreakdownByEnum.USER]:
            request = CostQueryRequest(
                start_date=now - timedelta(days=30),
                end_date=now,
                breakdown_by=breakdown,
            )
            assert request.breakdown_by == breakdown


class TestExportRequest:
    """Test ExportRequest schema."""

    def test_export_request_valid(self):
        """Test valid ExportRequest."""
        now = datetime.utcnow()
        request = ExportRequest(
            format=ExportFormatEnum.CSV,
            report_type=ReportTypeEnum.USAGE,
            start_date=now - timedelta(days=30),
            end_date=now,
        )

        assert request.format == ExportFormatEnum.CSV
        assert request.report_type == ReportTypeEnum.USAGE

    def test_export_request_defaults(self):
        """Test ExportRequest defaults."""
        now = datetime.utcnow()
        request = ExportRequest(
            format=ExportFormatEnum.JSON,
            report_type=ReportTypeEnum.COST,
            start_date=now - timedelta(days=30),
            end_date=now,
        )

        assert request.include_details is False

    def test_export_request_formats(self):
        """Test ExportRequest format options."""
        now = datetime.utcnow()

        for format_type in [ExportFormatEnum.CSV, ExportFormatEnum.JSON, ExportFormatEnum.PDF]:
            request = ExportRequest(
                format=format_type,
                report_type=ReportTypeEnum.USAGE,
                start_date=now - timedelta(days=30),
                end_date=now,
            )
            assert request.format == format_type

    def test_export_request_report_types(self):
        """Test ExportRequest report type options."""
        now = datetime.utcnow()

        for report_type in [ReportTypeEnum.USAGE, ReportTypeEnum.COST, ReportTypeEnum.ENGAGEMENT, ReportTypeEnum.SUMMARY]:
            request = ExportRequest(
                format=ExportFormatEnum.CSV,
                report_type=report_type,
                start_date=now - timedelta(days=30),
                end_date=now,
            )
            assert request.report_type == report_type


class TestDashboardRequest:
    """Test DashboardRequest schema."""

    def test_dashboard_request_valid(self):
        """Test valid DashboardRequest."""
        request = DashboardRequest(
            dashboard_type=DashboardTypeEnum.OVERVIEW,
            time_range=TimeRangeEnum.THIRTY_DAYS,
        )

        assert request.dashboard_type == DashboardTypeEnum.OVERVIEW
        assert request.time_range == TimeRangeEnum.THIRTY_DAYS

    def test_dashboard_request_defaults(self):
        """Test DashboardRequest defaults."""
        request = DashboardRequest(dashboard_type=DashboardTypeEnum.USAGE)

        assert request.time_range == TimeRangeEnum.THIRTY_DAYS
        assert request.refresh is False

    def test_dashboard_request_types(self):
        """Test DashboardRequest dashboard type options."""
        for dashboard_type in [DashboardTypeEnum.OVERVIEW, DashboardTypeEnum.USAGE, DashboardTypeEnum.COST, DashboardTypeEnum.ENGAGEMENT]:
            request = DashboardRequest(dashboard_type=dashboard_type)
            assert request.dashboard_type == dashboard_type

    def test_dashboard_request_time_ranges(self):
        """Test DashboardRequest time range options."""
        for time_range in [TimeRangeEnum.TWENTY_FOUR_HOURS, TimeRangeEnum.SEVEN_DAYS, TimeRangeEnum.THIRTY_DAYS, TimeRangeEnum.NINETY_DAYS, TimeRangeEnum.ONE_YEAR]:
            request = DashboardRequest(
                dashboard_type=DashboardTypeEnum.OVERVIEW,
                time_range=time_range,
            )
            assert request.time_range == time_range


class TestUsageDataPoint:
    """Test UsageDataPoint schema."""

    def test_usage_data_point_valid(self):
        """Test valid UsageDataPoint."""
        point = UsageDataPoint(
            timestamp=datetime.utcnow(),
            queries=50,
            documents=10,
            messages=100,
            tokens=5000,
        )

        assert point.queries == 50
        assert point.documents == 10


class TestUserUsageStats:
    """Test UserUsageStats schema."""

    def test_user_usage_stats_valid(self):
        """Test valid UserUsageStats."""
        stats = UserUsageStats(
            user_id=str(uuid4()),
            user_email="user@example.com",
            queries=50,
            documents=10,
            messages=100,
            tokens=5000,
        )

        assert stats.queries == 50
        assert stats.user_email == "user@example.com"


class TestUsageStatsResponse:
    """Test UsageStatsResponse schema."""

    def test_usage_stats_response_valid(self):
        """Test valid UsageStatsResponse."""
        now = datetime.utcnow()
        response = UsageStatsResponse(
            period="30d",
            start_date=now - timedelta(days=30),
            end_date=now,
            total_queries=500,
            total_documents=100,
            total_messages=1000,
            total_searches=200,
            total_tokens=50000,
            time_series=[
                UsageDataPoint(
                    timestamp=now,
                    queries=50,
                    documents=10,
                    messages=100,
                    tokens=5000,
                )
            ],
            by_event_type={"query_executed": 500, "document_uploaded": 100},
        )

        assert response.total_queries == 500
        assert len(response.time_series) == 1

    def test_usage_stats_response_optional_user_breakdown(self):
        """Test UsageStatsResponse optional user breakdown."""
        now = datetime.utcnow()
        response = UsageStatsResponse(
            period="30d",
            start_date=now - timedelta(days=30),
            end_date=now,
            total_queries=500,
            total_documents=100,
            total_messages=1000,
            total_searches=200,
            total_tokens=50000,
            time_series=[],
            by_event_type={},
            by_user=[
                UserUsageStats(
                    user_id=str(uuid4()),
                    user_email="user@example.com",
                    queries=50,
                    documents=10,
                    messages=100,
                    tokens=5000,
                )
            ],
        )

        assert response.by_user is not None
        assert len(response.by_user) == 1


class TestCostDataPoint:
    """Test CostDataPoint schema."""

    def test_cost_data_point_valid(self):
        """Test valid CostDataPoint."""
        point = CostDataPoint(
            timestamp=datetime.utcnow(),
            total_cost=10.50,
            llm_cost=8.00,
            embedding_cost=2.50,
        )

        assert point.total_cost == 10.50
        assert point.llm_cost == 8.00


class TestUserCostStats:
    """Test UserCostStats schema."""

    def test_user_cost_stats_valid(self):
        """Test valid UserCostStats."""
        stats = UserCostStats(
            user_id=str(uuid4()),
            user_email="user@example.com",
            total_cost=25.50,
            queries=100,
        )

        assert stats.total_cost == 25.50
        assert stats.queries == 100


class TestCostStatsResponse:
    """Test CostStatsResponse schema."""

    def test_cost_stats_response_valid(self):
        """Test valid CostStatsResponse."""
        now = datetime.utcnow()
        response = CostStatsResponse(
            period="30d",
            start_date=now - timedelta(days=30),
            end_date=now,
            total_cost_usd=150.00,
            llm_cost_usd=120.00,
            embedding_cost_usd=20.00,
            storage_cost_usd=10.00,
            time_series=[
                CostDataPoint(
                    timestamp=now,
                    total_cost=5.00,
                    llm_cost=4.00,
                    embedding_cost=1.00,
                )
            ],
            by_model={"gpt-4": 100.00, "gpt-3.5-turbo": 20.00},
            by_feature={"rag": 80.00, "chat": 40.00, "search": 10.00},
            projected_monthly_cost=180.00,
            cost_trend_percent=5.5,
        )

        assert response.total_cost_usd == 150.00
        assert response.projected_monthly_cost == 180.00


class TestEngagementDataPoint:
    """Test EngagementDataPoint schema."""

    def test_engagement_data_point_valid(self):
        """Test valid EngagementDataPoint."""
        point = EngagementDataPoint(
            timestamp=datetime.utcnow(),
            active_users=50,
            sessions=100,
            avg_session_duration_seconds=600,
        )

        assert point.active_users == 50
        assert point.sessions == 100


class TestUserEngagementStats:
    """Test UserEngagementStats schema."""

    def test_user_engagement_stats_valid(self):
        """Test valid UserEngagementStats."""
        stats = UserEngagementStats(
            user_id=str(uuid4()),
            user_email="user@example.com",
            engagement_score=85.5,
            sessions=20,
            queries=100,
            time_spent_hours=10.5,
        )

        assert stats.engagement_score == 85.5
        assert stats.time_spent_hours == 10.5


class TestEngagementStatsResponse:
    """Test EngagementStatsResponse schema."""

    def test_engagement_stats_response_valid(self):
        """Test valid EngagementStatsResponse."""
        response = EngagementStatsResponse(
            period="30d",
            total_active_users=100,
            daily_active_users=25.5,
            weekly_active_users=60,
            monthly_active_users=100,
            retention_rate=0.85,
            churn_rate=0.15,
            top_users=[
                UserEngagementStats(
                    user_id=str(uuid4()),
                    user_email="user@example.com",
                    engagement_score=95.0,
                    sessions=50,
                    queries=200,
                    time_spent_hours=20.0,
                )
            ],
            engagement_trend=[
                EngagementDataPoint(
                    timestamp=datetime.utcnow(),
                    active_users=50,
                    sessions=100,
                    avg_session_duration_seconds=600,
                )
            ],
        )

        assert response.total_active_users == 100
        assert response.retention_rate == 0.85


class TestDashboardSummary:
    """Test DashboardSummary schema."""

    def test_dashboard_summary_valid(self):
        """Test valid DashboardSummary."""
        summary = DashboardSummary(
            total_documents=100,
            documents_change_percent=5.5,
            total_queries=500,
            queries_change_percent=-2.3,
            total_cost_usd=150.00,
            cost_change_percent=10.0,
            active_users=25,
            users_change_percent=15.0,
        )

        assert summary.total_documents == 100
        assert summary.documents_change_percent == 5.5


class TestAnalyticsAlert:
    """Test AnalyticsAlert schema."""

    def test_analytics_alert_valid(self):
        """Test valid AnalyticsAlert."""
        alert = AnalyticsAlert(
            type=AlertTypeEnum.COST_SPIKE,
            severity=AlertSeverityEnum.WARNING,
            title="Cost Alert",
            message="Cost is 20% higher than average",
            value=120.00,
            threshold=100.00,
        )

        assert alert.type == AlertTypeEnum.COST_SPIKE
        assert alert.severity == AlertSeverityEnum.WARNING

    def test_analytics_alert_types(self):
        """Test AnalyticsAlert type options."""
        for alert_type in [AlertTypeEnum.COST_SPIKE, AlertTypeEnum.USAGE_LIMIT, AlertTypeEnum.ANOMALY]:
            alert = AnalyticsAlert(
                type=alert_type,
                severity=AlertSeverityEnum.INFO,
                title="Test Alert",
                message="Test message",
            )
            assert alert.type == alert_type

    def test_analytics_alert_severities(self):
        """Test AnalyticsAlert severity options."""
        for severity in [AlertSeverityEnum.INFO, AlertSeverityEnum.WARNING, AlertSeverityEnum.CRITICAL]:
            alert = AnalyticsAlert(
                type=AlertTypeEnum.COST_SPIKE,
                severity=severity,
                title="Test Alert",
                message="Test message",
            )
            assert alert.severity == severity


class TestOverviewDashboardResponse:
    """Test OverviewDashboardResponse schema."""

    def test_overview_dashboard_response_valid(self):
        """Test valid OverviewDashboardResponse."""
        now = datetime.utcnow()
        response = OverviewDashboardResponse(
            generated_at=now,
            time_range=TimeRangeEnum.THIRTY_DAYS,
            summary=DashboardSummary(
                total_documents=100,
                documents_change_percent=5.5,
                total_queries=500,
                queries_change_percent=-2.3,
                total_cost_usd=150.00,
                cost_change_percent=10.0,
                active_users=25,
                users_change_percent=15.0,
            ),
            usage_chart=[],
            cost_chart=[],
            engagement_chart=[],
            recent_documents=[],
            recent_queries=[],
            alerts=[],
        )

        assert response.time_range == TimeRangeEnum.THIRTY_DAYS


class TestExportResponse:
    """Test ExportResponse schema."""

    def test_export_response_valid(self):
        """Test valid ExportResponse."""
        response = ExportResponse(
            export_id=str(uuid4()),
            format=ExportFormatEnum.CSV,
            report_type=ReportTypeEnum.USAGE,
            download_url="https://example.com/export/abc123.csv",
            expires_at=datetime.utcnow() + timedelta(hours=24),
            file_size_bytes=1024 * 1024,
        )

        assert response.format == ExportFormatEnum.CSV
        assert response.file_size_bytes == 1024 * 1024


class TestRecentDocument:
    """Test RecentDocument schema."""

    def test_recent_document_valid(self):
        """Test valid RecentDocument."""
        doc = RecentDocument(
            document_id=str(uuid4()),
            title="Test Document",
            file_type="pdf",
            uploaded_at=datetime.utcnow(),
            uploaded_by="user@example.com",
        )

        assert doc.title == "Test Document"
        assert doc.file_type == "pdf"


class TestRecentQuery:
    """Test RecentQuery schema."""

    def test_recent_query_valid(self):
        """Test valid RecentQuery."""
        query = RecentQuery(
            query_id=str(uuid4()),
            query_text="What is the meaning of life?",
            executed_at=datetime.utcnow(),
            executed_by="user@example.com",
            tokens_used=500,
            latency_ms=250,
        )

        assert query.tokens_used == 500
        assert query.latency_ms == 250
