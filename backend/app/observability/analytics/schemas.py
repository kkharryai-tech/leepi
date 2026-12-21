"""
Pydantic schemas for the analytics module.

Request and response schemas for:
- Event tracking
- Usage queries
- Cost queries
- Dashboard data
- Data export
"""

from datetime import datetime
from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, field_validator, model_validator


# =============================================================================
# Enums
# =============================================================================


class GranularityEnum(str, Enum):
    """Granularity options for time-series data."""

    HOURLY = "hourly"
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"


class BreakdownByEnum(str, Enum):
    """Breakdown options for cost analysis."""

    MODEL = "model"
    FEATURE = "feature"
    USER = "user"


class ExportFormatEnum(str, Enum):
    """Export format options."""

    CSV = "csv"
    JSON = "json"
    PDF = "pdf"


class ReportTypeEnum(str, Enum):
    """Report type options."""

    USAGE = "usage"
    COST = "cost"
    ENGAGEMENT = "engagement"
    SUMMARY = "summary"


class DashboardTypeEnum(str, Enum):
    """Dashboard type options."""

    OVERVIEW = "overview"
    USAGE = "usage"
    COST = "cost"
    ENGAGEMENT = "engagement"


class TimeRangeEnum(str, Enum):
    """Time range options for dashboards."""

    TWENTY_FOUR_HOURS = "24h"
    SEVEN_DAYS = "7d"
    THIRTY_DAYS = "30d"
    NINETY_DAYS = "90d"
    ONE_YEAR = "1y"


class AlertTypeEnum(str, Enum):
    """Alert type options."""

    COST_SPIKE = "cost_spike"
    USAGE_LIMIT = "usage_limit"
    ANOMALY = "anomaly"


class AlertSeverityEnum(str, Enum):
    """Alert severity options."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


# =============================================================================
# Request Schemas
# =============================================================================


class TrackEventRequest(BaseModel):
    """Request schema for tracking a usage event."""

    event_type: str = Field(..., min_length=1, max_length=100)
    resource_type: Optional[str] = None
    resource_id: Optional[str] = None
    tokens_used: int = 0
    storage_bytes: int = 0
    duration_ms: Optional[int] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TrackEventBatchRequest(BaseModel):
    """Request schema for tracking multiple usage events."""

    events: List[TrackEventRequest] = Field(..., min_length=1)


class UsageQueryRequest(BaseModel):
    """Request schema for querying usage data."""

    start_date: datetime
    end_date: datetime
    granularity: GranularityEnum = GranularityEnum.DAILY
    event_types: Optional[List[str]] = None
    user_ids: Optional[List[str]] = None
    group_by: Optional[List[str]] = None

    @model_validator(mode="after")
    def validate_date_range(self) -> "UsageQueryRequest":
        """Validate that end_date is after start_date."""
        if self.end_date <= self.start_date:
            raise ValueError("end_date must be after start_date")
        return self


class CostQueryRequest(BaseModel):
    """Request schema for querying cost data."""

    start_date: datetime
    end_date: datetime
    granularity: GranularityEnum = GranularityEnum.DAILY
    breakdown_by: Optional[BreakdownByEnum] = None

    @model_validator(mode="after")
    def validate_date_range(self) -> "CostQueryRequest":
        """Validate that end_date is after start_date."""
        if self.end_date <= self.start_date:
            raise ValueError("end_date must be after start_date")
        return self


class ExportRequest(BaseModel):
    """Request schema for exporting analytics data."""

    format: ExportFormatEnum
    report_type: ReportTypeEnum
    start_date: datetime
    end_date: datetime
    include_details: bool = False

    @model_validator(mode="after")
    def validate_date_range(self) -> "ExportRequest":
        """Validate that end_date is after start_date."""
        if self.end_date <= self.start_date:
            raise ValueError("end_date must be after start_date")
        return self


class DashboardRequest(BaseModel):
    """Request schema for dashboard data."""

    dashboard_type: DashboardTypeEnum
    time_range: TimeRangeEnum = TimeRangeEnum.THIRTY_DAYS
    refresh: bool = False


# =============================================================================
# Response Schemas - Data Points
# =============================================================================


class UsageDataPoint(BaseModel):
    """Usage data point for time-series charts."""

    timestamp: datetime
    queries: int
    documents: int
    messages: int
    tokens: int


class CostDataPoint(BaseModel):
    """Cost data point for time-series charts."""

    timestamp: datetime
    total_cost: float
    llm_cost: float
    embedding_cost: float


class EngagementDataPoint(BaseModel):
    """Engagement data point for time-series charts."""

    timestamp: datetime
    active_users: int
    sessions: int
    avg_session_duration_seconds: int


# =============================================================================
# Response Schemas - User Stats
# =============================================================================


class UserUsageStats(BaseModel):
    """Usage statistics for a user."""

    user_id: str
    user_email: str
    queries: int
    documents: int
    messages: int
    tokens: int


class UserCostStats(BaseModel):
    """Cost statistics for a user."""

    user_id: str
    user_email: str
    total_cost: float
    queries: int


class UserEngagementStats(BaseModel):
    """Engagement statistics for a user."""

    user_id: str
    user_email: str
    engagement_score: float
    sessions: int
    queries: int
    time_spent_hours: float


# =============================================================================
# Response Schemas - Aggregated Stats
# =============================================================================


class UsageStatsResponse(BaseModel):
    """Response schema for usage statistics."""

    period: str
    start_date: datetime
    end_date: datetime

    # Totals
    total_queries: int
    total_documents: int
    total_messages: int
    total_searches: int
    total_tokens: int

    # Time series
    time_series: List[UsageDataPoint]

    # Breakdown
    by_event_type: Dict[str, int]
    by_user: Optional[List[UserUsageStats]] = None


class CostStatsResponse(BaseModel):
    """Response schema for cost statistics."""

    period: str
    start_date: datetime
    end_date: datetime

    # Totals
    total_cost_usd: float
    llm_cost_usd: float
    embedding_cost_usd: float
    storage_cost_usd: float

    # Time series
    time_series: List[CostDataPoint]

    # Breakdown
    by_model: Dict[str, float]
    by_feature: Dict[str, float]
    by_user: Optional[List[UserCostStats]] = None

    # Projections
    projected_monthly_cost: float
    cost_trend_percent: float


class EngagementStatsResponse(BaseModel):
    """Response schema for engagement statistics."""

    period: str

    # Overall
    total_active_users: int
    daily_active_users: float
    weekly_active_users: int
    monthly_active_users: int

    # Retention
    retention_rate: float
    churn_rate: float

    # Top users
    top_users: List[UserEngagementStats]

    # Trends
    engagement_trend: List[EngagementDataPoint]


# =============================================================================
# Response Schemas - Dashboard
# =============================================================================


class DashboardSummary(BaseModel):
    """Summary cards for dashboard."""

    total_documents: int
    documents_change_percent: float
    total_queries: int
    queries_change_percent: float
    total_cost_usd: float
    cost_change_percent: float
    active_users: int
    users_change_percent: float


class RecentDocument(BaseModel):
    """Recent document for dashboard."""

    document_id: str
    title: str
    file_type: str
    uploaded_at: datetime
    uploaded_by: str


class RecentQuery(BaseModel):
    """Recent query for dashboard."""

    query_id: str
    query_text: str
    executed_at: datetime
    executed_by: str
    tokens_used: int
    latency_ms: int


class AnalyticsAlert(BaseModel):
    """Analytics alert."""

    type: AlertTypeEnum
    severity: AlertSeverityEnum
    title: str
    message: str
    value: Optional[float] = None
    threshold: Optional[float] = None


class OverviewDashboardResponse(BaseModel):
    """Response schema for overview dashboard."""

    generated_at: datetime
    time_range: TimeRangeEnum

    # Summary cards
    summary: DashboardSummary

    # Charts data
    usage_chart: List[UsageDataPoint]
    cost_chart: List[CostDataPoint]
    engagement_chart: List[EngagementDataPoint]

    # Recent activity
    recent_documents: List[RecentDocument]
    recent_queries: List[RecentQuery]

    # Alerts
    alerts: List[AnalyticsAlert]


class UsageDashboardResponse(BaseModel):
    """Response schema for usage dashboard."""

    generated_at: datetime
    time_range: TimeRangeEnum

    # Overall stats
    total_queries: int
    total_documents: int
    total_messages: int
    total_tokens: int

    # Charts
    usage_over_time: List[UsageDataPoint]
    by_event_type: Dict[str, int]
    by_user: List[UserUsageStats]

    # Performance
    avg_query_latency_ms: float
    avg_search_latency_ms: float
    p95_query_latency_ms: float


class CostDashboardResponse(BaseModel):
    """Response schema for cost dashboard."""

    generated_at: datetime
    time_range: TimeRangeEnum

    # Overall stats
    total_cost_usd: float
    llm_cost_usd: float
    embedding_cost_usd: float
    storage_cost_usd: float

    # Charts
    cost_over_time: List[CostDataPoint]
    by_model: Dict[str, float]
    by_feature: Dict[str, float]
    by_user: List[UserCostStats]

    # Projections
    projected_monthly_cost: float
    cost_trend_percent: float
    budget_remaining_usd: Optional[float] = None


class EngagementDashboardResponse(BaseModel):
    """Response schema for engagement dashboard."""

    generated_at: datetime
    time_range: TimeRangeEnum

    # Overall stats
    total_active_users: int
    daily_active_users: float
    weekly_active_users: int
    monthly_active_users: int

    # Retention
    retention_rate: float
    churn_rate: float

    # Charts
    engagement_over_time: List[EngagementDataPoint]
    top_users: List[UserEngagementStats]


class ExportResponse(BaseModel):
    """Response schema for export request."""

    export_id: str
    format: ExportFormatEnum
    report_type: ReportTypeEnum
    download_url: str
    expires_at: datetime
    file_size_bytes: int


# =============================================================================
# Message Response
# =============================================================================


class MessageResponse(BaseModel):
    """Generic message response."""

    message: str
