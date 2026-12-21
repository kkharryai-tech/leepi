"""
Analytics module for Leepi.ai.

Provides usage tracking, cost tracking, aggregations, and reporting.
"""

from app.observability.analytics.models import (
    UsageEvent,
    UsageAggregate,
    CostBreakdown,
    UserEngagement,
    DashboardSnapshot,
    PeriodType,
    EventType,
)
from app.observability.analytics.service import AnalyticsService, IAnalyticsService
from app.observability.analytics.router import router

__all__ = [
    # Models
    "UsageEvent",
    "UsageAggregate",
    "CostBreakdown",
    "UserEngagement",
    "DashboardSnapshot",
    "PeriodType",
    "EventType",
    # Service
    "AnalyticsService",
    "IAnalyticsService",
    # Router
    "router",
]
