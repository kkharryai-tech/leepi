"""
Dependency injection for analytics module.

Provides FastAPI dependencies for injecting services and repositories.
"""

from fastapi import Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database.connection import get_db
from app.identity.auth.dependencies import get_current_user as get_auth_user
from app.identity.users.models import User
from app.identity.tenants.models import Organization, Membership

from app.observability.analytics.repository import (
    UsageEventRepository,
    UsageAggregateRepository,
    CostBreakdownRepository,
    UserEngagementRepository,
    DashboardSnapshotRepository,
)
from app.observability.analytics.service import AnalyticsService
from app.observability.analytics.collectors import (
    UsageCollector,
    CostCollector,
    PerformanceCollector,
)


# =============================================================================
# Repository Dependencies
# =============================================================================


def get_event_repository(
    db: AsyncSession = Depends(get_db),
) -> UsageEventRepository:
    """Get the usage event repository."""
    return UsageEventRepository(db)


def get_aggregate_repository(
    db: AsyncSession = Depends(get_db),
) -> UsageAggregateRepository:
    """Get the usage aggregate repository."""
    return UsageAggregateRepository(db)


def get_cost_repository(
    db: AsyncSession = Depends(get_db),
) -> CostBreakdownRepository:
    """Get the cost breakdown repository."""
    return CostBreakdownRepository(db)


def get_engagement_repository(
    db: AsyncSession = Depends(get_db),
) -> UserEngagementRepository:
    """Get the user engagement repository."""
    return UserEngagementRepository(db)


def get_snapshot_repository(
    db: AsyncSession = Depends(get_db),
) -> DashboardSnapshotRepository:
    """Get the dashboard snapshot repository."""
    return DashboardSnapshotRepository(db)


# =============================================================================
# Collector Dependencies
# =============================================================================


def get_usage_collector(
    event_repo: UsageEventRepository = Depends(get_event_repository),
) -> UsageCollector:
    """Get the usage collector."""
    return UsageCollector(event_repo=event_repo)


def get_cost_collector(
    event_repo: UsageEventRepository = Depends(get_event_repository),
    cost_repo: CostBreakdownRepository = Depends(get_cost_repository),
) -> CostCollector:
    """Get the cost collector."""
    return CostCollector(event_repo=event_repo, cost_repo=cost_repo)


def get_performance_collector(
    event_repo: UsageEventRepository = Depends(get_event_repository),
) -> PerformanceCollector:
    """Get the performance collector."""
    return PerformanceCollector(event_repo=event_repo)


# =============================================================================
# Service Dependencies
# =============================================================================


def get_analytics_service(
    event_repo: UsageEventRepository = Depends(get_event_repository),
    aggregate_repo: UsageAggregateRepository = Depends(get_aggregate_repository),
    cost_repo: CostBreakdownRepository = Depends(get_cost_repository),
    engagement_repo: UserEngagementRepository = Depends(get_engagement_repository),
    snapshot_repo: DashboardSnapshotRepository = Depends(get_snapshot_repository),
) -> AnalyticsService:
    """Get the analytics service with all dependencies injected."""
    return AnalyticsService(
        event_repo=event_repo,
        aggregate_repo=aggregate_repo,
        cost_repo=cost_repo,
        engagement_repo=engagement_repo,
        snapshot_repo=snapshot_repo,
    )


# =============================================================================
# Auth Context (JWT-based)
# =============================================================================


class CurrentUser:
    """Current authenticated user context."""

    def __init__(self, user_id: str, org_id: str):
        self.user_id = user_id
        self.org_id = org_id


async def get_current_user(
    user: User = Depends(get_auth_user),
    db: AsyncSession = Depends(get_db),
) -> CurrentUser:
    """Get current user context from JWT auth."""
    org_id = user.current_org_id

    if not org_id:
        result = await db.execute(
            select(Organization.id)
            .join(Membership, Membership.org_id == Organization.id)
            .where(Membership.user_id == user.id)
            .limit(1)
        )
        org_id = result.scalar_one_or_none()

    if not org_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User has no organization membership",
        )

    return CurrentUser(user_id=str(user.id), org_id=str(org_id))
