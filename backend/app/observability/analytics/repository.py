"""
Repository layer for analytics module.

Provides data access methods for analytics-related models.
All database operations are isolated here for testability.
"""

from datetime import datetime, date, timedelta
from typing import Optional, List, Protocol
from sqlalchemy import select, delete, func, and_
from sqlalchemy.ext.asyncio import AsyncSession

from app.observability.analytics.models import (
    UsageEvent,
    UsageAggregate,
    CostBreakdown,
    UserEngagement,
    DashboardSnapshot,
)


# =============================================================================
# Repository Protocols (Interfaces)
# =============================================================================


class IUsageEventRepository(Protocol):
    """Protocol for usage event repository operations."""

    async def create(self, event: UsageEvent) -> UsageEvent:
        """Create a new usage event."""
        ...

    async def create_many(self, events: List[UsageEvent]) -> List[UsageEvent]:
        """Create multiple usage events."""
        ...

    async def get_events(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
        user_id: Optional[str] = None,
        event_types: Optional[List[str]] = None,
        limit: int = 1000,
    ) -> List[UsageEvent]:
        """Get events for an organization within a time range."""
        ...

    async def get_events_by_type(
        self,
        org_id: str,
        event_type: str,
        start: datetime,
        end: datetime,
        limit: int = 1000,
    ) -> List[UsageEvent]:
        """Get events of a specific type."""
        ...

    async def count_events(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
        event_type: Optional[str] = None,
    ) -> int:
        """Count events in a time range."""
        ...

    async def delete_old_events(
        self,
        org_id: str,
        before: datetime,
    ) -> int:
        """Delete events older than a given date."""
        ...


class IUsageAggregateRepository(Protocol):
    """Protocol for usage aggregate repository operations."""

    async def upsert(self, aggregate: UsageAggregate) -> UsageAggregate:
        """Upsert a usage aggregate."""
        ...

    async def get_aggregates(
        self,
        org_id: str,
        period_type: str,
        start: datetime,
        end: datetime,
    ) -> List[UsageAggregate]:
        """Get aggregates for a time range."""
        ...

    async def get_latest_aggregate(
        self,
        org_id: str,
        period_type: str,
    ) -> Optional[UsageAggregate]:
        """Get the most recent aggregate."""
        ...


class ICostBreakdownRepository(Protocol):
    """Protocol for cost breakdown repository operations."""

    async def upsert(self, breakdown: CostBreakdown) -> CostBreakdown:
        """Upsert a cost breakdown."""
        ...

    async def get_breakdown(
        self,
        org_id: str,
        period_type: str,
        period_start: datetime,
    ) -> Optional[CostBreakdown]:
        """Get a specific cost breakdown."""
        ...

    async def get_breakdowns(
        self,
        org_id: str,
        period_type: str,
        start: datetime,
        end: datetime,
    ) -> List[CostBreakdown]:
        """Get cost breakdowns for a time range."""
        ...


class IUserEngagementRepository(Protocol):
    """Protocol for user engagement repository operations."""

    async def upsert(self, engagement: UserEngagement) -> UserEngagement:
        """Upsert a user engagement record."""
        ...

    async def get_user_engagement(
        self,
        org_id: str,
        user_id: str,
        days: int = 30,
    ) -> List[UserEngagement]:
        """Get engagement records for a user."""
        ...

    async def get_engagement_by_date(
        self,
        org_id: str,
        date: date,
    ) -> List[UserEngagement]:
        """Get all engagement records for a date."""
        ...

    async def get_top_engaged_users(
        self,
        org_id: str,
        days: int = 30,
        limit: int = 10,
    ) -> List[UserEngagement]:
        """Get top engaged users."""
        ...

    async def get_active_user_count(
        self,
        org_id: str,
        days: int = 30,
    ) -> int:
        """Get count of active users."""
        ...

    async def get_for_period(
        self,
        org_id: str,
        start: date,
        end: date,
    ) -> List["UserEngagement"]:
        """Get engagement records for a date range."""
        ...


class IDashboardSnapshotRepository(Protocol):
    """Protocol for dashboard snapshot repository operations."""

    async def upsert(self, snapshot: DashboardSnapshot) -> DashboardSnapshot:
        """Upsert a dashboard snapshot."""
        ...

    async def get_valid_snapshot(
        self,
        org_id: str,
        dashboard_type: str,
    ) -> Optional[DashboardSnapshot]:
        """Get a valid (not expired) snapshot."""
        ...

    async def delete_snapshot(
        self,
        org_id: str,
        dashboard_type: str,
    ) -> bool:
        """Delete a specific snapshot."""
        ...

    async def delete_all_snapshots(
        self,
        org_id: str,
    ) -> int:
        """Delete all snapshots for an organization."""
        ...


# =============================================================================
# Repository Implementations
# =============================================================================


class UsageEventRepository:
    """SQLAlchemy implementation of usage event repository."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, event: UsageEvent) -> UsageEvent:
        """Create a new usage event."""
        self.session.add(event)
        await self.session.flush()
        await self.session.refresh(event)
        return event

    async def create_many(self, events: List[UsageEvent]) -> List[UsageEvent]:
        """Create multiple usage events."""
        self.session.add_all(events)
        await self.session.flush()
        # Optimization: Skip individual refresh to avoid N+1 selects.
        # IDs and timestamps are pre-generated by the collector.
        return events

    async def get_events(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
        user_id: Optional[str] = None,
        event_types: Optional[List[str]] = None,
        limit: int = 1000,
    ) -> List[UsageEvent]:
        """Get events for an organization within a time range."""
        conditions = [
            UsageEvent.organization_id == org_id,
            UsageEvent.event_timestamp >= start,
            UsageEvent.event_timestamp < end,
        ]

        if user_id:
            conditions.append(UsageEvent.user_id == user_id)

        if event_types:
            conditions.append(UsageEvent.event_type.in_(event_types))

        result = await self.session.execute(
            select(UsageEvent)
            .where(and_(*conditions))
            .order_by(UsageEvent.event_timestamp.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_events_by_type(
        self,
        org_id: str,
        event_type: str,
        start: datetime,
        end: datetime,
        limit: int = 1000,
    ) -> List[UsageEvent]:
        """Get events of a specific type."""
        result = await self.session.execute(
            select(UsageEvent)
            .where(
                and_(
                    UsageEvent.organization_id == org_id,
                    UsageEvent.event_type == event_type,
                    UsageEvent.event_timestamp >= start,
                    UsageEvent.event_timestamp < end,
                )
            )
            .order_by(UsageEvent.event_timestamp.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def count_events(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
        event_type: Optional[str] = None,
    ) -> int:
        """Count events in a time range."""
        conditions = [
            UsageEvent.organization_id == org_id,
            UsageEvent.event_timestamp >= start,
            UsageEvent.event_timestamp < end,
        ]

        if event_type:
            conditions.append(UsageEvent.event_type == event_type)

        result = await self.session.execute(
            select(func.count())
            .select_from(UsageEvent)
            .where(and_(*conditions))
        )
        return result.scalar() or 0

    async def delete_old_events(
        self,
        org_id: str,
        before: datetime,
    ) -> int:
        """Delete events older than a given date."""
        result = await self.session.execute(
            delete(UsageEvent).where(
                and_(
                    UsageEvent.organization_id == org_id,
                    UsageEvent.event_timestamp < before,
                )
            )
        )
        return result.rowcount  # type: ignore[attr-defined]


class UsageAggregateRepository:
    """SQLAlchemy implementation of usage aggregate repository."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def upsert(self, aggregate: UsageAggregate) -> UsageAggregate:
        """Upsert a usage aggregate."""
        # Check for existing record by unique constraint
        existing = await self.session.execute(
            select(UsageAggregate).where(
                and_(
                    UsageAggregate.organization_id == aggregate.organization_id,
                    UsageAggregate.period_type == aggregate.period_type,
                    UsageAggregate.period_start == aggregate.period_start,
                )
            )
        )
        existing_record = existing.scalar_one_or_none()

        if existing_record:
            # Update existing record
            for key, value in aggregate.__dict__.items():
                if not key.startswith("_") and key != "id":
                    setattr(existing_record, key, value)
            await self.session.flush()
            await self.session.refresh(existing_record)
            return existing_record
        else:
            # Create new record
            self.session.add(aggregate)
            await self.session.flush()
            await self.session.refresh(aggregate)
            return aggregate

    async def get_aggregates(
        self,
        org_id: str,
        period_type: str,
        start: datetime,
        end: datetime,
    ) -> List[UsageAggregate]:
        """Get aggregates for a time range."""
        result = await self.session.execute(
            select(UsageAggregate)
            .where(
                and_(
                    UsageAggregate.organization_id == org_id,
                    UsageAggregate.period_type == period_type,
                    UsageAggregate.period_start >= start,
                    UsageAggregate.period_start < end,
                )
            )
            .order_by(UsageAggregate.period_start.asc())
        )
        return list(result.scalars().all())

    async def get_latest_aggregate(
        self,
        org_id: str,
        period_type: str,
    ) -> Optional[UsageAggregate]:
        """Get the most recent aggregate."""
        result = await self.session.execute(
            select(UsageAggregate)
            .where(
                and_(
                    UsageAggregate.organization_id == org_id,
                    UsageAggregate.period_type == period_type,
                )
            )
            .order_by(UsageAggregate.period_start.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()


class CostBreakdownRepository:
    """SQLAlchemy implementation of cost breakdown repository."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def upsert(self, breakdown: CostBreakdown) -> CostBreakdown:
        """Upsert a cost breakdown."""
        # Check for existing record by unique constraint
        existing = await self.session.execute(
            select(CostBreakdown).where(
                and_(
                    CostBreakdown.organization_id == breakdown.organization_id,
                    CostBreakdown.period_type == breakdown.period_type,
                    CostBreakdown.period_start == breakdown.period_start,
                )
            )
        )
        existing_record = existing.scalar_one_or_none()

        if existing_record:
            # Update existing record
            for key, value in breakdown.__dict__.items():
                if not key.startswith("_") and key != "id":
                    setattr(existing_record, key, value)
            await self.session.flush()
            await self.session.refresh(existing_record)
            return existing_record
        else:
            # Create new record
            self.session.add(breakdown)
            await self.session.flush()
            await self.session.refresh(breakdown)
            return breakdown

    async def get_breakdown(
        self,
        org_id: str,
        period_type: str,
        period_start: datetime,
    ) -> Optional[CostBreakdown]:
        """Get a specific cost breakdown."""
        result = await self.session.execute(
            select(CostBreakdown)
            .where(
                and_(
                    CostBreakdown.organization_id == org_id,
                    CostBreakdown.period_type == period_type,
                    CostBreakdown.period_start == period_start,
                )
            )
        )
        return result.scalar_one_or_none()

    async def get_breakdowns(
        self,
        org_id: str,
        period_type: str,
        start: datetime,
        end: datetime,
    ) -> List[CostBreakdown]:
        """Get cost breakdowns for a time range."""
        result = await self.session.execute(
            select(CostBreakdown)
            .where(
                and_(
                    CostBreakdown.organization_id == org_id,
                    CostBreakdown.period_type == period_type,
                    CostBreakdown.period_start >= start,
                    CostBreakdown.period_start < end,
                )
            )
            .order_by(CostBreakdown.period_start.asc())
        )
        return list(result.scalars().all())


class UserEngagementRepository:
    """SQLAlchemy implementation of user engagement repository."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def upsert(self, engagement: UserEngagement) -> UserEngagement:
        """Upsert a user engagement record."""
        # Check for existing record by unique constraint
        existing = await self.session.execute(
            select(UserEngagement).where(
                and_(
                    UserEngagement.organization_id == engagement.organization_id,
                    UserEngagement.user_id == engagement.user_id,
                    UserEngagement.engagement_date == engagement.engagement_date,
                )
            )
        )
        existing_record = existing.scalar_one_or_none()

        if existing_record:
            # Update existing record
            for key, value in engagement.__dict__.items():
                if not key.startswith("_") and key != "id":
                    setattr(existing_record, key, value)
            await self.session.flush()
            await self.session.refresh(existing_record)
            return existing_record
        else:
            # Create new record
            self.session.add(engagement)
            await self.session.flush()
            await self.session.refresh(engagement)
            return engagement

    async def get_user_engagement(
        self,
        org_id: str,
        user_id: str,
        days: int = 30,
    ) -> List[UserEngagement]:
        """Get engagement records for a user."""
        cutoff_date = date.today() - timedelta(days=days)
        result = await self.session.execute(
            select(UserEngagement)
            .where(
                and_(
                    UserEngagement.organization_id == org_id,
                    UserEngagement.user_id == user_id,
                    UserEngagement.engagement_date >= cutoff_date,
                )
            )
            .order_by(UserEngagement.engagement_date.desc())
        )
        return list(result.scalars().all())

    async def get_engagement_by_date(
        self,
        org_id: str,
        date: date,
    ) -> List[UserEngagement]:
        """Get all engagement records for a date."""
        result = await self.session.execute(
            select(UserEngagement)
            .where(
                and_(
                    UserEngagement.organization_id == org_id,
                    UserEngagement.engagement_date == date,
                )
            )
        )
        return list(result.scalars().all())

    async def get_top_engaged_users(
        self,
        org_id: str,
        days: int = 30,
        limit: int = 10,
    ) -> List[UserEngagement]:
        """Get top engaged users by average engagement score."""
        cutoff_date = date.today() - timedelta(days=days)
        result = await self.session.execute(
            select(UserEngagement)
            .where(
                and_(
                    UserEngagement.organization_id == org_id,
                    UserEngagement.engagement_date >= cutoff_date,
                )
            )
            .order_by(UserEngagement.engagement_score.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_active_user_count(
        self,
        org_id: str,
        days: int = 30,
    ) -> int:
        """Get count of active users."""
        cutoff_date = date.today() - timedelta(days=days)
        result = await self.session.execute(
            select(func.count(func.distinct(UserEngagement.user_id)))
            .where(
                and_(
                    UserEngagement.organization_id == org_id,
                    UserEngagement.engagement_date >= cutoff_date,
                )
            )
        )
        return result.scalar() or 0

    async def get_for_period(
        self,
        org_id: str,
        start: date,
        end: date,
    ) -> List[UserEngagement]:
        """Get engagement records for a date range."""
        result = await self.session.execute(
            select(UserEngagement)
            .where(
                and_(
                    UserEngagement.organization_id == org_id,
                    UserEngagement.engagement_date >= start,
                    UserEngagement.engagement_date <= end,
                )
            )
            .order_by(UserEngagement.engagement_date.asc())
        )
        return list(result.scalars().all())


class DashboardSnapshotRepository:
    """SQLAlchemy implementation of dashboard snapshot repository."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def upsert(self, snapshot: DashboardSnapshot) -> DashboardSnapshot:
        """Upsert a dashboard snapshot."""
        # Check for existing record by unique constraint
        existing = await self.session.execute(
            select(DashboardSnapshot).where(
                and_(
                    DashboardSnapshot.organization_id == snapshot.organization_id,
                    DashboardSnapshot.dashboard_type == snapshot.dashboard_type,
                )
            )
        )
        existing_record = existing.scalar_one_or_none()

        if existing_record:
            # Update existing record
            for key, value in snapshot.__dict__.items():
                if not key.startswith("_") and key != "id":
                    setattr(existing_record, key, value)
            await self.session.flush()
            await self.session.refresh(existing_record)
            return existing_record
        else:
            # Create new record
            self.session.add(snapshot)
            await self.session.flush()
            await self.session.refresh(snapshot)
            return snapshot

    async def get_valid_snapshot(
        self,
        org_id: str,
        dashboard_type: str,
    ) -> Optional[DashboardSnapshot]:
        """Get a valid (not expired) snapshot."""
        now = datetime.utcnow()
        result = await self.session.execute(
            select(DashboardSnapshot)
            .where(
                and_(
                    DashboardSnapshot.organization_id == org_id,
                    DashboardSnapshot.dashboard_type == dashboard_type,
                    DashboardSnapshot.valid_until > now,
                )
            )
        )
        return result.scalar_one_or_none()

    async def delete_snapshot(
        self,
        org_id: str,
        dashboard_type: str,
    ) -> bool:
        """Delete a specific snapshot."""
        result = await self.session.execute(
            delete(DashboardSnapshot).where(
                and_(
                    DashboardSnapshot.organization_id == org_id,
                    DashboardSnapshot.dashboard_type == dashboard_type,
                )
            )
        )
        return result.rowcount > 0  # type: ignore[attr-defined]

    async def delete_all_snapshots(
        self,
        org_id: str,
    ) -> int:
        """Delete all snapshots for an organization."""
        result = await self.session.execute(
            delete(DashboardSnapshot).where(
                DashboardSnapshot.organization_id == org_id
            )
        )
        return result.rowcount  # type: ignore[attr-defined]
