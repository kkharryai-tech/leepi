"""
FastAPI dependency injection for the timeline module.
"""

from typing import Optional

from fastapi import Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database.connection import get_db
from app.platform.events import event_bus
from app.identity.auth.dependencies import get_current_user as get_auth_user
from app.identity.users.models import User
from app.identity.tenants.models import Organization, Membership

from app.features.timeline.repository import (
    VersionRepository,
    SnapshotRepository,
    TimelineEntryRepository,
)
from app.features.timeline.service import TimelineService


class CurrentUser:
    """
    Represents the current authenticated user context.
    """

    def __init__(
        self,
        user_id: str,
        org_id: str,
        user_name: Optional[str] = None,
        email: Optional[str] = None,
    ):
        self.user_id = user_id
        self.org_id = org_id
        self.user_name = user_name
        self.email = email


async def get_current_user(
    user: User = Depends(get_auth_user),
    db: AsyncSession = Depends(get_db),
) -> CurrentUser:
    """Get the current user context from JWT auth."""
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

    return CurrentUser(
        user_id=str(user.id),
        org_id=str(org_id),
        user_name=user.full_name or user.username,
        email=user.email,
    )


def get_version_repository(
    db: AsyncSession = Depends(get_db),
) -> VersionRepository:
    """Get the version repository."""
    return VersionRepository(db)


def get_snapshot_repository(
    db: AsyncSession = Depends(get_db),
) -> SnapshotRepository:
    """Get the snapshot repository."""
    return SnapshotRepository(db)


def get_timeline_entry_repository(
    db: AsyncSession = Depends(get_db),
) -> TimelineEntryRepository:
    """Get the timeline entry repository."""
    return TimelineEntryRepository(db)


def get_timeline_service(
    version_repo: VersionRepository = Depends(get_version_repository),
    snapshot_repo: SnapshotRepository = Depends(get_snapshot_repository),
    timeline_repo: TimelineEntryRepository = Depends(get_timeline_entry_repository),
) -> TimelineService:
    """Get the timeline service with all dependencies."""
    return TimelineService(
        version_repo=version_repo,
        snapshot_repo=snapshot_repo,
        timeline_repo=timeline_repo,
        event_bus=event_bus,
    )
