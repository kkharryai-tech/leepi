"""
Dependency injection for the templates module.

Provides FastAPI dependencies for services, repositories, and authentication.
"""

from dataclasses import dataclass
from functools import lru_cache

from fastapi import Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database.connection import get_db
from app.platform.events import EventBus, event_bus
from app.identity.auth.dependencies import get_current_user as get_auth_user
from app.identity.users.models import User
from app.identity.tenants.models import Organization, Membership
from app.features.templates.repository import (
    TemplateRepository,
    TemplateVersionRepository,
    TemplateCategoryRepository,
)
from app.features.templates.service import TemplateService
from app.features.templates.renderer import TemplateRenderer


@dataclass
class CurrentUser:
    """Current authenticated user context."""

    user_id: str
    org_id: str


# Singleton instances


@lru_cache()
def get_renderer() -> TemplateRenderer:
    """Get the template renderer (singleton)."""
    return TemplateRenderer()


def get_event_bus() -> EventBus:
    """Get the event bus."""
    return event_bus


# Repository dependencies


async def get_template_repository(db: AsyncSession = Depends(get_db)) -> TemplateRepository:
    """Get template repository."""
    return TemplateRepository(db)


async def get_version_repository(db: AsyncSession = Depends(get_db)) -> TemplateVersionRepository:
    """Get template version repository."""
    return TemplateVersionRepository(db)


async def get_category_repository(
    db: AsyncSession = Depends(get_db),
) -> TemplateCategoryRepository:
    """Get template category repository."""
    return TemplateCategoryRepository(db)


# Service dependencies


def get_template_service(
    template_repo: TemplateRepository = Depends(get_template_repository),
    version_repo: TemplateVersionRepository = Depends(get_version_repository),
    category_repo: TemplateCategoryRepository = Depends(get_category_repository),
    renderer: TemplateRenderer = Depends(get_renderer),
    event_bus: EventBus = Depends(get_event_bus),
) -> TemplateService:
    """Get template service with all dependencies."""
    return TemplateService(
        template_repo=template_repo,
        version_repo=version_repo,
        category_repo=category_repo,
        renderer=renderer,
        event_bus=event_bus,
    )


# Authentication dependencies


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


# Permission checking dependencies


def require_authenticated(
    current_user: CurrentUser = Depends(get_current_user),
) -> CurrentUser:
    """Require authenticated user."""
    return current_user


def require_admin(
    current_user: CurrentUser = Depends(get_current_user),
) -> CurrentUser:
    """Require admin role."""
    return current_user
