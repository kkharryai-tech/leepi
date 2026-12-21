"""
FastAPI dependencies for the sharing module.

Provides dependency injection for sharing services and repositories.
"""

from typing import Optional
from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database.connection import get_db
from app.platform.events.bus import get_event_bus, EventBus
from app.features.sharing.repository import FolderShareRepository, IFolderShareRepository
from app.features.sharing.service import SharingService, ISharingService


async def get_folder_share_repository(
    db: AsyncSession = Depends(get_db),
) -> IFolderShareRepository:
    """Dependency to get FolderShareRepository."""
    return FolderShareRepository(db)


async def get_sharing_service(
    db: AsyncSession = Depends(get_db),
    event_bus: EventBus = Depends(get_event_bus),
) -> ISharingService:
    """Dependency to get SharingService."""
    from app.features.sharing.service import get_sharing_service as factory
    return factory(db, event_bus)
