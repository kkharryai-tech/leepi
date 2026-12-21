"""
Repository for the sharing module.

Data access layer for FolderShare records.
"""

from typing import Optional, List, Protocol
from sqlalchemy import select, func, and_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.features.sharing.models import FolderShare, SharePermission
from app.business.documents.models import DocumentCollection


class IFolderShareRepository(Protocol):
    """Protocol for folder share repository."""

    async def create(self, share: FolderShare) -> FolderShare:
        """Create a new folder share."""
        ...

    async def get(self, share_id: str, org_id: str) -> Optional[FolderShare]:
        """Get a share by ID."""
        ...

    async def get_by_folder_and_user(
        self,
        folder_id: str,
        user_id: str,
        org_id: str,
        include_deleted: bool = False,
    ) -> Optional[FolderShare]:
        """Get a share by folder and user."""
        ...

    async def get_active_share(
        self,
        folder_id: str,
        user_id: str,
        org_id: str,
    ) -> Optional[FolderShare]:
        """Get an active (not revoked) share."""
        ...

    async def get_active_shares_for_user(
        self,
        user_id: str,
        org_id: str,
    ) -> List[FolderShare]:
        """Get all active shares for a user."""
        ...

    async def get_shares_by_folder(
        self,
        folder_id: str,
        org_id: str,
    ) -> List[FolderShare]:
        """Get all shares for a folder."""
        ...

    async def count_by_folder(self, folder_id: str, org_id: str) -> int:
        """Count active shares for a folder."""
        ...

    async def count_by_owner(self, user_id: str, org_id: str) -> int:
        """Count total shares created by a user (owner)."""
        ...

    async def update(self, share: FolderShare) -> FolderShare:
        """Update a share."""
        ...

    async def soft_delete(self, share: FolderShare, revoked_by_id: str) -> None:
        """Soft delete (revoke) a share."""
        ...


class FolderShareRepository:
    """Repository implementation for FolderShare."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(self, share: FolderShare) -> FolderShare:
        """Create a new folder share."""
        self._session.add(share)
        await self._session.flush()
        await self._session.refresh(share, attribute_names=["folder", "shared_with", "shared_by"])
        return share

    async def get(self, share_id: str, org_id: str) -> Optional[FolderShare]:
        """Get a share by ID."""
        stmt = (
            select(FolderShare)
            .options(
                selectinload(FolderShare.folder),
                selectinload(FolderShare.shared_with),
                selectinload(FolderShare.shared_by),
            )
            .where(
                and_(
                    FolderShare.id == share_id,
                    FolderShare.org_id == org_id,
                    FolderShare.is_deleted == False,  # noqa: E712
                )
            )
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_folder_and_user(
        self,
        folder_id: str,
        user_id: str,
        org_id: str,
        include_deleted: bool = False,
    ) -> Optional[FolderShare]:
        """Get a share by folder and user."""
        conditions = [
            FolderShare.folder_id == folder_id,
            FolderShare.shared_with_user_id == user_id,
            FolderShare.org_id == org_id,
        ]
        if not include_deleted:
            conditions.append(FolderShare.is_deleted == False)  # noqa: E712

        stmt = (
            select(FolderShare)
            .options(
                selectinload(FolderShare.folder),
                selectinload(FolderShare.shared_with),
                selectinload(FolderShare.shared_by),
            )
            .where(and_(*conditions))
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_active_share(
        self,
        folder_id: str,
        user_id: str,
        org_id: str,
    ) -> Optional[FolderShare]:
        """Get an active (not revoked) share."""
        return await self.get_by_folder_and_user(
            folder_id, user_id, org_id, include_deleted=False
        )

    async def get_active_shares_for_user(
        self,
        user_id: str,
        org_id: str,
    ) -> List[FolderShare]:
        """Get all active shares for a user."""
        stmt = (
            select(FolderShare)
            .options(
                selectinload(FolderShare.folder),
                selectinload(FolderShare.shared_with),
                selectinload(FolderShare.shared_by),
            )
            .where(
                and_(
                    FolderShare.shared_with_user_id == user_id,
                    FolderShare.org_id == org_id,
                    FolderShare.is_deleted == False,  # noqa: E712
                )
            )
            .order_by(FolderShare.created_at.desc())
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_shares_by_folder(
        self,
        folder_id: str,
        org_id: str,
    ) -> List[FolderShare]:
        """Get all shares for a folder."""
        stmt = (
            select(FolderShare)
            .options(
                selectinload(FolderShare.folder),
                selectinload(FolderShare.shared_with),
                selectinload(FolderShare.shared_by),
            )
            .where(
                and_(
                    FolderShare.folder_id == folder_id,
                    FolderShare.org_id == org_id,
                    FolderShare.is_deleted == False,  # noqa: E712
                )
            )
            .order_by(FolderShare.created_at.desc())
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def count_by_folder(self, folder_id: str, org_id: str) -> int:
        """Count active shares for a folder."""
        stmt = (
            select(func.count(FolderShare.id))
            .where(
                and_(
                    FolderShare.folder_id == folder_id,
                    FolderShare.org_id == org_id,
                    FolderShare.is_deleted == False,  # noqa: E712
                )
            )
        )
        result = await self._session.execute(stmt)
        return result.scalar() or 0

    async def count_by_owner(self, user_id: str, org_id: str) -> int:
        """Count total shares created by a user (owner of folders)."""
        # Count shares where the folder is owned by this user
        stmt = (
            select(func.count(FolderShare.id))
            .join(DocumentCollection, FolderShare.folder_id == DocumentCollection.id)
            .where(
                and_(
                    DocumentCollection.owner_id == user_id,
                    FolderShare.org_id == org_id,
                    FolderShare.is_deleted == False,  # noqa: E712
                )
            )
        )
        result = await self._session.execute(stmt)
        return result.scalar() or 0

    async def update(self, share: FolderShare) -> FolderShare:
        """Update a share."""
        await self._session.flush()
        await self._session.refresh(share, attribute_names=["folder", "shared_with", "shared_by"])
        return share

    async def soft_delete(self, share: FolderShare, revoked_by_id: str) -> None:
        """Soft delete (revoke) a share."""
        from datetime import datetime, timezone
        share.is_deleted = True
        share.deleted_at = datetime.now(timezone.utc)
        share.revoked_by_user_id = revoked_by_id
        await self._session.flush()


def get_folder_share_repository(session: AsyncSession) -> FolderShareRepository:
    """Factory function for FolderShareRepository."""
    return FolderShareRepository(session)
