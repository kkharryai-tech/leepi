"""
Service for the sharing module.

Business logic for folder sharing operations.
"""

from typing import List, Optional, Protocol
from datetime import datetime, timezone
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.sharing.models import FolderShare, SharePermission
from app.features.sharing.repository import IFolderShareRepository, FolderShareRepository
from app.features.sharing.schemas import (
    FolderShareResponse,
    SharedWithMeResponse,
    ShareStatsResponse,
)
from app.features.sharing.events import (
    FolderShared,
    FolderShareUpdated,
    FolderShareRevoked,
)
from app.business.documents.models import DocumentCollection
from app.platform.events.bus import EventBus
from app.platform.logging import get_logger

logger = get_logger(__name__)


class SharingError(Exception):
    """Base exception for sharing errors."""
    pass


class FolderNotFoundError(SharingError):
    """Raised when folder is not found."""
    pass


class UserNotFoundError(SharingError):
    """Raised when user is not found."""
    pass


class ShareNotFoundError(SharingError):
    """Raised when share is not found."""
    pass


class PermissionDeniedError(SharingError):
    """Raised when user doesn't have permission."""
    pass


class AlreadySharedError(SharingError):
    """Raised when folder is already shared with user."""
    pass


class SelfShareError(SharingError):
    """Raised when trying to share folder with self."""
    pass


class QuotaExceededError(SharingError):
    """Raised when sharing quota is exceeded."""
    pass


class ISharingService(Protocol):
    """Protocol for sharing service."""

    async def share_folder(
        self,
        folder_id: str,
        user_id: str,
        permission: str,
        shared_by_id: str,
        org_id: str,
    ) -> FolderShare:
        """Share a folder with a user."""
        ...

    async def update_share(
        self,
        share_id: str,
        permission: str,
        updated_by_id: str,
        org_id: str,
    ) -> FolderShare:
        """Update a share's permission."""
        ...

    async def revoke_share(
        self,
        share_id: str,
        revoked_by_id: str,
        org_id: str,
    ) -> None:
        """Revoke a folder share."""
        ...

    async def get_folder_shares(
        self,
        folder_id: str,
        org_id: str,
    ) -> List[FolderShareResponse]:
        """Get all shares for a folder."""
        ...

    async def get_shared_with_me(
        self,
        user_id: str,
        org_id: str,
    ) -> List[SharedWithMeResponse]:
        """Get all folders shared with a user."""
        ...

    async def check_folder_permission(
        self,
        folder_id: str,
        user_id: str,
        org_id: str,
        required: str,
    ) -> bool:
        """Check if user has required permission on folder."""
        ...


class SharingService:
    """Service implementation for folder sharing."""

    def __init__(
        self,
        session: AsyncSession,
        share_repo: IFolderShareRepository,
        event_bus: Optional[EventBus] = None,
    ):
        self._session = session
        self._share_repo = share_repo
        self._event_bus = event_bus

    async def share_folder(
        self,
        folder_id: str,
        user_id: str,
        permission: str,
        shared_by_id: str,
        org_id: str,
    ) -> FolderShare:
        """
        Share a folder with a user.

        Args:
            folder_id: ID of the folder to share
            user_id: ID of the user to share with
            permission: Permission level ("viewer" or "editor")
            shared_by_id: ID of the user sharing the folder
            org_id: Organization ID

        Returns:
            The created FolderShare

        Raises:
            FolderNotFoundError: If folder doesn't exist
            PermissionDeniedError: If sharer isn't the folder owner
            SelfShareError: If trying to share with self
            AlreadySharedError: If folder is already shared with user
        """
        from sqlalchemy import select
        from sqlalchemy.orm import selectinload

        # 1. Get folder and verify it exists
        stmt = (
            select(DocumentCollection)
            .where(
                DocumentCollection.id == folder_id,
                DocumentCollection.org_id == org_id,
                DocumentCollection.is_deleted == False,  # noqa: E712
            )
        )
        result = await self._session.execute(stmt)
        folder = result.scalar_one_or_none()

        if not folder:
            raise FolderNotFoundError(f"Folder {folder_id} not found")

        # 2. Verify sharer is the folder owner
        if folder.owner_id != shared_by_id:
            raise PermissionDeniedError("Only folder owner can share")

        # 3. Prevent sharing with self
        if user_id == shared_by_id:
            raise SelfShareError("Cannot share folder with yourself")

        # 4. Get target user info
        from app.identity.users.models import User
        user_stmt = select(User).where(User.id == user_id)
        user_result = await self._session.execute(user_stmt)
        target_user = user_result.scalar_one_or_none()

        if not target_user:
            raise UserNotFoundError(f"User {user_id} not found")

        # Get sharer info
        sharer_stmt = select(User).where(User.id == shared_by_id)
        sharer_result = await self._session.execute(sharer_stmt)
        sharer = sharer_result.scalar_one_or_none()

        # 5. Check if already shared (including soft-deleted)
        existing = await self._share_repo.get_by_folder_and_user(
            folder_id, user_id, org_id, include_deleted=True
        )

        if existing:
            if not existing.is_deleted:
                raise AlreadySharedError(f"Folder already shared with {target_user.email}")

            # Reactivate soft-deleted share
            existing.is_deleted = False
            existing.deleted_at = None
            existing.permission = permission
            existing.shared_by_user_id = shared_by_id
            existing.revoked_by_user_id = None
            await self._share_repo.update(existing)
            share = existing
        else:
            # Create new share
            share = FolderShare(
                folder_id=folder_id,
                shared_with_user_id=user_id,
                shared_by_user_id=shared_by_id,
                permission=permission,
                org_id=org_id,
            )
            share = await self._share_repo.create(share)

        # 6. Emit event
        if self._event_bus:
            await self._event_bus.publish(FolderShared(
                folder_id=folder_id,
                folder_name=folder.name,
                shared_with_user_id=user_id,
                shared_with_email=target_user.email,
                permission=permission,
                shared_by_user_id=shared_by_id,
                shared_by_email=sharer.email if sharer else "",
                org_id=org_id,
            ))

        logger.info(
            "folder_shared",
            folder_id=folder_id,
            shared_with_user_id=user_id,
            permission=permission,
            shared_by_user_id=shared_by_id,
        )

        return share

    async def update_share(
        self,
        share_id: str,
        permission: str,
        updated_by_id: str,
        org_id: str,
    ) -> FolderShare:
        """Update a share's permission level."""
        from sqlalchemy import select
        from app.identity.users.models import User

        # Get the share
        share = await self._share_repo.get(share_id, org_id)
        if not share:
            raise ShareNotFoundError(f"Share {share_id} not found")

        # Get folder to verify ownership
        stmt = select(DocumentCollection).where(
            DocumentCollection.id == share.folder_id,
            DocumentCollection.org_id == org_id,
        )
        result = await self._session.execute(stmt)
        folder = result.scalar_one_or_none()

        if not folder:
            raise FolderNotFoundError(f"Folder {share.folder_id} not found")

        # Only owner can update shares
        if folder.owner_id != updated_by_id:
            raise PermissionDeniedError("Only folder owner can update shares")

        old_permission = share.permission
        share.permission = permission
        share = await self._share_repo.update(share)

        # Get user info for event
        user_stmt = select(User).where(User.id == share.shared_with_user_id)
        user_result = await self._session.execute(user_stmt)
        target_user = user_result.scalar_one_or_none()

        updater_stmt = select(User).where(User.id == updated_by_id)
        updater_result = await self._session.execute(updater_stmt)
        updater = updater_result.scalar_one_or_none()

        # Emit event
        if self._event_bus:
            await self._event_bus.publish(FolderShareUpdated(
                folder_id=share.folder_id,
                folder_name=folder.name,
                user_id=share.shared_with_user_id,
                user_email=target_user.email if target_user else "",
                old_permission=old_permission,
                new_permission=permission,
                updated_by_id=updated_by_id,
                updated_by_email=updater.email if updater else "",
                org_id=org_id,
            ))

        logger.info(
            "share_permission_updated",
            share_id=share_id,
            old_permission=old_permission,
            new_permission=permission,
        )

        return share

    async def revoke_share(
        self,
        share_id: str,
        revoked_by_id: str,
        org_id: str,
    ) -> None:
        """Revoke a folder share (soft delete)."""
        from sqlalchemy import select
        from app.identity.users.models import User

        # Get the share
        share = await self._share_repo.get(share_id, org_id)
        if not share:
            raise ShareNotFoundError(f"Share {share_id} not found")

        # Get folder to verify ownership
        stmt = select(DocumentCollection).where(
            DocumentCollection.id == share.folder_id,
            DocumentCollection.org_id == org_id,
        )
        result = await self._session.execute(stmt)
        folder = result.scalar_one_or_none()

        if not folder:
            raise FolderNotFoundError(f"Folder {share.folder_id} not found")

        # Only owner can revoke shares
        if folder.owner_id != revoked_by_id:
            raise PermissionDeniedError("Only folder owner can revoke shares")

        # Get user info for event
        user_stmt = select(User).where(User.id == share.shared_with_user_id)
        user_result = await self._session.execute(user_stmt)
        target_user = user_result.scalar_one_or_none()

        revoker_stmt = select(User).where(User.id == revoked_by_id)
        revoker_result = await self._session.execute(revoker_stmt)
        revoker = revoker_result.scalar_one_or_none()

        # Soft delete
        await self._share_repo.soft_delete(share, revoked_by_id)

        # Emit event
        if self._event_bus:
            await self._event_bus.publish(FolderShareRevoked(
                folder_id=share.folder_id,
                folder_name=folder.name,
                revoked_user_id=share.shared_with_user_id,
                revoked_user_email=target_user.email if target_user else "",
                revoked_by_id=revoked_by_id,
                revoked_by_email=revoker.email if revoker else "",
                org_id=org_id,
            ))

        logger.info(
            "share_revoked",
            share_id=share_id,
            revoked_by_id=revoked_by_id,
        )

    async def get_folder_shares(
        self,
        folder_id: str,
        org_id: str,
    ) -> List[FolderShareResponse]:
        """Get all shares for a folder."""
        shares = await self._share_repo.get_shares_by_folder(folder_id, org_id)

        return [
            FolderShareResponse(
                id=share.id,
                folder_id=share.folder_id,
                folder_name=share.folder.name if share.folder else "",
                shared_with_user_id=share.shared_with_user_id,
                shared_with_email=share.shared_with.email if share.shared_with else "",
                shared_with_name=share.shared_with.name if share.shared_with else None,
                shared_by_user_id=share.shared_by_user_id,
                shared_by_email=share.shared_by.email if share.shared_by else None,
                permission=share.permission,
                created_at=share.created_at,
                updated_at=share.updated_at,
            )
            for share in shares
        ]

    async def get_shared_with_me(
        self,
        user_id: str,
        org_id: str,
    ) -> List[SharedWithMeResponse]:
        """Get all folders shared with a user."""
        from sqlalchemy import select, func
        from app.business.documents.models import Document
        from app.identity.users.models import User

        shares = await self._share_repo.get_active_shares_for_user(user_id, org_id)

        results = []
        for share in shares:
            folder = share.folder
            if not folder:
                continue

            # Get owner info
            owner_stmt = select(User).where(User.id == folder.owner_id)
            owner_result = await self._session.execute(owner_stmt)
            owner = owner_result.scalar_one_or_none()

            # Count documents in folder
            doc_count_stmt = (
                select(func.count(Document.id))
                .where(
                    Document.folder_id == folder.id,
                    Document.is_deleted == False,  # noqa: E712
                )
            )
            doc_count_result = await self._session.execute(doc_count_stmt)
            doc_count = doc_count_result.scalar() or 0

            results.append(SharedWithMeResponse(
                id=share.id,
                folder_id=folder.id,
                folder_name=folder.name,
                folder_description=folder.description,
                folder_path=folder.path,
                owner_id=folder.owner_id or "",
                owner_email=owner.email if owner else "",
                owner_name=owner.name if owner else None,
                permission=share.permission,
                shared_at=share.created_at,
                document_count=doc_count,
            ))

        return results

    async def check_folder_permission(
        self,
        folder_id: str,
        user_id: str,
        org_id: str,
        required: str,
    ) -> bool:
        """
        Check if user has required permission on a folder.

        Permission hierarchy:
        - owner: Can share, move, delete folder
        - editor: Can add/remove documents, create subfolders
        - viewer: Can view folder and documents

        Args:
            folder_id: ID of the folder
            user_id: ID of the user to check
            org_id: Organization ID
            required: Required permission ("viewer", "editor", or "owner")

        Returns:
            True if user has required permission
        """
        from sqlalchemy import select

        # Get folder
        stmt = select(DocumentCollection).where(
            DocumentCollection.id == folder_id,
            DocumentCollection.org_id == org_id,
            DocumentCollection.is_deleted == False,  # noqa: E712
        )
        result = await self._session.execute(stmt)
        folder = result.scalar_one_or_none()

        if not folder:
            return False

        # Owner always has full access
        if folder.owner_id == user_id:
            return True

        # If owner permission required, user must be owner
        if required == "owner":
            return False

        # Check share record
        share = await self._share_repo.get_active_share(folder_id, user_id, org_id)
        if not share:
            return False

        if required == "viewer":
            return True  # Both viewer and editor can view

        if required == "editor":
            return share.permission == SharePermission.EDITOR

        return False

    async def get_accessible_folder_ids(
        self,
        user_id: str,
        org_id: str,
    ) -> List[str]:
        """
        Get all folder IDs the user can access (owned + shared).

        Used for filtering search results.
        """
        from sqlalchemy import select

        # Get owned folders
        owned_stmt = (
            select(DocumentCollection.id)
            .where(
                DocumentCollection.owner_id == user_id,
                DocumentCollection.org_id == org_id,
                DocumentCollection.is_deleted == False,  # noqa: E712
            )
        )
        owned_result = await self._session.execute(owned_stmt)
        owned_ids = [str(row[0]) for row in owned_result.all()]

        # Get shared folders
        shares = await self._share_repo.get_active_shares_for_user(user_id, org_id)
        shared_ids = [str(s.folder_id) for s in shares]

        return owned_ids + shared_ids

    async def get_share_stats(self, folder_id: str, org_id: str) -> ShareStatsResponse:
        """Get share statistics for a folder."""
        shares = await self._share_repo.get_shares_by_folder(folder_id, org_id)

        viewer_count = sum(1 for s in shares if s.permission == SharePermission.VIEWER)
        editor_count = sum(1 for s in shares if s.permission == SharePermission.EDITOR)

        return ShareStatsResponse(
            total_shares=len(shares),
            viewer_count=viewer_count,
            editor_count=editor_count,
        )


def get_sharing_service(
    session: AsyncSession,
    event_bus: Optional[EventBus] = None,
) -> SharingService:
    """Factory function for SharingService."""
    share_repo = FolderShareRepository(session)
    return SharingService(session, share_repo, event_bus)
