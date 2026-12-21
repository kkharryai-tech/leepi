"""
API router for the sharing module.

Endpoints for folder sharing operations.
"""

from typing import List

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database.connection import get_db
from app.platform.events.bus import get_event_bus, EventBus
from app.identity.auth.dependencies import CurrentUser
from app.features.sharing.schemas import (
    ShareFolderRequest,
    UpdateShareRequest,
    FolderShareResponse,
    SharedWithMeResponse,
    FolderSharesListResponse,
    ShareStatsResponse,
)
from app.features.sharing.service import (
    SharingService,
    get_sharing_service,
    FolderNotFoundError,
    UserNotFoundError,
    ShareNotFoundError,
    PermissionDeniedError,
    AlreadySharedError,
    SelfShareError,
    QuotaExceededError,
)

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/api/v1/folders", tags=["sharing"])


async def get_service(
    db: AsyncSession = Depends(get_db),
    event_bus: EventBus = Depends(get_event_bus),
) -> SharingService:
    """Dependency to get SharingService."""
    return get_sharing_service(db, event_bus)


@router.post("/{folder_id}/share", response_model=FolderShareResponse)
async def share_folder(
    folder_id: str,
    request: ShareFolderRequest,
    current_user: CurrentUser,
    service: SharingService = Depends(get_service),
):
    """
    Share a folder with another user in your organization.

    Only the folder owner can share the folder. The target user must
    be in the same organization.

    - **user_id**: ID of the user to share with
    - **permission**: "viewer" (read-only) or "editor" (can add/edit documents)
    """
    try:
        share = await service.share_folder(
            folder_id=folder_id,
            user_id=request.user_id,
            permission=request.permission,
            shared_by_id=current_user.id,
            org_id=current_user.current_org_id,
        )

        return FolderShareResponse(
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

    except FolderNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Folder not found",
        )
    except UserNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )
    except PermissionDeniedError as e:
        logger.exception(f"share_folder_permission_denied folder_id={folder_id} error={e}")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Permission denied",
        )
    except SelfShareError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot share folder with yourself",
        )
    except AlreadySharedError as e:
        logger.exception(f"share_folder_already_shared folder_id={folder_id} error={e}")
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Folder is already shared with this user",
        )
    except QuotaExceededError as e:
        logger.exception(f"share_folder_quota_exceeded folder_id={folder_id} error={e}")
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="Sharing quota exceeded",
            headers={"X-Upgrade-Required": "true"},
        )


@router.delete("/{folder_id}/share/{user_id}")
async def revoke_share(
    folder_id: str,
    user_id: str,
    current_user: CurrentUser,
    service: SharingService = Depends(get_service),
    db: AsyncSession = Depends(get_db),
):
    """
    Revoke a user's access to a folder.

    Only the folder owner can revoke shares.
    """
    from app.features.sharing.repository import FolderShareRepository

    try:
        # Find the share by folder and user
        share_repo = FolderShareRepository(db)
        share = await share_repo.get_by_folder_and_user(
            folder_id, user_id, current_user.current_org_id
        )

        if not share:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Share not found",
            )

        await service.revoke_share(
            share_id=share.id,
            revoked_by_id=current_user.id,
            org_id=current_user.current_org_id,
        )

        return {"message": "Share revoked successfully"}

    except PermissionDeniedError as e:
        logger.exception(f"revoke_share_permission_denied folder_id={folder_id} error={e}")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Permission denied",
        )
    except ShareNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Share not found",
        )


@router.patch("/{folder_id}/share/{user_id}", response_model=FolderShareResponse)
async def update_share_permission(
    folder_id: str,
    user_id: str,
    request: UpdateShareRequest,
    current_user: CurrentUser,
    service: SharingService = Depends(get_service),
    db: AsyncSession = Depends(get_db),
):
    """
    Update a user's permission level on a shared folder.

    Only the folder owner can update share permissions.

    - **permission**: "viewer" (read-only) or "editor" (can add/edit documents)
    """
    from app.features.sharing.repository import FolderShareRepository

    try:
        # Find the share by folder and user
        share_repo = FolderShareRepository(db)
        share = await share_repo.get_by_folder_and_user(
            folder_id, user_id, current_user.current_org_id
        )

        if not share:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Share not found",
            )

        updated_share = await service.update_share(
            share_id=share.id,
            permission=request.permission,
            updated_by_id=current_user.id,
            org_id=current_user.current_org_id,
        )

        return FolderShareResponse(
            id=updated_share.id,
            folder_id=updated_share.folder_id,
            folder_name=updated_share.folder.name if updated_share.folder else "",
            shared_with_user_id=updated_share.shared_with_user_id,
            shared_with_email=updated_share.shared_with.email if updated_share.shared_with else "",
            shared_with_name=updated_share.shared_with.name if updated_share.shared_with else None,
            shared_by_user_id=updated_share.shared_by_user_id,
            shared_by_email=updated_share.shared_by.email if updated_share.shared_by else None,
            permission=updated_share.permission,
            created_at=updated_share.created_at,
            updated_at=updated_share.updated_at,
        )

    except PermissionDeniedError as e:
        logger.exception(f"update_share_permission_denied folder_id={folder_id} error={e}")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Permission denied",
        )
    except ShareNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Share not found",
        )


@router.get("/{folder_id}/shares", response_model=FolderSharesListResponse)
async def list_folder_shares(
    folder_id: str,
    current_user: CurrentUser,
    service: SharingService = Depends(get_service),
):
    """
    List all users a folder is shared with.

    Returns shares for the specified folder. Only the folder owner
    or users with access can view this list.
    """
    # Check if user has at least viewer access
    has_access = await service.check_folder_permission(
        folder_id=folder_id,
        user_id=current_user.id,
        org_id=current_user.current_org_id,
        required="viewer",
    )

    if not has_access:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied to this folder",
        )

    shares = await service.get_folder_shares(folder_id, current_user.current_org_id)

    return FolderSharesListResponse(
        shares=shares,
        total=len(shares),
    )


@router.get("/shared-with-me", response_model=List[SharedWithMeResponse])
async def list_shared_with_me(
    current_user: CurrentUser,
    service: SharingService = Depends(get_service),
):
    """
    List all folders shared with the current user.

    Returns folders that other users have shared with you,
    along with your permission level and the owner information.
    """
    return await service.get_shared_with_me(
        user_id=current_user.id,
        org_id=current_user.current_org_id,
    )


@router.get("/{folder_id}/shares/stats", response_model=ShareStatsResponse)
async def get_share_stats(
    folder_id: str,
    current_user: CurrentUser,
    service: SharingService = Depends(get_service),
):
    """
    Get share statistics for a folder.

    Returns the total number of shares and breakdown by permission level.
    """
    # Check if user has at least viewer access
    has_access = await service.check_folder_permission(
        folder_id=folder_id,
        user_id=current_user.id,
        org_id=current_user.current_org_id,
        required="viewer",
    )

    if not has_access:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied to this folder",
        )

    return await service.get_share_stats(folder_id, current_user.current_org_id)
