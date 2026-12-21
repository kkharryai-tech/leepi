"""
FastAPI router for the notifications module.

Defines all notification API endpoints.
"""

from typing import Optional, NoReturn
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database import get_db
from app.platform.utils import PaginationParams, PaginatedResponse
from app.platform.exceptions import NotFoundError
from app.integrations.notifications.schemas import (
    NotificationResponse,
    NotificationListResponse,
    UnreadCountResponse,
    MarkReadRequest,
    MarkReadResponse,
)
from app.integrations.notifications.service import NotificationService
from app.integrations.notifications.repository import NotificationRepository


router = APIRouter(prefix="/api/v1/notifications", tags=["notifications"])


# ============== Dependency Injection ==============


async def get_notification_service(db: AsyncSession = Depends(get_db)) -> NotificationService:
    """Create notification service with async database session."""
    return NotificationService(
        notification_repo=NotificationRepository(db),
    )


# Placeholder for auth dependency - will be replaced with actual auth
async def get_current_user_id() -> str:
    """
    Get current authenticated user ID.

    This is a placeholder - should be replaced with actual auth implementation.
    """
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Not authenticated",
        headers={"WWW-Authenticate": "Bearer"},
    )


def handle_service_exception(e: Exception) -> NoReturn:
    """Convert service exceptions to HTTP exceptions."""
    if isinstance(e, NotFoundError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )
    else:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        )


# ============== Notification Endpoints ==============


@router.get(
    "",
    response_model=NotificationListResponse,
    summary="List notifications",
    description="List notifications for the authenticated user.",
)
async def list_notifications(
    page: int = Query(default=1, ge=1, description="Page number"),
    per_page: int = Query(default=20, ge=1, le=100, description="Items per page"),
    is_read: Optional[bool] = Query(None, description="Filter by read status"),
    notification_type: Optional[str] = Query(None, description="Filter by type"),
    user_id: str = Depends(get_current_user_id),
    service: NotificationService = Depends(get_notification_service),
) -> NotificationListResponse:
    """List notifications for the current user."""
    try:
        pagination = PaginationParams(page=page, per_page=per_page)
        notifications, total = await service.list_notifications(
            user_id=user_id,
            pagination=pagination,
            is_read=is_read,
            notification_type=notification_type,
        )

        # Get unread count
        unread_response = await service.get_unread_count(user_id)

        return NotificationListResponse(
            notifications=[
                NotificationResponse.model_validate(n) for n in notifications
            ],
            total=total,
            unread_count=unread_response.unread_count,
            page=page,
            per_page=per_page,
            has_more=(page * per_page) < total,
        )
    except Exception as e:
        handle_service_exception(e)


@router.get(
    "/unread-count",
    response_model=UnreadCountResponse,
    summary="Get unread count",
    description="Get the number of unread notifications.",
)
async def get_unread_count(
    user_id: str = Depends(get_current_user_id),
    service: NotificationService = Depends(get_notification_service),
) -> UnreadCountResponse:
    """Get unread notification count."""
    try:
        return await service.get_unread_count(user_id)
    except Exception as e:
        handle_service_exception(e)


@router.get(
    "/{notification_id}",
    response_model=NotificationResponse,
    summary="Get notification",
    description="Get a specific notification by ID.",
)
async def get_notification(
    notification_id: str,
    user_id: str = Depends(get_current_user_id),
    service: NotificationService = Depends(get_notification_service),
) -> NotificationResponse:
    """Get a notification by ID."""
    try:
        notification = await service.get_notification(notification_id, user_id)
        return NotificationResponse.model_validate(notification)
    except Exception as e:
        handle_service_exception(e)


@router.patch(
    "/{notification_id}/read",
    response_model=NotificationResponse,
    summary="Mark as read",
    description="Mark a notification as read.",
)
async def mark_notification_read(
    notification_id: str,
    user_id: str = Depends(get_current_user_id),
    service: NotificationService = Depends(get_notification_service),
) -> NotificationResponse:
    """Mark a notification as read."""
    try:
        notification = await service.mark_as_read(notification_id, user_id)
        return NotificationResponse.model_validate(notification)
    except Exception as e:
        handle_service_exception(e)


@router.post(
    "/mark-read",
    response_model=MarkReadResponse,
    summary="Mark multiple as read",
    description="Mark multiple notifications as read.",
)
async def mark_notifications_read(
    request: MarkReadRequest,
    user_id: str = Depends(get_current_user_id),
    service: NotificationService = Depends(get_notification_service),
) -> MarkReadResponse:
    """Mark multiple notifications as read."""
    try:
        count = await service.mark_many_as_read(
            user_id=user_id,
            notification_ids=request.notification_ids,
        )
        return MarkReadResponse(
            marked_count=count,
            notification_ids=request.notification_ids,
        )
    except Exception as e:
        handle_service_exception(e)


@router.post(
    "/mark-all-read",
    response_model=MarkReadResponse,
    summary="Mark all as read",
    description="Mark all notifications as read.",
)
async def mark_all_read(
    user_id: str = Depends(get_current_user_id),
    service: NotificationService = Depends(get_notification_service),
) -> MarkReadResponse:
    """Mark all notifications as read."""
    try:
        count = await service.mark_all_as_read(user_id)
        return MarkReadResponse(
            marked_count=count,
            notification_ids=[],
        )
    except Exception as e:
        handle_service_exception(e)


@router.delete(
    "/{notification_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete notification",
    description="Delete a notification.",
)
async def delete_notification(
    notification_id: str,
    user_id: str = Depends(get_current_user_id),
    service: NotificationService = Depends(get_notification_service),
) -> None:
    """Delete a notification."""
    try:
        await service.delete_notification(notification_id, user_id)
    except Exception as e:
        handle_service_exception(e)
