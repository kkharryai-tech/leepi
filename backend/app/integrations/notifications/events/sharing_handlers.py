"""
Event handlers for sharing domain events.

Subscribes to sharing events and dispatches notifications and emails.
"""

from typing import Optional
import structlog

from app.platform.events import register_handler
from app.features.sharing.events import (
    FolderShared,
    FolderShareUpdated,
    FolderShareRevoked,
)
from app.integrations.notifications.service import NotificationService
from app.integrations.notifications.email.service import EmailService

logger = structlog.get_logger(__name__)


class SharingEventHandler:
    """
    Handler for sharing domain events.

    Dispatches in-app notifications and emails based on sharing events.
    """

    def __init__(
        self,
        notification_service: NotificationService,
        email_service: EmailService,
        get_user_email: Optional[callable] = None,
        get_user_name: Optional[callable] = None,
    ):
        """
        Initialize the handler.

        Args:
            notification_service: Service for creating notifications
            email_service: Service for sending emails
            get_user_email: Callback to get user email by ID
            get_user_name: Callback to get user display name by ID
        """
        self.notification_service = notification_service
        self.email_service = email_service
        self._get_user_email = get_user_email or self._default_get_user_email
        self._get_user_name = get_user_name or self._default_get_user_name

    async def _default_get_user_email(self, user_id: str) -> Optional[str]:
        """Default implementation - should be replaced with actual user lookup."""
        logger.warning("Using default get_user_email - no actual lookup", user_id=user_id)
        return None

    async def _default_get_user_name(self, user_id: str) -> Optional[str]:
        """Default implementation - should be replaced with actual user lookup."""
        logger.warning("Using default get_user_name - no actual lookup", user_id=user_id)
        return None

    # ============== Folder Sharing Event Handlers ==============

    async def handle_folder_shared(self, event: FolderShared) -> None:
        """
        Handle FolderShared event.

        Actions:
        - Send in-app notification to the user the folder was shared with
        - Send email notification to the user
        """
        logger.info(
            "Handling FolderShared event",
            folder_id=event.folder_id,
            shared_with_user_id=event.shared_with_user_id,
            permission=event.permission,
        )

        # Get sharer name for the notification message
        sharer_name = await self._get_user_name(event.shared_by_user_id)

        # Send in-app notification
        await self.notification_service.notify_folder_shared(
            user_id=event.shared_with_user_id,
            folder_id=event.folder_id,
            folder_name=event.folder_name,
            shared_by_name=sharer_name,
            permission=event.permission,
            org_id=event.org_id,
        )

        # Send email notification
        shared_with_email = await self._get_user_email(event.shared_with_user_id)
        if shared_with_email:
            try:
                folder_url = f"https://leepi.ai/documents?folder={event.folder_id}"
                await self.email_service.send_folder_shared(
                    to_email=shared_with_email,
                    folder_name=event.folder_name,
                    shared_by_name=sharer_name,
                    permission=event.permission,
                    folder_url=folder_url,
                )
                logger.info("Folder shared email sent", to=shared_with_email)
            except Exception as e:
                logger.exception("Failed to send folder shared email", error=str(e))

    async def handle_folder_share_updated(self, event: FolderShareUpdated) -> None:
        """
        Handle FolderShareUpdated event.

        Actions:
        - Send in-app notification about permission change
        - Send email notification about permission change
        """
        logger.info(
            "Handling FolderShareUpdated event",
            folder_id=event.folder_id,
            user_id=event.user_id,
            old_permission=event.old_permission,
            new_permission=event.new_permission,
        )

        # Get updater name for the notification message
        updater_name = await self._get_user_name(event.updated_by_id)

        # Send in-app notification
        await self.notification_service.notify_folder_access_changed(
            user_id=event.user_id,
            folder_id=event.folder_id,
            folder_name=event.folder_name,
            old_permission=event.old_permission,
            new_permission=event.new_permission,
            changed_by_name=updater_name,
            org_id=event.org_id,
        )

        # Send email notification
        user_email = await self._get_user_email(event.user_id)
        if user_email:
            try:
                await self.email_service.send_folder_access_changed(
                    to_email=user_email,
                    folder_name=event.folder_name,
                    old_permission=event.old_permission,
                    new_permission=event.new_permission,
                    changed_by_name=updater_name,
                )
                logger.info("Folder access changed email sent", to=user_email)
            except Exception as e:
                logger.exception("Failed to send folder access changed email", error=str(e))

    async def handle_folder_share_revoked(self, event: FolderShareRevoked) -> None:
        """
        Handle FolderShareRevoked event.

        Actions:
        - Send in-app notification about access revocation
        - Send email notification about access revocation
        """
        logger.info(
            "Handling FolderShareRevoked event",
            folder_id=event.folder_id,
            revoked_user_id=event.revoked_user_id,
        )

        # Get revoker name for the notification message
        revoker_name = await self._get_user_name(event.revoked_by_id)

        # Send in-app notification
        await self.notification_service.notify_folder_access_revoked(
            user_id=event.revoked_user_id,
            folder_id=event.folder_id,
            folder_name=event.folder_name,
            revoked_by_name=revoker_name,
            org_id=event.org_id,
        )

        # Send email notification
        user_email = await self._get_user_email(event.revoked_user_id)
        if user_email:
            try:
                await self.email_service.send_folder_access_revoked(
                    to_email=user_email,
                    folder_name=event.folder_name,
                    revoked_by_name=revoker_name,
                )
                logger.info("Folder access revoked email sent", to=user_email)
            except Exception as e:
                logger.exception("Failed to send folder access revoked email", error=str(e))


def register_sharing_handlers(
    notification_service: NotificationService,
    email_service: EmailService,
    get_user_email: Optional[callable] = None,
    get_user_name: Optional[callable] = None,
) -> SharingEventHandler:
    """
    Register all sharing event handlers.

    Args:
        notification_service: Service for creating notifications
        email_service: Service for sending emails
        get_user_email: Callback to get user email by ID
        get_user_name: Callback to get user display name by ID

    Returns:
        SharingEventHandler instance
    """
    handler = SharingEventHandler(
        notification_service=notification_service,
        email_service=email_service,
        get_user_email=get_user_email,
        get_user_name=get_user_name,
    )

    # Register handlers with the event bus
    register_handler(
        FolderShared,
        handler.handle_folder_shared,
        description="Send folder shared notification and email",
        priority=10,
    )

    register_handler(
        FolderShareUpdated,
        handler.handle_folder_share_updated,
        description="Send folder access changed notification and email",
        priority=10,
    )

    register_handler(
        FolderShareRevoked,
        handler.handle_folder_share_revoked,
        description="Send folder access revoked notification and email",
        priority=10,
    )

    logger.info("Sharing event handlers registered")

    return handler
