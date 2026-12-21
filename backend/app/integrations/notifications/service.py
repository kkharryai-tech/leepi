"""
Service layer for the notifications module.

Contains business logic for notification management and dispatch.
"""

from datetime import datetime
from typing import Optional, List, Tuple, Protocol, Dict, Any
from uuid import uuid4
import structlog

from app.integrations.notifications.models import (
    Notification,
    NotificationType,
    NotificationPriority,
)
from app.integrations.notifications.schemas import (
    NotificationCreate,
    NotificationResponse,
    NotificationListResponse,
    UnreadCountResponse,
)
from app.integrations.notifications.repository import (
    INotificationRepository,
    NotificationRepository,
)
from app.platform.events import EventBus, publish_event
from app.platform.exceptions import NotFoundError, AuthorizationError
from app.platform.utils.pagination import PaginationParams

logger = structlog.get_logger(__name__)


class INotificationService(Protocol):
    """Protocol defining the notification service interface."""

    async def create_notification(
        self,
        user_id: str,
        notification_type: NotificationType,
        title: str,
        message: str,
        data: Optional[Dict[str, Any]] = None,
        priority: NotificationPriority = NotificationPriority.NORMAL,
        action_url: Optional[str] = None,
        group_key: Optional[str] = None,
        expires_at: Optional[datetime] = None,
    ) -> Notification:
        """Create a new notification."""
        ...

    async def create_notifications_for_users(
        self,
        user_ids: List[str],
        notification_type: NotificationType,
        title: str,
        message: str,
        data: Optional[Dict[str, Any]] = None,
        priority: NotificationPriority = NotificationPriority.NORMAL,
        action_url: Optional[str] = None,
    ) -> List[Notification]:
        """Create notifications for multiple users."""
        ...

    async def get_notification(
        self,
        notification_id: str,
        user_id: str,
    ) -> Notification:
        """Get a notification by ID."""
        ...

    async def list_notifications(
        self,
        user_id: str,
        pagination: PaginationParams,
        is_read: Optional[bool] = None,
        notification_type: Optional[str] = None,
    ) -> Tuple[List[Notification], int]:
        """List notifications for a user."""
        ...

    async def get_unread_count(self, user_id: str) -> UnreadCountResponse:
        """Get unread notification count."""
        ...

    async def mark_as_read(
        self,
        notification_id: str,
        user_id: str,
    ) -> Notification:
        """Mark a notification as read."""
        ...

    async def mark_many_as_read(
        self,
        user_id: str,
        notification_ids: List[str],
    ) -> int:
        """Mark multiple notifications as read."""
        ...

    async def mark_all_as_read(self, user_id: str) -> int:
        """Mark all notifications as read."""
        ...

    async def delete_notification(
        self,
        notification_id: str,
        user_id: str,
    ) -> None:
        """Delete a notification."""
        ...


class NotificationService:
    """
    Service for notification management.

    Handles notification creation, retrieval, and status updates.
    """

    def __init__(
        self,
        notification_repo: INotificationRepository,
        event_bus: Optional[EventBus] = None,
    ):
        """Initialize the service with dependencies."""
        self.notification_repo = notification_repo
        self.event_bus = event_bus
        self.logger = structlog.get_logger(__name__)

    def _publish_event(self, event: Any) -> None:
        """Publish an event to the event bus."""
        if self.event_bus:
            self.event_bus.publish(event)
        else:
            publish_event(event)

    async def create_notification(
        self,
        user_id: str,
        notification_type: NotificationType,
        title: str,
        message: str,
        data: Optional[Dict[str, Any]] = None,
        priority: NotificationPriority = NotificationPriority.NORMAL,
        action_url: Optional[str] = None,
        group_key: Optional[str] = None,
        expires_at: Optional[datetime] = None,
        dedupe_minutes: Optional[int] = None,
    ) -> Optional[Notification]:
        """
        Create a new notification.

        Args:
            user_id: User to send notification to
            notification_type: Type of notification
            title: Notification title
            message: Notification message
            data: Additional data payload
            priority: Notification priority
            action_url: Optional action URL
            group_key: Optional grouping key for deduplication
            expires_at: Optional expiration time
            dedupe_minutes: Skip if similar notification sent within N minutes

        Returns:
            Created notification or None if deduplicated
        """
        # Check for deduplication
        if dedupe_minutes:
            exists = await self.notification_repo.exists_recent(
                user_id=user_id,
                notification_type=notification_type.value,
                group_key=group_key,
                within_minutes=dedupe_minutes,
            )
            if exists:
                self.logger.debug(
                    "Skipping duplicate notification",
                    user_id=user_id,
                    type=notification_type.value,
                    group_key=group_key,
                )
                return None

        notification = Notification(
            id=str(uuid4()),
            user_id=user_id,
            type=notification_type.value,
            title=title,
            message=message,
            data=data or {},
            priority=priority.value,
            action_url=action_url,
            group_key=group_key,
            expires_at=expires_at,
        )

        notification = await self.notification_repo.create(notification)

        self.logger.info(
            "Notification created",
            notification_id=notification.id,
            user_id=user_id,
            type=notification_type.value,
        )

        return notification

    async def create_notifications_for_users(
        self,
        user_ids: List[str],
        notification_type: NotificationType,
        title: str,
        message: str,
        data: Optional[Dict[str, Any]] = None,
        priority: NotificationPriority = NotificationPriority.NORMAL,
        action_url: Optional[str] = None,
        exclude_user_id: Optional[str] = None,
    ) -> List[Notification]:
        """
        Create notifications for multiple users.

        Args:
            user_ids: List of user IDs
            notification_type: Type of notification
            title: Notification title
            message: Notification message
            data: Additional data payload
            priority: Notification priority
            action_url: Optional action URL
            exclude_user_id: Optional user ID to exclude (e.g., the actor)

        Returns:
            List of created notifications
        """
        notifications = []
        for user_id in user_ids:
            if exclude_user_id and user_id == exclude_user_id:
                continue

            notification = Notification(
                id=str(uuid4()),
                user_id=user_id,
                type=notification_type.value,
                title=title,
                message=message,
                data=data or {},
                priority=priority.value,
                action_url=action_url,
            )
            notifications.append(notification)

        if notifications:
            notifications = await self.notification_repo.create_bulk(notifications)
            self.logger.info(
                "Bulk notifications created",
                count=len(notifications),
                type=notification_type.value,
            )

        return notifications

    async def get_notification(
        self,
        notification_id: str,
        user_id: str,
    ) -> Notification:
        """Get a notification by ID."""
        notification = await self.notification_repo.get_by_id_and_user(
            notification_id, user_id
        )
        if not notification:
            raise NotFoundError("Notification", notification_id)
        return notification

    async def list_notifications(
        self,
        user_id: str,
        pagination: PaginationParams,
        is_read: Optional[bool] = None,
        notification_type: Optional[str] = None,
    ) -> Tuple[List[Notification], int]:
        """List notifications for a user."""
        return await self.notification_repo.list_by_user(
            user_id=user_id,
            pagination=pagination,
            is_read=is_read,
            notification_type=notification_type,
        )

    async def get_unread_count(self, user_id: str) -> UnreadCountResponse:
        """Get unread notification count."""
        total = await self.notification_repo.count_unread(user_id)
        by_type = await self.notification_repo.count_unread_by_type(user_id)

        return UnreadCountResponse(
            unread_count=total,
            by_type=by_type,
        )

    async def mark_as_read(
        self,
        notification_id: str,
        user_id: str,
    ) -> Notification:
        """Mark a notification as read."""
        notification = await self.notification_repo.get_by_id_and_user(
            notification_id, user_id
        )
        if not notification:
            raise NotFoundError("Notification", notification_id)

        if not notification.is_read:
            notification = await self.notification_repo.mark_as_read(notification)
            self.logger.debug(
                "Notification marked as read",
                notification_id=notification_id,
                user_id=user_id,
            )

        return notification

    async def mark_many_as_read(
        self,
        user_id: str,
        notification_ids: List[str],
    ) -> int:
        """Mark multiple notifications as read."""
        count = await self.notification_repo.mark_many_as_read(
            user_id=user_id,
            notification_ids=notification_ids,
        )
        self.logger.info(
            "Multiple notifications marked as read",
            count=count,
            user_id=user_id,
        )
        return count

    async def mark_all_as_read(self, user_id: str) -> int:
        """Mark all notifications as read."""
        count = await self.notification_repo.mark_all_as_read(user_id)
        self.logger.info(
            "All notifications marked as read",
            count=count,
            user_id=user_id,
        )
        return count

    async def delete_notification(
        self,
        notification_id: str,
        user_id: str,
    ) -> None:
        """Delete a notification."""
        notification = await self.notification_repo.get_by_id_and_user(
            notification_id, user_id
        )
        if not notification:
            raise NotFoundError("Notification", notification_id)

        await self.notification_repo.soft_delete(notification)
        self.logger.debug(
            "Notification deleted",
            notification_id=notification_id,
            user_id=user_id,
        )

    async def delete_many(
        self,
        user_id: str,
        notification_ids: List[str],
    ) -> int:
        """Delete multiple notifications."""
        count = await self.notification_repo.soft_delete_many(
            user_id=user_id,
            notification_ids=notification_ids,
        )
        self.logger.info(
            "Multiple notifications deleted",
            count=count,
            user_id=user_id,
        )
        return count

    async def cleanup_expired(self) -> int:
        """Clean up expired notifications."""
        count = await self.notification_repo.delete_expired()
        if count > 0:
            self.logger.info("Cleaned up expired notifications", count=count)
        return count

    # ============== Convenience Methods for Common Notifications ==============

    async def notify_invitation_sent(
        self,
        inviter_id: str,
        org_id: str,
        org_name: str,
        invitee_email: str,
        role: str,
    ) -> Optional[Notification]:
        """Notify the inviter that an invitation was sent."""
        return await self.create_notification(
            user_id=inviter_id,
            notification_type=NotificationType.INVITATION_SENT,
            title="Invitation Sent",
            message=f"You invited {invitee_email} to join {org_name} as {role}",
            data={
                "org_id": org_id,
                "org_name": org_name,
                "invitee_email": invitee_email,
                "role": role,
            },
            priority=NotificationPriority.LOW,
            dedupe_minutes=5,
        )

    async def notify_invitation_received(
        self,
        user_id: str,
        org_id: str,
        org_name: str,
        inviter_name: Optional[str],
        role: str,
        accept_url: str,
    ) -> Optional[Notification]:
        """Notify a user that they received an invitation."""
        inviter_text = f" from {inviter_name}" if inviter_name else ""
        return await self.create_notification(
            user_id=user_id,
            notification_type=NotificationType.INVITATION_RECEIVED,
            title="You're Invited!",
            message=f"You've been invited{inviter_text} to join {org_name} as {role}",
            data={
                "org_id": org_id,
                "org_name": org_name,
                "inviter_name": inviter_name,
                "role": role,
            },
            priority=NotificationPriority.HIGH,
            action_url=accept_url,
            group_key=f"invitation:{org_id}",
        )

    async def notify_member_joined(
        self,
        admin_user_ids: List[str],
        org_id: str,
        org_name: str,
        new_member_name: str,
        new_member_email: str,
        actor_id: Optional[str] = None,
    ) -> List[Notification]:
        """Notify admins that a new member joined."""
        return await self.create_notifications_for_users(
            user_ids=admin_user_ids,
            notification_type=NotificationType.INVITATION_ACCEPTED,
            title="New Team Member",
            message=f"{new_member_name or new_member_email} joined {org_name}",
            data={
                "org_id": org_id,
                "org_name": org_name,
                "member_name": new_member_name,
                "member_email": new_member_email,
            },
            priority=NotificationPriority.NORMAL,
            exclude_user_id=actor_id,
        )

    async def notify_welcome(
        self,
        user_id: str,
        org_id: str,
        org_name: str,
    ) -> Optional[Notification]:
        """Send welcome notification to a new member."""
        return await self.create_notification(
            user_id=user_id,
            notification_type=NotificationType.MEMBER_ADDED,
            title=f"Welcome to {org_name}!",
            message="You're now a member. Start exploring your new workspace.",
            data={
                "org_id": org_id,
                "org_name": org_name,
            },
            priority=NotificationPriority.NORMAL,
            action_url=f"/org/{org_id}",
        )

    async def notify_member_removed(
        self,
        user_id: str,
        org_id: str,
        org_name: str,
    ) -> Optional[Notification]:
        """Notify a user they were removed from an organization."""
        return await self.create_notification(
            user_id=user_id,
            notification_type=NotificationType.MEMBER_REMOVED,
            title="Removed from Organization",
            message=f"You've been removed from {org_name}",
            data={
                "org_id": org_id,
                "org_name": org_name,
            },
            priority=NotificationPriority.HIGH,
        )

    async def notify_role_changed(
        self,
        user_id: str,
        org_id: str,
        org_name: str,
        old_role: str,
        new_role: str,
    ) -> Optional[Notification]:
        """Notify a user that their role changed."""
        return await self.create_notification(
            user_id=user_id,
            notification_type=NotificationType.MEMBER_ROLE_CHANGED,
            title="Role Updated",
            message=f"Your role in {org_name} changed from {old_role} to {new_role}",
            data={
                "org_id": org_id,
                "org_name": org_name,
                "old_role": old_role,
                "new_role": new_role,
            },
            priority=NotificationPriority.NORMAL,
        )

    async def notify_ownership_transferred(
        self,
        old_owner_id: str,
        new_owner_id: str,
        org_id: str,
        org_name: str,
    ) -> Tuple[Optional[Notification], Optional[Notification]]:
        """Notify both old and new owners about ownership transfer."""
        old_owner_notification = await self.create_notification(
            user_id=old_owner_id,
            notification_type=NotificationType.OWNERSHIP_TRANSFERRED,
            title="Ownership Transferred",
            message=f"You transferred ownership of {org_name}",
            data={
                "org_id": org_id,
                "org_name": org_name,
            },
            priority=NotificationPriority.NORMAL,
        )

        new_owner_notification = await self.create_notification(
            user_id=new_owner_id,
            notification_type=NotificationType.OWNERSHIP_RECEIVED,
            title="You're Now the Owner",
            message=f"You are now the owner of {org_name}",
            data={
                "org_id": org_id,
                "org_name": org_name,
            },
            priority=NotificationPriority.HIGH,
            action_url=f"/org/{org_id}/settings",
        )

        return old_owner_notification, new_owner_notification

    async def notify_team_created(
        self,
        member_user_ids: List[str],
        org_id: str,
        org_name: str,
        team_id: str,
        team_name: str,
        creator_id: str,
        creator_name: Optional[str] = None,
    ) -> List[Notification]:
        """Notify org members about a new team."""
        creator_text = f" by {creator_name}" if creator_name else ""
        return await self.create_notifications_for_users(
            user_ids=member_user_ids,
            notification_type=NotificationType.TEAM_CREATED,
            title="New Team Created",
            message=f"Team '{team_name}' was created{creator_text} in {org_name}",
            data={
                "org_id": org_id,
                "org_name": org_name,
                "team_id": team_id,
                "team_name": team_name,
                "creator_name": creator_name,
            },
            priority=NotificationPriority.LOW,
            exclude_user_id=creator_id,
        )

    async def notify_organization_deleted(
        self,
        member_user_ids: List[str],
        org_id: str,
        org_name: str,
        deleted_by_id: str,
    ) -> List[Notification]:
        """Notify all members that the organization was deleted."""
        return await self.create_notifications_for_users(
            user_ids=member_user_ids,
            notification_type=NotificationType.ORGANIZATION_DELETED,
            title="Organization Deleted",
            message=f"The organization '{org_name}' has been deleted",
            data={
                "org_id": org_id,
                "org_name": org_name,
            },
            priority=NotificationPriority.HIGH,
            exclude_user_id=deleted_by_id,
        )

    # ============== Nudge Notifications ==============

    async def send_nudge_invite_team(
        self,
        user_id: str,
        org_id: str,
        org_name: str,
    ) -> Optional[Notification]:
        """Send 'Invite your team' nudge."""
        return await self.create_notification(
            user_id=user_id,
            notification_type=NotificationType.NUDGE_INVITE_TEAM,
            title="Invite Your Team",
            message=f"Add team members to {org_name} to collaborate together",
            data={
                "org_id": org_id,
                "org_name": org_name,
                "nudge_type": "invite_team",
            },
            priority=NotificationPriority.LOW,
            action_url=f"/org/{org_id}/members",
            group_key=f"nudge:invite_team:{org_id}",
            dedupe_minutes=60 * 24 * 3,  # 3 days
        )

    async def send_nudge_complete_profile(
        self,
        user_id: str,
    ) -> Optional[Notification]:
        """Send 'Complete your profile' nudge."""
        return await self.create_notification(
            user_id=user_id,
            notification_type=NotificationType.NUDGE_COMPLETE_PROFILE,
            title="Complete Your Profile",
            message="Add a profile photo and bio to help your team recognize you",
            data={
                "nudge_type": "complete_profile",
            },
            priority=NotificationPriority.LOW,
            action_url="/settings/profile",
            group_key="nudge:complete_profile",
            dedupe_minutes=60 * 24 * 7,  # 7 days
        )

    async def send_nudge_pending_invites(
        self,
        user_id: str,
        org_id: str,
        org_name: str,
        pending_count: int,
    ) -> Optional[Notification]:
        """Send 'Review pending invites' nudge."""
        return await self.create_notification(
            user_id=user_id,
            notification_type=NotificationType.NUDGE_PENDING_INVITES,
            title="Pending Invitations",
            message=f"You have {pending_count} pending invitation(s) for {org_name}",
            data={
                "org_id": org_id,
                "org_name": org_name,
                "nudge_type": "pending_invites",
                "pending_count": pending_count,
            },
            priority=NotificationPriority.LOW,
            action_url=f"/org/{org_id}/invitations",
            group_key=f"nudge:pending_invites:{org_id}",
            dedupe_minutes=60 * 24 * 5,  # 5 days
        )

    async def send_nudge_upgrade_plan(
        self,
        user_id: str,
        org_id: str,
        org_name: str,
        current_count: int,
        limit: int,
    ) -> Optional[Notification]:
        """Send 'Upgrade for more members' nudge."""
        return await self.create_notification(
            user_id=user_id,
            notification_type=NotificationType.NUDGE_UPGRADE_PLAN,
            title="Approaching Member Limit",
            message=f"{org_name} has {current_count}/{limit} members. Upgrade for more.",
            data={
                "org_id": org_id,
                "org_name": org_name,
                "nudge_type": "upgrade_plan",
                "current_count": current_count,
                "limit": limit,
            },
            priority=NotificationPriority.NORMAL,
            action_url=f"/org/{org_id}/billing",
            group_key=f"nudge:upgrade_plan:{org_id}",
            dedupe_minutes=60 * 24 * 7,  # 7 days
        )

    # ============== Folder Sharing Notifications ==============

    async def notify_folder_shared(
        self,
        user_id: str,
        folder_id: str,
        folder_name: str,
        shared_by_name: Optional[str],
        permission: str,
        org_id: str,
    ) -> Optional[Notification]:
        """Notify a user that a folder was shared with them."""
        sharer_text = f" by {shared_by_name}" if shared_by_name else ""
        permission_desc = "view" if permission == "viewer" else "view and edit"
        return await self.create_notification(
            user_id=user_id,
            notification_type=NotificationType.FOLDER_SHARED,
            title="Folder Shared With You",
            message=f"'{folder_name}' was shared with you{sharer_text}. You can {permission_desc} documents.",
            data={
                "folder_id": folder_id,
                "folder_name": folder_name,
                "shared_by_name": shared_by_name,
                "permission": permission,
                "org_id": org_id,
            },
            priority=NotificationPriority.NORMAL,
            action_url=f"/documents?folder={folder_id}",
            group_key=f"folder_shared:{folder_id}",
        )

    async def notify_folder_access_changed(
        self,
        user_id: str,
        folder_id: str,
        folder_name: str,
        old_permission: str,
        new_permission: str,
        changed_by_name: Optional[str],
        org_id: str,
    ) -> Optional[Notification]:
        """Notify a user that their folder access permission changed."""
        changer_text = f" by {changed_by_name}" if changed_by_name else ""
        new_permission_desc = "view" if new_permission == "viewer" else "view and edit"
        return await self.create_notification(
            user_id=user_id,
            notification_type=NotificationType.FOLDER_ACCESS_CHANGED,
            title="Folder Access Updated",
            message=f"Your access to '{folder_name}' changed from {old_permission} to {new_permission}{changer_text}.",
            data={
                "folder_id": folder_id,
                "folder_name": folder_name,
                "old_permission": old_permission,
                "new_permission": new_permission,
                "changed_by_name": changed_by_name,
                "org_id": org_id,
            },
            priority=NotificationPriority.NORMAL,
            action_url=f"/documents?folder={folder_id}",
        )

    async def notify_folder_access_revoked(
        self,
        user_id: str,
        folder_id: str,
        folder_name: str,
        revoked_by_name: Optional[str],
        org_id: str,
    ) -> Optional[Notification]:
        """Notify a user that their folder access was revoked."""
        revoker_text = f" by {revoked_by_name}" if revoked_by_name else ""
        return await self.create_notification(
            user_id=user_id,
            notification_type=NotificationType.FOLDER_ACCESS_REVOKED,
            title="Folder Access Revoked",
            message=f"Your access to '{folder_name}' was revoked{revoker_text}.",
            data={
                "folder_id": folder_id,
                "folder_name": folder_name,
                "revoked_by_name": revoked_by_name,
                "org_id": org_id,
            },
            priority=NotificationPriority.HIGH,
        )
