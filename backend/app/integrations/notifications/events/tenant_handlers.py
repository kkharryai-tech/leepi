"""
Event handlers for tenant domain events.

Subscribes to tenant events and dispatches notifications and emails.
"""

from typing import Optional, List
import structlog

from app.platform.events import subscribe_to, handler_registry, register_handler
from app.identity.tenants.events import (
    InvitationSent,
    InvitationAccepted,
    InvitationCancelled,
    InvitationExpired,
    MemberAdded,
    MemberRemoved,
    MemberRoleChanged,
    OwnershipTransferred,
    TeamCreated,
    TeamDeleted,
    OrganizationDeleted,
)
from app.integrations.notifications.models import NotificationType, NotificationPriority
from app.integrations.notifications.service import NotificationService
from app.integrations.notifications.repository import NotificationRepository
from app.integrations.notifications.email.service import EmailService, EmailConfig

logger = structlog.get_logger(__name__)


class TenantEventHandler:
    """
    Handler for tenant domain events.

    Dispatches in-app notifications and emails based on tenant events.
    """

    def __init__(
        self,
        notification_service: NotificationService,
        email_service: EmailService,
        get_user_email: Optional[callable] = None,
        get_user_name: Optional[callable] = None,
        get_org_members: Optional[callable] = None,
        get_org_admins: Optional[callable] = None,
    ):
        """
        Initialize the handler.

        Args:
            notification_service: Service for creating notifications
            email_service: Service for sending emails
            get_user_email: Callback to get user email by ID
            get_user_name: Callback to get user display name by ID
            get_org_members: Callback to get organization member user IDs
            get_org_admins: Callback to get organization admin user IDs
        """
        self.notification_service = notification_service
        self.email_service = email_service
        self._get_user_email = get_user_email or self._default_get_user_email
        self._get_user_name = get_user_name or self._default_get_user_name
        self._get_org_members = get_org_members or self._default_get_org_members
        self._get_org_admins = get_org_admins or self._default_get_org_admins

    async def _default_get_user_email(self, user_id: str) -> Optional[str]:
        """Default implementation - should be replaced with actual user lookup."""
        logger.warning("Using default get_user_email - no actual lookup", user_id=user_id)
        return None

    async def _default_get_user_name(self, user_id: str) -> Optional[str]:
        """Default implementation - should be replaced with actual user lookup."""
        logger.warning("Using default get_user_name - no actual lookup", user_id=user_id)
        return None

    async def _default_get_org_members(self, org_id: str) -> List[str]:
        """Default implementation - should be replaced with actual lookup."""
        logger.warning("Using default get_org_members - no actual lookup", org_id=org_id)
        return []

    async def _default_get_org_admins(self, org_id: str) -> List[str]:
        """Default implementation - should be replaced with actual lookup."""
        logger.warning("Using default get_org_admins - no actual lookup", org_id=org_id)
        return []

    # ============== Invitation Event Handlers ==============

    async def handle_invitation_sent(self, event: InvitationSent) -> None:
        """
        Handle InvitationSent event.

        Actions:
        - Send email to invitee with accept link
        - Create in-app notification for inviter
        """
        logger.info(
            "Handling InvitationSent event",
            invitation_id=event.invitation_id,
            email=event.email,
            org_id=event.org_id,
        )

        # Get inviter name
        inviter_name = None
        if event.invited_by:
            inviter_name = await self._get_user_name(event.invited_by)

        # Get org name from metadata (should be passed in event or looked up)
        org_name = event.metadata.get("org_name", "the organization")

        # Build accept URL
        accept_url = f"https://leepi.ai/invitations/{event.metadata.get('token', event.invitation_id)}"

        # Send email to invitee
        try:
            await self.email_service.send_invitation(
                to_email=event.email,
                org_name=org_name,
                inviter_name=inviter_name,
                role=event.role,
                accept_url=accept_url,
                expires_at=event.expires_at,
            )
            logger.info("Invitation email sent", to=event.email)
        except Exception as e:
            logger.exception("Failed to send invitation email", error=str(e))

        # Create notification for inviter
        if event.invited_by:
            await self.notification_service.notify_invitation_sent(
                inviter_id=event.invited_by,
                org_id=event.org_id,
                org_name=org_name,
                invitee_email=event.email,
                role=event.role,
            )

    async def handle_invitation_accepted(self, event: InvitationAccepted) -> None:
        """
        Handle InvitationAccepted event.

        Actions:
        - Notify org admins "{user} joined {org}"
        """
        logger.info(
            "Handling InvitationAccepted event",
            invitation_id=event.invitation_id,
            user_id=event.accepted_by_user_id,
            org_id=event.org_id,
        )

        org_name = event.metadata.get("org_name", "the organization")

        # Get new member info
        member_name = await self._get_user_name(event.accepted_by_user_id)
        member_email = event.email

        # Get org admins to notify
        admin_ids = await self._get_org_admins(event.org_id)

        if admin_ids:
            await self.notification_service.notify_member_joined(
                admin_user_ids=admin_ids,
                org_id=event.org_id,
                org_name=org_name,
                new_member_name=member_name,
                new_member_email=member_email,
                actor_id=event.accepted_by_user_id,
            )

    # ============== Member Event Handlers ==============

    async def handle_member_added(self, event: MemberAdded) -> None:
        """
        Handle MemberAdded event.

        Actions:
        - Send welcome notification to new member
        - Send welcome email to new member
        """
        logger.info(
            "Handling MemberAdded event",
            member_user_id=event.member_user_id,
            org_id=event.org_id,
            via_invitation=event.via_invitation,
        )

        org_name = event.metadata.get("org_name", "the organization")

        # Send welcome notification
        await self.notification_service.notify_welcome(
            user_id=event.member_user_id,
            org_id=event.org_id,
            org_name=org_name,
        )

        # Send welcome email
        member_email = await self._get_user_email(event.member_user_id)
        member_name = await self._get_user_name(event.member_user_id)

        if member_email:
            try:
                await self.email_service.send_welcome(
                    to_email=member_email,
                    user_name=member_name,
                    org_name=org_name,
                )
            except Exception as e:
                logger.exception("Failed to send welcome email", error=str(e))

    async def handle_member_removed(self, event: MemberRemoved) -> None:
        """
        Handle MemberRemoved event.

        Actions:
        - Send notification to removed member
        - Send email to removed member
        """
        logger.info(
            "Handling MemberRemoved event",
            member_user_id=event.member_user_id,
            org_id=event.org_id,
        )

        org_name = event.metadata.get("org_name", "the organization")

        # Send notification to removed member
        await self.notification_service.notify_member_removed(
            user_id=event.member_user_id,
            org_id=event.org_id,
            org_name=org_name,
        )

        # Send email to removed member
        member_email = await self._get_user_email(event.member_user_id)

        if member_email:
            try:
                await self.email_service.send_member_removed(
                    to_email=member_email,
                    org_name=org_name,
                )
            except Exception as e:
                logger.exception("Failed to send member removed email", error=str(e))

    async def handle_member_role_changed(self, event: MemberRoleChanged) -> None:
        """
        Handle MemberRoleChanged event.

        Actions:
        - Notify user "Your role changed to {role}"
        - Send email notification
        """
        logger.info(
            "Handling MemberRoleChanged event",
            member_user_id=event.member_user_id,
            old_role=event.old_role,
            new_role=event.new_role,
            org_id=event.org_id,
        )

        org_name = event.metadata.get("org_name", "the organization")

        # Send notification
        await self.notification_service.notify_role_changed(
            user_id=event.member_user_id,
            org_id=event.org_id,
            org_name=org_name,
            old_role=event.old_role,
            new_role=event.new_role,
        )

        # Send email
        member_email = await self._get_user_email(event.member_user_id)

        if member_email:
            try:
                await self.email_service.send_role_changed(
                    to_email=member_email,
                    org_name=org_name,
                    old_role=event.old_role,
                    new_role=event.new_role,
                )
            except Exception as e:
                logger.exception("Failed to send role changed email", error=str(e))

    # ============== Ownership Event Handlers ==============

    async def handle_ownership_transferred(self, event: OwnershipTransferred) -> None:
        """
        Handle OwnershipTransferred event.

        Actions:
        - Email both old and new owner
        - Notify both with in-app notifications
        """
        logger.info(
            "Handling OwnershipTransferred event",
            old_owner_id=event.old_owner_id,
            new_owner_id=event.new_owner_id,
            org_id=event.org_id,
        )

        org_name = event.metadata.get("org_name", "the organization")

        # Get names for emails
        old_owner_name = await self._get_user_name(event.old_owner_id)
        new_owner_name = await self._get_user_name(event.new_owner_id)

        # Send notifications
        await self.notification_service.notify_ownership_transferred(
            old_owner_id=event.old_owner_id,
            new_owner_id=event.new_owner_id,
            org_id=event.org_id,
            org_name=org_name,
        )

        # Send emails
        old_owner_email = await self._get_user_email(event.old_owner_id)
        new_owner_email = await self._get_user_email(event.new_owner_id)

        if old_owner_email:
            try:
                await self.email_service.send_ownership_transfer(
                    to_email=old_owner_email,
                    org_name=org_name,
                    is_new_owner=False,
                    other_party_name=new_owner_name,
                )
            except Exception as e:
                logger.exception("Failed to send ownership email to old owner", error=str(e))

        if new_owner_email:
            try:
                await self.email_service.send_ownership_transfer(
                    to_email=new_owner_email,
                    org_name=org_name,
                    is_new_owner=True,
                    other_party_name=old_owner_name,
                )
            except Exception as e:
                logger.exception("Failed to send ownership email to new owner", error=str(e))

    # ============== Team Event Handlers ==============

    async def handle_team_created(self, event: TeamCreated) -> None:
        """
        Handle TeamCreated event.

        Actions:
        - Notify org members about new team
        """
        logger.info(
            "Handling TeamCreated event",
            team_id=event.team_id,
            team_name=event.name,
            org_id=event.org_id,
        )

        # Skip default team notifications
        if event.is_default:
            return

        org_name = event.metadata.get("org_name", "the organization")
        creator_name = None
        if event.user_id:
            creator_name = await self._get_user_name(event.user_id)

        # Get all org members
        member_ids = await self._get_org_members(event.org_id)

        if member_ids:
            await self.notification_service.notify_team_created(
                member_user_ids=member_ids,
                org_id=event.org_id,
                org_name=org_name,
                team_id=event.team_id,
                team_name=event.name,
                creator_id=event.user_id,
                creator_name=creator_name,
            )

    async def handle_team_deleted(self, event: TeamDeleted) -> None:
        """
        Handle TeamDeleted event.

        Actions:
        - No notification currently (team deletion is admin action)
        """
        logger.info(
            "Handling TeamDeleted event",
            team_id=event.team_id,
            team_name=event.name,
            org_id=event.org_id,
        )
        # No notification for team deletion currently

    # ============== Organization Event Handlers ==============

    async def handle_organization_deleted(self, event: OrganizationDeleted) -> None:
        """
        Handle OrganizationDeleted event.

        Actions:
        - Notify all members that org was deleted
        """
        logger.info(
            "Handling OrganizationDeleted event",
            org_id=event.org_id,
            org_name=event.name,
        )

        # Get all org members
        member_ids = await self._get_org_members(event.org_id)

        if member_ids:
            await self.notification_service.notify_organization_deleted(
                member_user_ids=member_ids,
                org_id=event.org_id,
                org_name=event.name,
                deleted_by_id=event.deleted_by,
            )


def register_tenant_handlers(
    notification_service: NotificationService,
    email_service: EmailService,
    get_user_email: Optional[callable] = None,
    get_user_name: Optional[callable] = None,
    get_org_members: Optional[callable] = None,
    get_org_admins: Optional[callable] = None,
) -> TenantEventHandler:
    """
    Register all tenant event handlers.

    Args:
        notification_service: Service for creating notifications
        email_service: Service for sending emails
        get_user_email: Callback to get user email by ID
        get_user_name: Callback to get user display name by ID
        get_org_members: Callback to get organization member user IDs
        get_org_admins: Callback to get organization admin user IDs

    Returns:
        TenantEventHandler instance
    """
    handler = TenantEventHandler(
        notification_service=notification_service,
        email_service=email_service,
        get_user_email=get_user_email,
        get_user_name=get_user_name,
        get_org_members=get_org_members,
        get_org_admins=get_org_admins,
    )

    # Register handlers with the event bus
    register_handler(
        InvitationSent,
        handler.handle_invitation_sent,
        description="Send invitation email and notify inviter",
        priority=10,
    )

    register_handler(
        InvitationAccepted,
        handler.handle_invitation_accepted,
        description="Notify admins about new member",
        priority=10,
    )

    register_handler(
        MemberAdded,
        handler.handle_member_added,
        description="Send welcome notification and email",
        priority=10,
    )

    register_handler(
        MemberRemoved,
        handler.handle_member_removed,
        description="Notify removed member",
        priority=10,
    )

    register_handler(
        MemberRoleChanged,
        handler.handle_member_role_changed,
        description="Notify member about role change",
        priority=10,
    )

    register_handler(
        OwnershipTransferred,
        handler.handle_ownership_transferred,
        description="Notify old and new owners",
        priority=10,
    )

    register_handler(
        TeamCreated,
        handler.handle_team_created,
        description="Notify org members about new team",
        priority=5,
    )

    register_handler(
        TeamDeleted,
        handler.handle_team_deleted,
        description="Handle team deletion",
        priority=5,
    )

    register_handler(
        OrganizationDeleted,
        handler.handle_organization_deleted,
        description="Notify all members about org deletion",
        priority=10,
    )

    logger.info("Tenant event handlers registered")

    return handler
