"""
Invitation manager for handling invitation-specific business logic.

Provides higher-level operations for invitation management including
sending, accepting, and cancelling invitations.
"""

from datetime import datetime, timedelta, timezone
from typing import List, Optional, Protocol, Tuple
from uuid import uuid4

from app.identity.tenants.models import Invitation, MembershipRole
from app.identity.tenants.repository import IInvitationRepository
from app.identity.tenants.invitation.token import generate_invitation_token
from app.platform.utils.pagination import PaginationParams


class IInvitationManager(Protocol):
    """Protocol defining the invitation manager interface."""

    async def create_invitation(
        self,
        org_id: str,
        email: str,
        role: MembershipRole,
        invited_by_id: str,
        expires_in_days: int = 7,
    ) -> Invitation:
        """Create a new invitation."""
        ...

    async def get_by_token(self, token: str) -> Optional[Invitation]:
        """Get invitation by token."""
        ...

    async def accept(self, invitation_id: str) -> Optional[Invitation]:
        """Mark invitation as accepted."""
        ...

    async def cancel(self, invitation_id: str) -> bool:
        """Cancel an invitation."""
        ...

    async def list_pending(
        self, org_id: str, pagination: PaginationParams
    ) -> Tuple[List[Invitation], int]:
        """List pending invitations for an organization."""
        ...


class InvitationManager:
    """
    Manager for invitation operations.

    Provides business logic for creating, validating, and managing
    organization invitations.
    """

    # Default invitation expiry in days
    DEFAULT_EXPIRY_DAYS = 7

    # Maximum expiry in days
    MAX_EXPIRY_DAYS = 30

    def __init__(self, repository: IInvitationRepository):
        """
        Initialize the manager.

        Args:
            repository: Invitation repository for data access
        """
        self.repository = repository

    async def create_invitation(
        self,
        org_id: str,
        email: str,
        role: MembershipRole,
        invited_by_id: str,
        expires_in_days: int = DEFAULT_EXPIRY_DAYS,
    ) -> Invitation:
        """
        Create a new invitation.

        Args:
            org_id: Organization ID
            email: Email to invite
            role: Role to assign when invitation is accepted
            invited_by_id: ID of the user sending the invitation
            expires_in_days: Number of days until invitation expires

        Returns:
            The created invitation

        Raises:
            ValueError: If validation fails
        """
        # Normalize email
        email = email.lower().strip()

        # Validate email format
        if not self._is_valid_email(email):
            raise ValueError("Invalid email format")

        # Validate expiry
        if expires_in_days < 1:
            expires_in_days = 1
        elif expires_in_days > self.MAX_EXPIRY_DAYS:
            expires_in_days = self.MAX_EXPIRY_DAYS

        # Check for existing pending invitation
        existing = await self.repository.get_by_email_and_org(email, org_id)
        if existing and not existing.is_expired and not existing.is_accepted:
            raise ValueError(f"An invitation has already been sent to {email}")

        # Generate unique token
        token = await self._generate_unique_token()

        # Calculate expiry
        expires_at = datetime.now(timezone.utc) + timedelta(days=expires_in_days)

        invitation = Invitation(
            id=str(uuid4()),
            org_id=org_id,
            email=email,
            role=role.value,
            token=token,
            expires_at=expires_at,
            invited_by_id=invited_by_id,
        )

        return await self.repository.create(invitation)

    async def get_by_id(self, invitation_id: str) -> Optional[Invitation]:
        """Get invitation by ID."""
        return await self.repository.get_by_id(invitation_id)

    async def get_by_token(self, token: str) -> Optional[Invitation]:
        """Get invitation by token."""
        return await self.repository.get_by_token(token)

    async def get_by_email_and_org(
        self, email: str, org_id: str
    ) -> Optional[Invitation]:
        """Get invitation by email and organization."""
        email = email.lower().strip()
        return await self.repository.get_by_email_and_org(email, org_id)

    async def accept(self, invitation_id: str) -> Optional[Invitation]:
        """
        Mark invitation as accepted.

        Args:
            invitation_id: Invitation ID

        Returns:
            Updated invitation or None if not found

        Raises:
            ValueError: If invitation is expired or already accepted
        """
        invitation = await self.repository.get_by_id(invitation_id)
        if not invitation:
            return None

        if invitation.is_expired:
            raise ValueError("This invitation has expired")

        if invitation.is_accepted:
            raise ValueError("This invitation has already been accepted")

        return await self.repository.mark_accepted(invitation)

    async def cancel(self, invitation_id: str) -> bool:
        """
        Cancel an invitation.

        Args:
            invitation_id: Invitation ID

        Returns:
            True if cancelled, False if not found

        Raises:
            ValueError: If invitation is already accepted
        """
        invitation = await self.repository.get_by_id(invitation_id)
        if not invitation:
            return False

        if invitation.is_accepted:
            raise ValueError("Cannot cancel an already accepted invitation")

        await self.repository.delete(invitation)
        return True

    async def list_pending(
        self, org_id: str, pagination: PaginationParams
    ) -> Tuple[List[Invitation], int]:
        """
        List pending invitations for an organization.

        Args:
            org_id: Organization ID
            pagination: Pagination parameters

        Returns:
            Tuple of (invitations, total_count)
        """
        return await self.repository.list_pending_by_org(org_id, pagination)

    async def list_by_email(self, email: str) -> List[Invitation]:
        """
        List all pending invitations for an email.

        Args:
            email: Email address

        Returns:
            List of pending invitations
        """
        email = email.lower().strip()
        return await self.repository.list_by_email(email)

    async def resend(self, invitation_id: str, expires_in_days: int = DEFAULT_EXPIRY_DAYS) -> Optional[Invitation]:
        """
        Resend an invitation with a new token and expiry.

        Args:
            invitation_id: Invitation ID
            expires_in_days: New expiry in days

        Returns:
            Updated invitation or None if not found

        Raises:
            ValueError: If invitation is already accepted
        """
        invitation = await self.repository.get_by_id(invitation_id)
        if not invitation:
            return None

        if invitation.is_accepted:
            raise ValueError("Cannot resend an already accepted invitation")

        # Generate new token
        new_token = await self._generate_unique_token()

        # Calculate new expiry
        new_expires_at = datetime.now(timezone.utc) + timedelta(days=expires_in_days)

        invitation.token = new_token
        invitation.expires_at = new_expires_at

        return await self.repository.update(invitation)

    async def cleanup_expired(self, org_id: Optional[str] = None) -> int:
        """
        Delete expired invitations.

        Args:
            org_id: Optional organization ID to limit cleanup

        Returns:
            Number of invitations deleted
        """
        return await self.repository.delete_expired(org_id)

    async def count_pending(self, org_id: str) -> int:
        """
        Count pending invitations for an organization.

        Args:
            org_id: Organization ID

        Returns:
            Number of pending invitations
        """
        return await self.repository.count_pending(org_id)

    async def validate_token(self, token: str) -> Tuple[bool, Optional[str], Optional[Invitation]]:
        """
        Validate an invitation token.

        Args:
            token: Token to validate

        Returns:
            Tuple of (is_valid, error_message, invitation)
        """
        invitation = await self.repository.get_by_token(token)

        if not invitation:
            return False, "Invalid invitation token", None

        if invitation.is_expired:
            return False, "This invitation has expired", invitation

        if invitation.is_accepted:
            return False, "This invitation has already been accepted", invitation

        return True, None, invitation

    async def _generate_unique_token(self) -> str:
        """Generate a unique invitation token."""
        token = generate_invitation_token()
        while await self.repository.token_exists(token):
            token = generate_invitation_token()
        return token

    def _is_valid_email(self, email: str) -> bool:
        """Basic email validation."""
        if not email:
            return False
        if "@" not in email:
            return False
        parts = email.split("@")
        if len(parts) != 2:
            return False
        local, domain = parts
        if not local or not domain:
            return False
        if "." not in domain:
            return False
        return True
