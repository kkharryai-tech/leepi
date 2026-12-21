"""
Integration tests for the tenants module.

These tests verify the complete flow of operations using real database
connections (file-based SQLite) to ensure all components work together.
"""

import pytest
import uuid
from datetime import datetime, timedelta

from app.identity.tenants.models import (
    Organization,
    Team,
    Membership,
    Invitation,
    MembershipRole,
    SubscriptionTier,
)
from app.identity.tenants.repository import (
    OrganizationRepository,
    TeamRepository,
    MembershipRepository,
    InvitationRepository,
)
from app.identity.tenants.service import TenantService
from app.identity.tenants.schemas import (
    OrganizationCreate,
    OrganizationUpdate,
    TeamCreate,
    TeamUpdate,
    MembershipCreate,
    MembershipUpdate,
    InvitationCreate,
)
from app.platform.utils.pagination import PaginationParams


def _create_service(db_session):
    """Helper to create TenantService with repositories."""
    return TenantService(
        org_repo=OrganizationRepository(db_session),
        team_repo=TeamRepository(db_session),
        membership_repo=MembershipRepository(db_session),
        invitation_repo=InvitationRepository(db_session),
    )


# ============== Test Organization Lifecycle ==============


class TestOrganizationLifecycle:
    """Integration tests for complete organization lifecycle."""

    @pytest.mark.asyncio
    async def test_full_org_lifecycle(self, db_session):
        """Test complete organization lifecycle: create, update, delete."""
        service = _create_service(db_session)
        membership_repo = MembershipRepository(db_session)
        org_repo = OrganizationRepository(db_session)
        pagination = PaginationParams(page=1, page_size=10)

        user_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(
            name="Test Organization",
            slug="test-org",
        )
        org = await service.create_organization(user_id, org_create)

        assert org.name == "Test Organization"
        assert org.slug == "test-org"
        assert org.is_deleted is False

        # Verify owner membership was created
        memberships, total = await membership_repo.list_by_org_id(org.id, pagination)
        assert total == 1
        assert len(memberships) == 1
        assert memberships[0].user_id == user_id
        assert memberships[0].role == MembershipRole.OWNER.value

        # Update organization
        org_update = OrganizationUpdate(name="Updated Organization")
        updated_org = await service.update_organization(org.id, org_update, user_id)
        assert updated_org.name == "Updated Organization"

        # Delete organization
        await service.delete_organization(org.id, user_id)

        # Verify soft delete
        deleted_org = await org_repo.get_by_id(org.id, include_deleted=True)
        assert deleted_org is not None
        assert deleted_org.is_deleted is True

        # Normal get should not find it
        not_found = await org_repo.get_by_id(org.id, include_deleted=False)
        assert not_found is None

    @pytest.mark.asyncio
    async def test_personal_organization_creation(self, db_session):
        """Test personal organization has correct defaults."""
        service = _create_service(db_session)
        user_id = str(uuid.uuid4())

        org_create = OrganizationCreate(
            name="Personal Workspace",
            slug="personal-workspace",
            is_personal=True,
        )
        org = await service.create_organization(user_id, org_create)

        assert org.is_personal is True
        assert org.subscription_tier == SubscriptionTier.FREE.value

    @pytest.mark.asyncio
    async def test_slug_uniqueness_enforcement(self, db_session):
        """Test that slug uniqueness is properly enforced."""
        service = _create_service(db_session)
        user_id = str(uuid.uuid4())

        # Create first organization
        org_create1 = OrganizationCreate(name="First Org", slug="unique-slug")
        await service.create_organization(user_id, org_create1)

        # Try to create another with same slug - should generate unique variant
        org_create2 = OrganizationCreate(name="Second Org", slug="unique-slug")
        org2 = await service.create_organization(user_id, org_create2)

        # Slug should be modified to be unique
        assert org2.slug != "unique-slug"
        assert org2.slug.startswith("unique-slug")


# ============== Test Membership Flow ==============


class TestMembershipFlow:
    """Integration tests for membership operations."""

    @pytest.mark.asyncio
    async def test_invite_accept_flow(self, db_session):
        """Test complete invitation and acceptance flow."""
        service = _create_service(db_session)
        invitation_repo = InvitationRepository(db_session)

        owner_id = str(uuid.uuid4())
        new_user_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Team Org", slug="team-org")
        org = await service.create_organization(owner_id, org_create)

        # Send invitation
        invite_create = InvitationCreate(
            email="newuser@example.com",
            role=MembershipRole.MEMBER,
        )
        invitation = await service.send_invitation(org.id, invite_create, owner_id)

        # Invitation should be pending (no accepted_at)
        assert invitation.accepted_at is None
        assert invitation.email == "newuser@example.com"

        # Accept invitation (token, user_id, user_email)
        membership = await service.accept_invitation(
            invitation.token, new_user_id, "newuser@example.com"
        )

        assert membership.user_id == new_user_id
        assert membership.org_id == org.id
        assert membership.role == MembershipRole.MEMBER.value

        # Verify invitation is now accepted
        updated_invitation = await invitation_repo.get_by_id(invitation.id)
        assert updated_invitation.is_accepted is True

    @pytest.mark.asyncio
    async def test_member_role_promotion(self, db_session):
        """Test promoting a member through role hierarchy."""
        service = _create_service(db_session)

        owner_id = str(uuid.uuid4())
        member_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Promo Org", slug="promo-org")
        org = await service.create_organization(owner_id, org_create)

        # Add member directly
        membership_create = MembershipCreate(user_id=member_id, role=MembershipRole.VIEWER)
        membership = await service.add_member(org.id, membership_create, owner_id)
        assert membership.role == MembershipRole.VIEWER.value

        # Promote to member
        update1 = MembershipUpdate(role=MembershipRole.MEMBER)
        updated1 = await service.update_member_role(org.id, member_id, update1, owner_id)
        assert updated1.role == MembershipRole.MEMBER.value

        # Promote to admin
        update2 = MembershipUpdate(role=MembershipRole.ADMIN)
        updated2 = await service.update_member_role(org.id, member_id, update2, owner_id)
        assert updated2.role == MembershipRole.ADMIN.value

    @pytest.mark.asyncio
    async def test_ownership_transfer(self, db_session):
        """Test transferring organization ownership."""
        service = _create_service(db_session)
        membership_repo = MembershipRepository(db_session)

        owner_id = str(uuid.uuid4())
        new_owner_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Transfer Org", slug="transfer-org")
        org = await service.create_organization(owner_id, org_create)

        # Add new member as admin
        membership_create = MembershipCreate(user_id=new_owner_id, role=MembershipRole.ADMIN)
        await service.add_member(org.id, membership_create, owner_id)

        # Transfer ownership
        await service.transfer_ownership(org.id, new_owner_id, owner_id)

        # Verify new owner
        new_owner_membership = await membership_repo.get_by_user_and_org(new_owner_id, org.id)
        assert new_owner_membership.role == MembershipRole.OWNER.value

        # Verify old owner is now admin
        old_owner_membership = await membership_repo.get_by_user_and_org(owner_id, org.id)
        assert old_owner_membership.role == MembershipRole.ADMIN.value

    @pytest.mark.asyncio
    async def test_member_removal(self, db_session):
        """Test removing a member from organization."""
        service = _create_service(db_session)
        membership_repo = MembershipRepository(db_session)
        pagination = PaginationParams(page=1, page_size=10)

        owner_id = str(uuid.uuid4())
        member_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Remove Org", slug="remove-org")
        org = await service.create_organization(owner_id, org_create)

        # Add member
        membership_create = MembershipCreate(user_id=member_id, role=MembershipRole.MEMBER)
        await service.add_member(org.id, membership_create, owner_id)

        # Verify member exists
        memberships, total = await membership_repo.list_by_org_id(org.id, pagination)
        assert total == 2

        # Remove member
        await service.remove_member(org.id, member_id, owner_id)

        # Verify member is removed
        memberships_after, total_after = await membership_repo.list_by_org_id(org.id, pagination)
        assert total_after == 1
        assert memberships_after[0].user_id == owner_id


# ============== Test Team Operations ==============


class TestTeamOperations:
    """Integration tests for team operations."""

    @pytest.mark.asyncio
    async def test_team_lifecycle(self, db_session):
        """Test complete team lifecycle within an organization."""
        service = _create_service(db_session)
        pagination = PaginationParams(page=1, page_size=10)

        owner_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Team Test Org", slug="team-test-org")
        org = await service.create_organization(owner_id, org_create)

        # Create team
        team_create = TeamCreate(name="Engineering", description="Engineering team")
        team = await service.create_team(org.id, team_create, owner_id)

        assert team.name == "Engineering"
        assert team.org_id == org.id
        assert team.is_default is False

        # Update team
        team_update = TeamUpdate(name="Engineering Team", description="Updated")
        updated_team = await service.update_team(org.id, team.id, team_update, owner_id)
        assert updated_team.name == "Engineering Team"

        # List teams (includes the default team created with the org + our new team)
        teams, total = await service.list_teams(org.id, owner_id, pagination)
        assert total == 2  # default team + Engineering team
        assert len(teams) == 2

        # Delete team (non-default team)
        await service.delete_team(org.id, team.id, owner_id)

        # Verify team is deleted (only default team remains)
        teams_after, total_after = await service.list_teams(org.id, owner_id, pagination)
        assert total_after == 1  # only default team remains

    @pytest.mark.asyncio
    async def test_multiple_teams(self, db_session):
        """Test creating multiple teams in an organization."""
        service = _create_service(db_session)
        pagination = PaginationParams(page=1, page_size=10)

        owner_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Multi Team Org", slug="multi-team-org")
        org = await service.create_organization(owner_id, org_create)

        # Create multiple teams
        team_names = ["Engineering", "Design", "Marketing", "Sales"]
        for name in team_names:
            team_create = TeamCreate(name=name)
            await service.create_team(org.id, team_create, owner_id)

        # List all teams (includes default team created with org + 4 created teams)
        teams, total = await service.list_teams(org.id, owner_id, pagination)
        assert total == 5  # default team + 4 created teams
        assert len(teams) == 5


# ============== Test Invitation Operations ==============


class TestInvitationOperations:
    """Integration tests for invitation operations."""

    @pytest.mark.asyncio
    async def test_invitation_cancellation(self, db_session):
        """Test cancelling a pending invitation."""
        service = _create_service(db_session)
        invitation_repo = InvitationRepository(db_session)

        owner_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Invite Cancel Org", slug="invite-cancel-org")
        org = await service.create_organization(owner_id, org_create)

        # Create invitation
        invite_create = InvitationCreate(email="cancel@example.com", role=MembershipRole.MEMBER)
        invitation = await service.send_invitation(org.id, invite_create, owner_id)

        # Cancel invitation (this deletes the invitation)
        await service.cancel_invitation(org.id, invitation.id, owner_id)

        # Verify invitation was deleted
        cancelled = await invitation_repo.get_by_id(invitation.id)
        assert cancelled is None

    @pytest.mark.asyncio
    async def test_list_pending_invitations(self, db_session):
        """Test listing only pending invitations."""
        service = _create_service(db_session)
        pagination = PaginationParams(page=1, page_size=10)

        owner_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="List Invites Org", slug="list-invites-org")
        org = await service.create_organization(owner_id, org_create)

        # Create multiple invitations
        for i in range(3):
            invite_create = InvitationCreate(
                email=f"user{i}@example.com",
                role=MembershipRole.MEMBER,
            )
            await service.send_invitation(org.id, invite_create, owner_id)

        # List pending invitations
        invitations, total = await service.list_invitations(org.id, owner_id, pagination)
        assert total == 3
        assert len(invitations) == 3

        # Cancel one (cancellation deletes the invitation)
        await service.cancel_invitation(org.id, invitations[0].id, owner_id)

        # List again - should have one less
        remaining, remaining_total = await service.list_invitations(org.id, owner_id, pagination)
        assert remaining_total == 2


# ============== Test Authorization ==============


class TestAuthorizationIntegration:
    """Integration tests for authorization rules."""

    @pytest.mark.asyncio
    async def test_viewer_cannot_modify(self, db_session):
        """Test that viewers cannot modify organization."""
        from app.platform.exceptions.base import AuthorizationError

        service = _create_service(db_session)

        owner_id = str(uuid.uuid4())
        viewer_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Auth Test Org", slug="auth-test-org")
        org = await service.create_organization(owner_id, org_create)

        # Add viewer
        membership_create = MembershipCreate(user_id=viewer_id, role=MembershipRole.VIEWER)
        await service.add_member(org.id, membership_create, owner_id)

        # Viewer should not be able to update org
        with pytest.raises(AuthorizationError):
            org_update = OrganizationUpdate(name="Hacked Org")
            await service.update_organization(org.id, org_update, viewer_id)

    @pytest.mark.asyncio
    async def test_member_cannot_manage_members(self, db_session):
        """Test that regular members cannot manage other members."""
        from app.platform.exceptions.base import AuthorizationError

        service = _create_service(db_session)

        owner_id = str(uuid.uuid4())
        member_id = str(uuid.uuid4())
        another_user_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Member Auth Org", slug="member-auth-org")
        org = await service.create_organization(owner_id, org_create)

        # Add member
        membership_create = MembershipCreate(user_id=member_id, role=MembershipRole.MEMBER)
        await service.add_member(org.id, membership_create, owner_id)

        # Member should not be able to add others
        with pytest.raises(AuthorizationError):
            another_membership = MembershipCreate(user_id=another_user_id, role=MembershipRole.VIEWER)
            await service.add_member(org.id, another_membership, member_id)

    @pytest.mark.asyncio
    async def test_admin_can_manage_members(self, db_session):
        """Test that admins can manage members."""
        service = _create_service(db_session)

        owner_id = str(uuid.uuid4())
        admin_id = str(uuid.uuid4())
        new_member_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Admin Auth Org", slug="admin-auth-org")
        org = await service.create_organization(owner_id, org_create)

        # Add admin
        admin_membership = MembershipCreate(user_id=admin_id, role=MembershipRole.ADMIN)
        await service.add_member(org.id, admin_membership, owner_id)

        # Admin should be able to add new members
        new_membership = MembershipCreate(user_id=new_member_id, role=MembershipRole.MEMBER)
        membership = await service.add_member(org.id, new_membership, admin_id)

        assert membership.user_id == new_member_id
        assert membership.role == MembershipRole.MEMBER.value


# ============== Test Edge Cases ==============


class TestEdgeCases:
    """Integration tests for edge cases and error handling."""

    @pytest.mark.asyncio
    async def test_cannot_remove_last_owner(self, db_session):
        """Test that the last owner cannot be removed."""
        from app.platform.exceptions.base import BadRequestError

        service = _create_service(db_session)

        owner_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Last Owner Org", slug="last-owner-org")
        org = await service.create_organization(owner_id, org_create)

        # Try to remove the only owner
        with pytest.raises(BadRequestError):
            await service.remove_member(org.id, owner_id, owner_id)

    @pytest.mark.asyncio
    async def test_cannot_demote_last_owner(self, db_session):
        """Test that the last owner cannot be demoted."""
        from app.platform.exceptions.base import BadRequestError

        service = _create_service(db_session)

        owner_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Demote Owner Org", slug="demote-owner-org")
        org = await service.create_organization(owner_id, org_create)

        # Try to demote the only owner (this raises BadRequestError: "Cannot change your own role")
        with pytest.raises(BadRequestError):
            update = MembershipUpdate(role=MembershipRole.ADMIN)
            await service.update_member_role(org.id, owner_id, update, owner_id)

    @pytest.mark.asyncio
    async def test_duplicate_member_prevention(self, db_session):
        """Test that duplicate memberships are prevented."""
        from app.platform.exceptions.base import ConflictError

        service = _create_service(db_session)

        owner_id = str(uuid.uuid4())
        member_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Dup Member Org", slug="dup-member-org")
        org = await service.create_organization(owner_id, org_create)

        # Add member
        membership_create = MembershipCreate(user_id=member_id, role=MembershipRole.MEMBER)
        await service.add_member(org.id, membership_create, owner_id)

        # Try to add same member again
        with pytest.raises(ConflictError):
            await service.add_member(org.id, membership_create, owner_id)

    @pytest.mark.asyncio
    async def test_expired_invitation_cannot_be_accepted(self, db_session):
        """Test that expired invitations cannot be accepted."""
        from app.platform.exceptions.base import BadRequestError

        service = _create_service(db_session)
        invitation_repo = InvitationRepository(db_session)

        owner_id = str(uuid.uuid4())
        new_user_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Expired Invite Org", slug="expired-invite-org")
        org = await service.create_organization(owner_id, org_create)

        # Create invitation
        invite_create = InvitationCreate(email="expired@example.com", role=MembershipRole.MEMBER)
        invitation = await service.send_invitation(org.id, invite_create, owner_id)

        # Manually expire the invitation
        invitation_model = await invitation_repo.get_by_id(invitation.id)
        invitation_model.expires_at = datetime.utcnow() - timedelta(days=1)
        db_session.commit()

        # Try to accept expired invitation (token, user_id, user_email)
        with pytest.raises(BadRequestError):
            await service.accept_invitation(invitation.token, new_user_id, "expired@example.com")

    @pytest.mark.asyncio
    async def test_non_member_cannot_access_org(self, db_session):
        """Test that non-members cannot access organization resources."""
        from app.platform.exceptions.base import AuthorizationError

        service = _create_service(db_session)
        pagination = PaginationParams(page=1, page_size=10)

        owner_id = str(uuid.uuid4())
        outsider_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Private Org", slug="private-org")
        org = await service.create_organization(owner_id, org_create)

        # Non-member should not be able to list teams
        with pytest.raises(AuthorizationError):
            await service.list_teams(org.id, outsider_id, pagination)


# ============== Test Concurrent Operations ==============


class TestConcurrentOperations:
    """Integration tests for concurrent access scenarios."""

    @pytest.mark.asyncio
    async def test_multiple_organizations_for_user(self, db_session):
        """Test user can be member of multiple organizations."""
        service = _create_service(db_session)
        pagination = PaginationParams(page=1, page_size=10)

        user_id = str(uuid.uuid4())

        # Create multiple organizations
        org_slugs = ["org-one", "org-two", "org-three"]
        for i, slug in enumerate(org_slugs):
            org_create = OrganizationCreate(name=f"Organization {i + 1}", slug=slug)
            await service.create_organization(user_id, org_create)

        # Get user's organizations
        orgs, total = await service.list_user_organizations(user_id, pagination)
        assert total == 3
        assert len(orgs) == 3

    @pytest.mark.asyncio
    async def test_organization_with_multiple_members(self, db_session):
        """Test organization with many members."""
        service = _create_service(db_session)
        pagination = PaginationParams(page=1, page_size=10)

        owner_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Big Team Org", slug="big-team-org")
        org = await service.create_organization(owner_id, org_create)

        # Add multiple members
        member_ids = [str(uuid.uuid4()) for _ in range(5)]
        for member_id in member_ids:
            membership_create = MembershipCreate(user_id=member_id, role=MembershipRole.MEMBER)
            await service.add_member(org.id, membership_create, owner_id)

        # List all members
        members, total = await service.list_members(org.id, owner_id, pagination)
        assert total == 6  # 5 members + 1 owner
        assert len(members) == 6


# ============== Additional Integration Tests ==============


class TestOrganizationIntegrationAdvanced:
    """Additional integration tests for organization operations."""

    @pytest.mark.asyncio
    async def test_organization_settings_update(self, db_session):
        """Test updating organization settings."""
        service = _create_service(db_session)

        owner_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(
            name="Settings Org",
            slug="settings-org",
        )
        org = await service.create_organization(owner_id, org_create)

        # Update settings
        org_update = OrganizationUpdate(
            settings={"theme": "dark", "notifications": False, "language": "en"}
        )
        updated_org = await service.update_organization(org.id, org_update, owner_id)

        assert updated_org.settings["theme"] == "dark"
        assert updated_org.settings["notifications"] is False
        assert updated_org.settings["language"] == "en"

    @pytest.mark.asyncio
    async def test_organization_subscription_tier(self, db_session):
        """Test organization subscription tier defaults."""
        service = _create_service(db_session)

        owner_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Subscription Org", slug="sub-org")
        org = await service.create_organization(owner_id, org_create)

        # Verify default tier
        assert org.subscription_tier == SubscriptionTier.FREE.value

    @pytest.mark.asyncio
    async def test_list_organizations_multiple_users(self, db_session):
        """Test listing organizations for multiple users."""
        service = _create_service(db_session)

        user1_id = str(uuid.uuid4())
        user2_id = str(uuid.uuid4())
        pagination = PaginationParams(page=1, page_size=10)

        # User 1 creates 3 organizations
        for i in range(3):
            org_create = OrganizationCreate(name=f"User1 Org {i}", slug=f"user1-org-{i}")
            await service.create_organization(user1_id, org_create)

        # User 2 creates 2 organizations
        for i in range(2):
            org_create = OrganizationCreate(name=f"User2 Org {i}", slug=f"user2-org-{i}")
            await service.create_organization(user2_id, org_create)

        # Verify each user sees only their own orgs
        user1_orgs, total1 = await service.list_user_organizations(user1_id, pagination)
        assert total1 == 3

        user2_orgs, total2 = await service.list_user_organizations(user2_id, pagination)
        assert total2 == 2


class TestTeamIntegrationAdvanced:
    """Additional integration tests for team operations."""

    @pytest.mark.asyncio
    async def test_default_team_creation(self, db_session):
        """Test that default team is created with organization."""
        service = _create_service(db_session)
        team_repo = TeamRepository(db_session)

        owner_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Default Team Org", slug="default-team-org")
        org = await service.create_organization(owner_id, org_create)

        # Verify default team exists
        default_team = await team_repo.get_default_team(org.id)
        assert default_team is not None
        assert default_team.is_default is True
        assert default_team.org_id == org.id

    @pytest.mark.asyncio
    async def test_cannot_delete_default_team(self, db_session):
        """Test that default team cannot be deleted."""
        from app.platform.exceptions.base import BadRequestError

        service = _create_service(db_session)
        team_repo = TeamRepository(db_session)

        owner_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="No Delete Default Org", slug="no-delete-default-org")
        org = await service.create_organization(owner_id, org_create)

        # Get default team
        default_team = await team_repo.get_default_team(org.id)

        # Try to delete default team
        with pytest.raises(BadRequestError):
            await service.delete_team(org.id, default_team.id, owner_id)

    @pytest.mark.asyncio
    async def test_team_name_uniqueness_per_org(self, db_session):
        """Test that team names must be unique within organization."""
        from app.platform.exceptions.base import ConflictError

        service = _create_service(db_session)

        owner_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Team Unique Org", slug="team-unique-org")
        org = await service.create_organization(owner_id, org_create)

        # Create team
        team_create = TeamCreate(name="UniqueTeam")
        await service.create_team(org.id, team_create, owner_id)

        # Try to create team with same name
        with pytest.raises(ConflictError):
            await service.create_team(org.id, team_create, owner_id)


class TestInvitationIntegrationAdvanced:
    """Additional integration tests for invitation operations."""

    @pytest.mark.asyncio
    async def test_invitation_with_different_roles(self, db_session):
        """Test invitations with different role assignments."""
        service = _create_service(db_session)

        owner_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Role Invite Org", slug="role-invite-org")
        org = await service.create_organization(owner_id, org_create)

        # Create invitations with different roles
        roles = [MembershipRole.VIEWER, MembershipRole.MEMBER, MembershipRole.ADMIN]
        for i, role in enumerate(roles):
            invite_create = InvitationCreate(
                email=f"role{i}@example.com",
                role=role,
            )
            invitation = await service.send_invitation(org.id, invite_create, owner_id)
            assert invitation.role == role.value

    @pytest.mark.asyncio
    async def test_invitation_retrieval_by_token(self, db_session):
        """Test retrieving invitation by token."""
        service = _create_service(db_session)

        owner_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Token Invite Org", slug="token-invite-org")
        org = await service.create_organization(owner_id, org_create)

        # Create invitation
        invite_create = InvitationCreate(email="token@example.com", role=MembershipRole.MEMBER)
        invitation = await service.send_invitation(org.id, invite_create, owner_id)

        # Retrieve by token
        retrieved = await service.get_invitation_by_token(invitation.token)
        assert retrieved.id == invitation.id
        assert retrieved.email == "token@example.com"

    @pytest.mark.asyncio
    async def test_duplicate_invitation_prevention(self, db_session):
        """Test that duplicate invitations to same email are prevented."""
        from app.platform.exceptions.base import ConflictError

        service = _create_service(db_session)

        owner_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Dup Invite Org", slug="dup-invite-org")
        org = await service.create_organization(owner_id, org_create)

        # Create invitation
        invite_create = InvitationCreate(email="duplicate@example.com", role=MembershipRole.MEMBER)
        await service.send_invitation(org.id, invite_create, owner_id)

        # Try to create duplicate invitation
        with pytest.raises(ConflictError):
            await service.send_invitation(org.id, invite_create, owner_id)


class TestMembershipIntegrationAdvanced:
    """Additional integration tests for membership operations."""

    @pytest.mark.asyncio
    async def test_list_members_by_organization(self, db_session):
        """Test listing members of an organization."""
        service = _create_service(db_session)
        pagination = PaginationParams(page=1, page_size=10)

        owner_id = str(uuid.uuid4())
        member_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="List Members Org", slug="list-members-org")
        org = await service.create_organization(owner_id, org_create)

        # Add member
        membership_create = MembershipCreate(user_id=member_id, role=MembershipRole.MEMBER)
        await service.add_member(org.id, membership_create, owner_id)

        # List members
        members, total = await service.list_members(org.id, owner_id, pagination)
        assert total == 2  # owner + member
        assert len(members) == 2

    @pytest.mark.asyncio
    async def test_admin_cannot_promote_to_owner(self, db_session):
        """Test that admins cannot promote members to owner."""
        from app.platform.exceptions.base import AuthorizationError

        service = _create_service(db_session)

        owner_id = str(uuid.uuid4())
        admin_id = str(uuid.uuid4())
        member_id = str(uuid.uuid4())

        # Create organization
        org_create = OrganizationCreate(name="Promote Test Org", slug="promote-test-org")
        org = await service.create_organization(owner_id, org_create)

        # Add admin
        admin_membership = MembershipCreate(user_id=admin_id, role=MembershipRole.ADMIN)
        await service.add_member(org.id, admin_membership, owner_id)

        # Add member
        member_membership = MembershipCreate(user_id=member_id, role=MembershipRole.MEMBER)
        await service.add_member(org.id, member_membership, owner_id)

        # Admin tries to promote member to owner - should fail
        with pytest.raises(AuthorizationError):
            update = MembershipUpdate(role=MembershipRole.OWNER)
            await service.update_member_role(org.id, member_id, update, admin_id)
