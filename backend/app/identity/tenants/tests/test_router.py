"""
Tests for tenant router endpoints.

Comprehensive tests for all API endpoints in the tenants module.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime
from uuid import uuid4
from fastapi import FastAPI
from fastapi.testclient import TestClient

# FIX: The tenants router was refactored to use CurrentUser (Annotated type
# from auth.dependencies) instead of standalone get_current_user_id /
# get_current_user_email functions. We now override get_current_user to
# inject a mock User object that all endpoint handlers receive via the
# CurrentUser = Annotated[User, Depends(get_current_user)] dependency chain.
from app.identity.tenants.router import router, get_tenant_service
from app.identity.auth.dependencies import get_current_user
from app.identity.tenants.service import TenantService
from app.identity.tenants.models import (
    Organization,
    Team,
    Membership,
    Invitation,
    MembershipRole,
    SubscriptionTier,
)
from app.platform.exceptions import (
    NotFoundError,
    ValidationError,
    ConflictError,
    AuthorizationError,
    BadRequestError,
)


@pytest.fixture
def mock_service():
    """Create mocked TenantService."""
    return AsyncMock(spec=TenantService)


@pytest.fixture
def app(mock_service):
    """Create FastAPI test app.

    Overrides get_current_user to return a mock User object with
    id="test-user-id" and email="test@example.com". This flows into
    all endpoints that depend on CurrentUser.
    """
    test_app = FastAPI()
    test_app.include_router(router)

    async def override_service():
        return mock_service

    # Provide a mock User object that satisfies CurrentUser dependency
    mock_user = MagicMock()
    mock_user.id = "test-user-id"
    mock_user.email = "test@example.com"
    mock_user.is_active = True
    mock_user.is_superuser = False

    async def override_current_user():
        return mock_user

    test_app.dependency_overrides[get_tenant_service] = override_service
    test_app.dependency_overrides[get_current_user] = override_current_user

    return test_app


@pytest.fixture
def client(app):
    """Create test client."""
    return TestClient(app)


@pytest.fixture
def sample_org():
    """Create sample organization for tests."""
    return Organization(
        id=str(uuid4()),
        name="Test Organization",
        slug="test-org",
        settings={},
        subscription_tier=SubscriptionTier.FREE.value,
        is_personal=False,
        owner_id="test-user-id",
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_team():
    """Create sample team for tests."""
    return Team(
        id=str(uuid4()),
        org_id=str(uuid4()),
        name="Engineering",
        description="Engineering team",
        is_default=False,
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_membership():
    """Create sample membership for tests."""
    return Membership(
        id=str(uuid4()),
        user_id="test-user-id",
        org_id=str(uuid4()),
        role=MembershipRole.OWNER.value,
        created_at=datetime.utcnow(),
        joined_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_invitation():
    """Create sample invitation for tests."""
    return Invitation(
        id=str(uuid4()),
        org_id=str(uuid4()),
        email="invitee@example.com",
        role=MembershipRole.MEMBER.value,
        token="test-token",
        expires_at=datetime.utcnow(),
        created_at=datetime.utcnow(),
    )


# ============== Organization Endpoint Tests ==============


class TestCreateOrganizationEndpoint:
    """Tests for POST /organizations endpoint."""

    def test_create_organization_201(self, client, mock_service, sample_org):
        """Test successful organization creation returns 201."""
        mock_service.create_organization.return_value = sample_org
        mock_service.org_repo = MagicMock()
        mock_service.org_repo.count_members = AsyncMock(return_value=1)

        response = client.post(
            "/api/v1/organizations",
            json={"name": "Test Organization"}
        )

        assert response.status_code == 201
        assert response.json()["name"] == "Test Organization"

    def test_create_organization_unauthenticated_401(self, app, mock_service):
        """Test unauthenticated request returns 401."""
        # Override get_current_user to raise 401 — simulating missing/invalid token
        async def raise_401():
            from fastapi import HTTPException
            raise HTTPException(status_code=401, detail="Not authenticated")

        app.dependency_overrides[get_current_user] = raise_401
        client = TestClient(app)

        response = client.post(
            "/api/v1/organizations",
            json={"name": "Test"}
        )

        assert response.status_code == 401

    def test_create_organization_invalid_data_422(self, client, mock_service):
        """Test invalid data returns 422."""
        response = client.post(
            "/api/v1/organizations",
            json={"name": ""}  # Empty name is invalid
        )

        assert response.status_code == 422


class TestGetOrganizationEndpoint:
    """Tests for GET /organizations/{org_id} endpoint."""

    def test_get_organization_200(self, client, mock_service, sample_org, sample_membership):
        """Test successful organization retrieval returns 200."""
        mock_service.get_organization.return_value = sample_org
        mock_service.get_user_membership.return_value = sample_membership
        mock_service.org_repo = MagicMock()
        mock_service.org_repo.count_members = AsyncMock(return_value=5)

        response = client.get(f"/api/v1/organizations/{sample_org.id}")

        assert response.status_code == 200
        assert response.json()["id"] == sample_org.id

    def test_get_organization_not_found_404(self, client, mock_service):
        """Test non-existent organization returns 404."""
        mock_service.get_organization.side_effect = NotFoundError("Organization", "non-existent")

        response = client.get("/api/v1/organizations/non-existent")

        assert response.status_code == 404

    def test_get_organization_not_member_403(self, client, mock_service):
        """Test non-member access returns 403."""
        mock_service.get_organization.side_effect = AuthorizationError("Not a member")

        response = client.get("/api/v1/organizations/some-org-id")

        assert response.status_code == 403


class TestUpdateOrganizationEndpoint:
    """Tests for PATCH /organizations/{org_id} endpoint."""

    def test_update_organization_200(self, client, mock_service, sample_org):
        """Test successful update returns 200."""
        sample_org.name = "Updated Name"
        mock_service.update_organization.return_value = sample_org

        response = client.patch(
            f"/api/v1/organizations/{sample_org.id}",
            json={"name": "Updated Name"}
        )

        assert response.status_code == 200
        assert response.json()["name"] == "Updated Name"

    def test_update_organization_not_admin_403(self, client, mock_service):
        """Test non-admin update returns 403."""
        mock_service.update_organization.side_effect = AuthorizationError("Admin required")

        response = client.patch(
            "/api/v1/organizations/some-org-id",
            json={"name": "New Name"}
        )

        assert response.status_code == 403

    def test_update_organization_not_found_404(self, client, mock_service):
        """Test updating non-existent org returns 404."""
        mock_service.update_organization.side_effect = NotFoundError("Organization", "non-existent")

        response = client.patch(
            "/api/v1/organizations/non-existent",
            json={"name": "New Name"}
        )

        assert response.status_code == 404


class TestDeleteOrganizationEndpoint:
    """Tests for DELETE /organizations/{org_id} endpoint."""

    def test_delete_organization_204(self, client, mock_service, sample_org):
        """Test successful deletion returns 204."""
        mock_service.delete_organization.return_value = sample_org

        response = client.delete(f"/api/v1/organizations/{sample_org.id}")

        assert response.status_code == 204

    def test_delete_organization_not_owner_403(self, client, mock_service):
        """Test non-owner deletion returns 403."""
        mock_service.delete_organization.side_effect = AuthorizationError("Owner required")

        response = client.delete("/api/v1/organizations/some-org-id")

        assert response.status_code == 403

    def test_delete_organization_not_found_404(self, client, mock_service):
        """Test deleting non-existent org returns 404."""
        mock_service.delete_organization.side_effect = NotFoundError("Organization", "non-existent")

        response = client.delete("/api/v1/organizations/non-existent")

        assert response.status_code == 404


class TestListOrganizationsEndpoint:
    """Tests for GET /organizations endpoint."""

    def test_list_organizations_200(self, client, mock_service, sample_org):
        """Test successful listing returns 200."""
        mock_service.list_user_organizations.return_value = ([sample_org], 1)

        response = client.get("/api/v1/organizations")

        assert response.status_code == 200
        assert response.json()["total"] == 1

    def test_list_organizations_pagination(self, client, mock_service, sample_org):
        """Test pagination parameters are respected."""
        mock_service.list_user_organizations.return_value = ([sample_org], 5)

        response = client.get("/api/v1/organizations?page=2&per_page=2")

        assert response.status_code == 200
        mock_service.list_user_organizations.assert_called_once()

    def test_list_organizations_empty(self, client, mock_service):
        """Test empty list returns correctly."""
        mock_service.list_user_organizations.return_value = ([], 0)

        response = client.get("/api/v1/organizations")

        assert response.status_code == 200
        assert response.json()["total"] == 0
        assert response.json()["items"] == []


# ============== Team Endpoint Tests ==============


class TestTeamEndpoints:
    """Tests for team endpoints."""

    def test_create_team_201(self, client, mock_service, sample_team):
        """Test successful team creation returns 201."""
        mock_service.create_team.return_value = sample_team

        response = client.post(
            f"/api/v1/organizations/{sample_team.org_id}/teams",
            json={"name": "Engineering"}
        )

        assert response.status_code == 201
        assert response.json()["name"] == "Engineering"

    def test_create_team_not_admin_403(self, client, mock_service):
        """Test non-admin team creation returns 403."""
        mock_service.create_team.side_effect = AuthorizationError("Admin required")

        response = client.post(
            "/api/v1/organizations/some-org/teams",
            json={"name": "Engineering"}
        )

        assert response.status_code == 403

    def test_list_teams_200(self, client, mock_service, sample_team):
        """Test successful team listing returns 200."""
        mock_service.list_teams.return_value = ([sample_team], 1)

        response = client.get(f"/api/v1/organizations/{sample_team.org_id}/teams")

        assert response.status_code == 200
        assert response.json()["total"] == 1

    def test_get_team_200(self, client, mock_service, sample_team):
        """Test successful team retrieval returns 200."""
        mock_service.get_team.return_value = sample_team
        mock_service.team_repo = MagicMock()
        mock_service.team_repo.count_members = AsyncMock(return_value=5)

        response = client.get(
            f"/api/v1/organizations/{sample_team.org_id}/teams/{sample_team.id}"
        )

        assert response.status_code == 200
        assert response.json()["name"] == "Engineering"

    def test_get_team_not_found_404(self, client, mock_service):
        """Test non-existent team returns 404."""
        mock_service.get_team.side_effect = NotFoundError("Team", "non-existent")

        response = client.get("/api/v1/organizations/org-id/teams/non-existent")

        assert response.status_code == 404

    def test_update_team_200(self, client, mock_service, sample_team):
        """Test successful team update returns 200."""
        sample_team.name = "Updated Team"
        mock_service.update_team.return_value = sample_team

        response = client.patch(
            f"/api/v1/organizations/{sample_team.org_id}/teams/{sample_team.id}",
            json={"name": "Updated Team"}
        )

        assert response.status_code == 200
        assert response.json()["name"] == "Updated Team"

    def test_delete_team_204(self, client, mock_service, sample_team):
        """Test successful team deletion returns 204."""
        mock_service.delete_team.return_value = None

        response = client.delete(
            f"/api/v1/organizations/{sample_team.org_id}/teams/{sample_team.id}"
        )

        assert response.status_code == 204

    def test_delete_default_team_400(self, client, mock_service):
        """Test deleting default team returns 400."""
        mock_service.delete_team.side_effect = BadRequestError("Cannot delete default team")

        response = client.delete("/api/v1/organizations/org-id/teams/default-team-id")

        assert response.status_code == 400


# ============== Member Endpoint Tests ==============


class TestMemberEndpoints:
    """Tests for member endpoints."""

    def test_list_members_200(self, client, mock_service, sample_membership):
        """Test successful member listing returns 200."""
        mock_service.list_members.return_value = ([sample_membership], 1)

        response = client.get("/api/v1/organizations/org-id/members")

        assert response.status_code == 200
        assert response.json()["total"] == 1

    def test_add_member_201(self, client, mock_service, sample_membership):
        """Test successful member addition returns 201."""
        mock_service.add_member.return_value = sample_membership

        response = client.post(
            "/api/v1/organizations/org-id/members",
            json={"user_id": "new-user-id", "role": "member"}
        )

        assert response.status_code == 201

    def test_add_member_not_admin_403(self, client, mock_service):
        """Test non-admin member addition returns 403."""
        mock_service.add_member.side_effect = AuthorizationError("Admin required")

        response = client.post(
            "/api/v1/organizations/org-id/members",
            json={"user_id": "new-user-id", "role": "member"}
        )

        assert response.status_code == 403

    def test_add_member_duplicate_409(self, client, mock_service):
        """Test duplicate member addition returns 409."""
        mock_service.add_member.side_effect = ConflictError("Already a member")

        response = client.post(
            "/api/v1/organizations/org-id/members",
            json={"user_id": "existing-user-id", "role": "member"}
        )

        assert response.status_code == 409

    def test_update_member_role_200(self, client, mock_service, sample_membership):
        """Test successful role update returns 200."""
        sample_membership.role = MembershipRole.ADMIN.value
        mock_service.update_member_role.return_value = sample_membership

        response = client.patch(
            "/api/v1/organizations/org-id/members/user-id",
            json={"role": "admin"}
        )

        assert response.status_code == 200

    def test_update_member_role_not_owner_403(self, client, mock_service):
        """Test non-owner role update returns 403."""
        mock_service.update_member_role.side_effect = AuthorizationError("Owner required")

        response = client.patch(
            "/api/v1/organizations/org-id/members/user-id",
            json={"role": "admin"}
        )

        assert response.status_code == 403

    def test_remove_member_204(self, client, mock_service):
        """Test successful member removal returns 204."""
        mock_service.remove_member.return_value = None

        response = client.delete("/api/v1/organizations/org-id/members/user-id")

        assert response.status_code == 204

    def test_remove_owner_400(self, client, mock_service):
        """Test removing owner returns 400."""
        mock_service.remove_member.side_effect = BadRequestError("Cannot remove owner")

        response = client.delete("/api/v1/organizations/org-id/members/owner-id")

        assert response.status_code == 400


# ============== Invitation Endpoint Tests ==============


class TestInvitationEndpoints:
    """Tests for invitation endpoints."""

    def test_send_invitation_201(self, client, mock_service, sample_invitation):
        """Test successful invitation sending returns 201."""
        mock_service.send_invitation.return_value = sample_invitation

        response = client.post(
            "/api/v1/organizations/org-id/invitations",
            json={"email": "new@example.com", "role": "member"}
        )

        assert response.status_code == 201

    def test_send_invitation_not_admin_403(self, client, mock_service):
        """Test non-admin invitation returns 403."""
        mock_service.send_invitation.side_effect = AuthorizationError("Admin required")

        response = client.post(
            "/api/v1/organizations/org-id/invitations",
            json={"email": "new@example.com", "role": "member"}
        )

        assert response.status_code == 403

    def test_send_invitation_duplicate_409(self, client, mock_service):
        """Test duplicate invitation returns 409."""
        mock_service.send_invitation.side_effect = ConflictError("Already invited")

        response = client.post(
            "/api/v1/organizations/org-id/invitations",
            json={"email": "existing@example.com", "role": "member"}
        )

        assert response.status_code == 409

    def test_list_invitations_200(self, client, mock_service, sample_invitation):
        """Test successful invitation listing returns 200."""
        mock_service.list_invitations.return_value = ([sample_invitation], 1)

        response = client.get("/api/v1/organizations/org-id/invitations")

        assert response.status_code == 200
        assert response.json()["total"] == 1

    def test_get_invitation_by_token_200(self, client, mock_service, sample_invitation, sample_org):
        """Test successful invitation retrieval by token returns 200."""
        mock_service.get_invitation_by_token.return_value = sample_invitation
        mock_service.org_repo = MagicMock()
        mock_service.org_repo.get_by_id = AsyncMock(return_value=sample_org)

        response = client.get(f"/api/v1/invitations/{sample_invitation.token}")

        assert response.status_code == 200
        assert response.json()["email"] == sample_invitation.email

    def test_get_invitation_invalid_token_404(self, client, mock_service):
        """Test invalid token returns 404."""
        mock_service.get_invitation_by_token.side_effect = NotFoundError("Invitation", "invalid")

        response = client.get("/api/v1/invitations/invalid-token")

        assert response.status_code == 404

    def test_accept_invitation_200(self, client, mock_service, sample_membership):
        """Test successful invitation acceptance returns 200."""
        mock_service.accept_invitation.return_value = sample_membership

        response = client.post("/api/v1/invitations/valid-token/accept")

        assert response.status_code == 200

    def test_accept_invitation_expired_400(self, client, mock_service):
        """Test accepting expired invitation returns 400."""
        mock_service.accept_invitation.side_effect = BadRequestError("Invitation expired")

        response = client.post("/api/v1/invitations/expired-token/accept")

        assert response.status_code == 400

    def test_cancel_invitation_204(self, client, mock_service):
        """Test successful invitation cancellation returns 204."""
        mock_service.cancel_invitation.return_value = None

        response = client.delete("/api/v1/organizations/org-id/invitations/inv-id")

        assert response.status_code == 204


# ============== Ownership Transfer Endpoint Tests ==============


class TestOwnershipTransferEndpoint:
    """Tests for ownership transfer endpoint."""

    def test_transfer_ownership_200(self, client, mock_service, sample_org):
        """Test successful ownership transfer returns 200."""
        mock_service.transfer_ownership.return_value = sample_org
        mock_service.get_organization.return_value = sample_org

        response = client.post(
            f"/api/v1/organizations/{sample_org.id}/transfer-ownership",
            json={"new_owner_id": "new-owner-id"}
        )

        assert response.status_code == 200

    def test_transfer_ownership_not_owner_403(self, client, mock_service):
        """Test non-owner transfer returns 403."""
        mock_service.transfer_ownership.side_effect = AuthorizationError("Owner required")

        response = client.post(
            "/api/v1/organizations/org-id/transfer-ownership",
            json={"new_owner_id": "new-owner-id"}
        )

        assert response.status_code == 403

    def test_transfer_ownership_non_member_404(self, client, mock_service):
        """Test transfer to non-member returns 404."""
        mock_service.transfer_ownership.side_effect = NotFoundError("Membership", "non-member")

        response = client.post(
            "/api/v1/organizations/org-id/transfer-ownership",
            json={"new_owner_id": "non-member-id"}
        )

        assert response.status_code == 404


# ============== Error Handling Tests ==============


class TestErrorHandling:
    """Tests for error handling."""

    def test_not_found_returns_404(self, client, mock_service):
        """Test NotFoundError returns 404."""
        mock_service.get_organization.side_effect = NotFoundError("Organization", "id")

        response = client.get("/api/v1/organizations/non-existent")

        assert response.status_code == 404

    def test_conflict_returns_409(self, client, mock_service):
        """Test ConflictError returns 409."""
        mock_service.create_organization.side_effect = ConflictError("Slug already exists")
        mock_service.org_repo = MagicMock()
        mock_service.org_repo.count_members = AsyncMock(return_value=1)

        response = client.post(
            "/api/v1/organizations",
            json={"name": "Test", "slug": "existing-slug"}
        )

        assert response.status_code == 409

    def test_authorization_error_returns_403(self, client, mock_service):
        """Test AuthorizationError returns 403."""
        mock_service.update_organization.side_effect = AuthorizationError("Permission denied")

        response = client.patch(
            "/api/v1/organizations/org-id",
            json={"name": "New Name"}
        )

        assert response.status_code == 403

    def test_validation_error_returns_422(self, client, mock_service):
        """Test ValidationError returns 422."""
        mock_service.create_organization.side_effect = ValidationError("Invalid data", field="name")

        response = client.post(
            "/api/v1/organizations",
            json={"name": "Test"}
        )

        assert response.status_code == 422

    def test_bad_request_returns_400(self, client, mock_service):
        """Test BadRequestError returns 400."""
        mock_service.delete_team.side_effect = BadRequestError("Cannot delete default team")

        response = client.delete("/api/v1/organizations/org-id/teams/default-team")

        assert response.status_code == 400


# ============== Additional Organization Tests ==============


class TestOrganizationEndpointsAdvanced:
    """Additional tests for organization endpoints."""

    def test_create_organization_with_custom_slug(self, client, mock_service, sample_org):
        """Test creating organization with custom slug."""
        sample_org.slug = "custom-slug"
        mock_service.create_organization.return_value = sample_org
        mock_service.org_repo = MagicMock()
        mock_service.org_repo.count_members = AsyncMock(return_value=1)

        response = client.post(
            "/api/v1/organizations",
            json={"name": "Test Organization", "slug": "custom-slug"}
        )

        assert response.status_code == 201
        assert response.json()["slug"] == "custom-slug"

    def test_update_organization_settings(self, client, mock_service, sample_org):
        """Test updating organization settings."""
        sample_org.settings = {"theme": "dark"}
        mock_service.update_organization.return_value = sample_org

        response = client.patch(
            f"/api/v1/organizations/{sample_org.id}",
            json={"settings": {"theme": "dark"}}
        )

        assert response.status_code == 200
        assert response.json()["settings"]["theme"] == "dark"

    def test_update_organization_logo_url(self, client, mock_service, sample_org):
        """Test updating organization logo URL."""
        sample_org.logo_url = "https://example.com/logo.png"
        mock_service.update_organization.return_value = sample_org

        response = client.patch(
            f"/api/v1/organizations/{sample_org.id}",
            json={"logo_url": "https://example.com/logo.png"}
        )

        assert response.status_code == 200
        assert response.json()["logo_url"] == "https://example.com/logo.png"

    def test_list_organizations_page_2(self, client, mock_service, sample_org):
        """Test listing organizations on page 2."""
        mock_service.list_user_organizations.return_value = ([sample_org], 10)

        response = client.get("/api/v1/organizations?page=2&per_page=5")

        assert response.status_code == 200
        assert response.json()["page"] == 2
        assert response.json()["per_page"] == 5

    def test_create_personal_organization(self, client, mock_service, sample_org):
        """Test creating personal organization."""
        sample_org.is_personal = True
        mock_service.create_organization.return_value = sample_org
        mock_service.org_repo = MagicMock()
        mock_service.org_repo.count_members = AsyncMock(return_value=1)

        response = client.post(
            "/api/v1/organizations",
            json={"name": "Personal Workspace", "is_personal": True}
        )

        assert response.status_code == 201
        assert response.json()["is_personal"] is True


# ============== Additional Team Tests ==============


class TestTeamEndpointsAdvanced:
    """Additional tests for team endpoints."""

    def test_create_team_with_description(self, client, mock_service, sample_team):
        """Test creating team with description."""
        mock_service.create_team.return_value = sample_team

        response = client.post(
            f"/api/v1/organizations/{sample_team.org_id}/teams",
            json={"name": "Engineering", "description": "Engineering team"}
        )

        assert response.status_code == 201
        assert response.json()["description"] == "Engineering team"

    def test_list_teams_pagination(self, client, mock_service, sample_team):
        """Test team listing pagination."""
        mock_service.list_teams.return_value = ([sample_team], 10)

        response = client.get(f"/api/v1/organizations/{sample_team.org_id}/teams?page=2&per_page=5")

        assert response.status_code == 200
        assert response.json()["page"] == 2
        mock_service.list_teams.assert_called_once()

    def test_update_team_description(self, client, mock_service, sample_team):
        """Test updating team description."""
        sample_team.description = "Updated description"
        mock_service.update_team.return_value = sample_team

        response = client.patch(
            f"/api/v1/organizations/{sample_team.org_id}/teams/{sample_team.id}",
            json={"description": "Updated description"}
        )

        assert response.status_code == 200
        assert response.json()["description"] == "Updated description"

    def test_delete_team_not_found_404(self, client, mock_service):
        """Test deleting non-existent team returns 404."""
        mock_service.delete_team.side_effect = NotFoundError("Team", "non-existent")

        response = client.delete("/api/v1/organizations/org-id/teams/non-existent")

        assert response.status_code == 404

    def test_update_team_not_found_404(self, client, mock_service):
        """Test updating non-existent team returns 404."""
        mock_service.update_team.side_effect = NotFoundError("Team", "non-existent")

        response = client.patch(
            "/api/v1/organizations/org-id/teams/non-existent",
            json={"name": "Updated"}
        )

        assert response.status_code == 404


# ============== Additional Member Tests ==============


class TestMemberEndpointsAdvanced:
    """Additional tests for member endpoints."""

    def test_list_members_pagination(self, client, mock_service, sample_membership):
        """Test member listing pagination."""
        mock_service.list_members.return_value = ([sample_membership], 20)

        response = client.get("/api/v1/organizations/org-id/members?page=3&per_page=5")

        assert response.status_code == 200
        assert response.json()["page"] == 3
        assert response.json()["total"] == 20

    def test_update_member_role_to_viewer(self, client, mock_service, sample_membership):
        """Test updating member role to viewer."""
        sample_membership.role = MembershipRole.VIEWER.value
        mock_service.update_member_role.return_value = sample_membership

        response = client.patch(
            "/api/v1/organizations/org-id/members/user-id",
            json={"role": "viewer"}
        )

        assert response.status_code == 200
        assert response.json()["role"] == "viewer"

    def test_remove_member_not_found_404(self, client, mock_service):
        """Test removing non-existent member returns 404."""
        mock_service.remove_member.side_effect = NotFoundError("Membership", "non-existent")

        response = client.delete("/api/v1/organizations/org-id/members/non-existent")

        assert response.status_code == 404

    def test_add_member_with_viewer_role(self, client, mock_service, sample_membership):
        """Test adding member with viewer role."""
        sample_membership.role = MembershipRole.VIEWER.value
        mock_service.add_member.return_value = sample_membership

        response = client.post(
            "/api/v1/organizations/org-id/members",
            json={"user_id": "new-user-id", "role": "viewer"}
        )

        assert response.status_code == 201
        assert response.json()["role"] == "viewer"


# ============== Additional Invitation Tests ==============


class TestInvitationEndpointsAdvanced:
    """Additional tests for invitation endpoints."""

    def test_list_invitations_pagination(self, client, mock_service, sample_invitation):
        """Test invitation listing pagination."""
        mock_service.list_invitations.return_value = ([sample_invitation], 15)

        response = client.get("/api/v1/organizations/org-id/invitations?page=2&per_page=5")

        assert response.status_code == 200
        assert response.json()["page"] == 2
        assert response.json()["total"] == 15

    def test_send_invitation_with_admin_role(self, client, mock_service, sample_invitation):
        """Test sending invitation with admin role."""
        sample_invitation.role = MembershipRole.ADMIN.value
        mock_service.send_invitation.return_value = sample_invitation

        response = client.post(
            "/api/v1/organizations/org-id/invitations",
            json={"email": "admin@example.com", "role": "admin"}
        )

        assert response.status_code == 201
        assert response.json()["role"] == "admin"

    def test_cancel_invitation_not_found_404(self, client, mock_service):
        """Test canceling non-existent invitation returns 404."""
        mock_service.cancel_invitation.side_effect = NotFoundError("Invitation", "non-existent")

        response = client.delete("/api/v1/organizations/org-id/invitations/non-existent")

        assert response.status_code == 404

    def test_accept_invitation_already_member_409(self, client, mock_service):
        """Test accepting invitation when already a member returns 409."""
        mock_service.accept_invitation.side_effect = ConflictError("Already a member")

        response = client.post("/api/v1/invitations/valid-token/accept")

        assert response.status_code == 409

    def test_accept_invitation_token_not_found_404(self, client, mock_service):
        """Test accepting invitation with invalid token returns 404."""
        mock_service.accept_invitation.side_effect = NotFoundError("Invitation", "invalid")

        response = client.post("/api/v1/invitations/invalid-token/accept")

        assert response.status_code == 404

    def test_send_invitation_invalid_email_422(self, client, mock_service):
        """Test sending invitation with invalid email returns 422."""
        response = client.post(
            "/api/v1/organizations/org-id/invitations",
            json={"email": "not-an-email", "role": "member"}
        )

        assert response.status_code == 422
