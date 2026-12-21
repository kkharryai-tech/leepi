"""
Tests for user API endpoints.

Tests FastAPI router endpoints for user management.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime
from uuid import uuid4
from fastapi import FastAPI
from fastapi.testclient import TestClient

# FIX: get_current_admin_user_id was removed from users/router.py. Admin
# endpoints now use CurrentSuperuser = Annotated[User, Depends(get_current_superuser)]
# from auth.dependencies. We override get_current_superuser for admin tests.
from app.identity.users.router import router, get_user_service
from app.identity.auth.dependencies import get_current_user_id, get_current_superuser
from app.identity.users.models import User, UserProfile, UserPreferences
from app.identity.users.service import UserService
from app.platform.exceptions import NotFoundError, ValidationError, ConflictError, AuthorizationError


@pytest.fixture
def mock_service():
    """Create mocked UserService."""
    return AsyncMock(spec=UserService)


@pytest.fixture
def app(mock_service):
    """Create test FastAPI application."""
    app = FastAPI()
    app.include_router(router)

    # Override dependencies
    app.dependency_overrides[get_user_service] = lambda: mock_service

    return app


@pytest.fixture
def authenticated_app(app, mock_service):
    """Create test app with authenticated user."""
    user_id = str(uuid4())

    async def get_test_user_id():
        return user_id

    app.dependency_overrides[get_current_user_id] = get_test_user_id

    return app, user_id


@pytest.fixture
def admin_app(app, mock_service):
    """Create test app with admin user.

    Overrides both get_current_user_id (for non-admin endpoints) and
    get_current_superuser (for admin endpoints that use CurrentSuperuser).
    """
    admin_id = str(uuid4())

    async def get_test_admin_id():
        return admin_id

    # Mock superuser object for admin endpoints (CurrentSuperuser dependency)
    mock_admin = MagicMock()
    mock_admin.id = admin_id
    mock_admin.is_active = True
    mock_admin.is_superuser = True

    async def get_test_superuser():
        return mock_admin

    app.dependency_overrides[get_current_user_id] = get_test_admin_id
    app.dependency_overrides[get_current_superuser] = get_test_superuser

    return app, admin_id


@pytest.fixture
def sample_user():
    """Create sample user for testing."""
    return User(
        id=str(uuid4()),
        email="test@example.com",
        is_active=True,
        is_verified=False,
        is_superuser=False,
        created_at=datetime.utcnow(),
        updated_at=None,
    )


@pytest.fixture
def sample_profile(sample_user):
    """Create sample profile for testing."""
    return UserProfile(
        id=str(uuid4()),
        user_id=sample_user.id,
        display_name="Test User",
        avatar_url=None,
        bio="Test bio",
        timezone="UTC",
        language="en",
        created_at=datetime.utcnow(),
        updated_at=None,
    )


@pytest.fixture
def sample_preferences(sample_user):
    """Create sample preferences for testing."""
    return UserPreferences(
        id=str(uuid4()),
        user_id=sample_user.id,
        theme="system",
        email_notifications=True,
        keyboard_shortcuts_enabled=True,
        sidebar_collapsed=False,
        default_llm_provider=None,
        created_at=datetime.utcnow(),
        updated_at=None,
    )


class TestGetCurrentUser:
    """Tests for GET /users/me endpoint."""

    def test_get_me_authenticated(self, authenticated_app, mock_service, sample_user, sample_profile, sample_preferences):
        """Test GET /users/me returns current user."""
        app, user_id = authenticated_app
        sample_user.id = user_id
        sample_profile.user_id = user_id
        sample_preferences.user_id = user_id

        mock_service.get_user_by_id.return_value = sample_user
        mock_service.get_profile.return_value = sample_profile
        mock_service.get_preferences.return_value = sample_preferences

        client = TestClient(app)
        response = client.get("/api/v1/users/me")

        assert response.status_code == 200
        data = response.json()
        assert data["email"] == "test@example.com"
        assert data["profile"]["display_name"] == "Test User"
        assert data["preferences"]["theme"] == "system"

    def test_get_me_unauthenticated(self, app):
        """Test GET /users/me without token returns 401."""
        client = TestClient(app)
        response = client.get("/api/v1/users/me")

        assert response.status_code == 401


class TestUpdateCurrentUser:
    """Tests for PATCH /users/me endpoint."""

    def test_update_me_success(self, authenticated_app, mock_service, sample_user):
        """Test PATCH /users/me updates user."""
        app, user_id = authenticated_app
        sample_user.id = user_id
        sample_user.is_active = False

        mock_service.update_user.return_value = sample_user

        client = TestClient(app)
        response = client.patch(
            "/api/v1/users/me",
            json={"is_active": False},
        )

        assert response.status_code == 200
        mock_service.update_user.assert_called_once()

    def test_update_me_invalid_data(self, authenticated_app, mock_service):
        """Test PATCH /users/me with invalid data returns 422."""
        app, user_id = authenticated_app

        client = TestClient(app)
        response = client.patch(
            "/api/v1/users/me",
            json={"email": "invalid-email"},  # Invalid email format
        )

        assert response.status_code == 422


class TestDeleteCurrentUser:
    """Tests for DELETE /users/me endpoint."""

    def test_delete_me_success(self, authenticated_app, mock_service, sample_user):
        """Test DELETE /users/me soft deletes account."""
        app, user_id = authenticated_app
        sample_user.id = user_id

        mock_service.delete_user.return_value = sample_user

        client = TestClient(app)
        response = client.delete("/api/v1/users/me")

        assert response.status_code == 204
        mock_service.delete_user.assert_called_once()


class TestGetProfile:
    """Tests for GET /users/me/profile endpoint."""

    def test_get_profile(self, authenticated_app, mock_service, sample_profile):
        """Test GET /users/me/profile returns profile."""
        app, user_id = authenticated_app
        sample_profile.user_id = user_id

        mock_service.get_profile.return_value = sample_profile

        client = TestClient(app)
        response = client.get("/api/v1/users/me/profile")

        assert response.status_code == 200
        data = response.json()
        assert data["display_name"] == "Test User"


class TestUpdateProfile:
    """Tests for PATCH /users/me/profile endpoint."""

    def test_update_profile(self, authenticated_app, mock_service, sample_profile):
        """Test PATCH /users/me/profile updates profile."""
        app, user_id = authenticated_app
        sample_profile.user_id = user_id
        sample_profile.display_name = "New Name"

        mock_service.update_profile.return_value = sample_profile

        client = TestClient(app)
        response = client.patch(
            "/api/v1/users/me/profile",
            json={"display_name": "New Name"},
        )

        assert response.status_code == 200
        mock_service.update_profile.assert_called_once()

    def test_update_profile_display_name_too_long(self, authenticated_app, mock_service):
        """Test profile update with too long display_name returns 422."""
        app, user_id = authenticated_app

        client = TestClient(app)
        response = client.patch(
            "/api/v1/users/me/profile",
            json={"display_name": "a" * 101},  # Too long
        )

        assert response.status_code == 422


class TestGetPreferences:
    """Tests for GET /users/me/preferences endpoint."""

    def test_get_preferences(self, authenticated_app, mock_service, sample_preferences):
        """Test GET /users/me/preferences returns preferences."""
        app, user_id = authenticated_app
        sample_preferences.user_id = user_id

        mock_service.get_preferences.return_value = sample_preferences

        client = TestClient(app)
        response = client.get("/api/v1/users/me/preferences")

        assert response.status_code == 200
        data = response.json()
        assert data["theme"] == "system"


class TestUpdatePreferences:
    """Tests for PATCH /users/me/preferences endpoint."""

    def test_update_preferences(self, authenticated_app, mock_service, sample_preferences):
        """Test PATCH /users/me/preferences updates preferences."""
        app, user_id = authenticated_app
        sample_preferences.user_id = user_id
        sample_preferences.theme = "dark"

        mock_service.update_preferences.return_value = sample_preferences

        client = TestClient(app)
        response = client.patch(
            "/api/v1/users/me/preferences",
            json={"theme": "dark"},
        )

        assert response.status_code == 200
        mock_service.update_preferences.assert_called_once()

    def test_update_preferences_invalid_theme(self, authenticated_app, mock_service):
        """Test preferences update with invalid theme returns 422."""
        app, user_id = authenticated_app

        client = TestClient(app)
        response = client.patch(
            "/api/v1/users/me/preferences",
            json={"theme": "invalid_theme"},
        )

        assert response.status_code == 422


class TestChangePassword:
    """Tests for POST /users/me/password endpoint."""

    def test_change_password_success(self, authenticated_app, mock_service, sample_user):
        """Test POST /users/me/password changes password."""
        app, user_id = authenticated_app
        sample_user.id = user_id

        mock_service.change_password.return_value = sample_user

        client = TestClient(app)
        response = client.post(
            "/api/v1/users/me/password",
            json={
                "current_password": "OldPassword123",
                "new_password": "NewPassword456",
            },
        )

        assert response.status_code == 204
        mock_service.change_password.assert_called_once()


class TestAdminListUsers:
    """Tests for GET /users (admin) endpoint."""

    def test_list_users_admin(self, admin_app, mock_service, sample_user):
        """Test GET /users as admin returns paginated list."""
        app, admin_id = admin_app

        mock_service.list_users.return_value = ([sample_user], 1)

        client = TestClient(app)
        response = client.get("/api/v1/users")

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert len(data["items"]) == 1

    def test_list_users_pagination(self, admin_app, mock_service, sample_user):
        """Test GET /users pagination parameters."""
        app, admin_id = admin_app

        mock_service.list_users.return_value = ([sample_user], 50)

        client = TestClient(app)
        response = client.get("/api/v1/users?page=2&per_page=10")

        assert response.status_code == 200
        mock_service.list_users.assert_called_once()

    def test_list_users_non_admin(self, app):
        """Test GET /users as non-admin returns 403."""
        client = TestClient(app)
        response = client.get("/api/v1/users")

        assert response.status_code == 403


class TestAdminGetUser:
    """Tests for GET /users/{id} (admin) endpoint."""

    def test_get_user_by_id_admin(self, admin_app, mock_service, sample_user):
        """Test GET /users/{id} as admin returns user."""
        app, admin_id = admin_app

        mock_service.get_user_by_id.return_value = sample_user

        client = TestClient(app)
        response = client.get(f"/api/v1/users/{sample_user.id}")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == sample_user.id

    def test_get_user_by_id_non_admin(self, app, sample_user):
        """Test GET /users/{id} as non-admin returns 403."""
        client = TestClient(app)
        response = client.get(f"/api/v1/users/{sample_user.id}")

        assert response.status_code == 403

    def test_get_user_by_id_not_found(self, admin_app, mock_service):
        """Test GET /users/{id} for non-existent user returns 404."""
        app, admin_id = admin_app

        mock_service.get_user_by_id.side_effect = NotFoundError("User", "non-existent")

        client = TestClient(app)
        response = client.get("/api/v1/users/non-existent")

        assert response.status_code == 404


class TestAdminUpdateUser:
    """Tests for PATCH /users/{id} (admin) endpoint."""

    def test_admin_update_user(self, admin_app, mock_service, sample_user):
        """Test PATCH /users/{id} as admin updates user."""
        app, admin_id = admin_app
        sample_user.is_superuser = True

        mock_service.admin_update_user.return_value = sample_user

        client = TestClient(app)
        response = client.patch(
            f"/api/v1/users/{sample_user.id}",
            json={"is_superuser": True},
        )

        assert response.status_code == 200
        mock_service.admin_update_user.assert_called_once()


class TestAdminDeleteUser:
    """Tests for DELETE /users/{id} (admin) endpoint."""

    def test_admin_delete_user(self, admin_app, mock_service, sample_user):
        """Test DELETE /users/{id} as admin deletes user."""
        app, admin_id = admin_app

        mock_service.delete_user.return_value = sample_user

        client = TestClient(app)
        response = client.delete(f"/api/v1/users/{sample_user.id}")

        assert response.status_code == 204
        mock_service.delete_user.assert_called_once()


class TestErrorHandling:
    """Tests for error handling in router."""

    def test_not_found_error_returns_404(self, authenticated_app, mock_service):
        """Test NotFoundError is converted to 404."""
        app, user_id = authenticated_app

        mock_service.get_user_by_id.side_effect = NotFoundError("User", user_id)
        mock_service.get_profile.side_effect = NotFoundError("UserProfile", user_id)
        mock_service.get_preferences.side_effect = NotFoundError("UserPreferences", user_id)

        client = TestClient(app)

        # Use profile endpoint since get_me calls multiple services
        response = client.get("/api/v1/users/me/profile")

        assert response.status_code == 404

    def test_validation_error_returns_422(self, authenticated_app, mock_service):
        """Test ValidationError is converted to 422."""
        app, user_id = authenticated_app

        mock_service.update_profile.side_effect = ValidationError(
            message="Invalid field",
            field="display_name",
        )

        client = TestClient(app)
        response = client.patch(
            "/api/v1/users/me/profile",
            json={"display_name": "Test"},
        )

        assert response.status_code == 422

    def test_conflict_error_returns_409(self, authenticated_app, mock_service):
        """Test ConflictError is converted to 409."""
        app, user_id = authenticated_app

        mock_service.update_user.side_effect = ConflictError(
            message="Email already exists",
            resource="User",
            conflict_field="email",
        )

        client = TestClient(app)
        response = client.patch(
            "/api/v1/users/me",
            json={"email": "existing@example.com"},
        )

        assert response.status_code == 409

    def test_authorization_error_returns_403(self, admin_app, mock_service, sample_user):
        """Test AuthorizationError is converted to 403."""
        app, admin_id = admin_app

        mock_service.admin_update_user.side_effect = AuthorizationError(
            message="Cannot remove your own superuser status",
        )

        client = TestClient(app)
        response = client.patch(
            f"/api/v1/users/{admin_id}",
            json={"is_superuser": False},
        )

        assert response.status_code == 403
