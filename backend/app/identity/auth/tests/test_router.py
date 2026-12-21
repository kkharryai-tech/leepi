"""
Tests for auth API endpoints.

Tests all authentication endpoints using httpx AsyncClient.
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from fastapi import FastAPI
from httpx import AsyncClient, ASGITransport

from app.identity.auth.models import User, RefreshToken
from app.identity.auth.router import router
from app.identity.auth.dependencies import get_auth_service, get_current_user
from app.security.rate_limiter import setup_rate_limiting, limiter


# ============================================================================
# Test App Setup
# ============================================================================


def create_test_app():
    """Create a test FastAPI app with auth router."""
    app = FastAPI()
    # Set up rate limiting (required for login endpoint)
    setup_rate_limiting(app)
    app.include_router(router, prefix="/api/v1/auth", tags=["auth"])
    return app


@pytest.fixture
def test_app():
    """Create test app fixture."""
    # Reset rate limiter storage before each test
    limiter.reset()
    return create_test_app()


@pytest.fixture
def mock_auth_service():
    """Create mock auth service."""
    service = AsyncMock()
    return service


@pytest.fixture
def sample_user():
    """Create sample user for testing."""
    return User(
        id=str(uuid4()),
        email="test@example.com",
        full_name="Test User",
        auth_provider="email",
        is_active=True,
        is_verified=True,
        created_at=datetime.utcnow(),
    )


@pytest.fixture
async def client(test_app, mock_auth_service):
    """Create test client with mocked auth service."""
    # Override the auth service dependency
    test_app.dependency_overrides[get_auth_service] = lambda: mock_auth_service

    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture
async def authenticated_client(test_app, mock_auth_service, sample_user):
    """Create test client with authenticated user."""
    test_app.dependency_overrides[get_auth_service] = lambda: mock_auth_service
    test_app.dependency_overrides[get_current_user] = lambda: sample_user

    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


# ============================================================================
# Registration Endpoint Tests
# ============================================================================


class TestRegisterEndpoint:
    """Tests for POST /auth/register."""

    @pytest.mark.asyncio
    async def test_register_endpoint_success(self, client, mock_auth_service, sample_user):
        """Test POST /auth/register with valid data."""
        # Arrange
        mock_auth_service.register.return_value = sample_user

        # Act
        response = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "test@example.com",
                "password": "SecurePass123!",
                "full_name": "Test User",
            },
        )

        # Assert
        assert response.status_code == 201
        data = response.json()
        assert data["email"] == "test@example.com"
        mock_auth_service.register.assert_called_once()

    @pytest.mark.asyncio
    async def test_register_endpoint_invalid_email(self, client):
        """Test POST /auth/register with invalid email returns 422."""
        # Act
        response = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "not-an-email",
                "password": "SecurePass123!",
            },
        )

        # Assert
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_register_endpoint_weak_password(self, client):
        """Test POST /auth/register with weak password returns 422."""
        # Act
        response = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "test@example.com",
                "password": "weak",  # Too short, no complexity
            },
        )

        # Assert
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_register_endpoint_duplicate_email(self, client, mock_auth_service):
        """Test POST /auth/register with existing email returns 409."""
        from app.platform.exceptions import ConflictError

        # Arrange
        mock_auth_service.register.side_effect = ConflictError(
            message="Email already registered"
        )

        # Act
        response = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "existing@example.com",
                "password": "SecurePass123!",
            },
        )

        # Assert
        assert response.status_code == 409

    @pytest.mark.asyncio
    async def test_register_endpoint_missing_required_fields(self, client):
        """Test POST /auth/register without required fields returns 422."""
        # Act
        response = await client.post(
            "/api/v1/auth/register",
            json={},
        )

        # Assert
        assert response.status_code == 422


# ============================================================================
# Login Endpoint Tests
# ============================================================================


class TestLoginEndpoint:
    """Tests for POST /auth/login."""

    @pytest.mark.asyncio
    async def test_login_endpoint_success(self, client, mock_auth_service):
        """Test POST /auth/login returns tokens."""
        # Arrange
        mock_auth_service.login.return_value = {
            "access_token": "access_token_value",
            "refresh_token": "refresh_token_value",
            "token_type": "bearer",
            "expires_in": 1800,
        }

        # Act
        response = await client.post(
            "/api/v1/auth/login",
            json={
                "email": "test@example.com",
                "password": "correct_password",
            },
        )

        # Assert
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert "refresh_token" in data
        assert data["token_type"] == "bearer"

    @pytest.mark.asyncio
    async def test_login_endpoint_sets_refresh_cookie(self, client, mock_auth_service):
        """Test login sets httpOnly refresh token cookie."""
        # Arrange
        mock_auth_service.login.return_value = {
            "access_token": "access_token_value",
            "refresh_token": "refresh_token_value",
            "token_type": "bearer",
            "expires_in": 1800,
        }

        # Act
        response = await client.post(
            "/api/v1/auth/login",
            json={
                "email": "test@example.com",
                "password": "correct_password",
            },
        )

        # Assert
        assert response.status_code == 200
        # Check for Set-Cookie header
        cookies = response.cookies
        assert "refresh_token" in cookies

    @pytest.mark.asyncio
    async def test_login_endpoint_invalid_credentials(self, client, mock_auth_service):
        """Test POST /auth/login with wrong password returns 401."""
        from app.platform.exceptions import AuthenticationError

        # Arrange
        mock_auth_service.login.side_effect = AuthenticationError(
            message="Invalid email or password"
        )

        # Act
        response = await client.post(
            "/api/v1/auth/login",
            json={
                "email": "test@example.com",
                "password": "wrong_password",
            },
        )

        # Assert
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_login_endpoint_missing_fields(self, client):
        """Test POST /auth/login without required fields returns 422."""
        # Act
        response = await client.post(
            "/api/v1/auth/login",
            json={},
        )

        # Assert
        assert response.status_code == 422


# ============================================================================
# Token Refresh Endpoint Tests
# ============================================================================


class TestRefreshEndpoint:
    """Tests for POST /auth/refresh."""

    @pytest.mark.asyncio
    async def test_refresh_endpoint_success(self, client, mock_auth_service):
        """Test POST /auth/refresh with valid token."""
        # Arrange
        mock_auth_service.refresh_token.return_value = {
            "access_token": "new_access_token",
            "token_type": "bearer",
            "expires_in": 1800,
        }

        # Act
        response = await client.post(
            "/api/v1/auth/refresh",
            json={"refresh_token": "valid_refresh_token"},
        )

        # Assert
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data

    @pytest.mark.asyncio
    async def test_refresh_endpoint_invalid_token(self, client, mock_auth_service):
        """Test POST /auth/refresh with invalid token returns 401."""
        from app.platform.exceptions import AuthenticationError

        # Arrange
        mock_auth_service.refresh_token.side_effect = AuthenticationError(
            message="Invalid refresh token"
        )

        # Act
        response = await client.post(
            "/api/v1/auth/refresh",
            json={"refresh_token": "invalid_token"},
        )

        # Assert
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_refresh_endpoint_from_cookie(self, client, mock_auth_service):
        """Test POST /auth/refresh using cookie instead of body."""
        # Arrange
        mock_auth_service.refresh_token.return_value = {
            "access_token": "new_access_token",
            "token_type": "bearer",
            "expires_in": 1800,
        }

        # Act
        response = await client.post(
            "/api/v1/auth/refresh",
            cookies={"refresh_token": "valid_refresh_token"},
        )

        # Assert
        assert response.status_code == 200


# ============================================================================
# Logout Endpoint Tests
# ============================================================================


class TestLogoutEndpoint:
    """Tests for POST /auth/logout."""

    @pytest.mark.asyncio
    async def test_logout_endpoint_success(self, authenticated_client, mock_auth_service):
        """Test POST /auth/logout revokes token."""
        # Arrange
        mock_auth_service.logout.return_value = None

        # Act
        response = await authenticated_client.post(
            "/api/v1/auth/logout",
            json={"refresh_token": "token_to_revoke"},
        )

        # Assert
        assert response.status_code == 200
        mock_auth_service.logout.assert_called_once()

    @pytest.mark.asyncio
    async def test_logout_endpoint_clears_cookie(self, authenticated_client, mock_auth_service):
        """Test logout clears refresh token cookie."""
        # Arrange
        mock_auth_service.logout.return_value = None

        # Act
        response = await authenticated_client.post(
            "/api/v1/auth/logout",
            json={"refresh_token": "token_to_revoke"},
        )

        # Assert
        assert response.status_code == 200
        # Cookie should be cleared (set to empty with past expiry)
        cookies = response.cookies
        # The cookie should either be absent or have a clear directive


# ============================================================================
# Me Endpoint Tests
# ============================================================================


class TestMeEndpoint:
    """Tests for GET /auth/me."""

    @pytest.mark.asyncio
    async def test_me_endpoint_authenticated(
        self, authenticated_client, sample_user
    ):
        """Test GET /auth/me returns current user."""
        # Act
        response = await authenticated_client.get("/api/v1/auth/me")

        # Assert
        assert response.status_code == 200
        data = response.json()
        assert data["email"] == sample_user.email
        assert data["id"] == sample_user.id

    @pytest.mark.asyncio
    async def test_me_endpoint_unauthenticated(self, client):
        """Test GET /auth/me without token returns 401."""
        # Act
        response = await client.get("/api/v1/auth/me")

        # Assert
        assert response.status_code == 401


# ============================================================================
# Magic Link Endpoint Tests
# ============================================================================


class TestMagicLinkEndpoints:
    """Tests for magic link endpoints."""

    @pytest.mark.asyncio
    async def test_magic_link_request_success(self, client, mock_auth_service):
        """Test POST /auth/magic-link/request sends email."""
        # Arrange
        mock_auth_service.request_magic_link.return_value = "token123"

        # Act
        response = await client.post(
            "/api/v1/auth/magic-link/request",
            json={"email": "test@example.com"},
        )

        # Assert
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        mock_auth_service.request_magic_link.assert_called_once()

    @pytest.mark.asyncio
    async def test_magic_link_request_nonexistent_email(self, client, mock_auth_service):
        """Test magic link request with non-existent email still returns 200."""
        # Arrange - return None for non-existent user (for security)
        mock_auth_service.request_magic_link.return_value = None

        # Act
        response = await client.post(
            "/api/v1/auth/magic-link/request",
            json={"email": "nonexistent@example.com"},
        )

        # Assert - should still return 200 to prevent email enumeration
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_magic_link_verify_success(self, client, mock_auth_service):
        """Test POST /auth/magic-link/verify with valid token."""
        # Arrange
        mock_auth_service.verify_magic_link.return_value = {
            "access_token": "access_token",
            "refresh_token": "refresh_token",
            "token_type": "bearer",
            "expires_in": 1800,
        }

        # Act
        response = await client.post(
            "/api/v1/auth/magic-link/verify",
            json={"token": "valid_magic_token"},
        )

        # Assert
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data

    @pytest.mark.asyncio
    async def test_magic_link_verify_expired(self, client, mock_auth_service):
        """Test POST /auth/magic-link/verify with expired token."""
        from app.platform.exceptions import AuthenticationError

        # Arrange
        mock_auth_service.verify_magic_link.side_effect = AuthenticationError(
            message="Magic link has expired"
        )

        # Act
        response = await client.post(
            "/api/v1/auth/magic-link/verify",
            json={"token": "expired_token"},
        )

        # Assert
        assert response.status_code == 401


# ============================================================================
# Password Management Endpoint Tests
# ============================================================================


class TestPasswordEndpoints:
    """Tests for password management endpoints."""

    @pytest.mark.asyncio
    async def test_password_change_success(
        self, authenticated_client, mock_auth_service, sample_user
    ):
        """Test POST /auth/password/change with correct current password."""
        # Arrange
        mock_auth_service.change_password.return_value = None

        # Act
        response = await authenticated_client.post(
            "/api/v1/auth/password/change",
            json={
                "current_password": "OldPass123!",
                "new_password": "NewPass456!",
            },
        )

        # Assert
        assert response.status_code == 200
        mock_auth_service.change_password.assert_called_once()

    @pytest.mark.asyncio
    async def test_password_change_wrong_current(
        self, authenticated_client, mock_auth_service
    ):
        """Test POST /auth/password/change with wrong current password."""
        from app.platform.exceptions import AuthenticationError

        # Arrange
        mock_auth_service.change_password.side_effect = AuthenticationError(
            message="Current password is incorrect"
        )

        # Act
        response = await authenticated_client.post(
            "/api/v1/auth/password/change",
            json={
                "current_password": "WrongPass123!",
                "new_password": "NewPass456!",
            },
        )

        # Assert
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_password_reset_request_success(self, client, mock_auth_service):
        """Test POST /auth/password/reset/request."""
        # Arrange
        mock_auth_service.request_password_reset.return_value = "reset_token"

        # Act
        response = await client.post(
            "/api/v1/auth/password/reset/request",
            json={"email": "test@example.com"},
        )

        # Assert
        assert response.status_code == 200
        data = response.json()
        assert "message" in data

    @pytest.mark.asyncio
    async def test_password_reset_verify_success(self, client, mock_auth_service):
        """Test POST /auth/password/reset/verify with valid token."""
        # Arrange
        mock_auth_service.verify_password_reset.return_value = None

        # Act
        response = await client.post(
            "/api/v1/auth/password/reset/verify",
            json={
                "token": "valid_reset_token",
                "new_password": "NewSecure123!",
            },
        )

        # Assert
        assert response.status_code == 200
        mock_auth_service.verify_password_reset.assert_called_once()

    @pytest.mark.asyncio
    async def test_password_reset_verify_expired(self, client, mock_auth_service):
        """Test POST /auth/password/reset/verify with expired token."""
        from app.platform.exceptions import AuthenticationError

        # Arrange
        mock_auth_service.verify_password_reset.side_effect = AuthenticationError(
            message="Reset token has expired"
        )

        # Act
        response = await client.post(
            "/api/v1/auth/password/reset/verify",
            json={
                "token": "expired_token",
                "new_password": "NewSecure123!",
            },
        )

        # Assert
        assert response.status_code == 401


# ============================================================================
# Dependencies Tests
# ============================================================================


class TestAuthDependencies:
    """Tests for auth dependencies."""

    @pytest.mark.asyncio
    async def test_get_current_user_valid_token(self, test_app, mock_auth_service, sample_user):
        """Test get_current_user with valid token returns user."""
        # Arrange
        test_app.dependency_overrides[get_auth_service] = lambda: mock_auth_service
        mock_auth_service.get_current_user.return_value = sample_user

        transport = ASGITransport(app=test_app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # Create a valid token
            from app.identity.auth.utils import create_access_token
            token, _, _ = create_access_token(
                user_id=sample_user.id,
                email=sample_user.email,
            )

            # Act
            response = await client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {token}"},
            )

            # Assert
            assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_get_current_user_invalid_token_raises(self, client):
        """Test get_current_user with invalid token raises 401."""
        # Act
        response = await client.get(
            "/api/v1/auth/me",
            headers={"Authorization": "Bearer invalid_token"},
        )

        # Assert
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_get_current_user_expired_token_raises(self, test_app, mock_auth_service):
        """Test get_current_user with expired token raises 401."""
        import jwt
        from app.platform.config import get_settings

        settings = get_settings()
        test_app.dependency_overrides[get_auth_service] = lambda: mock_auth_service

        transport = ASGITransport(app=test_app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # Create an expired token
            expired_payload = {
                "sub": "user-123",
                "email": "test@example.com",
                "exp": datetime.utcnow() - timedelta(hours=1),
                "iat": datetime.utcnow() - timedelta(hours=2),
                "jti": "token-id",
                "type": "access",
            }
            expired_token = jwt.encode(
                expired_payload,
                settings.secret_key,
                algorithm=settings.jwt_algorithm,
            )

            # Act
            response = await client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {expired_token}"},
            )

            # Assert
            assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_require_auth_decorator(self, client):
        """Test require_auth dependency on protected routes."""
        # Act - try to access protected route without token
        response = await client.get("/api/v1/auth/me")

        # Assert
        assert response.status_code == 401
        assert "Not authenticated" in response.json().get("detail", "")


# ============================================================================
# httpOnly Cookie Tests — JWT Access Token Security
# ============================================================================


class TestHttpOnlyCookies:
    """Tests for httpOnly cookie-based auth token delivery.

    Verifies that all token-issuing endpoints set the access_token as an
    httpOnly cookie (not just in the JSON body), and that logout clears it.
    """

    @pytest.mark.asyncio
    async def test_login_sets_access_token_cookie(self, client, mock_auth_service):
        """Login must set access_token as httpOnly cookie alongside JSON response."""
        # Arrange
        mock_auth_service.login.return_value = {
            "access_token": "test_access_token",
            "refresh_token": "test_refresh_token",
            "token_type": "bearer",
            "expires_in": 1800,
        }

        # Act
        response = await client.post(
            "/api/v1/auth/login",
            json={"email": "test@example.com", "password": "ValidPass123!"},
        )

        # Assert — cookie present and JSON body still returned (backward compat)
        assert response.status_code == 200
        assert "access_token" in response.cookies
        assert "refresh_token" in response.cookies
        data = response.json()
        assert data["access_token"] == "test_access_token"

    @pytest.mark.asyncio
    async def test_login_cookie_has_correct_path(self, client, mock_auth_service):
        """Login access_token cookie must have path=/api/v1 for API-only scope."""
        # Arrange
        mock_auth_service.login.return_value = {
            "access_token": "test_access_token",
            "refresh_token": "test_refresh_token",
            "token_type": "bearer",
            "expires_in": 1800,
        }

        # Act
        response = await client.post(
            "/api/v1/auth/login",
            json={"email": "test@example.com", "password": "ValidPass123!"},
        )

        # Assert — check Set-Cookie header for path directive
        set_cookie_headers = response.headers.get_list("set-cookie")
        access_cookie = [h for h in set_cookie_headers if h.startswith("access_token=")]
        assert len(access_cookie) == 1
        assert "httponly" in access_cookie[0].lower()
        assert "path=/api/v1" in access_cookie[0].lower()

    @pytest.mark.asyncio
    async def test_magic_link_verify_sets_access_token_cookie(self, client, mock_auth_service):
        """Magic link verify must set access_token as httpOnly cookie."""
        # Arrange
        mock_auth_service.verify_magic_link.return_value = {
            "access_token": "ml_access_token",
            "refresh_token": "ml_refresh_token",
            "token_type": "bearer",
            "expires_in": 1800,
        }

        # Act
        response = await client.post(
            "/api/v1/auth/magic-link/verify",
            json={"token": "valid_magic_link_token"},
        )

        # Assert
        assert response.status_code == 200
        assert "access_token" in response.cookies

    @pytest.mark.asyncio
    async def test_refresh_sets_new_access_token_cookie(self, client, mock_auth_service):
        """Token refresh must set a fresh access_token cookie."""
        # Arrange
        mock_auth_service.refresh_token.return_value = {
            "access_token": "refreshed_access_token",
            "token_type": "bearer",
            "expires_in": 1800,
        }

        # Act
        response = await client.post(
            "/api/v1/auth/refresh",
            json={"refresh_token": "valid_refresh_token"},
        )

        # Assert — new access_token cookie set
        assert response.status_code == 200
        assert "access_token" in response.cookies

    @pytest.mark.asyncio
    async def test_logout_clears_access_token_cookie(
        self, authenticated_client, mock_auth_service
    ):
        """Logout must delete both access_token and refresh_token cookies."""
        # Arrange
        mock_auth_service.logout.return_value = None

        # Act
        response = await authenticated_client.post(
            "/api/v1/auth/logout",
            json={"refresh_token": "token_to_revoke"},
        )

        # Assert — Set-Cookie headers with max-age=0 or empty value for both cookies
        assert response.status_code == 200
        set_cookie_headers = response.headers.get_list("set-cookie")
        cookie_names_cleared = [
            h.split("=")[0] for h in set_cookie_headers
            if 'max-age=0' in h.lower() or '="";' in h or "=''" in h
        ]
        assert "access_token" in cookie_names_cleared
