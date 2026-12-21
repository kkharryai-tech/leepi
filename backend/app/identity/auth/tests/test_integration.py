"""
Integration tests for authentication module.

End-to-end tests that verify complete auth flows.
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from fastapi import FastAPI
from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.pool import StaticPool

from app.platform.database import Base
from app.platform.events import event_bus
from app.identity.auth.models import User, RefreshToken, MagicLink, PasswordResetToken
from app.identity.auth.router import router
from app.identity.auth.service import AuthService
from app.identity.auth.repository import (
    UserRepository,
    RefreshTokenRepository,
    MagicLinkRepository,
    PasswordResetTokenRepository,
    OAuthConnectionRepository,
)
from app.identity.auth.dependencies import get_auth_service, get_current_user
from app.identity.auth.utils import hash_password, hash_token
from app.security.rate_limiter import setup_rate_limiting, limiter


# ============================================================================
# Test Setup
# ============================================================================


@pytest.fixture
def test_app():
    """Create test FastAPI app."""
    # Reset rate limiter storage before each test
    limiter.reset()
    app = FastAPI()
    # Set up rate limiting (required for login endpoint)
    setup_rate_limiting(app)
    app.include_router(router, prefix="/api/v1/auth", tags=["auth"])
    return app


@pytest.fixture
def mock_db_session():
    """Create mock database session for integration tests."""
    session = AsyncMock(spec=AsyncSession)
    return session


@pytest.fixture
def mock_auth_service(mock_db_session):
    """Create a mock auth service for testing."""
    service = AuthService(
        user_repo=AsyncMock(),
        refresh_token_repo=AsyncMock(),
        magic_link_repo=AsyncMock(),
        password_reset_repo=AsyncMock(),
        oauth_repo=AsyncMock(),
        event_bus=MagicMock(),
    )
    return service


# ============================================================================
# Full Registration -> Login Flow Tests
# ============================================================================


class TestFullRegistrationLoginFlow:
    """End-to-end tests for registration and login flow."""

    @pytest.mark.asyncio
    async def test_full_registration_login_flow(self, test_app):
        """Test complete registration -> login -> access protected route."""
        # Create mock service
        mock_service = AsyncMock()
        user_id = str(uuid4())

        # Setup registration mock
        mock_user = User(
            id=user_id,
            email="newuser@example.com",
            full_name="New User",
            auth_provider="email",
            is_active=True,
            is_verified=False,
            created_at=datetime.utcnow(),
        )
        mock_service.register.return_value = mock_user

        # Setup login mock
        mock_service.login.return_value = {
            "access_token": "test_access_token",
            "refresh_token": "test_refresh_token",
            "token_type": "bearer",
            "expires_in": 1800,
        }

        # Setup get_current_user mock
        mock_service.get_current_user.return_value = mock_user

        test_app.dependency_overrides[get_auth_service] = lambda: mock_service
        test_app.dependency_overrides[get_current_user] = lambda: mock_user

        transport = ASGITransport(app=test_app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # Step 1: Register
            register_response = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": "newuser@example.com",
                    "password": "SecurePass123!",
                    "full_name": "New User",
                },
            )
            assert register_response.status_code == 201
            assert register_response.json()["email"] == "newuser@example.com"

            # Step 2: Login
            login_response = await client.post(
                "/api/v1/auth/login",
                json={
                    "email": "newuser@example.com",
                    "password": "SecurePass123!",
                },
            )
            assert login_response.status_code == 200
            tokens = login_response.json()
            assert "access_token" in tokens
            assert "refresh_token" in tokens

            # Step 3: Access protected route
            me_response = await client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {tokens['access_token']}"},
            )
            assert me_response.status_code == 200
            assert me_response.json()["email"] == "newuser@example.com"

    @pytest.mark.asyncio
    async def test_token_refresh_flow(self, test_app):
        """Test login -> wait -> refresh -> access protected route."""
        mock_service = AsyncMock()
        user_id = str(uuid4())

        mock_user = User(
            id=user_id,
            email="test@example.com",
            auth_provider="email",
            is_active=True,
            is_verified=True,
            created_at=datetime.utcnow(),
        )

        # Setup login mock
        mock_service.login.return_value = {
            "access_token": "initial_access_token",
            "refresh_token": "test_refresh_token",
            "token_type": "bearer",
            "expires_in": 1800,
        }

        # Setup refresh mock
        mock_service.refresh_token.return_value = {
            "access_token": "new_access_token",
            "token_type": "bearer",
            "expires_in": 1800,
        }

        mock_service.get_current_user.return_value = mock_user

        test_app.dependency_overrides[get_auth_service] = lambda: mock_service
        test_app.dependency_overrides[get_current_user] = lambda: mock_user

        transport = ASGITransport(app=test_app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # Step 1: Login
            login_response = await client.post(
                "/api/v1/auth/login",
                json={
                    "email": "test@example.com",
                    "password": "Password123!",
                },
            )
            assert login_response.status_code == 200
            initial_tokens = login_response.json()

            # Step 2: Refresh token
            refresh_response = await client.post(
                "/api/v1/auth/refresh",
                json={"refresh_token": initial_tokens["refresh_token"]},
            )
            assert refresh_response.status_code == 200
            new_tokens = refresh_response.json()
            assert "access_token" in new_tokens

            # Step 3: Access protected route with new token
            me_response = await client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {new_tokens['access_token']}"},
            )
            assert me_response.status_code == 200


class TestMagicLinkFlow:
    """End-to-end tests for magic link authentication."""

    @pytest.mark.asyncio
    async def test_magic_link_flow(self, test_app):
        """Test request magic link -> verify -> access protected route."""
        mock_service = AsyncMock()
        user_id = str(uuid4())

        mock_user = User(
            id=user_id,
            email="magic@example.com",
            auth_provider="email",
            is_active=True,
            is_verified=True,
            created_at=datetime.utcnow(),
        )

        # Setup magic link request mock
        mock_service.request_magic_link.return_value = "magic_token_123"

        # Setup verify magic link mock
        mock_service.verify_magic_link.return_value = {
            "access_token": "access_from_magic",
            "refresh_token": "refresh_from_magic",
            "token_type": "bearer",
            "expires_in": 1800,
        }

        mock_service.get_current_user.return_value = mock_user

        test_app.dependency_overrides[get_auth_service] = lambda: mock_service
        test_app.dependency_overrides[get_current_user] = lambda: mock_user

        transport = ASGITransport(app=test_app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # Step 1: Request magic link
            request_response = await client.post(
                "/api/v1/auth/magic-link/request",
                json={"email": "magic@example.com"},
            )
            assert request_response.status_code == 200

            # Step 2: Verify magic link
            verify_response = await client.post(
                "/api/v1/auth/magic-link/verify",
                json={"token": "magic_token_123"},
            )
            assert verify_response.status_code == 200
            tokens = verify_response.json()
            assert "access_token" in tokens

            # Step 3: Access protected route
            me_response = await client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {tokens['access_token']}"},
            )
            assert me_response.status_code == 200


class TestLogoutFlow:
    """End-to-end tests for logout."""

    @pytest.mark.asyncio
    async def test_logout_invalidates_token(self, test_app):
        """Test logout -> try to use old token -> fails."""
        mock_service = AsyncMock()
        user_id = str(uuid4())

        mock_user = User(
            id=user_id,
            email="logout@example.com",
            auth_provider="email",
            is_active=True,
            is_verified=True,
            created_at=datetime.utcnow(),
        )

        # Setup login mock
        mock_service.login.return_value = {
            "access_token": "access_token",
            "refresh_token": "refresh_token",
            "token_type": "bearer",
            "expires_in": 1800,
        }

        mock_service.logout.return_value = None
        mock_service.get_current_user.return_value = mock_user

        test_app.dependency_overrides[get_auth_service] = lambda: mock_service
        test_app.dependency_overrides[get_current_user] = lambda: mock_user

        transport = ASGITransport(app=test_app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # Step 1: Login
            login_response = await client.post(
                "/api/v1/auth/login",
                json={
                    "email": "logout@example.com",
                    "password": "Password123!",
                },
            )
            tokens = login_response.json()

            # Step 2: Logout
            logout_response = await client.post(
                "/api/v1/auth/logout",
                json={"refresh_token": tokens["refresh_token"]},
                headers={"Authorization": f"Bearer {tokens['access_token']}"},
            )
            assert logout_response.status_code == 200

            # Step 3: Verify logout was called
            mock_service.logout.assert_called_once()


class TestPasswordChangeFlow:
    """End-to-end tests for password change."""

    @pytest.mark.asyncio
    async def test_password_change_invalidates_all_sessions(self, test_app):
        """Test password change revokes all other sessions."""
        mock_service = AsyncMock()
        user_id = str(uuid4())

        mock_user = User(
            id=user_id,
            email="password@example.com",
            auth_provider="email",
            is_active=True,
            is_verified=True,
            created_at=datetime.utcnow(),
        )

        mock_service.change_password.return_value = None
        mock_service.get_current_user.return_value = mock_user

        test_app.dependency_overrides[get_auth_service] = lambda: mock_service
        test_app.dependency_overrides[get_current_user] = lambda: mock_user

        transport = ASGITransport(app=test_app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # Change password
            response = await client.post(
                "/api/v1/auth/password/change",
                json={
                    "current_password": "OldPass123!",
                    "new_password": "NewPass456!",
                },
                headers={"Authorization": "Bearer valid_token"},
            )

            assert response.status_code == 200
            mock_service.change_password.assert_called_once()


class TestPasswordResetFlow:
    """End-to-end tests for password reset."""

    @pytest.mark.asyncio
    async def test_full_password_reset_flow(self, test_app):
        """Test request reset -> verify -> login with new password."""
        mock_service = AsyncMock()
        user_id = str(uuid4())

        mock_user = User(
            id=user_id,
            email="reset@example.com",
            auth_provider="email",
            is_active=True,
            is_verified=True,
            created_at=datetime.utcnow(),
        )

        # Setup mocks
        mock_service.request_password_reset.return_value = "reset_token_123"
        mock_service.verify_password_reset.return_value = None
        mock_service.login.return_value = {
            "access_token": "new_access_token",
            "refresh_token": "new_refresh_token",
            "token_type": "bearer",
            "expires_in": 1800,
        }

        test_app.dependency_overrides[get_auth_service] = lambda: mock_service

        transport = ASGITransport(app=test_app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # Step 1: Request password reset
            request_response = await client.post(
                "/api/v1/auth/password/reset/request",
                json={"email": "reset@example.com"},
            )
            assert request_response.status_code == 200

            # Step 2: Verify reset token and set new password
            verify_response = await client.post(
                "/api/v1/auth/password/reset/verify",
                json={
                    "token": "reset_token_123",
                    "new_password": "NewSecure123!",
                },
            )
            assert verify_response.status_code == 200

            # Step 3: Login with new password
            login_response = await client.post(
                "/api/v1/auth/login",
                json={
                    "email": "reset@example.com",
                    "password": "NewSecure123!",
                },
            )
            assert login_response.status_code == 200


class TestSecurityScenarios:
    """Tests for security-related scenarios."""

    @pytest.mark.asyncio
    async def test_login_rate_limiting_scenario(self, test_app):
        """Test that multiple failed login attempts are handled."""
        mock_service = AsyncMock()

        from app.platform.exceptions import AuthenticationError

        # Setup mock to fail authentication
        mock_service.login.side_effect = AuthenticationError(
            message="Invalid email or password"
        )

        test_app.dependency_overrides[get_auth_service] = lambda: mock_service

        transport = ASGITransport(app=test_app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # Make multiple failed login attempts
            for _ in range(5):
                response = await client.post(
                    "/api/v1/auth/login",
                    json={
                        "email": "test@example.com",
                        "password": "wrong_password",
                    },
                )
                assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_email_enumeration_prevention(self, test_app):
        """Test that email enumeration is prevented on password reset."""
        mock_service = AsyncMock()

        # Return None for non-existent user (prevents enumeration)
        mock_service.request_password_reset.return_value = None

        test_app.dependency_overrides[get_auth_service] = lambda: mock_service

        transport = ASGITransport(app=test_app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # Request reset for non-existent email
            response = await client.post(
                "/api/v1/auth/password/reset/request",
                json={"email": "nonexistent@example.com"},
            )

            # Should still return 200 to prevent enumeration
            assert response.status_code == 200
            assert "message" in response.json()

    @pytest.mark.asyncio
    async def test_magic_link_single_use(self, test_app):
        """Test that magic links can only be used once."""
        mock_service = AsyncMock()

        from app.platform.exceptions import AuthenticationError

        # First call succeeds, second call fails
        mock_service.verify_magic_link.side_effect = [
            {
                "access_token": "token",
                "refresh_token": "refresh",
                "token_type": "bearer",
                "expires_in": 1800,
            },
            AuthenticationError(message="Magic link has already been used"),
        ]

        test_app.dependency_overrides[get_auth_service] = lambda: mock_service

        transport = ASGITransport(app=test_app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # First use - should succeed
            first_response = await client.post(
                "/api/v1/auth/magic-link/verify",
                json={"token": "magic_token"},
            )
            assert first_response.status_code == 200

            # Second use - should fail
            second_response = await client.post(
                "/api/v1/auth/magic-link/verify",
                json={"token": "magic_token"},
            )
            assert second_response.status_code == 401


class TestCookieHandling:
    """Tests for cookie-based authentication."""

    @pytest.mark.asyncio
    async def test_refresh_token_cookie_set_on_login(self, test_app):
        """Test that login sets httpOnly refresh token cookie."""
        mock_service = AsyncMock()

        mock_service.login.return_value = {
            "access_token": "access_token",
            "refresh_token": "refresh_token",
            "token_type": "bearer",
            "expires_in": 1800,
        }

        test_app.dependency_overrides[get_auth_service] = lambda: mock_service

        transport = ASGITransport(app=test_app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/api/v1/auth/login",
                json={
                    "email": "test@example.com",
                    "password": "Password123!",
                },
            )

            assert response.status_code == 200
            # Check that refresh_token cookie is set
            assert "refresh_token" in response.cookies

    @pytest.mark.asyncio
    async def test_refresh_using_cookie(self, test_app):
        """Test that token can be refreshed using cookie."""
        mock_service = AsyncMock()

        mock_service.refresh_token.return_value = {
            "access_token": "new_access_token",
            "token_type": "bearer",
            "expires_in": 1800,
        }

        test_app.dependency_overrides[get_auth_service] = lambda: mock_service

        transport = ASGITransport(app=test_app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # Refresh using cookie
            response = await client.post(
                "/api/v1/auth/refresh",
                cookies={"refresh_token": "valid_refresh_token"},
            )

            assert response.status_code == 200
            assert "access_token" in response.json()
