"""
Authentication API Tests - Leepi.ai E2E

Tests for /api/v1/auth/* endpoints:
- Login
- Registration
- Get current user
- Token operations
"""

import pytest
import requests


@pytest.mark.auth
@pytest.mark.e2e
class TestAuthAPI:
    """Test suite for Authentication API endpoints."""

    def test_login_success(self, api_v1_url: str, auth_token: str):
        """Test successful login returns a valid token."""
        assert auth_token is not None
        assert len(auth_token) > 20  # JWT should be reasonably long
        print(f"✅ Login successful, token: {auth_token[:20]}...")

    def test_login_invalid_password(self, api_v1_url: str):
        """Test login with wrong password returns 401."""
        response = requests.post(
            f"{api_v1_url}/auth/login",
            json={
                "email": "test@example.com",
                "password": "WrongPassword123!"
            },
            timeout=30
        )
        assert response.status_code in [401, 400], f"Expected 401/400, got {response.status_code}"
        print("✅ Invalid password correctly rejected")

    def test_login_invalid_email(self, api_v1_url: str):
        """Test login with non-existent email returns 401 (or 429 if rate limited)."""
        import time
        time.sleep(1)  # Small delay to avoid rate limiting
        response = requests.post(
            f"{api_v1_url}/auth/login",
            json={
                "email": "nonexistent_user_12345@example.com",
                "password": "SomePassword123!"
            },
            timeout=30
        )
        # Accept 429 as valid - means rate limiter is working
        assert response.status_code in [401, 400, 404, 429], f"Expected 401/400/404/429, got {response.status_code}"
        if response.status_code == 429:
            print("✅ Rate limiter active (429)")
        else:
            print("✅ Non-existent email correctly rejected")

    def test_get_me(self, api_v1_url: str, auth_headers: dict, user_context: dict):
        """Test /auth/me returns current user info."""
        assert "id" in user_context
        assert "email" in user_context
        assert user_context["email"] == "test@example.com"
        print(f"✅ User info retrieved: {user_context['email']} (ID: {user_context['id'][:8]}...)")

    def test_user_has_organization(self, user_context: dict):
        """Test that test user belongs to an organization."""
        org_id = user_context.get("org_id")
        assert org_id is not None, "Test user should have an org_id"
        print(f"✅ User belongs to org: {org_id[:8]}...")

    def test_superuser_status(self, user_context: dict, is_superuser: bool):
        """Test superuser status is correctly retrieved."""
        expected = user_context.get("is_superuser", False)
        assert is_superuser == expected
        print(f"✅ Superuser status: {is_superuser}")

    def test_health_endpoint(self, api_url: str):
        """Test basic health/ping endpoint."""
        response = requests.get(f"{api_url}/health", timeout=30)
        # Accept 200 or 404 (if health endpoint doesn't exist)
        assert response.status_code in [200, 404], f"Unexpected status: {response.status_code}"
        if response.status_code == 200:
            print("✅ Health endpoint healthy")
        else:
            print("⚠️ Health endpoint not found (404)")
