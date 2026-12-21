"""Tests for OAuth provider timeout configuration.

Verifies all httpx.AsyncClient instantiations have explicit timeouts
to prevent indefinite hangs on Google/GitHub auth endpoints.
"""

import pytest
from unittest.mock import patch, AsyncMock, MagicMock

from app.identity.auth.oauth import GoogleOAuthProvider, GitHubOAuthProvider


class TestOAuthTimeouts:
    """All OAuth httpx clients must have explicit timeout."""

    def _make_google_provider(self) -> GoogleOAuthProvider:
        return GoogleOAuthProvider(
            client_id="test-client-id",
            client_secret="test-client-secret",
        )

    def _make_github_provider(self) -> GitHubOAuthProvider:
        return GitHubOAuthProvider(
            client_id="test-client-id",
            client_secret="test-client-secret",
        )

    @pytest.mark.asyncio
    async def test_google_exchange_code_has_timeout(self):
        """Google token exchange httpx client should have explicit timeout."""
        provider = self._make_google_provider()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"access_token": "test"}

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.return_value = mock_response
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            await provider.exchange_code("code", "http://localhost/callback")

            mock_client_cls.assert_called_once_with(timeout=30)

    @pytest.mark.asyncio
    async def test_google_get_user_info_has_timeout(self):
        """Google user info httpx client should have explicit timeout."""
        provider = self._make_google_provider()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": "123",
            "email": "test@example.com",
            "name": "Test User",
        }

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.return_value = mock_response
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            await provider.get_user_info("access-token")

            mock_client_cls.assert_called_once_with(timeout=30)

    @pytest.mark.asyncio
    async def test_github_exchange_code_has_timeout(self):
        """GitHub token exchange httpx client should have explicit timeout."""
        provider = self._make_github_provider()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"access_token": "test"}

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.return_value = mock_response
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            await provider.exchange_code("code", "http://localhost/callback")

            mock_client_cls.assert_called_once_with(timeout=30)

    @pytest.mark.asyncio
    async def test_github_get_user_info_has_timeout(self):
        """GitHub user info httpx client should have explicit timeout."""
        provider = self._make_github_provider()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 123,
            "login": "testuser",
            "name": "Test User",
            "email": "test@example.com",
            "avatar_url": "https://example.com/avatar.png",
        }

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.return_value = mock_response
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            await provider.get_user_info("access-token")

            # May be called multiple times (user info + email endpoint)
            assert mock_client_cls.call_count >= 1
            for call in mock_client_cls.call_args_list:
                assert call.kwargs.get("timeout") == 30
