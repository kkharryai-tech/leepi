"""Tests for NangoClient — async httpx wrapper around self-hosted Nango REST API."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from app.integrations.connectors.nango_client import NangoClient, NangoAPIError


@pytest.fixture
def nango():
    """NangoClient instance pointed at a fake self-hosted URL."""
    return NangoClient(
        secret_key="test-secret-key",
        base_url="http://nango-server:3003",
        timeout=5,
    )


class TestNangoClientInit:
    """Test NangoClient initialization."""

    def test_init_stores_config(self, nango: NangoClient):
        assert nango._secret_key == "test-secret-key"
        assert nango._base_url == "http://nango-server:3003"
        assert nango._timeout == 5

    def test_init_strips_trailing_slash(self):
        client = NangoClient(
            secret_key="key",
            base_url="http://nango:3003/",
        )
        assert client._base_url == "http://nango:3003"

    def test_default_timeout_is_30(self):
        client = NangoClient(secret_key="key", base_url="http://nango:3003")
        assert client._timeout == 30


class TestGetConnection:
    """Test get_connection() — retrieve connection details from Nango."""

    @pytest.mark.asyncio
    async def test_get_connection_success(self, nango: NangoClient):
        mock_response = httpx.Response(
            200,
            json={
                "id": 1,
                "connection_id": "org-abc123",
                "provider_config_key": "google-drive",
                "credentials": {"type": "OAUTH2"},
            },
            request=httpx.Request("GET", "http://nango-server:3003/connection/org-abc123"),
        )
        with patch.object(nango, "_client") as mock_client:
            mock_client.get = AsyncMock(return_value=mock_response)
            result = await nango.get_connection("google-drive", "org-abc123")

        assert result["connection_id"] == "org-abc123"
        assert result["provider_config_key"] == "google-drive"
        mock_client.get.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_connection_not_found_raises(self, nango: NangoClient):
        mock_response = httpx.Response(
            404,
            json={"error": "Connection not found"},
            request=httpx.Request("GET", "http://nango-server:3003/connection/org-bad"),
        )
        with patch.object(nango, "_client") as mock_client:
            mock_client.get = AsyncMock(return_value=mock_response)
            with pytest.raises(NangoAPIError, match="404"):
                await nango.get_connection("google-drive", "org-bad")

    @pytest.mark.asyncio
    async def test_get_connection_timeout(self, nango: NangoClient):
        with patch.object(nango, "_client") as mock_client:
            mock_client.get = AsyncMock(side_effect=httpx.TimeoutException("timed out"))
            with pytest.raises(NangoAPIError, match="timed out"):
                await nango.get_connection("google-drive", "org-abc123")


class TestProxyGet:
    """Test proxy_get() — authenticated GET via Nango proxy."""

    @pytest.mark.asyncio
    async def test_proxy_get_success(self, nango: NangoClient):
        mock_response = httpx.Response(
            200,
            json={"files": [{"id": "f1", "name": "doc.pdf"}]},
            request=httpx.Request("GET", "http://nango-server:3003/proxy/drive/v3/files"),
        )
        with patch.object(nango, "_client") as mock_client:
            mock_client.get = AsyncMock(return_value=mock_response)
            result = await nango.proxy_get(
                "drive/v3/files",
                "google-drive",
                "org-abc123",
                params={"q": "name contains 'report'"},
            )

        assert result.status_code == 200
        assert result.json()["files"][0]["name"] == "doc.pdf"

    @pytest.mark.asyncio
    async def test_proxy_get_sends_correct_headers(self, nango: NangoClient):
        mock_response = httpx.Response(
            200,
            json={},
            request=httpx.Request("GET", "http://nango-server:3003/proxy/drive/v3/files"),
        )
        with patch.object(nango, "_client") as mock_client:
            mock_client.get = AsyncMock(return_value=mock_response)
            await nango.proxy_get("drive/v3/files", "google-drive", "org-abc123")

        call_kwargs = mock_client.get.call_args
        headers = call_kwargs.kwargs.get("headers", {})
        assert headers["Connection-Id"] == "org-abc123"
        assert headers["Provider-Config-Key"] == "google-drive"

    @pytest.mark.asyncio
    async def test_proxy_get_server_error_raises(self, nango: NangoClient):
        mock_response = httpx.Response(
            502,
            text="Bad Gateway",
            request=httpx.Request("GET", "http://nango-server:3003/proxy/drive/v3/files"),
        )
        with patch.object(nango, "_client") as mock_client:
            mock_client.get = AsyncMock(return_value=mock_response)
            with pytest.raises(NangoAPIError, match="502"):
                await nango.proxy_get(
                    "drive/v3/files", "google-drive", "org-abc123",
                    raise_for_status=True,
                )


class TestProxyPost:
    """Test proxy_post() — authenticated POST via Nango proxy."""

    @pytest.mark.asyncio
    async def test_proxy_post_success(self, nango: NangoClient):
        mock_response = httpx.Response(
            200,
            json={"ok": True, "ts": "123456.789"},
            request=httpx.Request("POST", "http://nango-server:3003/proxy/api/chat.postMessage"),
        )
        with patch.object(nango, "_client") as mock_client:
            mock_client.post = AsyncMock(return_value=mock_response)
            result = await nango.proxy_post(
                "api/chat.postMessage",
                "slack",
                "org-abc123",
                json_body={"channel": "C123", "text": "Hello"},
            )

        assert result.status_code == 200
        assert result.json()["ok"] is True

    @pytest.mark.asyncio
    async def test_proxy_post_sends_correct_headers(self, nango: NangoClient):
        mock_response = httpx.Response(
            200,
            json={"ok": True},
            request=httpx.Request("POST", "http://nango-server:3003/proxy/api/chat.postMessage"),
        )
        with patch.object(nango, "_client") as mock_client:
            mock_client.post = AsyncMock(return_value=mock_response)
            await nango.proxy_post(
                "api/chat.postMessage", "slack", "org-abc123",
                json_body={"channel": "C123"},
            )

        call_kwargs = mock_client.post.call_args
        headers = call_kwargs.kwargs.get("headers", {})
        assert headers["Connection-Id"] == "org-abc123"
        assert headers["Provider-Config-Key"] == "slack"


class TestProxyGetBytes:
    """Test proxy_get_bytes() — binary download via Nango proxy."""

    @pytest.mark.asyncio
    async def test_proxy_get_bytes_success(self, nango: NangoClient):
        fake_content = b"%PDF-1.4 fake pdf content"
        mock_response = httpx.Response(
            200,
            content=fake_content,
            request=httpx.Request("GET", "http://nango-server:3003/proxy/drive/v3/files/f1"),
        )
        with patch.object(nango, "_client") as mock_client:
            mock_client.get = AsyncMock(return_value=mock_response)
            data = await nango.proxy_get_bytes(
                "drive/v3/files/f1?alt=media",
                "google-drive",
                "org-abc123",
            )

        assert data == fake_content

    @pytest.mark.asyncio
    async def test_proxy_get_bytes_not_found_raises(self, nango: NangoClient):
        mock_response = httpx.Response(
            404,
            text="Not Found",
            request=httpx.Request("GET", "http://nango-server:3003/proxy/drive/v3/files/f1"),
        )
        with patch.object(nango, "_client") as mock_client:
            mock_client.get = AsyncMock(return_value=mock_response)
            with pytest.raises(NangoAPIError, match="404"):
                await nango.proxy_get_bytes(
                    "drive/v3/files/f1?alt=media",
                    "google-drive",
                    "org-abc123",
                )


class TestDeleteConnection:
    """Test delete_connection() — remove connection from Nango."""

    @pytest.mark.asyncio
    async def test_delete_connection_success(self, nango: NangoClient):
        mock_response = httpx.Response(
            204,
            request=httpx.Request("DELETE", "http://nango-server:3003/connection/org-abc123"),
        )
        with patch.object(nango, "_client") as mock_client:
            mock_client.delete = AsyncMock(return_value=mock_response)
            await nango.delete_connection("google-drive", "org-abc123")

        mock_client.delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_connection_not_found_raises(self, nango: NangoClient):
        mock_response = httpx.Response(
            404,
            json={"error": "Connection not found"},
            request=httpx.Request("DELETE", "http://nango-server:3003/connection/org-bad"),
        )
        with patch.object(nango, "_client") as mock_client:
            mock_client.delete = AsyncMock(return_value=mock_response)
            with pytest.raises(NangoAPIError, match="404"):
                await nango.delete_connection("google-drive", "org-bad")


class TestAuthHeaders:
    """Test that the secret key auth header is always sent."""

    @pytest.mark.asyncio
    async def test_auth_header_on_connection_request(self, nango: NangoClient):
        mock_response = httpx.Response(
            200,
            json={"connection_id": "org-abc123"},
            request=httpx.Request("GET", "http://nango-server:3003/connection/org-abc123"),
        )
        with patch.object(nango, "_client") as mock_client:
            mock_client.get = AsyncMock(return_value=mock_response)
            await nango.get_connection("google-drive", "org-abc123")

        call_kwargs = mock_client.get.call_args
        headers = call_kwargs.kwargs.get("headers", {})
        assert headers["Authorization"] == "Bearer test-secret-key"
