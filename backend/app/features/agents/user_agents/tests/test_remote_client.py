"""Tests for RemoteAgentClient — mocked httpx."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from app.features.agents.user_agents.remote_client import AgentServiceError, RemoteAgentClient


class TestAgentServiceError:
    def test_default_status_code(self):
        err = AgentServiceError("something went wrong")
        assert err.status_code == 500
        assert err.detail == "something went wrong"
        assert str(err) == "something went wrong"

    def test_custom_status_code(self):
        err = AgentServiceError("not found", status_code=404)
        assert err.status_code == 404


class TestRemoteAgentClientInit:
    def test_trailing_slash_stripped_from_base_url(self):
        client = RemoteAgentClient("http://agent-service:8000/")
        assert client._base_url == "http://agent-service:8000"

    def test_default_timeout(self):
        client = RemoteAgentClient("http://agent-service:8000")
        assert client._timeout == 300.0

    def test_custom_timeout(self):
        client = RemoteAgentClient("http://agent-service:8000", timeout=60.0)
        assert client._timeout == 60.0

    def test_client_starts_as_none(self):
        client = RemoteAgentClient("http://agent-service:8000")
        assert client._client is None


class TestRemoteAgentClientGetClient:
    def test_creates_client_on_first_call(self):
        client = RemoteAgentClient("http://agent-service:8000")
        http_client = client._get_client()
        assert http_client is not None
        assert isinstance(http_client, httpx.AsyncClient)

    def test_reuses_existing_client(self):
        client = RemoteAgentClient("http://agent-service:8000")
        first = client._get_client()
        second = client._get_client()
        assert first is second

    def test_recreates_client_when_closed(self):
        client = RemoteAgentClient("http://agent-service:8000")
        first = client._get_client()
        # Simulate closed client
        first._state = httpx._client.ClientState.CLOSED  # type: ignore[attr-defined]
        second = client._get_client()
        assert first is not second


def _patched_client(client: RemoteAgentClient, mock_http: AsyncMock) -> None:
    """Inject mock_http as the active HTTP client, bypassing the is_closed check."""
    mock_http.is_closed = False
    client._client = mock_http


class TestRemoteAgentClientListAgents:
    @pytest.mark.asyncio
    async def test_list_agents_returns_json(self):
        client = RemoteAgentClient("http://agent-service:8000")
        mock_http = AsyncMock()
        mock_response = MagicMock()
        mock_response.json.return_value = [{"slug": "presentation"}]
        mock_http.get = AsyncMock(return_value=mock_response)
        mock_response.raise_for_status = MagicMock()
        _patched_client(client, mock_http)

        result = await client.list_agents()
        assert result == [{"slug": "presentation"}]
        mock_http.get.assert_called_once_with("/agents/")

    @pytest.mark.asyncio
    async def test_list_agents_raises_on_http_error(self):
        client = RemoteAgentClient("http://agent-service:8000")
        mock_http = AsyncMock()
        mock_response = MagicMock()
        mock_response.status_code = 503
        mock_http.get = AsyncMock(
            side_effect=httpx.HTTPStatusError("service unavailable", request=MagicMock(), response=mock_response)
        )
        _patched_client(client, mock_http)

        with pytest.raises(AgentServiceError) as exc_info:
            await client.list_agents()
        assert exc_info.value.status_code == 503

    @pytest.mark.asyncio
    async def test_list_agents_raises_on_connection_error(self):
        client = RemoteAgentClient("http://agent-service:8000")
        mock_http = AsyncMock()
        mock_http.get = AsyncMock(side_effect=httpx.ConnectError("connection refused"))
        _patched_client(client, mock_http)

        with pytest.raises(AgentServiceError):
            await client.list_agents()


class TestRemoteAgentClientGetAgent:
    @pytest.mark.asyncio
    async def test_get_agent_hits_correct_url(self):
        client = RemoteAgentClient("http://agent-service:8000")
        mock_http = AsyncMock()
        mock_response = MagicMock()
        mock_response.json.return_value = {"slug": "presentation", "display_name": "Presentation"}
        mock_response.raise_for_status = MagicMock()
        mock_http.get = AsyncMock(return_value=mock_response)
        _patched_client(client, mock_http)

        result = await client.get_agent("presentation")
        assert result["slug"] == "presentation"
        mock_http.get.assert_called_once_with("/agents/presentation")

    @pytest.mark.asyncio
    async def test_get_agent_raises_on_404(self):
        client = RemoteAgentClient("http://agent-service:8000")
        mock_http = AsyncMock()
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_http.get = AsyncMock(
            side_effect=httpx.HTTPStatusError("not found", request=MagicMock(), response=mock_response)
        )
        _patched_client(client, mock_http)

        with pytest.raises(AgentServiceError) as exc_info:
            await client.get_agent("nonexistent")
        assert exc_info.value.status_code == 404


class TestRemoteAgentClientRunAgent:
    @pytest.mark.asyncio
    async def test_run_agent_posts_correct_payload(self):
        client = RemoteAgentClient("http://agent-service:8000")
        mock_http = AsyncMock()
        mock_response = MagicMock()
        mock_response.json.return_value = {"sections": [], "metadata": {}}
        mock_response.raise_for_status = MagicMock()
        mock_http.post = AsyncMock(return_value=mock_response)
        _patched_client(client, mock_http)

        result = await client.run_agent(
            slug="presentation",
            user_id="user-1",
            org_id="org-1",
            sources=[{"type": "web_url", "value": "https://example.com", "label": ""}],
            prompt="Make it executive",
            options={"slide_count": 10},
        )

        assert result == {"sections": [], "metadata": {}}
        call_args = mock_http.post.call_args
        assert call_args[0][0] == "/agents/presentation/run"
        payload = call_args[1]["json"]
        assert payload["user_id"] == "user-1"
        assert payload["org_id"] == "org-1"
        assert payload["prompt"] == "Make it executive"
        assert payload["options"]["slide_count"] == 10

    @pytest.mark.asyncio
    async def test_run_agent_raises_on_http_error(self):
        client = RemoteAgentClient("http://agent-service:8000")
        mock_http = AsyncMock()
        mock_response = MagicMock()
        mock_response.status_code = 422
        mock_response.text = "validation error"
        mock_http.post = AsyncMock(
            side_effect=httpx.HTTPStatusError("unprocessable", request=MagicMock(), response=mock_response)
        )
        _patched_client(client, mock_http)

        with pytest.raises(AgentServiceError) as exc_info:
            await client.run_agent("presentation", "u", "o", [], "", {})
        assert exc_info.value.status_code == 422
        assert "validation error" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_run_agent_raises_on_timeout(self):
        client = RemoteAgentClient("http://agent-service:8000", timeout=1.0)
        mock_http = AsyncMock()
        mock_http.post = AsyncMock(side_effect=httpx.TimeoutException("timed out"))
        _patched_client(client, mock_http)

        with pytest.raises(AgentServiceError) as exc_info:
            await client.run_agent("presentation", "u", "o", [], "", {})
        assert "timed out" in exc_info.value.detail.lower()

    @pytest.mark.asyncio
    async def test_run_agent_raises_on_generic_error(self):
        client = RemoteAgentClient("http://agent-service:8000")
        mock_http = AsyncMock()
        mock_http.post = AsyncMock(side_effect=RuntimeError("unexpected"))
        _patched_client(client, mock_http)

        with pytest.raises(AgentServiceError):
            await client.run_agent("presentation", "u", "o", [], "", {})


class TestRemoteAgentClientHealth:
    @pytest.mark.asyncio
    async def test_health_returns_status(self):
        client = RemoteAgentClient("http://agent-service:8000")
        mock_http = AsyncMock()
        mock_response = MagicMock()
        mock_response.json.return_value = {"status": "ok"}
        mock_response.raise_for_status = MagicMock()
        mock_http.get = AsyncMock(return_value=mock_response)
        _patched_client(client, mock_http)

        result = await client.health()
        assert result == {"status": "ok"}

    @pytest.mark.asyncio
    async def test_health_returns_unreachable_on_error(self):
        client = RemoteAgentClient("http://agent-service:8000")
        mock_http = AsyncMock()
        mock_http.get = AsyncMock(side_effect=httpx.ConnectError("refused"))
        _patched_client(client, mock_http)

        result = await client.health()
        assert result["status"] == "unreachable"
        assert "error" in result


class TestRemoteAgentClientClose:
    @pytest.mark.asyncio
    async def test_close_closes_client(self):
        client = RemoteAgentClient("http://agent-service:8000")
        mock_http = AsyncMock()
        mock_http.is_closed = False
        mock_http.aclose = AsyncMock()
        # Assign directly (is_closed already set correctly above)
        client._client = mock_http

        await client.close()
        mock_http.aclose.assert_called_once()
        assert client._client is None

    @pytest.mark.asyncio
    async def test_close_noop_when_already_closed(self):
        client = RemoteAgentClient("http://agent-service:8000")
        mock_http = AsyncMock()
        mock_http.is_closed = True
        mock_http.aclose = AsyncMock()
        client._client = mock_http

        await client.close()
        mock_http.aclose.assert_not_called()

    @pytest.mark.asyncio
    async def test_close_noop_when_no_client(self):
        client = RemoteAgentClient("http://agent-service:8000")
        # Should not raise
        await client.close()
