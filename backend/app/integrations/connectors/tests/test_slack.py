"""Tests for SlackProvider."""

import pytest
from unittest.mock import AsyncMock, MagicMock

import httpx

from app.integrations.connectors.providers.slack import SlackProvider
from app.integrations.connectors.schemas import BrowseResult, FetchResult, SendResult


@pytest.fixture
def provider():
    return SlackProvider()


@pytest.fixture
def mock_nango():
    return AsyncMock()


CONNECTION_ID = "org-test-org-123"


class TestSlackMetadata:
    """Class-level attributes are correct."""

    def test_name(self, provider):
        assert provider.name == "slack"

    def test_display_name(self, provider):
        assert provider.display_name == "Slack"

    def test_nango_integration_id(self, provider):
        assert provider.nango_integration_id == "slack"

    def test_supports_send_is_true(self, provider):
        assert provider.supports_send is True


class TestListItems:
    """Browse Slack channels."""

    @pytest.mark.asyncio
    async def test_list_channels(self, provider, mock_nango):
        """Lists accessible Slack channels as BrowseItems."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "ok": True,
            "channels": [
                {
                    "id": "C001",
                    "name": "general",
                    "num_members": 42,
                    "topic": {"value": "General discussion"},
                },
                {
                    "id": "C002",
                    "name": "engineering",
                    "num_members": 15,
                    "topic": {"value": "Engineering updates"},
                },
            ],
            "response_metadata": {"next_cursor": "cursor_next"},
        }
        mock_nango.proxy_get.return_value = mock_response

        result = await provider.list_items(mock_nango, CONNECTION_ID)

        assert isinstance(result, BrowseResult)
        assert len(result.items) == 2
        assert result.items[0].id == "C001"
        assert result.items[0].name == "general"
        assert result.items[0].is_folder is False
        assert result.next_page_token == "cursor_next"

    @pytest.mark.asyncio
    async def test_list_channels_with_pagination(self, provider, mock_nango):
        """Pagination cursor is forwarded."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "ok": True,
            "channels": [],
            "response_metadata": {},
        }
        mock_nango.proxy_get.return_value = mock_response

        await provider.list_items(mock_nango, CONNECTION_ID, page_token="cursor_abc")

        call_args = mock_nango.proxy_get.call_args
        params = call_args.kwargs.get("params") or call_args[1].get("params", {})
        assert params.get("cursor") == "cursor_abc"

    @pytest.mark.asyncio
    async def test_list_channels_empty(self, provider, mock_nango):
        """Empty channel list returns empty BrowseResult."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "ok": True,
            "channels": [],
            "response_metadata": {},
        }
        mock_nango.proxy_get.return_value = mock_response

        result = await provider.list_items(mock_nango, CONNECTION_ID)

        assert result.items == []
        assert result.next_page_token is None

    @pytest.mark.asyncio
    async def test_list_channels_with_query_filters(self, provider, mock_nango):
        """Search query filters channels by name (client-side)."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "ok": True,
            "channels": [
                {"id": "C001", "name": "general", "num_members": 42, "topic": {"value": ""}},
                {"id": "C002", "name": "eng-team", "num_members": 15, "topic": {"value": ""}},
            ],
            "response_metadata": {},
        }
        mock_nango.proxy_get.return_value = mock_response

        result = await provider.list_items(mock_nango, CONNECTION_ID, query="eng")

        # Should filter to only matching channels
        assert len(result.items) == 1
        assert result.items[0].name == "eng-team"


class TestFetchContent:
    """Fetch Slack channel history as text."""

    @pytest.mark.asyncio
    async def test_fetch_channel_messages(self, provider, mock_nango):
        """Fetches channel message history and concatenates."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "ok": True,
            "messages": [
                {"text": "Hello team!", "user": "U001", "ts": "1700000001.000"},
                {"text": "Meeting at 2pm", "user": "U002", "ts": "1700000002.000"},
                {"text": "Sounds good", "user": "U001", "ts": "1700000003.000"},
            ],
            "has_more": False,
        }
        mock_nango.proxy_get.return_value = mock_response

        result = await provider.fetch_content(mock_nango, CONNECTION_ID, "C001")

        assert isinstance(result, FetchResult)
        assert result.item_id == "C001"
        assert "Hello team!" in result.text
        assert "Meeting at 2pm" in result.text
        assert "Sounds good" in result.text

    @pytest.mark.asyncio
    async def test_fetch_empty_channel(self, provider, mock_nango):
        """Empty channel returns FetchResult with empty text."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "ok": True,
            "messages": [],
            "has_more": False,
        }
        mock_nango.proxy_get.return_value = mock_response

        result = await provider.fetch_content(mock_nango, CONNECTION_ID, "C001")

        assert result.item_id == "C001"
        assert result.text == ""


class TestSendMessage:
    """Send a message to a Slack channel."""

    @pytest.mark.asyncio
    async def test_send_message_success(self, provider, mock_nango):
        """Successfully sends a message via chat.postMessage."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "ok": True,
            "ts": "1700000001.000100",
            "channel": "C001",
        }
        mock_nango.proxy_post.return_value = mock_response

        result = await provider.send_message(
            mock_nango, CONNECTION_ID, "C001", "Hello from Leepi!"
        )

        assert isinstance(result, SendResult)
        assert result.success is True
        assert result.message_id == "1700000001.000100"

    @pytest.mark.asyncio
    async def test_send_message_failure(self, provider, mock_nango):
        """Failed send returns SendResult with error."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "ok": False,
            "error": "channel_not_found",
        }
        mock_nango.proxy_post.return_value = mock_response

        result = await provider.send_message(
            mock_nango, CONNECTION_ID, "C999", "Hello!"
        )

        assert result.success is False
        assert result.error == "channel_not_found"

    @pytest.mark.asyncio
    async def test_send_calls_correct_api(self, provider, mock_nango):
        """Verifies the Slack API path used for sending."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {"ok": True, "ts": "123.456"}
        mock_nango.proxy_post.return_value = mock_response

        await provider.send_message(mock_nango, CONNECTION_ID, "C001", "test")

        call_args = mock_nango.proxy_post.call_args
        path = call_args[0][0] if call_args[0] else call_args.kwargs.get("path")
        assert "chat.postMessage" in path
