"""Tests for NotionProvider."""

import pytest
from unittest.mock import AsyncMock, MagicMock

import httpx

from app.integrations.connectors.providers.notion import NotionProvider
from app.integrations.connectors.schemas import BrowseResult, FetchResult


@pytest.fixture
def provider():
    return NotionProvider()


@pytest.fixture
def mock_nango():
    return AsyncMock()


CONNECTION_ID = "org-test-org-123"


class TestNotionMetadata:
    """Class-level attributes are correct."""

    def test_name(self, provider):
        assert provider.name == "notion"

    def test_display_name(self, provider):
        assert provider.display_name == "Notion"

    def test_nango_integration_id(self, provider):
        assert provider.nango_integration_id == "notion"

    def test_supports_send_is_false(self, provider):
        assert provider.supports_send is False


class TestListItems:
    """Browse Notion pages via search API."""

    @pytest.mark.asyncio
    async def test_list_items_returns_pages(self, provider, mock_nango):
        """Listing returns Notion pages as BrowseItems."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "results": [
                {
                    "id": "page_1",
                    "object": "page",
                    "properties": {
                        "title": {
                            "title": [{"plain_text": "Project Roadmap"}]
                        }
                    },
                    "last_edited_time": "2026-02-01T10:00:00.000Z",
                },
                {
                    "id": "page_2",
                    "object": "page",
                    "properties": {
                        "title": {
                            "title": [{"plain_text": "Meeting Notes"}]
                        }
                    },
                    "last_edited_time": "2026-01-28T15:30:00.000Z",
                },
            ],
            "has_more": True,
            "next_cursor": "cursor_xyz",
        }
        mock_nango.proxy_post.return_value = mock_response

        result = await provider.list_items(mock_nango, CONNECTION_ID)

        assert isinstance(result, BrowseResult)
        assert len(result.items) == 2
        assert result.items[0].id == "page_1"
        assert result.items[0].name == "Project Roadmap"
        assert result.items[0].is_folder is False
        assert result.next_page_token == "cursor_xyz"

    @pytest.mark.asyncio
    async def test_list_items_with_query(self, provider, mock_nango):
        """Search query is forwarded to Notion search API."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {"results": [], "has_more": False}
        mock_nango.proxy_post.return_value = mock_response

        await provider.list_items(mock_nango, CONNECTION_ID, query="roadmap")

        call_args = mock_nango.proxy_post.call_args
        json_body = call_args.kwargs.get("json_body") or call_args[1].get("json_body", {})
        assert json_body.get("query") == "roadmap"

    @pytest.mark.asyncio
    async def test_list_items_with_pagination(self, provider, mock_nango):
        """Cursor is forwarded for pagination."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {"results": [], "has_more": False}
        mock_nango.proxy_post.return_value = mock_response

        await provider.list_items(mock_nango, CONNECTION_ID, page_token="cursor_abc")

        call_args = mock_nango.proxy_post.call_args
        json_body = call_args.kwargs.get("json_body") or call_args[1].get("json_body", {})
        assert json_body.get("start_cursor") == "cursor_abc"

    @pytest.mark.asyncio
    async def test_list_items_empty_response(self, provider, mock_nango):
        """Empty search returns empty BrowseResult."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {"results": [], "has_more": False}
        mock_nango.proxy_post.return_value = mock_response

        result = await provider.list_items(mock_nango, CONNECTION_ID)

        assert result.items == []
        assert result.next_page_token is None

    @pytest.mark.asyncio
    async def test_list_items_database_results_skipped(self, provider, mock_nango):
        """Database results (not pages) are filtered out."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "results": [
                {
                    "id": "db_1",
                    "object": "database",
                    "title": [{"plain_text": "Task Tracker"}],
                },
                {
                    "id": "page_1",
                    "object": "page",
                    "properties": {
                        "title": {
                            "title": [{"plain_text": "Real Page"}]
                        }
                    },
                    "last_edited_time": "2026-02-01T10:00:00.000Z",
                },
            ],
            "has_more": False,
        }
        mock_nango.proxy_post.return_value = mock_response

        result = await provider.list_items(mock_nango, CONNECTION_ID)

        assert len(result.items) == 1
        assert result.items[0].name == "Real Page"


class TestFetchContent:
    """Fetch Notion page content by recursively reading blocks."""

    @pytest.mark.asyncio
    async def test_fetch_page_with_text_blocks(self, provider, mock_nango):
        """Fetches page blocks and converts to markdown."""
        # Block children response
        blocks_response = MagicMock(spec=httpx.Response)
        blocks_response.status_code = 200
        blocks_response.json.return_value = {
            "results": [
                {
                    "type": "heading_1",
                    "heading_1": {
                        "rich_text": [{"plain_text": "Project Overview"}]
                    },
                    "has_children": False,
                },
                {
                    "type": "paragraph",
                    "paragraph": {
                        "rich_text": [{"plain_text": "This project aims to build a new feature."}]
                    },
                    "has_children": False,
                },
                {
                    "type": "bulleted_list_item",
                    "bulleted_list_item": {
                        "rich_text": [{"plain_text": "First milestone"}]
                    },
                    "has_children": False,
                },
            ],
            "has_more": False,
        }

        # Page metadata response
        page_response = MagicMock(spec=httpx.Response)
        page_response.status_code = 200
        page_response.json.return_value = {
            "id": "page_1",
            "properties": {
                "title": {
                    "title": [{"plain_text": "Project Overview"}]
                }
            },
        }

        mock_nango.proxy_get.side_effect = [page_response, blocks_response]

        result = await provider.fetch_content(mock_nango, CONNECTION_ID, "page_1")

        assert isinstance(result, FetchResult)
        assert result.item_id == "page_1"
        assert result.name == "Project Overview"
        assert "Project Overview" in result.text
        assert "new feature" in result.text

    @pytest.mark.asyncio
    async def test_fetch_page_with_empty_blocks(self, provider, mock_nango):
        """Empty page returns FetchResult with empty text."""
        page_response = MagicMock(spec=httpx.Response)
        page_response.status_code = 200
        page_response.json.return_value = {
            "id": "page_2",
            "properties": {
                "title": {
                    "title": [{"plain_text": "Empty Page"}]
                }
            },
        }
        blocks_response = MagicMock(spec=httpx.Response)
        blocks_response.status_code = 200
        blocks_response.json.return_value = {"results": [], "has_more": False}

        mock_nango.proxy_get.side_effect = [page_response, blocks_response]

        result = await provider.fetch_content(mock_nango, CONNECTION_ID, "page_2")

        assert result.item_id == "page_2"
        assert result.name == "Empty Page"


class TestSendMessage:
    """Notion does not support sending."""

    @pytest.mark.asyncio
    async def test_send_raises_not_implemented(self, provider, mock_nango):
        with pytest.raises(NotImplementedError):
            await provider.send_message(mock_nango, CONNECTION_ID, "#general", "hi")
