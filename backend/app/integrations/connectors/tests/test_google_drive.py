"""Tests for GoogleDriveProvider."""

import pytest
from unittest.mock import AsyncMock, MagicMock

import httpx

from app.integrations.connectors.providers.google_drive import GoogleDriveProvider
from app.integrations.connectors.schemas import BrowseResult, FetchResult


@pytest.fixture
def provider():
    return GoogleDriveProvider()


@pytest.fixture
def mock_nango():
    nango = AsyncMock()
    return nango


CONNECTION_ID = "org-test-org-123"


class TestGoogleDriveMetadata:
    """Class-level attributes are correct."""

    def test_name(self, provider):
        assert provider.name == "google_drive"

    def test_display_name(self, provider):
        assert provider.display_name == "Google Drive"

    def test_nango_integration_id(self, provider):
        assert provider.nango_integration_id == "google-drive"

    def test_supports_send_is_false(self, provider):
        assert provider.supports_send is False


class TestListItems:
    """Browse/search Drive files via Nango proxy."""

    @pytest.mark.asyncio
    async def test_list_items_returns_files(self, provider, mock_nango):
        """Listing root folder returns BrowseResult with items."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "files": [
                {
                    "id": "file_1",
                    "name": "Q4 Report.pdf",
                    "mimeType": "application/pdf",
                    "size": "1048576",
                    "modifiedTime": "2026-01-15T10:30:00Z",
                },
                {
                    "id": "folder_1",
                    "name": "Projects",
                    "mimeType": "application/vnd.google-apps.folder",
                    "modifiedTime": "2026-01-10T09:00:00Z",
                },
            ],
            "nextPageToken": "token_abc",
        }
        mock_nango.proxy_get.return_value = mock_response

        result = await provider.list_items(mock_nango, CONNECTION_ID)

        assert isinstance(result, BrowseResult)
        assert len(result.items) == 2
        assert result.items[0].id == "file_1"
        assert result.items[0].name == "Q4 Report.pdf"
        assert result.items[0].is_folder is False
        assert result.items[1].id == "folder_1"
        assert result.items[1].is_folder is True
        assert result.next_page_token == "token_abc"

    @pytest.mark.asyncio
    async def test_list_items_with_search_query(self, provider, mock_nango):
        """Search query is passed to the Drive API."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {"files": []}
        mock_nango.proxy_get.return_value = mock_response

        await provider.list_items(mock_nango, CONNECTION_ID, query="budget")

        call_args = mock_nango.proxy_get.call_args
        params = call_args.kwargs.get("params") or call_args[1].get("params", {})
        # The query should be in the 'q' parameter
        assert "budget" in params.get("q", "")

    @pytest.mark.asyncio
    async def test_list_items_with_folder_id(self, provider, mock_nango):
        """Browsing into a specific folder passes parent ID."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {"files": []}
        mock_nango.proxy_get.return_value = mock_response

        await provider.list_items(mock_nango, CONNECTION_ID, folder_id="folder_123")

        call_args = mock_nango.proxy_get.call_args
        params = call_args.kwargs.get("params") or call_args[1].get("params", {})
        assert "folder_123" in params.get("q", "")

    @pytest.mark.asyncio
    async def test_list_items_with_pagination(self, provider, mock_nango):
        """Page token is forwarded for pagination."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {"files": []}
        mock_nango.proxy_get.return_value = mock_response

        await provider.list_items(mock_nango, CONNECTION_ID, page_token="next_page")

        call_args = mock_nango.proxy_get.call_args
        params = call_args.kwargs.get("params") or call_args[1].get("params", {})
        assert params.get("pageToken") == "next_page"

    @pytest.mark.asyncio
    async def test_list_items_empty_response(self, provider, mock_nango):
        """Empty file list returns empty BrowseResult."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {"files": []}
        mock_nango.proxy_get.return_value = mock_response

        result = await provider.list_items(mock_nango, CONNECTION_ID)

        assert result.items == []
        assert result.next_page_token is None


class TestFetchContent:
    """Fetch file content via Nango proxy download."""

    @pytest.mark.asyncio
    async def test_fetch_google_doc_as_text(self, provider, mock_nango):
        """Google Docs are exported as plain text."""
        # First call: get file metadata
        metadata_response = MagicMock(spec=httpx.Response)
        metadata_response.status_code = 200
        metadata_response.json.return_value = {
            "id": "doc_1",
            "name": "Meeting Notes",
            "mimeType": "application/vnd.google-apps.document",
            "size": "5000",
        }
        # Second call: export as text
        export_response = MagicMock(spec=httpx.Response)
        export_response.status_code = 200
        export_response.text = "Meeting notes from Q4 planning session..."

        mock_nango.proxy_get.side_effect = [metadata_response, export_response]

        result = await provider.fetch_content(mock_nango, CONNECTION_ID, "doc_1")

        assert isinstance(result, FetchResult)
        assert result.item_id == "doc_1"
        assert result.name == "Meeting Notes"
        assert "Meeting notes" in result.text

    @pytest.mark.asyncio
    async def test_fetch_binary_file_as_bytes(self, provider, mock_nango):
        """Binary files (PDF, DOCX) are downloaded as bytes and decoded."""
        # First call: get file metadata
        metadata_response = MagicMock(spec=httpx.Response)
        metadata_response.status_code = 200
        metadata_response.json.return_value = {
            "id": "pdf_1",
            "name": "Report.pdf",
            "mimeType": "application/pdf",
            "size": "102400",
        }

        mock_nango.proxy_get.return_value = metadata_response
        mock_nango.proxy_get_bytes.return_value = b"PDF binary content here"

        result = await provider.fetch_content(mock_nango, CONNECTION_ID, "pdf_1")

        assert result.item_id == "pdf_1"
        assert result.name == "Report.pdf"
        assert result.mime_type == "application/pdf"

    @pytest.mark.asyncio
    async def test_fetch_google_sheet_as_csv(self, provider, mock_nango):
        """Google Sheets are exported as CSV text."""
        metadata_response = MagicMock(spec=httpx.Response)
        metadata_response.status_code = 200
        metadata_response.json.return_value = {
            "id": "sheet_1",
            "name": "Revenue Data",
            "mimeType": "application/vnd.google-apps.spreadsheet",
        }
        export_response = MagicMock(spec=httpx.Response)
        export_response.status_code = 200
        export_response.text = "Month,Revenue\nJan,100\nFeb,200"

        mock_nango.proxy_get.side_effect = [metadata_response, export_response]

        result = await provider.fetch_content(mock_nango, CONNECTION_ID, "sheet_1")

        assert result.item_id == "sheet_1"
        assert "Revenue" in result.text


class TestSendMessage:
    """Google Drive does not support sending."""

    @pytest.mark.asyncio
    async def test_send_raises_not_implemented(self, provider, mock_nango):
        with pytest.raises(NotImplementedError):
            await provider.send_message(mock_nango, CONNECTION_ID, "#general", "hi")
