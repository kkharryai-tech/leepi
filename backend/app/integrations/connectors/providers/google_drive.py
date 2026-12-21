"""Google Drive connector provider.

Browse folders, search files, and download content via Nango proxy.
All API calls are authenticated by Nango — this provider never sees tokens.
"""

from datetime import datetime
from typing import Optional

from app.integrations.connectors.nango_client import NangoClient
from app.integrations.connectors.schemas import (
    BrowseItem,
    BrowseResult,
    FetchResult,
)
from app.integrations.connectors.providers.base import BaseConnectorProvider
from app.platform.logging import get_logger

logger = get_logger(__name__)

# Google Workspace MIME types that require export (not direct download)
_GOOGLE_DOC_MIME = "application/vnd.google-apps.document"
_GOOGLE_SHEET_MIME = "application/vnd.google-apps.spreadsheet"
_GOOGLE_SLIDE_MIME = "application/vnd.google-apps.presentation"
_GOOGLE_FOLDER_MIME = "application/vnd.google-apps.folder"

# Export MIME type mapping for Google Workspace files
_EXPORT_MIMES = {
    _GOOGLE_DOC_MIME: "text/plain",
    _GOOGLE_SHEET_MIME: "text/csv",
    _GOOGLE_SLIDE_MIME: "text/plain",
}

_DRIVE_FILES_FIELDS = "files(id,name,mimeType,size,modifiedTime,iconLink),nextPageToken"


class GoogleDriveProvider(BaseConnectorProvider):
    """Google Drive — browse folders, search files, download content.

    Uses Drive API v3 via Nango proxy. Supports:
    - Folder traversal and file search
    - Google Docs/Sheets/Slides export to text/CSV
    - Binary file download (PDF, DOCX, etc.)
    """

    name = "google_drive"
    display_name = "Google Drive"
    nango_integration_id = "google-drive"
    icon = "google-drive"
    description = "Browse and import files from Google Drive"
    supports_send = False

    async def list_items(
        self,
        nango: NangoClient,
        connection_id: str,
        query: Optional[str] = None,
        folder_id: Optional[str] = None,
        page_token: Optional[str] = None,
        page_size: int = 20,
    ) -> BrowseResult:
        """Browse Drive files/folders or search by name.

        Args:
            nango: NangoClient for proxied API calls.
            connection_id: Nango connection ID.
            query: Optional search term (searches file names).
            folder_id: Optional parent folder ID to browse into.
            page_token: Pagination token.
            page_size: Items per page (max 100).

        Returns:
            BrowseResult with file/folder items.
        """
        # Build Drive API query filter
        q_parts: list[str] = ["trashed = false"]
        if folder_id:
            q_parts.append(f"'{folder_id}' in parents")
        elif not query:
            # Default: show root-level files
            q_parts.append("'root' in parents")
        if query:
            q_parts.append(f"name contains '{query}'")

        params: dict = {
            "q": " and ".join(q_parts),
            "fields": _DRIVE_FILES_FIELDS,
            "pageSize": min(page_size, 100),
            "orderBy": "modifiedTime desc",
        }
        if page_token:
            params["pageToken"] = page_token

        response = await nango.proxy_get(
            path="drive/v3/files",
            integration_id=self.nango_integration_id,
            connection_id=connection_id,
            params=params,
        )

        data = response.json()
        items: list[BrowseItem] = []

        for f in data.get("files", []):
            mime_type = f.get("mimeType", "")
            items.append(BrowseItem(
                id=f["id"],
                name=f.get("name", "Untitled"),
                mime_type=mime_type,
                size_bytes=int(f["size"]) if f.get("size") else None,
                is_folder=mime_type == _GOOGLE_FOLDER_MIME,
                modified_at=_parse_datetime(f.get("modifiedTime")),
                icon_url=f.get("iconLink"),
            ))

        return BrowseResult(
            items=items,
            next_page_token=data.get("nextPageToken"),
        )

    async def fetch_content(
        self,
        nango: NangoClient,
        connection_id: str,
        item_id: str,
    ) -> FetchResult:
        """Fetch file content — exports Google Workspace files, downloads binary.

        Args:
            nango: NangoClient for proxied API calls.
            connection_id: Nango connection ID.
            item_id: Google Drive file ID.

        Returns:
            FetchResult with text content.
        """
        # Get file metadata first
        metadata_response = await nango.proxy_get(
            path=f"drive/v3/files/{item_id}",
            integration_id=self.nango_integration_id,
            connection_id=connection_id,
            params={"fields": "id,name,mimeType,size"},
        )
        meta = metadata_response.json()
        mime_type = meta.get("mimeType", "")
        name = meta.get("name", "Untitled")

        # Google Workspace files → export as text/CSV
        if mime_type in _EXPORT_MIMES:
            export_mime = _EXPORT_MIMES[mime_type]
            export_response = await nango.proxy_get(
                path=f"drive/v3/files/{item_id}/export",
                integration_id=self.nango_integration_id,
                connection_id=connection_id,
                params={"mimeType": export_mime},
            )
            text = export_response.text
            logger.info(f"connector_drive_exported file_id={item_id} mime={mime_type} chars={len(text)}")
        else:
            # Binary file — download raw bytes
            content_bytes = await nango.proxy_get_bytes(
                path=f"drive/v3/files/{item_id}",
                integration_id=self.nango_integration_id,
                connection_id=connection_id,
            )
            # Try to decode as text; for truly binary files (PDF, etc.),
            # the caller (ConnectorService) would pipe through the document pipeline
            try:
                text = content_bytes.decode("utf-8")
            except UnicodeDecodeError:
                text = f"[Binary file: {name} ({len(content_bytes)} bytes)]"
            logger.info(f"connector_drive_downloaded file_id={item_id} bytes={len(content_bytes)}")

        return FetchResult(
            item_id=item_id,
            name=name,
            text=text,
            mime_type=mime_type,
            size_bytes=int(meta["size"]) if meta.get("size") else None,
        )


def _parse_datetime(value: Optional[str]) -> Optional[datetime]:
    """Parse ISO 8601 datetime string from Google API."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
