"""Notion connector provider.

Search pages and fetch block content via Nango proxy.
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

# Notion API version header (Nango proxy passes it through)
_NOTION_VERSION = "2022-06-28"


class NotionProvider(BaseConnectorProvider):
    """Notion — search pages and import block content as markdown.

    Uses Notion API v1 via Nango proxy. Supports:
    - Search across all accessible pages
    - Recursive block fetching → markdown conversion
    """

    name = "notion"
    display_name = "Notion"
    nango_integration_id = "notion"
    icon = "notion"
    description = "Browse and import Notion pages"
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
        """Search Notion pages via the search API.

        Args:
            nango: NangoClient for proxied API calls.
            connection_id: Nango connection ID.
            query: Optional search term.
            folder_id: Ignored (Notion doesn't have folders in the same sense).
            page_token: Cursor for pagination.
            page_size: Items per page.

        Returns:
            BrowseResult with page items (databases are filtered out).
        """
        body: dict = {
            "filter": {"value": "page", "property": "object"},
            "page_size": min(page_size, 100),
        }
        if query:
            body["query"] = query
        if page_token:
            body["start_cursor"] = page_token

        response = await nango.proxy_post(
            path="v1/search",
            integration_id=self.nango_integration_id,
            connection_id=connection_id,
            json_body=body,
        )

        data = response.json()
        items: list[BrowseItem] = []

        for result in data.get("results", []):
            # Only include pages, skip databases
            if result.get("object") != "page":
                continue

            title = _extract_page_title(result)
            modified = result.get("last_edited_time")

            items.append(BrowseItem(
                id=result["id"],
                name=title,
                mime_type="application/x-notion-page",
                is_folder=False,
                modified_at=_parse_datetime(modified),
            ))

        next_token = data.get("next_cursor") if data.get("has_more") else None

        return BrowseResult(
            items=items,
            next_page_token=next_token,
        )

    async def fetch_content(
        self,
        nango: NangoClient,
        connection_id: str,
        item_id: str,
    ) -> FetchResult:
        """Fetch page content by reading all blocks recursively.

        Args:
            nango: NangoClient for proxied API calls.
            connection_id: Nango connection ID.
            item_id: Notion page ID.

        Returns:
            FetchResult with markdown-formatted text.
        """
        # Get page metadata for the title
        page_response = await nango.proxy_get(
            path=f"v1/pages/{item_id}",
            integration_id=self.nango_integration_id,
            connection_id=connection_id,
        )
        page_data = page_response.json()
        title = _extract_page_title(page_data)

        # Fetch all blocks
        blocks = await self._fetch_blocks(nango, connection_id, item_id)
        text = _blocks_to_markdown(blocks)

        logger.info(f"connector_notion_fetched page_id={item_id} blocks={len(blocks)} chars={len(text)}")

        return FetchResult(
            item_id=item_id,
            name=title,
            text=text,
            mime_type="application/x-notion-page",
        )

    async def _fetch_blocks(
        self,
        nango: NangoClient,
        connection_id: str,
        block_id: str,
        max_depth: int = 3,
    ) -> list[dict]:
        """Recursively fetch blocks for a page or parent block.

        Args:
            nango: NangoClient instance.
            connection_id: Nango connection ID.
            block_id: Parent block/page ID.
            max_depth: Maximum recursion depth to prevent runaway.

        Returns:
            Flat list of block dicts.
        """
        if max_depth <= 0:
            return []

        blocks: list[dict] = []
        has_more = True
        start_cursor: Optional[str] = None

        while has_more:
            params: dict = {"page_size": 100}
            if start_cursor:
                params["start_cursor"] = start_cursor

            response = await nango.proxy_get(
                path=f"v1/blocks/{block_id}/children",
                integration_id=self.nango_integration_id,
                connection_id=connection_id,
                params=params,
            )
            data = response.json()

            for block in data.get("results", []):
                blocks.append(block)
                # Recurse into child blocks
                if block.get("has_children"):
                    children = await self._fetch_blocks(
                        nango, connection_id, block["id"], max_depth - 1
                    )
                    blocks.extend(children)

            has_more = data.get("has_more", False)
            start_cursor = data.get("next_cursor")

        return blocks


def _extract_page_title(page: dict) -> str:
    """Extract title from a Notion page object."""
    props = page.get("properties", {})

    # Try "title" property first (most common)
    title_prop = props.get("title") or props.get("Title") or props.get("Name")
    if title_prop and "title" in title_prop:
        parts = title_prop["title"]
        if parts:
            return "".join(p.get("plain_text", "") for p in parts)

    # Fallback: check all properties for a title type
    for prop in props.values():
        if isinstance(prop, dict) and "title" in prop:
            parts = prop["title"]
            if parts:
                return "".join(p.get("plain_text", "") for p in parts)

    return "Untitled"


def _blocks_to_markdown(blocks: list[dict]) -> str:
    """Convert Notion blocks to markdown text.

    Handles common block types: headings, paragraphs, lists, code, quotes, etc.
    """
    lines: list[str] = []

    for block in blocks:
        block_type = block.get("type", "")
        block_data = block.get(block_type, {})
        rich_text = block_data.get("rich_text", [])
        text = "".join(rt.get("plain_text", "") for rt in rich_text)

        if block_type == "heading_1":
            lines.append(f"# {text}")
        elif block_type == "heading_2":
            lines.append(f"## {text}")
        elif block_type == "heading_3":
            lines.append(f"### {text}")
        elif block_type == "paragraph":
            lines.append(text)
        elif block_type == "bulleted_list_item":
            lines.append(f"- {text}")
        elif block_type == "numbered_list_item":
            lines.append(f"1. {text}")
        elif block_type == "to_do":
            checked = block_data.get("checked", False)
            marker = "[x]" if checked else "[ ]"
            lines.append(f"- {marker} {text}")
        elif block_type == "toggle":
            lines.append(f"> {text}")
        elif block_type == "quote":
            lines.append(f"> {text}")
        elif block_type == "code":
            language = block_data.get("language", "")
            lines.append(f"```{language}")
            lines.append(text)
            lines.append("```")
        elif block_type == "divider":
            lines.append("---")
        elif block_type == "callout":
            icon = block_data.get("icon", {}).get("emoji", "")
            lines.append(f"{icon} {text}")
        elif block_type == "table_row":
            cells = block_data.get("cells", [])
            row_text = " | ".join(
                "".join(c.get("plain_text", "") for c in cell)
                for cell in cells
            )
            lines.append(f"| {row_text} |")
        elif text:
            # Fallback: any block with text
            lines.append(text)

    return "\n\n".join(line for line in lines if line)


def _parse_datetime(value: Optional[str]) -> Optional[datetime]:
    """Parse ISO 8601 datetime from Notion API."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
