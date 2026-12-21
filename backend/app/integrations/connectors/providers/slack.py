"""Slack connector provider.

List channels, fetch message history, and send messages via Nango proxy.
All API calls are authenticated by Nango — this provider never sees tokens.
"""

from datetime import datetime
from typing import Optional

from app.integrations.connectors.nango_client import NangoClient
from app.integrations.connectors.schemas import (
    BrowseItem,
    BrowseResult,
    FetchResult,
    SendResult,
)
from app.integrations.connectors.providers.base import BaseConnectorProvider
from app.platform.logging import get_logger

logger = get_logger(__name__)


class SlackProvider(BaseConnectorProvider):
    """Slack — list channels, fetch history, send messages.

    Uses Slack Web API via Nango proxy. Supports:
    - Channel listing with client-side name search
    - Channel history (conversations.history)
    - Message sending (chat.postMessage)
    """

    name = "slack"
    display_name = "Slack"
    nango_integration_id = "slack"
    icon = "slack"
    description = "Import channel messages and send notifications"
    supports_send = True

    async def list_items(
        self,
        nango: NangoClient,
        connection_id: str,
        query: Optional[str] = None,
        folder_id: Optional[str] = None,
        page_token: Optional[str] = None,
        page_size: int = 20,
    ) -> BrowseResult:
        """List accessible Slack channels.

        Args:
            nango: NangoClient for proxied API calls.
            connection_id: Nango connection ID.
            query: Optional name filter (client-side substring match).
            folder_id: Ignored (Slack doesn't have folders).
            page_token: Cursor for pagination.
            page_size: Items per page.

        Returns:
            BrowseResult with channel items.
        """
        params: dict = {
            "types": "public_channel,private_channel",
            "exclude_archived": "true",
            "limit": min(page_size, 200),
        }
        if page_token:
            params["cursor"] = page_token

        response = await nango.proxy_get(
            path="api/conversations.list",
            integration_id=self.nango_integration_id,
            connection_id=connection_id,
            params=params,
        )

        data = response.json()
        items: list[BrowseItem] = []

        for ch in data.get("channels", []):
            name = ch.get("name", "")
            # Client-side query filtering (Slack API doesn't support name search)
            if query and query.lower() not in name.lower():
                continue

            topic = ch.get("topic", {}).get("value", "")
            items.append(BrowseItem(
                id=ch["id"],
                name=name,
                mime_type="application/x-slack-channel",
                is_folder=False,
            ))

        # Extract pagination cursor
        response_meta = data.get("response_metadata", {})
        next_cursor = response_meta.get("next_cursor")
        # Slack returns empty string for no more pages
        next_token = next_cursor if next_cursor else None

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
        """Fetch recent messages from a Slack channel.

        Args:
            nango: NangoClient for proxied API calls.
            connection_id: Nango connection ID.
            item_id: Slack channel ID (e.g., C001).

        Returns:
            FetchResult with concatenated message text.
        """
        params: dict = {
            "channel": item_id,
            "limit": 200,  # Max messages per request
        }

        response = await nango.proxy_get(
            path="api/conversations.history",
            integration_id=self.nango_integration_id,
            connection_id=connection_id,
            params=params,
        )

        data = response.json()
        messages = data.get("messages", [])

        # Reverse to get chronological order (Slack returns newest first)
        messages.reverse()

        # Concatenate message texts
        lines: list[str] = []
        for msg in messages:
            text = msg.get("text", "").strip()
            if text:
                user = msg.get("user", "unknown")
                ts = msg.get("ts", "")
                timestamp = _format_slack_ts(ts)
                lines.append(f"[{timestamp}] {user}: {text}")

        full_text = "\n".join(lines)
        logger.info(f"connector_slack_fetched channel={item_id} messages={len(messages)} chars={len(full_text)}")

        return FetchResult(
            item_id=item_id,
            name=f"#{item_id}",
            text=full_text,
            mime_type="application/x-slack-channel",
        )

    async def send_message(
        self,
        nango: NangoClient,
        connection_id: str,
        channel: str,
        message: str,
    ) -> SendResult:
        """Send a message to a Slack channel via chat.postMessage.

        Args:
            nango: NangoClient for proxied API calls.
            connection_id: Nango connection ID.
            channel: Slack channel ID.
            message: Message text.

        Returns:
            SendResult with success status and message ID.
        """
        response = await nango.proxy_post(
            path="api/chat.postMessage",
            integration_id=self.nango_integration_id,
            connection_id=connection_id,
            json_body={
                "channel": channel,
                "text": message,
            },
        )

        data = response.json()

        if data.get("ok"):
            logger.info(f"connector_slack_sent channel={channel} ts={data.get('ts')}")
            return SendResult(
                success=True,
                message_id=data.get("ts"),
            )
        else:
            error = data.get("error", "unknown_error")
            logger.warning(f"connector_slack_send_failed channel={channel} error={error}")
            return SendResult(
                success=False,
                error=error,
            )


def _format_slack_ts(ts: str) -> str:
    """Format Slack message timestamp to human-readable."""
    if not ts:
        return ""
    try:
        epoch = float(ts.split(".")[0])
        dt = datetime.fromtimestamp(epoch)
        return dt.strftime("%Y-%m-%d %H:%M")
    except (ValueError, TypeError):
        return ts
