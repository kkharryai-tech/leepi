"""Abstract base for third-party connector providers.

Each provider implements API-specific browse/fetch/send logic.
Auth is handled entirely by Nango — providers never see tokens.
"""

from abc import ABC, abstractmethod
from typing import Optional

from app.integrations.connectors.nango_client import NangoClient
from app.integrations.connectors.schemas import BrowseResult, FetchResult, SendResult


class BaseConnectorProvider(ABC):
    """Abstract base for third-party providers.

    Subclasses implement provider-specific API calls via the NangoClient proxy.
    All API calls go through Nango, which injects OAuth tokens automatically.

    Attributes:
        name: Internal identifier (e.g., "google_drive").
        display_name: Human-readable name (e.g., "Google Drive").
        nango_integration_id: Nango integration config key (e.g., "google-drive").
        icon: Frontend icon identifier.
        description: Short description for the UI.
        supports_send: Whether this provider supports sending messages.
    """

    name: str
    display_name: str
    nango_integration_id: str
    icon: str
    description: str
    supports_send: bool = False

    @abstractmethod
    async def list_items(
        self,
        nango: NangoClient,
        connection_id: str,
        query: Optional[str] = None,
        folder_id: Optional[str] = None,
        page_token: Optional[str] = None,
        page_size: int = 20,
    ) -> BrowseResult:
        """Browse files/pages/channels from the provider.

        Args:
            nango: NangoClient for proxied API calls.
            connection_id: Nango connection ID (format: org-{org_id}).
            query: Optional search query.
            folder_id: Optional folder/parent ID to browse into.
            page_token: Pagination token for next page.
            page_size: Number of items per page.

        Returns:
            BrowseResult with items and optional pagination token.
        """
        ...

    @abstractmethod
    async def fetch_content(
        self,
        nango: NangoClient,
        connection_id: str,
        item_id: str,
    ) -> FetchResult:
        """Fetch the text content of a single item.

        Args:
            nango: NangoClient for proxied API calls.
            connection_id: Nango connection ID.
            item_id: Provider-specific item ID.

        Returns:
            FetchResult with extracted text content.
        """
        ...

    async def send_message(
        self,
        nango: NangoClient,
        connection_id: str,
        channel: str,
        message: str,
    ) -> SendResult:
        """Send a message via the provider (e.g., Slack chat.postMessage).

        Default implementation raises NotImplementedError.
        Override in providers that support sending.

        Args:
            nango: NangoClient for proxied API calls.
            connection_id: Nango connection ID.
            channel: Target channel/conversation ID.
            message: Message text to send.

        Returns:
            SendResult with success status.
        """
        raise NotImplementedError(f"{self.name} does not support sending messages")
