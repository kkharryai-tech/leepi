"""Pydantic request/response schemas for the connectors module."""

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class ConnectorProvider(str, Enum):
    """Supported connector providers."""
    GOOGLE_DRIVE = "google_drive"
    NOTION = "notion"
    SLACK = "slack"


class ConnectorAction(str, Enum):
    """Supported connector actions for the A8 agent."""
    IMPORT = "import"
    SEND = "send"


class ConnectorStatus(str, Enum):
    """Connection status values."""
    ACTIVE = "active"
    DISCONNECTED = "disconnected"
    ERROR = "error"


# --- Request schemas ---

class ConnectAccountRequest(BaseModel):
    """Request body for POST /{provider}/connected after Nango OAuth."""
    nango_connection_id: str = Field(
        ..., min_length=1, max_length=255,
        description="Nango connection ID (format: org-{org_id})",
    )
    nango_integration_id: str = Field(
        ..., min_length=1, max_length=255,
        description="Nango integration config key (e.g., google-drive)",
    )
    provider_account_name: str = Field(
        ..., min_length=1, max_length=255,
        description="Display name for the connected account (e.g., email)",
    )


class ImportItemsRequest(BaseModel):
    """Request body for POST /{provider}/import."""
    item_ids: list[str] = Field(
        ..., min_length=1, max_length=20,
        description="IDs of items to import from the provider",
    )


class SendMessageRequest(BaseModel):
    """Request body for POST /{provider}/send (Slack only)."""
    channel: str = Field(..., min_length=1, max_length=255)
    message: str = Field(..., min_length=1, max_length=4000)


class BrowseParams(BaseModel):
    """Query params for GET /{provider}/browse."""
    query: Optional[str] = Field(default=None, max_length=500)
    folder_id: Optional[str] = Field(default=None, max_length=255)
    page_token: Optional[str] = Field(default=None, max_length=500)
    page_size: int = Field(default=20, ge=1, le=100)


# --- Response schemas ---

class ConnectedAccountResponse(BaseModel):
    """Single connected account in API responses."""
    id: str
    provider: str
    provider_account_name: str
    status: str
    last_import_at: Optional[datetime] = None
    created_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


class ProviderInfo(BaseModel):
    """Provider metadata for the providers list endpoint."""
    name: str
    display_name: str
    icon: str
    description: str
    supports_browse: bool = True
    supports_send: bool = False
    connected: bool = False
    account: Optional[ConnectedAccountResponse] = None


class BrowseItem(BaseModel):
    """Single item returned from browse."""
    id: str
    name: str
    mime_type: Optional[str] = None
    size_bytes: Optional[int] = None
    is_folder: bool = False
    modified_at: Optional[datetime] = None
    icon_url: Optional[str] = None


class BrowseResult(BaseModel):
    """Response from GET /{provider}/browse."""
    items: list[BrowseItem] = Field(default_factory=list)
    next_page_token: Optional[str] = None
    total_count: Optional[int] = None


class FetchResult(BaseModel):
    """Result from fetching content from a provider item."""
    item_id: str
    name: str
    text: str
    mime_type: Optional[str] = None
    size_bytes: Optional[int] = None


class SendResult(BaseModel):
    """Result from sending a message via a provider."""
    success: bool
    message_id: Optional[str] = None
    error: Optional[str] = None


class ImportResult(BaseModel):
    """Response from POST /{provider}/import."""
    imported_count: int
    document_ids: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class ConnectorQuotaInfo(BaseModel):
    """Monthly quota usage for connectors."""
    imports_used: int
    imports_limit: int
    imports_remaining: int
    accounts_used: int
    accounts_limit: int
    accounts_remaining: int
