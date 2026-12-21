"""Domain events for the connectors module.

Events are emitted on connect/disconnect/import for cross-module communication.
"""

from dataclasses import dataclass
from typing import Optional

from app.platform.events.base import DomainEvent


@dataclass
class AccountConnected(DomainEvent):
    """Emitted when a third-party account is connected."""
    provider: str = ""
    provider_account_name: str = ""


@dataclass
class AccountDisconnected(DomainEvent):
    """Emitted when a third-party account is disconnected."""
    provider: str = ""


@dataclass
class ContentImported(DomainEvent):
    """Emitted when content is imported from a connected app."""
    provider: str = ""
    item_count: int = 0
    document_ids: list[str] = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.document_ids is None:
            self.document_ids = []
