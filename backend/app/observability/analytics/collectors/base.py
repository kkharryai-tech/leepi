"""
Base collector protocol for analytics.

Defines the interface for all data collectors.
"""

from typing import Protocol, Dict, Any, Optional
from datetime import datetime


class ICollector(Protocol):
    """Protocol for analytics collectors."""

    async def track_event(
        self,
        org_id: str,
        user_id: Optional[str],
        event_type: str,
        resource_type: Optional[str] = None,
        resource_id: Optional[str] = None,
        tokens_used: int = 0,
        storage_bytes: int = 0,
        duration_ms: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Track a generic event."""
        ...

    async def get_summary(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
    ) -> Dict[str, Any]:
        """Get summary statistics for a time range."""
        ...
