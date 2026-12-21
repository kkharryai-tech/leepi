"""
Search provider factory.

Returns the configured search provider based on settings.
Default: DuckDuckGo (free, no API key required).
"""

import logging

from app.platform.web_search.protocol import SearchProvider

logger = logging.getLogger(__name__)


def get_search_provider() -> SearchProvider:
    """Get the configured search provider instance."""
    from app.platform.config import get_settings

    settings = get_settings()
    provider_name = getattr(settings, "web_search_provider", "duckduckgo")
    timeout = getattr(settings, "web_search_timeout", 10)

    if provider_name == "duckduckgo":
        from app.platform.web_search.client import DuckDuckGoClient
        return DuckDuckGoClient(timeout=timeout)
    else:
        logger.warning(f"unknown_search_provider provider={provider_name}, falling back to duckduckgo")
        from app.platform.web_search.client import DuckDuckGoClient
        return DuckDuckGoClient(timeout=timeout)
