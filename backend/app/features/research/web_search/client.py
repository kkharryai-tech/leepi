# Backward-compat re-export from platform layer (consolidated client)
from app.platform.web_search.client import DuckDuckGoClient  # noqa: F401
from app.platform.web_search.protocol import WebSearchResult  # noqa: F401
from app.platform.web_search.exceptions import WebSearchError  # noqa: F401

__all__ = ["DuckDuckGoClient", "WebSearchResult", "WebSearchError"]
