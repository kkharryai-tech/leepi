# Backward-compat re-exports from platform layer
from app.platform.web_search.client import DuckDuckGoClient
from app.platform.web_search.exceptions import WebSearchError

__all__ = ["DuckDuckGoClient", "WebSearchError"]
