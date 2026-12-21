from app.platform.web_search.client import DuckDuckGoClient
from app.platform.web_search.exceptions import WebSearchError
from app.platform.web_search.protocol import SearchProvider, WebSearchResult
from app.platform.web_search.factory import get_search_provider

__all__ = [
    "DuckDuckGoClient",
    "WebSearchError",
    "SearchProvider",
    "WebSearchResult",
    "get_search_provider",
]
