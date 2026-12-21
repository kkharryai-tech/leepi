"""
Search provider protocol for web search abstraction.

Defines the interface that all search providers must implement.
Supports DuckDuckGo (default), with easy swap-in for Tavily, Brave, SearXNG.
"""

from typing import List, Dict, Any, Optional, Protocol
from dataclasses import dataclass, field


@dataclass
class WebSearchResult:
    """Individual web search result (shared across all providers)."""

    title: str
    url: str
    snippet: str
    position: int
    source: str = "web"
    page_content: Optional[str] = field(default=None, repr=False)


class SearchProvider(Protocol):
    """Protocol for web search providers."""

    async def search(
        self,
        query: str,
        max_results: int = 5,
    ) -> List[WebSearchResult]:
        """Execute web search and return results."""
        ...

    async def get_instant_answer(self, query: str) -> Optional[str]:
        """Get instant answer for factual queries (best-effort)."""
        ...

    def format_results_for_llm(
        self,
        results: List[WebSearchResult],
        max_snippet_length: int = 500,
        instant_answer: Optional[str] = None,
    ) -> str:
        """Format search results as context for LLM prompt."""
        ...

    def to_source_attribution(
        self,
        results: List[WebSearchResult],
    ) -> List[Dict[str, Any]]:
        """Convert results to source attribution format for citations."""
        ...
