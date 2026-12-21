"""
DuckDuckGo web search client.

Provides web search functionality using DuckDuckGo's free API.
No API key required, privacy-focused, unlimited searches.
Implements SearchProvider protocol for provider abstraction.
"""

import hashlib
import logging
from typing import List, Dict, Any, Optional

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
    retry_if_exception,
)

from app.platform.web_search.exceptions import WebSearchError
from app.platform.web_search.protocol import WebSearchResult

logger = logging.getLogger(__name__)


def _should_retry_ddg(e: BaseException) -> bool:
    if isinstance(e, WebSearchError):
        msg = str(e)
        if "418" in msg or "429" in msg or "Rate limit" in msg:
            return True
        if "500" in msg or "502" in msg or "503" in msg:
            return True
        if "ConnectTimeout" in msg or "ReadTimeout" in msg:
            return True
    return False


RETRY_DECORATOR = retry(
    wait=wait_random_exponential(multiplier=1, max=60),
    stop=stop_after_attempt(6),
    retry=retry_if_exception(_should_retry_ddg),
    reraise=True,
)


class DuckDuckGoClient:
    """
    DuckDuckGo web search client implementing SearchProvider protocol.

    Features:
    - Free, unlimited searches (no API key)
    - Privacy-focused (no tracking)
    - Tenacity retry with exponential backoff (6 attempts)
    - Instant answer support via ddgs.answers()
    - Query hash generation for caching
    """

    def __init__(self, timeout: int = 10):
        self.timeout = timeout

    @RETRY_DECORATOR
    async def search(
        self,
        query: str,
        max_results: int = 5,
        region: str = "wt-wt",
        safesearch: str = "moderate",
    ) -> List[WebSearchResult]:
        if not query or not query.strip():
            raise WebSearchError("Search query cannot be empty")

        try:
            logger.info(f"web_search_execute query={query} max_results={max_results}")

            results = []
            with DDGS(timeout=self.timeout) as ddgs:
                raw_results = ddgs.text(
                    query,
                    region=region,
                    safesearch=safesearch,
                    max_results=max_results,
                )

                for i, result in enumerate(raw_results):
                    results.append(
                        WebSearchResult(
                            title=result.get("title", ""),
                            url=result.get("href", ""),
                            snippet=result.get("body", ""),
                            position=i + 1,
                            source="web",
                        )
                    )

            logger.info(f"web_search_complete query={query} results_count={len(results)}")
            return results

        except Exception as e:
            logger.error(f"web_search_failed query={query} error={e}")
            raise WebSearchError(f"Web search failed: {str(e)}")

    async def get_instant_answer(self, query: str) -> Optional[str]:
        """Get instant answer from DuckDuckGo for factual queries.

        Best-effort: returns None on any failure. Never raises.
        """
        if not query or not query.strip():
            return None

        try:
            with DDGS(timeout=self.timeout) as ddgs:
                answers = ddgs.answers(query)
                if answers:
                    first = answers[0]
                    text = first.get("text", "")
                    if text and len(text) > 10:
                        logger.info(f"instant_answer_found query={query} length={len(text)}")
                        return text
            return None
        except Exception as e:
            logger.debug(f"instant_answer_failed query={query} error={e}")
            return None

    @staticmethod
    def generate_query_hash(query: str) -> str:
        normalized_query = query.strip().lower()
        return hashlib.sha256(normalized_query.encode("utf-8")).hexdigest()

    def format_results_for_llm(
        self,
        results: List[WebSearchResult],
        max_snippet_length: int = 500,
        instant_answer: Optional[str] = None,
    ) -> str:
        parts = []

        if instant_answer:
            parts.append(f"Direct Answer: {instant_answer}\n")

        if not results:
            parts.append("No web search results found.")
            return "\n".join(parts)

        parts.append("Web Search Results:\n")
        for result in results:
            # Prefer page_content (full extracted text) over snippet
            content = result.page_content if result.page_content else result.snippet
            truncated = content[:max_snippet_length]
            if len(content) > max_snippet_length:
                truncated += "..."

            parts.append(f"[{result.position}] {result.title}")
            parts.append(f"URL: {result.url}")
            parts.append(f"{truncated}\n")

        return "\n".join(parts)

    def to_source_attribution(
        self,
        results: List[WebSearchResult],
    ) -> List[Dict[str, Any]]:
        sources = []
        for result in results:
            sources.append(
                {
                    "type": "web",
                    "title": result.title,
                    "url": result.url,
                    "snippet": result.snippet[:500],
                    "relevance_score": None,
                }
            )
        return sources
