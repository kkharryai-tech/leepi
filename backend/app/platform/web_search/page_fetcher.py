"""
Page content fetcher for web search results.

Fetches actual page content for top search results to give the LLM
richer context than DuckDuckGo snippets (which are just meta descriptions).
Reuses URLTextExtractor for SSRF-protected HTML extraction.
"""

import asyncio
import logging
from typing import List

import httpx

from app.features.agents.extractors.url_extractor import URLTextExtractor
from app.platform.web_search.protocol import WebSearchResult

logger = logging.getLogger(__name__)

# Browser-like headers (same pattern as DocumentService.ingest_url)
_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


class PageFetcher:
    """Fetches and extracts text content from web search result URLs.

    Uses URLTextExtractor (production-tested, SSRF-protected) to fetch
    page content for top N search results in parallel. Gracefully falls
    back to the original snippet on any failure.
    """

    def __init__(
        self,
        max_content_length: int = 1500,
        timeout: float = 4.0,
    ):
        self.max_content_length = max_content_length
        self.timeout = timeout

    async def fetch_top_pages(
        self,
        results: List[WebSearchResult],
        max_pages: int = 2,
    ) -> List[WebSearchResult]:
        """Fetch page content for top N results in parallel.

        Mutates results in-place by setting page_content on successful fetches.
        On failure (timeout, 403, SSRF block), page_content stays None and the
        original snippet is used by format_results_for_llm().

        Args:
            results: Search results from DuckDuckGo.
            max_pages: Number of top results to fetch (default 2).

        Returns:
            The same results list with page_content populated where possible.
        """
        if not results:
            return results

        to_fetch = results[:max_pages]
        tasks = [self._fetch_single(r) for r in to_fetch]
        await asyncio.gather(*tasks, return_exceptions=True)
        return results

    async def _fetch_single(self, result: WebSearchResult) -> None:
        """Fetch a single page and set result.page_content."""
        try:
            async with httpx.AsyncClient(
                follow_redirects=True,
                max_redirects=3,
                timeout=self.timeout,
                headers=_BROWSER_HEADERS,
            ) as client:
                extractor = URLTextExtractor(http_client=client)
                text = await asyncio.wait_for(
                    extractor.extract(result.url),
                    timeout=self.timeout,
                )

            if text and len(text.strip()) > 50:
                result.page_content = text.strip()[:self.max_content_length]
                logger.info(
                    f"page_fetch_success url={result.url} chars={len(result.page_content)}"
                )
            else:
                logger.debug(f"page_fetch_empty url={result.url}")
        except asyncio.TimeoutError:
            logger.debug(f"page_fetch_timeout url={result.url}")
        except ValueError as e:
            # SSRF block, invalid URL, non-success status
            logger.debug(f"page_fetch_blocked url={result.url} reason={e}")
        except Exception as e:
            logger.debug(f"page_fetch_failed url={result.url} error={e}")
