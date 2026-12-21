"""Stock Image Service — Unsplash/Pexels free API fallback chain.

Fetches stock images for structured output sections when the Design Agent
assigns an ``image_query`` to a section. Uses free-tier APIs:
- Unsplash: 50 requests/hour free
- Pexels: 200 requests/hour free

Feature-flagged via ``enable_section_images`` (default: False).
API keys configured via ``unsplash_access_key`` and ``pexels_api_key``.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import httpx

logger = logging.getLogger(__name__)


@dataclass
class ImageResult:
    """A single stock image result.

    Attributes:
        url: Direct URL to the image (small/medium size).
        alt: Alt text or description.
        attribution: Required attribution text (photographer + source).
        source: Provider name ("unsplash" or "pexels").
    """

    url: str
    alt: str
    attribution: str
    source: str


class StockImageService:
    """Unsplash → Pexels → None fallback chain for stock images.

    Args:
        unsplash_key: Unsplash API access key (optional).
        pexels_key: Pexels API key (optional).
        timeout: HTTP timeout in seconds.
    """

    def __init__(
        self,
        unsplash_key: Optional[str] = None,
        pexels_key: Optional[str] = None,
        timeout: int = 10,
    ):
        self._unsplash_key = unsplash_key
        self._pexels_key = pexels_key
        self._timeout = timeout

    async def search(self, query: str, count: int = 1) -> list[ImageResult]:
        """Search for stock images matching a query.

        Tries Unsplash first, falls back to Pexels if Unsplash fails or
        has no API key configured.

        Args:
            query: 1-3 word search query from Design Agent.
            count: Number of images to return (default 1).

        Returns:
            List of ImageResult, may be empty if both APIs fail.
        """
        if not query or not query.strip():
            return []

        # Try Unsplash first
        if self._unsplash_key:
            results = await self._search_unsplash(query, count)
            if results:
                return results

        # Fallback to Pexels
        if self._pexels_key:
            results = await self._search_pexels(query, count)
            if results:
                return results

        return []

    async def _search_unsplash(self, query: str, count: int) -> list[ImageResult]:
        """Search Unsplash API.

        Args:
            query: Search query.
            count: Number of results.

        Returns:
            List of ImageResult from Unsplash.
        """
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.get(
                    "https://api.unsplash.com/search/photos",
                    params={"query": query, "per_page": count, "orientation": "landscape"},
                    headers={"Authorization": f"Client-ID {self._unsplash_key}"},
                )
                resp.raise_for_status()
                data = resp.json()

            results = []
            for photo in data.get("results", [])[:count]:
                results.append(ImageResult(
                    url=photo.get("urls", {}).get("small", ""),
                    alt=photo.get("alt_description", query),
                    attribution=f"Photo by {photo.get('user', {}).get('name', 'Unknown')} on Unsplash",
                    source="unsplash",
                ))
            return results

        except Exception as e:
            logger.warning(f"unsplash_search_failed query={query} error={e}")
            return []

    async def _search_pexels(self, query: str, count: int) -> list[ImageResult]:
        """Search Pexels API.

        Args:
            query: Search query.
            count: Number of results.

        Returns:
            List of ImageResult from Pexels.
        """
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.get(
                    "https://api.pexels.com/v1/search",
                    params={"query": query, "per_page": count, "orientation": "landscape"},
                    headers={"Authorization": self._pexels_key},
                )
                resp.raise_for_status()
                data = resp.json()

            results = []
            for photo in data.get("photos", [])[:count]:
                results.append(ImageResult(
                    url=photo.get("src", {}).get("medium", ""),
                    alt=photo.get("alt", query),
                    attribution=f"Photo by {photo.get('photographer', 'Unknown')} on Pexels",
                    source="pexels",
                ))
            return results

        except Exception as e:
            logger.warning(f"pexels_search_failed query={query} error={e}")
            return []
