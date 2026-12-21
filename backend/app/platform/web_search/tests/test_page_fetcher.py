"""Tests for PageFetcher — page content fetching for web search results."""

import asyncio

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.platform.web_search.page_fetcher import PageFetcher
from app.platform.web_search.protocol import WebSearchResult


def _make_result(url: str = "https://example.com", position: int = 1) -> WebSearchResult:
    return WebSearchResult(
        title=f"Page {position}",
        url=url,
        snippet="Short meta description",
        position=position,
    )


class TestPageFetcher:
    @pytest.mark.asyncio
    async def test_successful_fetch_populates_page_content(self):
        fetcher = PageFetcher(max_content_length=1500, timeout=4.0)
        results = [_make_result("https://example.com", 1)]

        with patch("app.platform.web_search.page_fetcher.URLTextExtractor") as MockExtractor:
            mock_instance = MagicMock()
            mock_instance.extract = AsyncMock(
                return_value="Current local time in San Francisco is 11:03 AM PDT. " * 5
            )
            MockExtractor.return_value = mock_instance

            await fetcher.fetch_top_pages(results, max_pages=1)

        assert results[0].page_content is not None
        assert "San Francisco" in results[0].page_content

    @pytest.mark.asyncio
    async def test_truncates_content_to_max_length(self):
        fetcher = PageFetcher(max_content_length=100, timeout=4.0)
        results = [_make_result()]

        with patch("app.platform.web_search.page_fetcher.URLTextExtractor") as MockExtractor:
            mock_instance = MagicMock()
            mock_instance.extract = AsyncMock(return_value="x" * 500)
            MockExtractor.return_value = mock_instance

            await fetcher.fetch_top_pages(results, max_pages=1)

        assert results[0].page_content is not None
        assert len(results[0].page_content) == 100

    @pytest.mark.asyncio
    async def test_timeout_leaves_page_content_none(self):
        fetcher = PageFetcher(max_content_length=1500, timeout=0.01)
        results = [_make_result()]

        async def slow_extract(url):
            await asyncio.sleep(5)
            return "content"

        with patch("app.platform.web_search.page_fetcher.URLTextExtractor") as MockExtractor:
            mock_instance = MagicMock()
            mock_instance.extract = slow_extract
            MockExtractor.return_value = mock_instance

            await fetcher.fetch_top_pages(results, max_pages=1)

        assert results[0].page_content is None

    @pytest.mark.asyncio
    async def test_ssrf_blocked_url_leaves_page_content_none(self):
        fetcher = PageFetcher()
        results = [_make_result("http://169.254.169.254/metadata")]

        with patch("app.platform.web_search.page_fetcher.URLTextExtractor") as MockExtractor:
            mock_instance = MagicMock()
            mock_instance.extract = AsyncMock(
                side_effect=ValueError("url_blocked_by_ssrf_protection")
            )
            MockExtractor.return_value = mock_instance

            await fetcher.fetch_top_pages(results, max_pages=1)

        assert results[0].page_content is None

    @pytest.mark.asyncio
    async def test_403_error_leaves_page_content_none(self):
        fetcher = PageFetcher()
        results = [_make_result()]

        with patch("app.platform.web_search.page_fetcher.URLTextExtractor") as MockExtractor:
            mock_instance = MagicMock()
            mock_instance.extract = AsyncMock(
                side_effect=ValueError("url_non_success_status code=403")
            )
            MockExtractor.return_value = mock_instance

            await fetcher.fetch_top_pages(results, max_pages=1)

        assert results[0].page_content is None

    @pytest.mark.asyncio
    async def test_only_fetches_top_n_pages(self):
        fetcher = PageFetcher()
        results = [_make_result(f"https://example{i}.com", i) for i in range(1, 6)]

        extract_call_count = 0

        async def counting_extract(url):
            nonlocal extract_call_count
            extract_call_count += 1
            return "Page content here with enough text to pass the 50 char minimum threshold"

        with patch("app.platform.web_search.page_fetcher.URLTextExtractor") as MockExtractor:
            mock_instance = MagicMock()
            mock_instance.extract = counting_extract
            MockExtractor.return_value = mock_instance

            await fetcher.fetch_top_pages(results, max_pages=2)

        assert extract_call_count == 2
        assert results[0].page_content is not None
        assert results[1].page_content is not None
        assert results[2].page_content is None
        assert results[3].page_content is None
        assert results[4].page_content is None

    @pytest.mark.asyncio
    async def test_all_fetches_fail_gracefully(self):
        fetcher = PageFetcher()
        results = [_make_result("https://a.com", 1), _make_result("https://b.com", 2)]

        with patch("app.platform.web_search.page_fetcher.URLTextExtractor") as MockExtractor:
            mock_instance = MagicMock()
            mock_instance.extract = AsyncMock(side_effect=Exception("Network error"))
            MockExtractor.return_value = mock_instance

            # Should not raise
            await fetcher.fetch_top_pages(results, max_pages=2)

        assert results[0].page_content is None
        assert results[1].page_content is None

    @pytest.mark.asyncio
    async def test_empty_results_returns_immediately(self):
        fetcher = PageFetcher()
        results = []
        returned = await fetcher.fetch_top_pages(results)
        assert returned == []

    @pytest.mark.asyncio
    async def test_short_content_skipped(self):
        fetcher = PageFetcher()
        results = [_make_result()]

        with patch("app.platform.web_search.page_fetcher.URLTextExtractor") as MockExtractor:
            mock_instance = MagicMock()
            mock_instance.extract = AsyncMock(return_value="tiny")
            MockExtractor.return_value = mock_instance

            await fetcher.fetch_top_pages(results, max_pages=1)

        assert results[0].page_content is None
