"""Tests for SearchProvider protocol, DuckDuckGoClient, and factory."""

import pytest
from unittest.mock import patch, MagicMock

from app.platform.web_search.protocol import SearchProvider, WebSearchResult
from app.platform.web_search.client import DuckDuckGoClient
from app.platform.web_search.factory import get_search_provider
from app.platform.web_search.exceptions import WebSearchError


class TestWebSearchResult:
    def test_dataclass_fields(self):
        result = WebSearchResult(
            title="Test Page",
            url="https://example.com",
            snippet="A test snippet",
            position=1,
        )
        assert result.title == "Test Page"
        assert result.url == "https://example.com"
        assert result.snippet == "A test snippet"
        assert result.position == 1
        assert result.source == "web"

    def test_page_content_field_defaults_to_none(self):
        result = WebSearchResult(
            title="T", url="http://x.com", snippet="s", position=1,
        )
        assert result.page_content is None

    def test_page_content_field_can_be_set(self):
        result = WebSearchResult(
            title="T", url="http://x.com", snippet="s", position=1,
            page_content="Full page text here",
        )
        assert result.page_content == "Full page text here"

    def test_custom_source(self):
        result = WebSearchResult(
            title="T", url="http://x.com", snippet="s", position=1, source="brave"
        )
        assert result.source == "brave"


class TestDuckDuckGoClientProtocol:
    def test_conforms_to_search_provider(self):
        """DuckDuckGoClient must satisfy the SearchProvider protocol."""
        client = DuckDuckGoClient(timeout=5)
        # Protocol conformance: has all required methods
        assert hasattr(client, "search")
        assert hasattr(client, "format_results_for_llm")
        assert hasattr(client, "to_source_attribution")
        assert hasattr(client, "get_instant_answer")
        assert callable(client.search)
        assert callable(client.format_results_for_llm)
        assert callable(client.to_source_attribution)
        assert callable(client.get_instant_answer)

    def test_format_results_for_llm_empty(self):
        client = DuckDuckGoClient()
        assert client.format_results_for_llm([]) == "No web search results found."

    def test_format_results_for_llm_with_results(self):
        client = DuckDuckGoClient()
        results = [
            WebSearchResult(title="Page 1", url="https://a.com", snippet="Snippet one", position=1),
            WebSearchResult(title="Page 2", url="https://b.com", snippet="Snippet two", position=2),
        ]
        formatted = client.format_results_for_llm(results)
        assert "[1] Page 1" in formatted
        assert "URL: https://a.com" in formatted
        assert "[2] Page 2" in formatted
        assert "Snippet one" in formatted

    def test_format_results_default_snippet_length_is_500(self):
        client = DuckDuckGoClient()
        snippet_450 = "a" * 450
        snippet_600 = "b" * 600
        results = [
            WebSearchResult(title="Short", url="http://x.com", snippet=snippet_450, position=1),
            WebSearchResult(title="Long", url="http://y.com", snippet=snippet_600, position=2),
        ]
        formatted = client.format_results_for_llm(results)
        # 450 chars fits within 500 default — no truncation
        assert snippet_450 in formatted
        assert "..." not in formatted.split("[2]")[0]
        # 600 chars exceeds 500 default — truncated
        assert "b" * 500 in formatted
        assert "..." in formatted.split("[2]")[1]

    def test_format_results_truncates_long_snippets(self):
        client = DuckDuckGoClient()
        long_snippet = "x" * 300
        results = [WebSearchResult(title="T", url="http://x.com", snippet=long_snippet, position=1)]
        formatted = client.format_results_for_llm(results, max_snippet_length=50)
        assert "..." in formatted

    def test_format_results_with_instant_answer(self):
        client = DuckDuckGoClient()
        results = [
            WebSearchResult(title="Page 1", url="https://a.com", snippet="Snippet one", position=1),
        ]
        formatted = client.format_results_for_llm(results, instant_answer="Paris is the capital of France.")
        assert "Direct Answer: Paris is the capital of France." in formatted
        assert "[1] Page 1" in formatted

    def test_format_results_instant_answer_none_omitted(self):
        client = DuckDuckGoClient()
        results = [
            WebSearchResult(title="Page 1", url="https://a.com", snippet="Snippet one", position=1),
        ]
        formatted = client.format_results_for_llm(results, instant_answer=None)
        assert "Direct Answer" not in formatted

    def test_format_results_prefers_page_content_over_snippet(self):
        client = DuckDuckGoClient()
        results = [
            WebSearchResult(
                title="Time Page", url="https://time.com", snippet="Short meta desc",
                position=1, page_content="Current local time in San Francisco is 11:03 AM PDT.",
            ),
        ]
        formatted = client.format_results_for_llm(results)
        assert "Current local time in San Francisco" in formatted
        assert "Short meta desc" not in formatted

    def test_format_results_falls_back_to_snippet_when_no_page_content(self):
        client = DuckDuckGoClient()
        results = [
            WebSearchResult(title="Page", url="https://a.com", snippet="Fallback snippet", position=1),
        ]
        formatted = client.format_results_for_llm(results)
        assert "Fallback snippet" in formatted

    @pytest.mark.asyncio
    async def test_get_instant_answer_returns_text(self):
        client = DuckDuckGoClient(timeout=5)
        mock_ddgs = MagicMock()
        mock_ddgs.__enter__ = MagicMock(return_value=mock_ddgs)
        mock_ddgs.__exit__ = MagicMock(return_value=False)
        mock_ddgs.answers.return_value = [{"text": "Paris is the capital of France and its largest city."}]

        with patch("app.platform.web_search.client.DDGS", return_value=mock_ddgs):
            answer = await client.get_instant_answer("capital of France")

        assert answer == "Paris is the capital of France and its largest city."

    @pytest.mark.asyncio
    async def test_get_instant_answer_returns_none_on_empty(self):
        client = DuckDuckGoClient(timeout=5)
        mock_ddgs = MagicMock()
        mock_ddgs.__enter__ = MagicMock(return_value=mock_ddgs)
        mock_ddgs.__exit__ = MagicMock(return_value=False)
        mock_ddgs.answers.return_value = []

        with patch("app.platform.web_search.client.DDGS", return_value=mock_ddgs):
            answer = await client.get_instant_answer("obscure query xyz")

        assert answer is None

    @pytest.mark.asyncio
    async def test_get_instant_answer_returns_none_on_exception(self):
        client = DuckDuckGoClient(timeout=5)
        mock_ddgs = MagicMock()
        mock_ddgs.__enter__ = MagicMock(return_value=mock_ddgs)
        mock_ddgs.__exit__ = MagicMock(return_value=False)
        mock_ddgs.answers.side_effect = Exception("API error")

        with patch("app.platform.web_search.client.DDGS", return_value=mock_ddgs):
            answer = await client.get_instant_answer("test query")

        assert answer is None

    @pytest.mark.asyncio
    async def test_get_instant_answer_skips_short_text(self):
        client = DuckDuckGoClient(timeout=5)
        mock_ddgs = MagicMock()
        mock_ddgs.__enter__ = MagicMock(return_value=mock_ddgs)
        mock_ddgs.__exit__ = MagicMock(return_value=False)
        mock_ddgs.answers.return_value = [{"text": "short"}]

        with patch("app.platform.web_search.client.DDGS", return_value=mock_ddgs):
            answer = await client.get_instant_answer("test")

        assert answer is None

    def test_to_source_attribution(self):
        client = DuckDuckGoClient()
        results = [
            WebSearchResult(title="Wiki", url="https://wiki.org", snippet="Paris is capital", position=1),
        ]
        sources = client.to_source_attribution(results)
        assert len(sources) == 1
        assert sources[0]["type"] == "web"
        assert sources[0]["title"] == "Wiki"
        assert sources[0]["url"] == "https://wiki.org"
        assert sources[0]["snippet"] == "Paris is capital"
        assert sources[0]["relevance_score"] is None

    def test_to_source_attribution_truncates_snippet(self):
        client = DuckDuckGoClient()
        long_snippet = "x" * 600
        results = [WebSearchResult(title="T", url="http://x.com", snippet=long_snippet, position=1)]
        sources = client.to_source_attribution(results)
        assert len(sources[0]["snippet"]) == 500

    def test_generate_query_hash_deterministic(self):
        h1 = DuckDuckGoClient.generate_query_hash("hello world")
        h2 = DuckDuckGoClient.generate_query_hash("  HELLO WORLD  ")
        assert h1 == h2
        assert len(h1) == 64

    @pytest.mark.asyncio
    async def test_search_empty_query_raises(self):
        client = DuckDuckGoClient()
        with pytest.raises(WebSearchError, match="empty"):
            await client.search("")

    @pytest.mark.asyncio
    async def test_search_whitespace_query_raises(self):
        client = DuckDuckGoClient()
        with pytest.raises(WebSearchError, match="empty"):
            await client.search("   ")

    @pytest.mark.asyncio
    async def test_search_calls_ddgs(self):
        client = DuckDuckGoClient(timeout=5)
        mock_ddgs = MagicMock()
        mock_ddgs.__enter__ = MagicMock(return_value=mock_ddgs)
        mock_ddgs.__exit__ = MagicMock(return_value=False)
        mock_ddgs.text.return_value = [
            {"title": "Result 1", "href": "https://r1.com", "body": "Body 1"},
            {"title": "Result 2", "href": "https://r2.com", "body": "Body 2"},
        ]

        with patch("app.platform.web_search.client.DDGS", return_value=mock_ddgs):
            results = await client.search("test query", max_results=2)

        assert len(results) == 2
        assert results[0].title == "Result 1"
        assert results[0].url == "https://r1.com"
        assert results[0].position == 1
        assert results[1].position == 2


class TestGetSearchProvider:
    @patch("app.platform.config.get_settings")
    def test_returns_duckduckgo_by_default(self, mock_settings):
        mock_settings.return_value = MagicMock(
            web_search_provider="duckduckgo",
            web_search_timeout=10,
        )
        provider = get_search_provider()
        assert isinstance(provider, DuckDuckGoClient)
        assert provider.timeout == 10

    @patch("app.platform.config.get_settings")
    def test_unknown_provider_falls_back_to_duckduckgo(self, mock_settings):
        mock_settings.return_value = MagicMock(
            web_search_provider="unknown_provider",
            web_search_timeout=15,
        )
        provider = get_search_provider()
        assert isinstance(provider, DuckDuckGoClient)

    @patch("app.platform.config.get_settings")
    def test_respects_timeout_setting(self, mock_settings):
        mock_settings.return_value = MagicMock(
            web_search_provider="duckduckgo",
            web_search_timeout=30,
        )
        provider = get_search_provider()
        assert provider.timeout == 30
