"""Tests for UrlContentExtractor — SSRF protection and HTML parsing."""

from __future__ import annotations

import ipaddress
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_service.url_extractor import UrlContentExtractor, _is_private_ip


# ─── _is_private_ip ───


class TestIsPrivateIp:
    def _mock_getaddrinfo(self, ip: str):
        """Return a socket.getaddrinfo-shaped result for the given IP."""
        return [(None, None, None, None, (ip, 0))]

    def test_loopback_is_private(self):
        with patch("socket.getaddrinfo", return_value=self._mock_getaddrinfo("127.0.0.1")):
            assert _is_private_ip("localhost") is True

    def test_10_range_is_private(self):
        with patch("socket.getaddrinfo", return_value=self._mock_getaddrinfo("10.0.0.1")):
            assert _is_private_ip("internal.corp") is True

    def test_172_16_range_is_private(self):
        with patch("socket.getaddrinfo", return_value=self._mock_getaddrinfo("172.16.0.1")):
            assert _is_private_ip("host.internal") is True

    def test_192_168_range_is_private(self):
        with patch("socket.getaddrinfo", return_value=self._mock_getaddrinfo("192.168.1.100")):
            assert _is_private_ip("router.local") is True

    def test_link_local_is_private(self):
        with patch("socket.getaddrinfo", return_value=self._mock_getaddrinfo("169.254.169.254")):
            assert _is_private_ip("metadata.internal") is True

    def test_public_ip_is_not_private(self):
        with patch("socket.getaddrinfo", return_value=self._mock_getaddrinfo("93.184.216.34")):
            assert _is_private_ip("example.com") is False

    def test_dns_resolution_failure_treated_as_private(self):
        import socket
        with patch("socket.getaddrinfo", side_effect=socket.gaierror("no such host")):
            assert _is_private_ip("does-not-exist.invalid") is True


# ─── UrlContentExtractor._validate_url ───


class TestValidateUrl:
    def setup_method(self):
        self.extractor = UrlContentExtractor()

    def test_valid_https_url_passes(self):
        with patch("agent_service.url_extractor._is_private_ip", return_value=False):
            # Should not raise
            self.extractor._validate_url("https://example.com/article")

    def test_valid_http_url_passes(self):
        with patch("agent_service.url_extractor._is_private_ip", return_value=False):
            self.extractor._validate_url("http://example.com")

    def test_ftp_scheme_raises(self):
        with pytest.raises(ValueError, match="Unsupported URL scheme"):
            self.extractor._validate_url("ftp://example.com/file.txt")

    def test_file_scheme_raises(self):
        with pytest.raises(ValueError, match="Unsupported URL scheme"):
            self.extractor._validate_url("file:///etc/passwd")

    def test_url_without_hostname_raises(self):
        with pytest.raises(ValueError, match="no hostname"):
            self.extractor._validate_url("https://")

    def test_private_ip_raises(self):
        with patch("agent_service.url_extractor._is_private_ip", return_value=True):
            with pytest.raises(ValueError, match="private IP"):
                self.extractor._validate_url("https://192.168.1.1/api")


# ─── UrlContentExtractor._parse_html ───


class TestParseHtml:
    def setup_method(self):
        self.extractor = UrlContentExtractor()

    def test_extracts_article_content(self):
        html = """
        <html>
          <head><title>My Article</title></head>
          <body>
            <nav>Nav menu</nav>
            <article>Main content goes here</article>
            <footer>Footer stuff</footer>
          </body>
        </html>
        """
        result = self.extractor._parse_html(html, "https://example.com")
        assert "Main content goes here" in result.text
        assert "Nav menu" not in result.text
        assert "Footer stuff" not in result.text
        assert result.title == "My Article"

    def test_removes_script_and_style_tags(self):
        html = """
        <html>
          <head><title>Test</title></head>
          <body>
            <main>
              <p>Real content</p>
              <script>alert('xss')</script>
              <style>.hidden { display: none; }</style>
            </main>
          </body>
        </html>
        """
        result = self.extractor._parse_html(html, "https://example.com")
        assert "Real content" in result.text
        assert "alert" not in result.text
        assert "display" not in result.text

    def test_truncates_at_50k_chars(self):
        long_content = "x" * 60_000
        html = f"<html><head><title>T</title></head><body><main>{long_content}</main></body></html>"
        result = self.extractor._parse_html(html, "https://example.com")
        assert len(result.text) <= 50_030  # truncation message adds ~21 chars
        assert "[Content truncated]" in result.text

    def test_title_falls_back_to_hostname(self):
        html = "<html><body><main>Content</main></body></html>"
        result = self.extractor._parse_html(html, "https://fallback-host.com/page")
        assert result.title == "fallback-host.com"

    def test_word_count_set(self):
        html = "<html><head><title>T</title></head><body><main>one two three</main></body></html>"
        result = self.extractor._parse_html(html, "https://example.com")
        assert result.word_count == 3

    def test_falls_back_to_body_when_no_main(self):
        html = "<html><head><title>T</title></head><body><p>Body content</p></body></html>"
        result = self.extractor._parse_html(html, "https://example.com")
        assert "Body content" in result.text


# ─── UrlContentExtractor.extract (async) ───


class TestExtractAsync:
    def setup_method(self):
        self.extractor = UrlContentExtractor()

    @pytest.mark.asyncio
    async def test_successful_html_extraction(self):
        mock_response = MagicMock()
        mock_response.headers = {"content-type": "text/html; charset=utf-8"}
        mock_response.text = "<html><head><title>Test Page</title></head><body><main>Hello</main></body></html>"
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)

        with patch("agent_service.url_extractor._is_private_ip", return_value=False), \
             patch.object(self.extractor, "_get_client", return_value=mock_client):
            result = await self.extractor.extract("https://example.com/article")

        assert result.title == "Test Page"
        assert "Hello" in result.text
        assert result.url == "https://example.com/article"

    @pytest.mark.asyncio
    async def test_unsupported_content_type_raises(self):
        mock_response = MagicMock()
        mock_response.headers = {"content-type": "application/pdf"}
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)

        with patch("agent_service.url_extractor._is_private_ip", return_value=False), \
             patch.object(self.extractor, "_get_client", return_value=mock_client):
            with pytest.raises(ValueError, match="Unsupported content type"):
                await self.extractor.extract("https://example.com/doc.pdf")

    @pytest.mark.asyncio
    async def test_private_url_raises_before_request(self):
        with patch("agent_service.url_extractor._is_private_ip", return_value=True):
            with pytest.raises(ValueError, match="private IP"):
                await self.extractor.extract("https://192.168.1.1/api")

    @pytest.mark.asyncio
    async def test_close_disposes_client(self):
        mock_client = MagicMock()
        mock_client.is_closed = False
        mock_client.aclose = AsyncMock()
        self.extractor._client = mock_client

        await self.extractor.close()

        mock_client.aclose.assert_called_once()
