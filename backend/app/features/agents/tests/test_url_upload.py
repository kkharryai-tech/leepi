"""Tests for URLTextExtractor — URL text extraction with SSRF protection.

Extracts plain text from URLs via httpx + beautifulsoup4. Comprehensive
SSRF protection: blocks private IPs, localhost, internal domains, AWS
metadata endpoint, DNS rebinding, redirect chains to private IPs, and
enforces max content-length.

Transparent to agents — extracted text feeds into same chunking pipeline.
"""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.features.agents.extractors.url_extractor import URLTextExtractor


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_httpx_client():
    client = AsyncMock()
    response = MagicMock(
        status_code=200,
        text="<html><body><h1>Title</h1><p>Article content here...</p></body></html>",
        headers={"content-type": "text/html", "content-length": "100"},
        url="https://example.com/article",
    )
    client.get = AsyncMock(return_value=response)
    return client


@pytest.fixture
def url_extractor(mock_httpx_client):
    return URLTextExtractor(http_client=mock_httpx_client)


# ---------------------------------------------------------------------------
# URL text extraction (beautifulsoup4)
# ---------------------------------------------------------------------------

class TestURLTextExtraction:
    """Core URL text extraction."""

    @pytest.mark.asyncio
    async def test_extract_url_returns_plain_text(self, url_extractor):
        result = await url_extractor.extract("https://example.com/article")
        assert isinstance(result, str)
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_extract_url_strips_html_tags(self, url_extractor):
        result = await url_extractor.extract("https://example.com/article")
        assert "<html>" not in result
        assert "<body>" not in result
        assert "<p>" not in result

    @pytest.mark.asyncio
    async def test_extract_url_strips_scripts_and_styles(
        self, mock_httpx_client
    ):
        mock_httpx_client.get.return_value = MagicMock(
            status_code=200,
            text=(
                "<html><head><style>body{color:red}</style>"
                "<script>alert('xss')</script></head>"
                "<body><p>Clean content</p></body></html>"
            ),
            headers={"content-type": "text/html", "content-length": "100"},
            url="https://example.com",
        )
        extractor = URLTextExtractor(http_client=mock_httpx_client)
        result = await extractor.extract("https://example.com")
        assert "alert" not in result
        assert "color:red" not in result
        assert "Clean content" in result

    @pytest.mark.asyncio
    async def test_extract_url_preserves_heading_structure(
        self, mock_httpx_client
    ):
        mock_httpx_client.get.return_value = MagicMock(
            status_code=200,
            text="<html><body><h1>Main Title</h1><h2>Section</h2><p>Body text</p></body></html>",
            headers={"content-type": "text/html", "content-length": "100"},
            url="https://example.com",
        )
        extractor = URLTextExtractor(http_client=mock_httpx_client)
        result = await extractor.extract("https://example.com")
        assert "Main Title" in result
        assert "Section" in result
        assert "Body text" in result

    @pytest.mark.asyncio
    async def test_extract_url_handles_404_response(self, mock_httpx_client):
        mock_httpx_client.get.return_value = MagicMock(
            status_code=404,
            text="Not Found",
            headers={"content-type": "text/html", "content-length": "9"},
            url="https://example.com/missing",
        )
        extractor = URLTextExtractor(http_client=mock_httpx_client)
        with pytest.raises(ValueError, match="non_success_status"):
            await extractor.extract("https://example.com/missing")

    @pytest.mark.asyncio
    async def test_extract_url_handles_timeout(self, mock_httpx_client):
        mock_httpx_client.get.side_effect = asyncio.TimeoutError()
        extractor = URLTextExtractor(http_client=mock_httpx_client)
        with pytest.raises(asyncio.TimeoutError):
            await extractor.extract("https://example.com/slow")

    @pytest.mark.asyncio
    async def test_extract_url_validates_url_format(self, url_extractor):
        with pytest.raises(ValueError, match="invalid_url"):
            await url_extractor.extract("not-a-url")

    @pytest.mark.asyncio
    async def test_extract_url_rejects_non_http_urls(self, url_extractor):
        with pytest.raises(ValueError, match="blocked"):
            await url_extractor.extract("ftp://example.com/file.txt")

    @pytest.mark.asyncio
    async def test_extract_url_respects_max_content_length(
        self, mock_httpx_client
    ):
        mock_httpx_client.get.return_value = MagicMock(
            status_code=200,
            text="x" * 100,
            headers={"content-type": "text/html", "content-length": str(20 * 1024 * 1024)},
            url="https://example.com/huge",
        )
        extractor = URLTextExtractor(http_client=mock_httpx_client)
        with pytest.raises(ValueError, match="content_too_large"):
            await extractor.extract("https://example.com/huge")


# ---------------------------------------------------------------------------
# SSRF protection (OWASP A10)
# ---------------------------------------------------------------------------

class TestSSRFProtection:
    """SSRF defense — blocks private IPs, localhost, metadata endpoints."""

    @pytest.mark.asyncio
    async def test_extract_url_rejects_private_ip_addresses(
        self, url_extractor
    ):
        with pytest.raises(ValueError, match="blocked"):
            await url_extractor.extract("https://192.168.1.1/admin")

    @pytest.mark.asyncio
    async def test_extract_url_rejects_localhost(self, url_extractor):
        with pytest.raises(ValueError, match="blocked"):
            await url_extractor.extract("https://localhost/admin")

    @pytest.mark.asyncio
    async def test_extract_url_rejects_internal_domains(self, url_extractor):
        with pytest.raises(ValueError, match="blocked"):
            await url_extractor.extract("https://127.0.0.1/admin")

    @pytest.mark.asyncio
    async def test_extract_url_rejects_aws_metadata_endpoint(
        self, url_extractor
    ):
        with pytest.raises(ValueError, match="blocked"):
            await url_extractor.extract("http://169.254.169.254/latest/meta-data/")

    @pytest.mark.asyncio
    @patch("socket.gethostbyname", return_value="192.168.1.100")
    async def test_extract_url_dns_rebinding_blocks_private_resolved_ip(
        self, mock_dns, url_extractor
    ):
        with pytest.raises(ValueError, match="private_ip"):
            await url_extractor.extract("https://evil-rebind.example.com/steal")

    @pytest.mark.asyncio
    async def test_extract_url_redirect_to_private_ip_blocked(
        self, mock_httpx_client
    ):
        mock_httpx_client.get.return_value = MagicMock(
            status_code=200,
            text="<html><body>OK</body></html>",
            headers={"content-type": "text/html", "content-length": "30"},
            url="http://192.168.1.1/internal",  # Redirected to private IP
        )
        extractor = URLTextExtractor(http_client=mock_httpx_client)
        with pytest.raises(ValueError, match="blocked"):
            await extractor.extract("https://example.com/redirect")

    @pytest.mark.asyncio
    async def test_extract_url_exceeding_max_content_length_blocked(
        self, mock_httpx_client
    ):
        mock_httpx_client.get.return_value = MagicMock(
            status_code=200,
            text="x" * 100,
            headers={"content-type": "text/html", "content-length": str(15 * 1024 * 1024)},
            url="https://example.com/big",
        )
        extractor = URLTextExtractor(http_client=mock_httpx_client)
        with pytest.raises(ValueError, match="content_too_large"):
            await extractor.extract("https://example.com/big")

    @pytest.mark.asyncio
    async def test_extract_url_max_redirects_exceeded_blocked(
        self, mock_httpx_client
    ):
        import httpx
        mock_httpx_client.get.side_effect = httpx.TooManyRedirects(
            "exceeded max redirects", request=MagicMock()
        )
        extractor = URLTextExtractor(http_client=mock_httpx_client)
        with pytest.raises(ValueError, match="too_many_redirects"):
            await extractor.extract("https://example.com/loop")
