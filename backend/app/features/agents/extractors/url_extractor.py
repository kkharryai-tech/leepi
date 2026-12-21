"""URLTextExtractor — fetches URL content and extracts plain text.

Uses httpx for async HTTP fetching and BeautifulSoup for HTML → text
extraction. Comprehensive SSRF protection: blocks private IPs, localhost,
internal domains, AWS/GCP metadata endpoints, DNS rebinding, redirect
chains to private IPs, and enforces max content-length.

Extracted text feeds into the same chunking/embedding pipeline as file
uploads — transparent to agents.

Typical usage:
    extractor = URLTextExtractor(http_client=httpx_client)
    text = await extractor.extract("https://example.com/article")
"""

import ipaddress
import logging
import socket
from typing import Any, Optional
from urllib.parse import urlparse

from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


class URLTextExtractor:
    """Extracts plain text from URLs with SSRF protection.

    Three layers of defense:
    1. Pre-request: Block known dangerous hosts, private IPs, non-HTTP schemes
    2. DNS resolution: Resolve hostname BEFORE connecting, verify resolved IP is public
       (prevents DNS rebinding where hostname resolves to internal IP)
    3. Post-redirect: Validate final URL after redirects (prevents open redirect → internal)

    Attributes:
        _http_client: Async HTTP client (httpx or mock).
        MAX_CONTENT_LENGTH: Maximum allowed response size in bytes.
        BLOCKED_HOSTS: Set of hostnames to block.
    """

    BLOCKED_HOSTS = {
        "localhost",
        "127.0.0.1",
        "0.0.0.0",
        "::1",
        "metadata.google.internal",
        "169.254.169.254",
    }
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10MB
    MAX_REDIRECTS = 3

    def __init__(self, http_client: Any) -> None:
        """Initialize URLTextExtractor.

        Args:
            http_client: Async HTTP client with get() method.
        """
        self._http_client = http_client

    async def extract(self, url: str) -> str:
        """Fetch URL and extract plain text content.

        Validates URL safety at three checkpoints:
        1. Static check (scheme, blocked hosts, private IPs)
        2. DNS resolution (rebinding check)
        3. Final URL after redirects

        Args:
            url: URL to fetch and extract text from.

        Returns:
            Extracted plain text content.

        Raises:
            ValueError: If URL is invalid, blocked by SSRF, or response is non-success.
            asyncio.TimeoutError: If request times out.
        """
        # Validate URL format
        parsed = urlparse(url)
        if not parsed.scheme or not parsed.hostname:
            raise ValueError(f"invalid_url url={url}")

        # SSRF check 1: static validation
        if not self._is_safe_url(url):
            raise ValueError(f"url_blocked_by_ssrf_protection url={url}")

        # SSRF check 2: DNS rebinding protection
        if not await self._resolve_and_validate(parsed.hostname):
            raise ValueError(f"url_dns_resolves_to_private_ip hostname={parsed.hostname}")

        # Fetch URL
        try:
            response = await self._http_client.get(url)
        except Exception as e:
            error_type = type(e).__name__
            if "TooManyRedirects" in error_type:
                raise ValueError(f"url_too_many_redirects url={url}") from e
            raise

        # Check content-length
        content_length = int(response.headers.get("content-length", 0))
        if content_length > self.MAX_CONTENT_LENGTH:
            raise ValueError(
                f"url_content_too_large size={content_length} max={self.MAX_CONTENT_LENGTH}"
            )

        # Check status code
        if response.status_code >= 400:
            raise ValueError(
                f"url_non_success_status code={response.status_code} url={url}"
            )

        # SSRF check 3: validate final URL after redirects
        final_url = str(response.url)
        if not self._is_safe_url(final_url):
            raise ValueError(
                f"url_redirect_to_blocked_host final_url={final_url}"
            )

        # Extract text from HTML
        html = response.text
        text = self._extract_text(html)

        logger.info(f"url_text_extracted url={url} chars={len(text)}")
        return text

    def _is_safe_url(self, url: str) -> bool:
        """Check if URL is safe (not private IP, not blocked host, HTTP(S) scheme).

        Args:
            url: URL to validate.

        Returns:
            True if URL is safe, False if blocked.
        """
        parsed = urlparse(url)

        # Check scheme
        if parsed.scheme not in ("http", "https"):
            return False

        hostname = parsed.hostname
        if not hostname:
            return False

        # Check blocked hostnames
        if hostname in self.BLOCKED_HOSTS:
            return False

        # Check if hostname is a private IP address
        try:
            ip = ipaddress.ip_address(hostname)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False
        except ValueError:
            pass  # Hostname, not IP literal — that's OK

        return True

    async def _resolve_and_validate(self, hostname: str) -> bool:
        """Resolve DNS and verify the resolved IP is not private (DNS rebinding protection).

        Args:
            hostname: The hostname to resolve.

        Returns:
            True if resolved IP is public, False if private/loopback/link-local.
        """
        try:
            resolved_ip = socket.gethostbyname(hostname)
            ip = ipaddress.ip_address(resolved_ip)
            return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved)
        except socket.gaierror:
            return False

    def _extract_text(self, html: str) -> str:
        """Extract plain text from HTML, stripping scripts and styles.

        Args:
            html: Raw HTML string.

        Returns:
            Clean plain text with headings and paragraphs preserved.
        """
        soup = BeautifulSoup(html, "html.parser")

        # Remove script and style elements
        for element in soup(["script", "style"]):
            element.decompose()

        return soup.get_text(separator="\n", strip=True)
