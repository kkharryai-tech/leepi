"""URL content extraction — fetch and parse any web page. SSRF-protected."""

from __future__ import annotations

import ipaddress
import logging
import socket
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from agent_service.config import config

logger = logging.getLogger(__name__)

# Private IP ranges to block (SSRF protection)
_PRIVATE_RANGES = [
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
]


@dataclass
class UrlContent:
    """Extracted content from a web URL."""

    text: str
    title: str
    url: str
    word_count: int


def _is_private_ip(hostname: str) -> bool:
    """Check if a hostname resolves to a private/internal IP address."""
    try:
        addr_info = socket.getaddrinfo(hostname, None)
        for _, _, _, _, sockaddr in addr_info:
            ip = ipaddress.ip_address(sockaddr[0])
            if any(ip in network for network in _PRIVATE_RANGES):
                return True
    except (socket.gaierror, ValueError):
        return True  # Fail closed on resolution errors
    return False


class UrlContentExtractor:
    """Fetch and extract main text content from any URL.

    SSRF-protected: blocks requests to private IP ranges, localhost,
    and cloud metadata endpoints.
    """

    def __init__(self) -> None:
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(config.url_fetch_timeout, connect=5.0),
                follow_redirects=True,
                limits=httpx.Limits(max_connections=10, max_keepalive_connections=3),
                headers={
                    "User-Agent": "Leepi-Agent/1.0 (https://leepi.ai)",
                },
            )
        return self._client

    async def extract(self, url: str) -> UrlContent:
        """Fetch a URL and extract its main text content."""
        self._validate_url(url)

        client = self._get_client()
        response = await client.get(url)
        response.raise_for_status()

        content_type = response.headers.get("content-type", "")
        if "text/html" not in content_type and "text/plain" not in content_type:
            raise ValueError(f"Unsupported content type: {content_type}")

        html = response.text
        return self._parse_html(html, url)

    def _validate_url(self, url: str) -> None:
        """Validate URL is safe to fetch (SSRF protection)."""
        parsed = urlparse(url)

        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme: {parsed.scheme}")

        hostname = parsed.hostname
        if not hostname:
            raise ValueError("URL has no hostname")

        # Block private IPs
        if _is_private_ip(hostname):
            raise ValueError(f"URL resolves to private IP: {hostname}")

    def _parse_html(self, html: str, url: str) -> UrlContent:
        """Extract main content text from HTML."""
        soup = BeautifulSoup(html, "html.parser")

        # Remove script, style, nav, footer, header elements
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        # Try to find main content area
        main = (
            soup.find("article")
            or soup.find("main")
            or soup.find(attrs={"role": "main"})
            or soup.find("div", class_=lambda c: c and "content" in c.lower() if c else False)
            or soup.body
        )

        text = main.get_text(separator="\n", strip=True) if main else ""

        # Collapse multiple newlines
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        text = "\n".join(lines)

        # Truncate to reasonable size (50K chars ≈ 12K tokens)
        if len(text) > 50_000:
            text = text[:50_000] + "\n\n[Content truncated]"

        title_tag = soup.find("title")
        title = title_tag.get_text(strip=True) if title_tag else urlparse(url).hostname or ""

        return UrlContent(
            text=text,
            title=title,
            url=url,
            word_count=len(text.split()),
        )

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
