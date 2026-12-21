"""Content filtering for responses and web search results."""

import re
import html
import logging
from typing import List, Optional, Dict
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class FilterAction(Enum):
    """Action to take on filtered content."""

    ALLOW = "allow"
    SANITIZE = "sanitize"
    BLOCK = "block"


@dataclass
class ContentFilterResult:
    """Result of content filtering."""

    action: FilterAction
    original_content: str
    filtered_content: str
    flags: List[str]


class ResponseContentFilter:
    """Filter LLM responses for potentially harmful or sensitive content."""

    # Patterns to detect sensitive information (for redaction)
    SENSITIVE_PATTERNS = [
        # Email addresses
        (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "email"),
        # Phone numbers (various formats)
        (r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b", "phone"),
        # SSN patterns
        (r"\b\d{3}[-]?\d{2}[-]?\d{4}\b", "ssn"),
        # Credit card numbers (basic patterns)
        (r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13})\b", "credit_card"),
        # API keys / tokens (generic patterns)
        (r"\b(?:api[_-]?key|token|secret)[:\s]*['\"]?[A-Za-z0-9_-]{20,}['\"]?", "api_key"),
        # File paths that might leak system info
        (r"(?:/(?:home|Users|root)/[\w/.-]+)|(?:[A-Z]:\\[\w\\.-]+)", "file_path"),
    ]

    def __init__(self, redact_pii: bool = True):
        """
        Initialize response filter.

        Args:
            redact_pii: Whether to redact PII patterns
        """
        self.redact_pii = redact_pii
        self._sensitive_compiled = [
            (re.compile(p, re.IGNORECASE), name) for p, name in self.SENSITIVE_PATTERNS
        ]

    def filter_response(self, content: str) -> ContentFilterResult:
        """
        Filter LLM response content.

        Args:
            content: The response content to filter

        Returns:
            ContentFilterResult with action and filtered content
        """
        flags = []
        filtered = content
        action = FilterAction.ALLOW

        if not self.redact_pii:
            return ContentFilterResult(
                action=action,
                original_content=content,
                filtered_content=content,
                flags=flags,
            )

        # Check for sensitive patterns and redact
        for pattern, name in self._sensitive_compiled:
            matches = pattern.findall(filtered)
            if matches:
                flags.append(f"sensitive:{name}:{len(matches)}")
                filtered = pattern.sub(f"[REDACTED:{name.upper()}]", filtered)
                action = FilterAction.SANITIZE

        if flags:
            logger.info(f"Response sanitized, redacted patterns: {flags}")

        return ContentFilterResult(
            action=action,
            original_content=content,
            filtered_content=filtered,
            flags=flags,
        )


class WebSearchResultSanitizer:
    """Sanitize web search results before including in prompts."""

    # Maximum lengths for each field
    MAX_TITLE_LENGTH = 200
    MAX_SNIPPET_LENGTH = 500
    MAX_URL_LENGTH = 2048

    # Suspicious URL patterns to block
    SUSPICIOUS_URL_PATTERNS = [
        r"^javascript:",
        r"^data:",
        r"^vbscript:",
        r"^file://",
    ]

    def __init__(self):
        """Initialize web result sanitizer."""
        self._url_pattern = re.compile(
            "|".join(self.SUSPICIOUS_URL_PATTERNS), re.IGNORECASE
        )

    def sanitize_results(
        self, results: List[Dict[str, str]]
    ) -> List[Dict[str, str]]:
        """
        Sanitize a list of web search results.

        Args:
            results: List of search result dicts with title, url, snippet

        Returns:
            List of sanitized results (invalid ones removed)
        """
        sanitized = []

        for result in results:
            safe_result = self.sanitize_single_result(result)
            if safe_result:
                sanitized.append(safe_result)

        return sanitized

    def sanitize_single_result(
        self, result: Dict[str, str]
    ) -> Optional[Dict[str, str]]:
        """
        Sanitize a single web search result.

        Args:
            result: Search result dict

        Returns:
            Sanitized result dict or None if blocked
        """
        url = result.get("url", "")

        # Check for suspicious URLs
        if self._url_pattern.search(url):
            logger.warning(f"Blocked suspicious URL: {url[:100]}")
            return None

        # Sanitize and truncate each field
        return {
            "title": self._sanitize_text(
                result.get("title", ""), self.MAX_TITLE_LENGTH
            ),
            "url": url[: self.MAX_URL_LENGTH],
            "snippet": self._sanitize_text(
                result.get("snippet", ""), self.MAX_SNIPPET_LENGTH
            ),
        }

    def _sanitize_text(self, text: str, max_length: int) -> str:
        """
        Sanitize text content from web results.

        Args:
            text: Raw text to sanitize
            max_length: Maximum allowed length

        Returns:
            Sanitized text
        """
        if not text:
            return ""

        # Decode HTML entities
        text = html.unescape(text)

        # Remove HTML tags
        text = re.sub(r"<[^>]+>", "", text)

        # Normalize whitespace
        text = " ".join(text.split())

        # Truncate
        return text[:max_length]


# Singleton instances
_response_filter: Optional[ResponseContentFilter] = None
_web_sanitizer: Optional[WebSearchResultSanitizer] = None


def get_response_filter() -> ResponseContentFilter:
    """Get the singleton response filter instance."""
    global _response_filter
    if _response_filter is None:
        _response_filter = ResponseContentFilter()
    return _response_filter


def get_web_sanitizer() -> WebSearchResultSanitizer:
    """Get the singleton web sanitizer instance."""
    global _web_sanitizer
    if _web_sanitizer is None:
        _web_sanitizer = WebSearchResultSanitizer()
    return _web_sanitizer
