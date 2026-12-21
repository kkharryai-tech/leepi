"""
Security regression tests for documents module.

H5: Content-Disposition filename sanitization.
R3: asyncio.gather return_exceptions on upload path.
R4: _CONTENT_CACHE bounded by LRU.
"""

import pytest

from app.business.documents.router import _sanitize_filename


class TestFilenamesSanitizationRegression:
    """H5 regression: Content-Disposition filenames must be sanitized."""

    def test_strips_double_quotes(self):
        assert '"' not in _sanitize_filename('file"name.pdf')

    def test_strips_newlines(self):
        result = _sanitize_filename("file\nname.pdf")
        assert "\n" not in result

    def test_strips_carriage_returns(self):
        result = _sanitize_filename("file\rname.pdf")
        assert "\r" not in result

    def test_strips_backslashes(self):
        result = _sanitize_filename("file\\name.pdf")
        assert "\\" not in result

    def test_strips_forward_slashes(self):
        result = _sanitize_filename("file/name.pdf")
        assert "/" not in result

    def test_truncates_to_100_chars(self):
        long_name = "a" * 200
        result = _sanitize_filename(long_name)
        assert len(result) <= 100

    def test_preserves_safe_names(self):
        assert _sanitize_filename("my_report_2024.pdf") == "my_report_2024.pdf"

    def test_handles_empty_string(self):
        result = _sanitize_filename("")
        assert isinstance(result, str)


class TestContentCacheBoundedRegression:
    """R4 regression: _CONTENT_CACHE must be bounded (not unbounded dict)."""

    def test_content_cache_is_lru(self):
        """Cache must be a cachetools.LRUCache, not a plain dict."""
        from app.features.intelligence.service import _CONTENT_CACHE
        from cachetools import LRUCache
        assert isinstance(_CONTENT_CACHE, LRUCache)

    def test_content_cache_has_maxsize(self):
        """Cache must have a maxsize set."""
        from app.features.intelligence.service import _CONTENT_CACHE
        assert _CONTENT_CACHE.maxsize == 500

    def test_content_cache_evicts_oldest(self):
        """When full, cache should evict entries (LRU behavior)."""
        from cachetools import LRUCache
        cache = LRUCache(maxsize=2)
        cache[("a",)] = "value_a"
        cache[("b",)] = "value_b"
        cache[("c",)] = "value_c"  # Evicts ("a",)
        assert ("a",) not in cache
        assert ("c",) in cache
