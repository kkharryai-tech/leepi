"""
Tests for cache singleton behavior.

Verifies that get_cache() returns the same instance across calls
(connection pool reuse) and that reset_cache() clears the singleton
for test isolation.
"""

import pytest
from unittest.mock import patch, MagicMock


class TestCacheSingleton:
    """Tests for get_cache() singleton pattern."""

    def setup_method(self):
        """Reset singleton before each test."""
        from app.platform.cache import reset_cache
        reset_cache()

    def teardown_method(self):
        """Reset singleton after each test."""
        from app.platform.cache import reset_cache
        reset_cache()

    def test_get_cache_returns_same_instance(self):
        """get_cache() must return the same object on repeated calls."""
        from app.platform.cache import get_cache

        cache1 = get_cache()
        cache2 = get_cache()

        assert cache1 is cache2, (
            "get_cache() returned different instances — "
            "this causes connection pool proliferation under concurrent load"
        )

    def test_get_cache_returns_same_instance_across_many_calls(self):
        """Simulate per-request calls — all must return same instance."""
        from app.platform.cache import get_cache

        instances = [get_cache() for _ in range(100)]
        first = instances[0]

        for i, inst in enumerate(instances):
            assert inst is first, f"Call {i} returned a different instance"

    def test_reset_cache_clears_singleton(self):
        """reset_cache() must allow a fresh instance to be created."""
        from app.platform.cache import get_cache, reset_cache

        cache1 = get_cache()
        reset_cache()
        cache2 = get_cache()

        assert cache1 is not cache2, (
            "reset_cache() did not clear the singleton"
        )

    @patch("app.platform.cache.get_settings")
    def test_get_cache_returns_memory_cache_when_disabled(self, mock_settings):
        """When cache_enabled=False, returns MemoryCache singleton."""
        from app.platform.cache import get_cache, MemoryCache

        mock_settings.return_value = MagicMock(
            cache_enabled=False,
            is_development=False,
        )

        cache = get_cache()
        assert isinstance(cache, MemoryCache)

        # Still singleton
        cache2 = get_cache()
        assert cache is cache2

    @patch("app.platform.cache.get_settings")
    def test_get_cache_returns_memory_cache_in_dev(self, mock_settings):
        """In development mode, returns MemoryCache singleton."""
        from app.platform.cache import get_cache, MemoryCache

        mock_settings.return_value = MagicMock(
            cache_enabled=True,
            is_development=True,
        )

        cache = get_cache()
        assert isinstance(cache, MemoryCache)

        # Still singleton
        cache2 = get_cache()
        assert cache is cache2


class TestRedisMaxConnections:
    """Tests for Redis connection pool size."""

    def test_default_max_connections_is_50(self):
        """Default max_connections must be 50, not 10."""
        from app.platform.cache.redis_cache import RedisCache

        cache = RedisCache(url="redis://localhost:6379/0")
        assert cache._max_connections == 50, (
            f"Expected max_connections=50, got {cache._max_connections}. "
            "A shared singleton pool needs more than 10 connections."
        )
