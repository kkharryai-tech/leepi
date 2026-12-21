"""
Tests for cache module.
"""

import pytest
import asyncio


class TestMemoryCache:
    """Tests for MemoryCache."""

    @pytest.fixture
    def cache(self):
        """Create a memory cache instance."""
        from app.platform.cache.memory_cache import MemoryCache

        return MemoryCache(default_ttl=60, cleanup_interval=3600)

    @pytest.mark.asyncio
    async def test_set_and_get(self, cache):
        """Test setting and getting values."""
        await cache.set("key1", "value1")
        result = await cache.get("key1")

        assert result == "value1"

    @pytest.mark.asyncio
    async def test_get_nonexistent(self, cache):
        """Test getting nonexistent key."""
        result = await cache.get("nonexistent")

        assert result is None

    @pytest.mark.asyncio
    async def test_delete(self, cache):
        """Test deleting a key."""
        await cache.set("key1", "value1")
        deleted = await cache.delete("key1")

        assert deleted is True
        assert await cache.get("key1") is None

    @pytest.mark.asyncio
    async def test_exists(self, cache):
        """Test checking key existence."""
        await cache.set("key1", "value1")

        assert await cache.exists("key1") is True
        assert await cache.exists("nonexistent") is False

    @pytest.mark.asyncio
    async def test_get_many(self, cache):
        """Test getting multiple values."""
        await cache.set("key1", "value1")
        await cache.set("key2", "value2")

        result = await cache.get_many(["key1", "key2", "key3"])

        assert result == {"key1": "value1", "key2": "value2"}

    @pytest.mark.asyncio
    async def test_set_many(self, cache):
        """Test setting multiple values."""
        await cache.set_many({"key1": "value1", "key2": "value2"})

        assert await cache.get("key1") == "value1"
        assert await cache.get("key2") == "value2"

    @pytest.mark.asyncio
    async def test_delete_many(self, cache):
        """Test deleting multiple keys."""
        await cache.set("key1", "value1")
        await cache.set("key2", "value2")

        count = await cache.delete_many(["key1", "key2"])

        assert count == 2
        assert await cache.get("key1") is None
        assert await cache.get("key2") is None

    @pytest.mark.asyncio
    async def test_clear(self, cache):
        """Test clearing cache."""
        await cache.set("key1", "value1")
        await cache.set("key2", "value2")

        count = await cache.clear()

        assert count == 2
        assert await cache.get("key1") is None
        assert await cache.get("key2") is None

    @pytest.mark.asyncio
    async def test_increment(self, cache):
        """Test incrementing a value."""
        result = await cache.increment("counter")
        assert result == 1

        result = await cache.increment("counter", 5)
        assert result == 6

    @pytest.mark.asyncio
    async def test_ttl(self, cache):
        """Test getting TTL."""
        await cache.set("key1", "value1", ttl=100)

        ttl = await cache.ttl("key1")

        assert ttl is not None
        assert ttl > 0
        assert ttl <= 100

    @pytest.mark.asyncio
    async def test_ttl_expiration(self, cache):
        """Test TTL expiration."""
        # Set with very short TTL
        await cache.set("key1", "value1", ttl=1)

        # Wait for expiration
        await asyncio.sleep(1.1)

        result = await cache.get("key1")
        assert result is None


class TestCacheHelpers:
    """Tests for cache helper functions."""

    def test_make_cache_key(self):
        """Test cache key creation."""
        from app.platform.cache.protocol import make_cache_key

        key = make_cache_key("users", "123")
        assert key == "leepi:users:123"

        key = make_cache_key("docs", "abc", prefix="myapp")
        assert key == "myapp:docs:abc"

    def test_serialize_deserialize(self):
        """Test value serialization."""
        from app.platform.cache.protocol import serialize_value, deserialize_value

        original = {"key": "value", "count": 42}
        serialized = serialize_value(original)
        deserialized = deserialize_value(serialized)

        assert deserialized == original
