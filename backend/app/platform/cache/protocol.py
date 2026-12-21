"""
Cache protocol definition.

Defines the interface for cache implementations.
"""

from __future__ import annotations

from typing import Protocol, Optional, Any, List, TypeVar
import json

T = TypeVar("T")


class ICache(Protocol):
    """
    Interface for cache implementations.

    All cache implementations must implement these methods.
    """

    async def get(self, key: str) -> Optional[Any]:
        """
        Get a value from the cache.

        Args:
            key: Cache key

        Returns:
            Cached value or None if not found/expired
        """
        ...

    async def set(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
    ) -> bool:
        """
        Set a value in the cache.

        Args:
            key: Cache key
            value: Value to cache (must be JSON-serializable)
            ttl: Time-to-live in seconds (None for default)

        Returns:
            True if successful
        """
        ...

    async def delete(self, key: str) -> bool:
        """
        Delete a value from the cache.

        Args:
            key: Cache key

        Returns:
            True if key existed and was deleted
        """
        ...

    async def exists(self, key: str) -> bool:
        """
        Check if a key exists in the cache.

        Args:
            key: Cache key

        Returns:
            True if key exists and is not expired
        """
        ...

    async def get_many(self, keys: List[str]) -> dict[str, Any]:
        """
        Get multiple values from the cache.

        Args:
            keys: List of cache keys

        Returns:
            Dictionary mapping keys to values (missing keys omitted)
        """
        ...

    async def set_many(
        self,
        items: dict[str, Any],
        ttl: Optional[int] = None,
    ) -> bool:
        """
        Set multiple values in the cache.

        Args:
            items: Dictionary of key-value pairs
            ttl: Time-to-live in seconds

        Returns:
            True if all items were set successfully
        """
        ...

    async def delete_many(self, keys: List[str]) -> int:
        """
        Delete multiple keys from the cache.

        Args:
            keys: List of cache keys

        Returns:
            Number of keys deleted
        """
        ...

    async def clear(self, pattern: str = "*") -> int:
        """
        Clear cache entries matching a pattern.

        Args:
            pattern: Glob pattern for keys to clear

        Returns:
            Number of keys cleared
        """
        ...

    async def increment(
        self,
        key: str,
        amount: int = 1,
    ) -> int:
        """
        Increment a numeric value in the cache.

        Args:
            key: Cache key
            amount: Amount to increment by

        Returns:
            New value after increment
        """
        ...

    async def ttl(self, key: str) -> Optional[int]:
        """
        Get the TTL of a key.

        Args:
            key: Cache key

        Returns:
            Remaining TTL in seconds, None if key doesn't exist,
            -1 if key has no expiry
        """
        ...

    async def close(self) -> None:
        """Close the cache connection."""
        ...


def make_cache_key(*parts: str, prefix: str = "leepi") -> str:
    """
    Create a namespaced cache key.

    Args:
        *parts: Key components to join
        prefix: Key prefix (default: "leepi")

    Returns:
        Namespaced cache key like "leepi:users:123"
    """
    return ":".join([prefix] + list(parts))


def serialize_value(value: Any) -> str:
    """Serialize a value for caching."""
    return json.dumps(value)


def deserialize_value(data: str) -> Any:
    """Deserialize a cached value."""
    return json.loads(data)
