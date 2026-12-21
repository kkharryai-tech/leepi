"""
In-memory cache implementation.

Development/fallback cache using a dictionary with TTL support.
"""

from __future__ import annotations

import asyncio
import logging
import time
import threading
from typing import Optional, Any, List, Dict, Tuple
from dataclasses import dataclass, field
import fnmatch

logger = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    """A cache entry with value and expiration."""
    value: Any
    expires_at: Optional[float] = None

    def is_expired(self) -> bool:
        """Check if the entry has expired."""
        if self.expires_at is None:
            return False
        return time.time() > self.expires_at


class MemoryCache:
    """
    In-memory cache implementation for development.

    Thread-safe dictionary-based cache with TTL support.
    Automatically cleans up expired entries periodically.
    """

    def __init__(
        self,
        default_ttl: int = 3600,
        cleanup_interval: int = 60,
    ):
        """
        Initialize memory cache.

        Args:
            default_ttl: Default TTL in seconds
            cleanup_interval: Interval for cleanup task in seconds
        """
        self._cache: Dict[str, CacheEntry] = {}
        self._default_ttl = default_ttl
        self._cleanup_interval = cleanup_interval
        self._lock: Optional[asyncio.Lock] = None
        self._thread_lock = threading.Lock()
        self._cleanup_task: Optional[asyncio.Task] = None

    def _get_lock(self) -> asyncio.Lock:
        """Get or create the async lock (lazy initialization for thread safety)."""
        if self._lock is None:
            with self._thread_lock:
                if self._lock is None:
                    self._lock = asyncio.Lock()
        return self._lock

    def _start_cleanup(self) -> None:
        """Start the background cleanup task."""
        if self._cleanup_task is None or self._cleanup_task.done():
            try:
                loop = asyncio.get_running_loop()
                self._cleanup_task = loop.create_task(self._cleanup_loop())
            except RuntimeError:
                pass  # No running loop

    async def _cleanup_loop(self) -> None:
        """Background task to clean up expired entries."""
        while True:
            await asyncio.sleep(self._cleanup_interval)
            await self._cleanup_expired()

    async def _cleanup_expired(self) -> int:
        """Remove expired entries from the cache."""
        async with self._get_lock():
            expired_keys = [
                key for key, entry in self._cache.items()
                if entry.is_expired()
            ]
            for key in expired_keys:
                del self._cache[key]
            if expired_keys:
                logger.debug(f"Cleaned up {len(expired_keys)} expired cache entries")
            return len(expired_keys)

    async def get(self, key: str) -> Optional[Any]:
        """Get a value from the cache."""
        async with self._get_lock():
            entry = self._cache.get(key)
            if entry is None:
                return None
            if entry.is_expired():
                del self._cache[key]
                return None
            return entry.value

    async def set(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
    ) -> bool:
        """Set a value in the cache."""
        self._start_cleanup()
        expire_time = ttl if ttl is not None else self._default_ttl
        expires_at = time.time() + expire_time if expire_time > 0 else None

        async with self._get_lock():
            self._cache[key] = CacheEntry(value=value, expires_at=expires_at)
        return True

    async def delete(self, key: str) -> bool:
        """Delete a value from the cache."""
        async with self._get_lock():
            if key in self._cache:
                del self._cache[key]
                return True
            return False

    async def exists(self, key: str) -> bool:
        """Check if a key exists in the cache."""
        async with self._get_lock():
            entry = self._cache.get(key)
            if entry is None:
                return False
            if entry.is_expired():
                del self._cache[key]
                return False
            return True

    async def get_many(self, keys: List[str]) -> dict[str, Any]:
        """Get multiple values from the cache."""
        result = {}
        async with self._get_lock():
            for key in keys:
                entry = self._cache.get(key)
                if entry is not None and not entry.is_expired():
                    result[key] = entry.value
                elif entry is not None and entry.is_expired():
                    del self._cache[key]
        return result

    async def set_many(
        self,
        items: dict[str, Any],
        ttl: Optional[int] = None,
    ) -> bool:
        """Set multiple values in the cache."""
        self._start_cleanup()
        expire_time = ttl if ttl is not None else self._default_ttl
        expires_at = time.time() + expire_time if expire_time > 0 else None

        async with self._get_lock():
            for key, value in items.items():
                self._cache[key] = CacheEntry(value=value, expires_at=expires_at)
        return True

    async def delete_many(self, keys: List[str]) -> int:
        """Delete multiple keys from the cache."""
        count = 0
        async with self._get_lock():
            for key in keys:
                if key in self._cache:
                    del self._cache[key]
                    count += 1
        return count

    async def clear(self, pattern: str = "*") -> int:
        """Clear cache entries matching a pattern."""
        async with self._get_lock():
            if pattern == "*":
                count = len(self._cache)
                self._cache.clear()
                return count

            # Pattern matching
            keys_to_delete = [
                key for key in self._cache
                if fnmatch.fnmatch(key, pattern)
            ]
            for key in keys_to_delete:
                del self._cache[key]
            return len(keys_to_delete)

    async def increment(
        self,
        key: str,
        amount: int = 1,
    ) -> int:
        """Increment a numeric value in the cache."""
        async with self._get_lock():
            entry = self._cache.get(key)
            if entry is None or entry.is_expired():
                # Initialize with amount
                self._cache[key] = CacheEntry(value=amount, expires_at=None)
                return amount

            try:
                new_value = int(entry.value) + amount
                entry.value = new_value
                return new_value
            except (TypeError, ValueError):
                # Value is not a number, replace it
                self._cache[key] = CacheEntry(value=amount, expires_at=entry.expires_at)
                return amount

    async def ttl(self, key: str) -> Optional[int]:
        """Get the TTL of a key."""
        async with self._get_lock():
            entry = self._cache.get(key)
            if entry is None:
                return None
            if entry.expires_at is None:
                return -1  # No expiry
            remaining = entry.expires_at - time.time()
            if remaining <= 0:
                del self._cache[key]
                return None
            return int(remaining)

    async def close(self) -> None:
        """Close the cache and stop cleanup task."""
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
        self._cache.clear()

    def size(self) -> int:
        """Get the number of entries in the cache."""
        return len(self._cache)
