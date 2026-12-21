"""
Redis cache implementation.

Production-ready cache using Redis for distributed caching.
"""

from __future__ import annotations

import logging
from typing import Optional, Any, List

import redis.asyncio as redis

from app.platform.cache.protocol import serialize_value, deserialize_value

logger = logging.getLogger(__name__)


class RedisCache:
    """
    Redis-based cache implementation.

    Features:
    - Connection pooling
    - Automatic serialization/deserialization
    - TTL support
    - Batch operations
    """

    def __init__(
        self,
        url: str = "redis://localhost:6379/0",
        default_ttl: int = 3600,
        max_connections: int = 50,
    ):
        """
        Initialize Redis cache.

        Args:
            url: Redis connection URL
            default_ttl: Default TTL in seconds
            max_connections: Maximum pool connections
        """
        self._url = url
        self._default_ttl = default_ttl
        self._client: Optional[redis.Redis] = None
        self._max_connections = max_connections

    async def _get_client(self) -> redis.Redis:
        """Get or create Redis client."""
        if self._client is None:
            self._client = redis.from_url(
                self._url,
                max_connections=self._max_connections,
                decode_responses=True,
                socket_timeout=5,
                socket_connect_timeout=5,
            )
        return self._client

    async def get(self, key: str) -> Optional[Any]:
        """Get a value from the cache."""
        try:
            client = await self._get_client()
            data = await client.get(key)
            if data is not None:
                return deserialize_value(data)
            return None
        except redis.RedisError as e:
            logger.warning(f"Redis get error for key {key}: {e}")
            return None

    async def set(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
    ) -> bool:
        """Set a value in the cache."""
        try:
            client = await self._get_client()
            data = serialize_value(value)
            expire = ttl if ttl is not None else self._default_ttl
            await client.set(key, data, ex=expire)
            return True
        except redis.RedisError as e:
            logger.warning(f"Redis set error for key {key}: {e}")
            return False

    async def delete(self, key: str) -> bool:
        """Delete a value from the cache."""
        try:
            client = await self._get_client()
            result = await client.delete(key)
            return result > 0
        except redis.RedisError as e:
            logger.warning(f"Redis delete error for key {key}: {e}")
            return False

    async def exists(self, key: str) -> bool:
        """Check if a key exists in the cache."""
        try:
            client = await self._get_client()
            return await client.exists(key) > 0
        except redis.RedisError as e:
            logger.warning(f"Redis exists error for key {key}: {e}")
            return False

    async def get_many(self, keys: List[str]) -> dict[str, Any]:
        """Get multiple values from the cache."""
        if not keys:
            return {}
        try:
            client = await self._get_client()
            values = await client.mget(keys)
            result = {}
            for key, value in zip(keys, values):
                if value is not None:
                    result[key] = deserialize_value(value)
            return result
        except redis.RedisError as e:
            logger.warning(f"Redis get_many error: {e}")
            return {}

    async def set_many(
        self,
        items: dict[str, Any],
        ttl: Optional[int] = None,
    ) -> bool:
        """Set multiple values in the cache."""
        if not items:
            return True
        try:
            client = await self._get_client()
            expire = ttl if ttl is not None else self._default_ttl

            # Use pipeline for atomic operation
            async with client.pipeline() as pipe:
                for key, value in items.items():
                    data = serialize_value(value)
                    pipe.set(key, data, ex=expire)
                await pipe.execute()
            return True
        except redis.RedisError as e:
            logger.warning(f"Redis set_many error: {e}")
            return False

    async def delete_many(self, keys: List[str]) -> int:
        """Delete multiple keys from the cache."""
        if not keys:
            return 0
        try:
            client = await self._get_client()
            return await client.delete(*keys)
        except redis.RedisError as e:
            logger.warning(f"Redis delete_many error: {e}")
            return 0

    async def clear(self, pattern: str = "*") -> int:
        """Clear cache entries matching a pattern."""
        try:
            client = await self._get_client()
            count = 0
            async for key in client.scan_iter(pattern):
                await client.delete(key)
                count += 1
            return count
        except redis.RedisError as e:
            logger.warning(f"Redis clear error: {e}")
            return 0

    async def increment(
        self,
        key: str,
        amount: int = 1,
    ) -> int:
        """Increment a numeric value in the cache."""
        try:
            client = await self._get_client()
            return await client.incrby(key, amount)
        except redis.RedisError as e:
            logger.warning(f"Redis increment error for key {key}: {e}")
            return 0

    async def ttl(self, key: str) -> Optional[int]:
        """Get the TTL of a key."""
        try:
            client = await self._get_client()
            result = await client.ttl(key)
            if result == -2:  # Key doesn't exist
                return None
            return result
        except redis.RedisError as e:
            logger.warning(f"Redis ttl error for key {key}: {e}")
            return None

    async def close(self) -> None:
        """Close the Redis connection."""
        if self._client:
            await self._client.close()
            self._client = None

    async def ping(self) -> bool:
        """Check if Redis is reachable."""
        try:
            client = await self._get_client()
            return await client.ping()
        except redis.RedisError as e:
            logger.warning(f"Redis ping error: {e}")
            return False
