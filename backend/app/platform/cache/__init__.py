"""Cache module for Leepi.ai."""

from typing import Optional

from app.platform.cache.protocol import ICache
from app.platform.cache.memory_cache import MemoryCache

from app.platform.config import get_settings

# Lazy import for RedisCache to handle missing redis dependency
RedisCache = None

# Singleton cache instance — shared across all requests to avoid
# creating a new Redis connection pool per request (which exhausts
# Upstash connection limits under concurrent load).
_cache_instance: Optional[ICache] = None


def _get_redis_cache():
    """Lazy import RedisCache."""
    global RedisCache
    if RedisCache is None:
        try:
            from app.platform.cache.redis_cache import RedisCache as _RedisCache
            RedisCache = _RedisCache
        except ImportError:
            RedisCache = None
    return RedisCache


def get_cache() -> ICache:
    """
    Get the singleton cache instance.

    Returns the same instance on every call so that all requests
    share one Redis connection pool instead of each creating its own.
    Returns RedisCache in production, MemoryCache in development
    or when cache is disabled.
    """
    global _cache_instance

    if _cache_instance is not None:
        return _cache_instance

    settings = get_settings()

    if not settings.cache_enabled:
        _cache_instance = MemoryCache()
        return _cache_instance

    if settings.is_development:
        _cache_instance = MemoryCache()
        return _cache_instance

    redis_cache_cls = _get_redis_cache()
    if redis_cache_cls is None:
        _cache_instance = MemoryCache()
        return _cache_instance

    _cache_instance = redis_cache_cls(
        url=settings.redis_url,
        default_ttl=settings.cache_default_ttl,
    )
    return _cache_instance


def reset_cache() -> None:
    """Reset the singleton cache instance.

    Used for test isolation — allows tests to get a fresh instance.
    """
    global _cache_instance
    _cache_instance = None


__all__ = [
    "ICache",
    "MemoryCache",
    "get_cache",
    "reset_cache",
]
