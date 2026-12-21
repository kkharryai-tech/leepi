"""Query result cache for graph neighbor lookups.

Process-level TTLCache (cachetools). Caches get_neighbors() results to avoid
repeated Neo4j/PostgreSQL queries. Invalidated on GraphUpdated event per org_id.
"""

from typing import Any, Optional

from cachetools import TTLCache

from app.platform.logging import get_logger

logger = get_logger(__name__)


class GraphQueryCache:
    """TTLCache wrapper for graph neighbor query results.

    Attributes:
        _cache: cachetools TTLCache instance.
        _hits: Running hit counter.
        _misses: Running miss counter.
    """

    def __init__(
        self,
        max_entries: int = 10_000,
        ttl_seconds: int = 300,
    ) -> None:
        self._cache: TTLCache = TTLCache(
            maxsize=max_entries, ttl=ttl_seconds
        )
        self._hits = 0
        self._misses = 0

    def _make_key(
        self, entity_id: str, org_id: str, depth: int
    ) -> str:
        """Build composite cache key.

        Args:
            entity_id: Entity ID.
            org_id: Organization ID.
            depth: Hop depth.

        Returns:
            Cache key string.
        """
        return f"{org_id}:{entity_id}:{depth}"

    def get(
        self, entity_id: str, org_id: str, depth: int
    ) -> Optional[Any]:
        """Look up cached neighbors.

        Args:
            entity_id: Entity ID.
            org_id: Organization ID.
            depth: Hop depth.

        Returns:
            Cached value or None on miss.
        """
        key = self._make_key(entity_id, org_id, depth)
        result = self._cache.get(key)
        if result is not None:
            self._hits += 1
        else:
            self._misses += 1
        return result

    def put(
        self,
        entity_id: str,
        org_id: str,
        depth: int,
        value: Any,
    ) -> None:
        """Store neighbors in cache.

        Args:
            entity_id: Entity ID.
            org_id: Organization ID.
            depth: Hop depth.
            value: Value to cache.
        """
        key = self._make_key(entity_id, org_id, depth)
        self._cache[key] = value

    def invalidate_org(self, org_id: str) -> None:
        """Remove all cached entries for a given org.

        Args:
            org_id: Organization ID whose entries to remove.
        """
        keys_to_remove = [
            k for k in self._cache if k.startswith(f"{org_id}:")
        ]
        for key in keys_to_remove:
            del self._cache[key]

        if keys_to_remove:
            logger.info(
                f"cache_invalidated org_id={org_id} "
                f"entries_removed={len(keys_to_remove)}"
            )

    def stats(self) -> dict[str, int]:
        """Return cache hit/miss statistics.

        Returns:
            Dict with hits, misses, and size.
        """
        return {
            "hits": self._hits,
            "misses": self._misses,
            "size": len(self._cache),
        }
