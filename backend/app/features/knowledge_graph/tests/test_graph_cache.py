"""Tests for graph query cache (cachetools TTLCache).

Tests cache hit/miss, TTL expiration, key format, and invalidation.
"""

import pytest
import time
from unittest.mock import patch
from uuid import uuid4

from app.features.knowledge_graph.cache.graph_cache import GraphQueryCache


@pytest.fixture
def graph_cache():
    """GraphQueryCache with small settings for testing."""
    return GraphQueryCache(max_entries=100, ttl_seconds=60)


class TestGraphQueryCache:
    """Tests for the GraphQueryCache."""

    def test_cache_miss_returns_none(self, graph_cache):
        """Cache miss returns None."""
        result = graph_cache.get("entity-1", "org-1", depth=2)
        assert result is None

    def test_cache_hit_returns_stored_value(self, graph_cache):
        """Cache hit returns the stored value."""
        neighbors = [{"id": "n1", "name": "Neighbor"}]
        graph_cache.put("entity-1", "org-1", depth=2, value=neighbors)

        result = graph_cache.get("entity-1", "org-1", depth=2)
        assert result == neighbors

    def test_cache_key_includes_org_id_entity_depth(self, graph_cache):
        """Different org_id/entity/depth combos don't collide."""
        graph_cache.put("entity-1", "org-1", depth=1, value=["a"])
        graph_cache.put("entity-1", "org-2", depth=1, value=["b"])
        graph_cache.put("entity-1", "org-1", depth=2, value=["c"])

        assert graph_cache.get("entity-1", "org-1", depth=1) == ["a"]
        assert graph_cache.get("entity-1", "org-2", depth=1) == ["b"]
        assert graph_cache.get("entity-1", "org-1", depth=2) == ["c"]

    def test_cache_expires_after_ttl(self):
        """Entries expire after TTL seconds."""
        cache = GraphQueryCache(max_entries=100, ttl_seconds=1)
        cache.put("entity-1", "org-1", depth=1, value=["data"])

        assert cache.get("entity-1", "org-1", depth=1) == ["data"]
        time.sleep(1.1)
        assert cache.get("entity-1", "org-1", depth=1) is None

    def test_cache_evicts_when_max_entries_reached(self):
        """LRU eviction when cache is full."""
        cache = GraphQueryCache(max_entries=3, ttl_seconds=300)
        cache.put("e1", "org", depth=1, value=["1"])
        cache.put("e2", "org", depth=1, value=["2"])
        cache.put("e3", "org", depth=1, value=["3"])
        # Add 4th — should evict e1
        cache.put("e4", "org", depth=1, value=["4"])

        assert cache.get("e1", "org", depth=1) is None
        assert cache.get("e4", "org", depth=1) == ["4"]

    def test_cache_invalidate_clears_org_entries(self, graph_cache):
        """Invalidate removes all entries for a given org."""
        graph_cache.put("e1", "org-1", depth=1, value=["a"])
        graph_cache.put("e2", "org-1", depth=1, value=["b"])
        graph_cache.put("e1", "org-2", depth=1, value=["c"])

        graph_cache.invalidate_org("org-1")

        assert graph_cache.get("e1", "org-1", depth=1) is None
        assert graph_cache.get("e2", "org-1", depth=1) is None
        assert graph_cache.get("e1", "org-2", depth=1) == ["c"]

    def test_cache_stats_tracks_hits_and_misses(self, graph_cache):
        """Stats track cache hits and misses."""
        graph_cache.put("e1", "org", depth=1, value=["data"])

        graph_cache.get("e1", "org", depth=1)  # hit
        graph_cache.get("e2", "org", depth=1)  # miss
        graph_cache.get("e1", "org", depth=1)  # hit

        stats = graph_cache.stats()
        assert stats["hits"] == 2
        assert stats["misses"] == 1
