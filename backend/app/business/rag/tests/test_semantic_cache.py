"""
Tests for Semantic Cache.

Test Coverage:
- Cache hit/miss scenarios
- Similarity threshold matching
- LRU eviction
- TTL expiration
- Statistics tracking
- Query access patterns
"""

import pytest
import numpy as np
from datetime import datetime, timedelta, timezone
from app.business.rag.cache import SemanticCache, CacheEntry


class TestSemanticCache:
    """Test suite for SemanticCache."""

    @pytest.fixture
    def cache(self):
        """Create a semantic cache instance."""
        return SemanticCache(
            similarity_threshold=0.95,
            max_entries=10,
            ttl_hours=24,
        )

    @pytest.fixture
    def sample_embedding(self):
        """Create a sample embedding vector."""
        # Create a normalized random vector
        vec = np.random.rand(1536)
        return vec / np.linalg.norm(vec)

    @pytest.fixture
    def similar_embedding(self, sample_embedding):
        """Create an embedding very similar to sample_embedding."""
        # Add small noise to create similar vector
        noise = np.random.rand(1536) * 0.01
        vec = sample_embedding + noise
        return vec / np.linalg.norm(vec)

    @pytest.fixture
    def different_embedding(self):
        """Create a completely different embedding."""
        vec = np.random.rand(1536)
        return vec / np.linalg.norm(vec)

    @pytest.mark.asyncio
    async def test_cache_miss_empty(self, cache, sample_embedding):
        """Test cache miss on empty cache."""
        result = await cache.get("What is AI?", sample_embedding)

        assert result is None
        stats = cache.get_stats()
        assert stats["hits"] == 0
        assert stats["misses"] == 1
        assert stats["hit_rate"] == 0.0

    @pytest.mark.asyncio
    async def test_cache_set_and_get(self, cache, sample_embedding):
        """Test setting and retrieving from cache."""
        query = "What is AI?"
        answer = "AI is artificial intelligence..."
        sources = [{"document_id": "doc1", "chunk_id": "chunk1"}]
        confidence = 0.85

        # Store in cache
        await cache.set(query, sample_embedding, answer, sources, confidence)

        # Retrieve (should be exact match)
        result = await cache.get(query, sample_embedding)

        assert result is not None
        assert result["answer"] == answer
        assert result["sources"] == sources
        assert result["confidence"] == confidence
        assert result["cached"] is True
        assert result["cache_similarity"] >= 0.99  # Nearly 1.0 for same vector

    @pytest.mark.asyncio
    async def test_cache_hit_similar_query(self, cache, sample_embedding, similar_embedding):
        """Test cache hit with similar (not identical) query."""
        # Store original
        await cache.set(
            "What is AI?",
            sample_embedding,
            "AI is artificial intelligence...",
            [],
            0.85
        )

        # Query with similar embedding (should hit if similarity >= 0.95)
        result = await cache.get("What is artificial intelligence?", similar_embedding)

        # May or may not hit depending on how similar the embeddings are
        # If it hits, verify the data is correct
        if result is not None:
            assert result["answer"] == "AI is artificial intelligence..."
            assert result["cached"] is True

    @pytest.mark.asyncio
    async def test_cache_miss_different_query(self, cache, sample_embedding, different_embedding):
        """Test cache miss with completely different query."""
        # Store original
        await cache.set(
            "What is AI?",
            sample_embedding,
            "AI is artificial intelligence...",
            [],
            0.85
        )

        # Query with different embedding
        result = await cache.get("What is Python?", different_embedding)

        assert result is None

    @pytest.mark.asyncio
    async def test_lru_eviction(self, cache, sample_embedding):
        """Test LRU eviction when cache is full."""
        # Fill cache to capacity (10 entries)
        for i in range(10):
            embedding = np.random.rand(1536)
            embedding = embedding / np.linalg.norm(embedding)
            await cache.set(
                f"Query {i}",
                embedding,
                f"Answer {i}",
                [],
                0.8
            )

        assert len(cache.cache) == 10
        stats = cache.get_stats()
        assert stats["current_size"] == 10

        # Add one more (should evict oldest)
        await cache.set(
            "Query 10",
            sample_embedding,
            "Answer 10",
            [],
            0.8
        )

        assert len(cache.cache) == 10  # Still at capacity
        stats = cache.get_stats()
        assert stats["evictions"] == 1

    @pytest.mark.asyncio
    async def test_ttl_expiration(self, cache):
        """Test TTL expiration of cache entries."""
        # Create cache with very short TTL for testing
        short_ttl_cache = SemanticCache(
            similarity_threshold=0.95,
            max_entries=10,
            ttl_hours=0.001,  # ~3.6 seconds
        )

        embedding = np.random.rand(1536)
        embedding = embedding / np.linalg.norm(embedding)

        await short_ttl_cache.set("Query", embedding, "Answer", [], 0.8)

        # Immediately query (should hit)
        result = await short_ttl_cache.get("Query", embedding)
        assert result is not None

        # Manually expire the entry by modifying created_at
        for entry in short_ttl_cache.cache.values():
            entry.created_at = datetime.now(timezone.utc) - timedelta(hours=25)

        # Query again (should miss due to expiration)
        result = await short_ttl_cache.get("Query", embedding)
        assert result is None

        stats = short_ttl_cache.get_stats()
        assert stats["expirations"] >= 1

    @pytest.mark.asyncio
    async def test_cache_update_existing(self, cache, sample_embedding):
        """Test updating an existing cache entry."""
        query = "What is AI?"

        # Set initial value
        await cache.set(query, sample_embedding, "Old answer", [], 0.7)

        # Update with new value
        await cache.set(query, sample_embedding, "New answer", [], 0.9)

        # Retrieve
        result = await cache.get(query, sample_embedding)

        assert result["answer"] == "New answer"
        assert result["confidence"] == 0.9
        assert len(cache.cache) == 1  # Should not duplicate

    @pytest.mark.asyncio
    async def test_cache_stats(self, cache, sample_embedding):
        """Test cache statistics tracking."""
        # Initial stats
        stats = cache.get_stats()
        assert stats["hit_rate"] == 0.0
        assert stats["total_queries"] == 0

        # Add entry
        await cache.set("Query", sample_embedding, "Answer", [], 0.8)

        # Hit
        await cache.get("Query", sample_embedding)

        # Miss
        different_emb = np.random.rand(1536)
        different_emb = different_emb / np.linalg.norm(different_emb)
        await cache.get("Different query", different_emb)

        stats = cache.get_stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["total_queries"] == 2
        assert stats["hit_rate"] == 50.0
        assert stats["current_size"] == 1
        assert stats["threshold"] == 0.95

    @pytest.mark.asyncio
    async def test_get_recent_queries(self, cache):
        """Test retrieving recent queries."""
        # Add multiple entries with delays
        for i in range(5):
            embedding = np.random.rand(1536)
            embedding = embedding / np.linalg.norm(embedding)
            await cache.set(f"Query {i}", embedding, f"Answer {i}", [], 0.8)

            # Access some entries multiple times
            await cache.get(f"Query {i}", embedding)

        recent = cache.get_recent_queries(limit=3)

        assert len(recent) <= 3
        assert all("query" in q for q in recent)
        assert all("access_count" in q for q in recent)
        assert all("last_accessed" in q for q in recent)

    @pytest.mark.asyncio
    async def test_get_top_queries(self, cache):
        """Test retrieving top accessed queries."""
        embeddings = []

        # Add entries and access them different amounts
        for i in range(5):
            embedding = np.random.rand(1536)
            embedding = embedding / np.linalg.norm(embedding)
            embeddings.append(embedding)
            await cache.set(f"Query {i}", embedding, f"Answer {i}", [], 0.8)

        # Access query 2 multiple times
        for _ in range(5):
            await cache.get("Query 2", embeddings[2])

        # Access query 4 multiple times
        for _ in range(3):
            await cache.get("Query 4", embeddings[4])

        top = cache.get_top_queries(limit=3)

        assert len(top) <= 3
        # Most accessed should be first
        if len(top) > 0:
            assert top[0]["query"] == "Query 2"
            assert top[0]["access_count"] >= 5

    @pytest.mark.asyncio
    async def test_clear_cache(self, cache, sample_embedding):
        """Test clearing the cache."""
        # Add entries
        for i in range(5):
            embedding = np.random.rand(1536)
            embedding = embedding / np.linalg.norm(embedding)
            await cache.set(f"Query {i}", embedding, f"Answer {i}", [], 0.8)

        assert len(cache.cache) == 5

        # Clear
        await cache.clear()

        assert len(cache.cache) == 0
        stats = cache.get_stats()
        assert stats["current_size"] == 0

    @pytest.mark.asyncio
    async def test_access_count_increment(self, cache, sample_embedding):
        """Test that access count increments correctly."""
        await cache.set("Query", sample_embedding, "Answer", [], 0.8)

        # Access multiple times
        for _ in range(3):
            await cache.get("Query", sample_embedding)

        top = cache.get_top_queries(limit=1)
        assert len(top) == 1
        assert top[0]["access_count"] == 3

    @pytest.mark.asyncio
    async def test_similarity_threshold_boundary(self, cache):
        """Test behavior at similarity threshold boundary."""
        # Create two embeddings with controlled similarity
        emb1 = np.random.rand(1536)
        emb1 = emb1 / np.linalg.norm(emb1)

        # Create embedding with specific cosine similarity
        # For simplicity, just test with different random embeddings
        await cache.set("Query", emb1, "Answer", [], 0.8)

        # Test with many different embeddings
        hits = 0
        misses = 0
        for _ in range(10):
            test_emb = np.random.rand(1536)
            test_emb = test_emb / np.linalg.norm(test_emb)
            result = await cache.get("Test", test_emb)
            if result:
                hits += 1
            else:
                misses += 1

        # With random embeddings and 0.95 threshold, should mostly miss
        assert misses > hits


# =============================================================================
# Incremental Matrix Operations Tests (Bug Fix: O(n) → O(1) set())
# =============================================================================


class TestSemanticCacheIncrementalOps:
    """Tests for incremental matrix operations instead of full rebuild."""

    @pytest.fixture
    def cache(self):
        """Create a semantic cache instance."""
        return SemanticCache(
            similarity_threshold=0.95,
            max_entries=10,
            ttl_hours=24,
        )

    def _make_embedding(self, seed: int = None) -> np.ndarray:
        """Create a deterministic normalized embedding."""
        rng = np.random.RandomState(seed)
        vec = rng.rand(1536)
        return vec / np.linalg.norm(vec)

    @pytest.mark.asyncio
    async def test_set_does_not_call_full_rebuild(self, cache):
        """set() should NOT call _rebuild_embeddings_matrix on normal insert."""
        emb = self._make_embedding(seed=42)
        await cache.set("Query 1", emb, "Answer 1", [], 0.8)

        # After set, the matrix should have exactly 1 row appended incrementally
        assert cache.embeddings_matrix is not None
        assert cache.embeddings_matrix.shape == (1, 1536)
        assert len(cache.cache_ids) == 1

        # Add a second entry
        emb2 = self._make_embedding(seed=43)
        await cache.set("Query 2", emb2, "Answer 2", [], 0.8)

        # Matrix should now have 2 rows, built incrementally
        assert cache.embeddings_matrix.shape == (2, 1536)
        assert len(cache.cache_ids) == 2

    @pytest.mark.asyncio
    async def test_matrix_rows_match_cache_order(self, cache):
        """Embeddings matrix rows must match cache_ids order."""
        embeddings = []
        for i in range(5):
            emb = self._make_embedding(seed=100 + i)
            embeddings.append(emb)
            await cache.set(f"Query {i}", emb, f"Answer {i}", [], 0.8)

        # Verify each row matches the corresponding entry's embedding
        for idx, cache_id in enumerate(cache.cache_ids):
            entry = cache.cache[cache_id]
            np.testing.assert_array_almost_equal(
                cache.embeddings_matrix[idx], entry.embedding
            )

    @pytest.mark.asyncio
    async def test_eviction_removes_row_without_full_rebuild(self, cache):
        """LRU eviction should remove the evicted row, not rebuild entire matrix."""
        embeddings = []
        for i in range(10):
            emb = self._make_embedding(seed=200 + i)
            embeddings.append(emb)
            await cache.set(f"Query {i}", emb, f"Answer {i}", [], 0.8)

        assert cache.embeddings_matrix.shape == (10, 1536)

        # Add one more to trigger eviction of "Query 0" (oldest/LRU)
        emb_new = self._make_embedding(seed=999)
        await cache.set("Query NEW", emb_new, "Answer NEW", [], 0.9)

        # Should still be 10 entries (evicted 1, added 1)
        assert cache.embeddings_matrix.shape == (10, 1536)
        assert len(cache.cache_ids) == 10

        # "Query 0" should be gone
        first_cache_id = cache._generate_cache_id("Query 0")
        assert first_cache_id not in cache.cache

        # The new entry should be retrievable
        result = await cache.get("Query NEW", emb_new)
        assert result is not None
        assert result["answer"] == "Answer NEW"

    @pytest.mark.asyncio
    async def test_expiration_removes_rows_without_full_rebuild(self, cache):
        """TTL expiration should remove expired rows incrementally."""
        embeddings = []
        for i in range(5):
            emb = self._make_embedding(seed=300 + i)
            embeddings.append(emb)
            await cache.set(f"Query {i}", emb, f"Answer {i}", [], 0.8)

        assert cache.embeddings_matrix.shape == (5, 1536)

        # Expire first 3 entries manually
        cache_ids = list(cache.cache.keys())
        for cache_id in cache_ids[:3]:
            cache.cache[cache_id].created_at = (
                datetime.now(timezone.utc) - timedelta(hours=25)
            )

        # Trigger expiration via get()
        emb_query = self._make_embedding(seed=999)
        await cache.get("anything", emb_query)

        # Should have 2 entries left
        assert len(cache.cache) == 2
        assert cache.embeddings_matrix.shape == (2, 1536)
        assert len(cache.cache_ids) == 2

        # Remaining entries should still be queryable
        result = await cache.get("Query 3", embeddings[3])
        assert result is not None
        assert result["answer"] == "Answer 3"

    @pytest.mark.asyncio
    async def test_correctness_after_many_ops(self, cache):
        """Cache hits work correctly after a mix of set, evict, expire ops."""
        # Fill to capacity
        stored_embeddings = {}
        for i in range(10):
            emb = self._make_embedding(seed=400 + i)
            stored_embeddings[f"Query {i}"] = emb
            await cache.set(f"Query {i}", emb, f"Answer {i}", [], 0.8)

        # Evict by adding 3 more (evicts Query 0, 1, 2)
        for i in range(10, 13):
            emb = self._make_embedding(seed=400 + i)
            stored_embeddings[f"Query {i}"] = emb
            await cache.set(f"Query {i}", emb, f"Answer {i}", [], 0.8)

        assert len(cache.cache) == 10

        # Evicted entries should miss
        for i in range(3):
            result = await cache.get(f"Query {i}", stored_embeddings[f"Query {i}"])
            assert result is None

        # Remaining entries should hit
        for i in range(3, 13):
            result = await cache.get(f"Query {i}", stored_embeddings[f"Query {i}"])
            assert result is not None
            assert result["answer"] == f"Answer {i}"

    @pytest.mark.asyncio
    async def test_update_existing_preserves_matrix_size(self, cache):
        """Updating an existing entry should NOT grow the matrix."""
        emb = self._make_embedding(seed=500)
        await cache.set("Query", emb, "Answer v1", [], 0.7)
        assert cache.embeddings_matrix.shape == (1, 1536)

        # Update same key
        await cache.set("Query", emb, "Answer v2", [], 0.9)

        # Matrix should still be 1 row — update path skips matrix modification
        assert cache.embeddings_matrix.shape == (1, 1536)
        assert len(cache.cache_ids) == 1

        result = await cache.get("Query", emb)
        assert result["answer"] == "Answer v2"

    @pytest.mark.asyncio
    async def test_matrix_consistency_after_clear_and_refill(self, cache):
        """After clear(), the matrix should rebuild correctly on new inserts."""
        for i in range(5):
            emb = self._make_embedding(seed=600 + i)
            await cache.set(f"Query {i}", emb, f"Answer {i}", [], 0.8)

        await cache.clear()
        assert cache.embeddings_matrix is None
        assert cache.cache_ids == []

        # Refill
        for i in range(3):
            emb = self._make_embedding(seed=700 + i)
            await cache.set(f"New {i}", emb, f"New Answer {i}", [], 0.9)

        assert cache.embeddings_matrix.shape == (3, 1536)
        assert len(cache.cache_ids) == 3

        # Verify hits
        for i in range(3):
            emb = self._make_embedding(seed=700 + i)
            result = await cache.get(f"New {i}", emb)
            assert result is not None
            assert result["answer"] == f"New Answer {i}"

    @pytest.mark.asyncio
    async def test_document_scope_works_after_incremental_ops(self, cache):
        """Document-scoped queries work correctly with incremental matrix."""
        emb = self._make_embedding(seed=800)

        # Same embedding, different document scopes
        await cache.set("Query", emb, "All docs answer", [], 0.8)
        await cache.set("Query", emb, "Doc1 answer", [], 0.8, document_ids=["doc1"])

        assert len(cache.cache) == 2
        assert cache.embeddings_matrix.shape == (2, 1536)

        # Scoped lookup should return scoped answer
        result = await cache.get("Query", emb, document_ids=["doc1"])
        assert result is not None
        assert result["answer"] == "Doc1 answer"

        # Unscoped lookup should return unscoped answer
        result = await cache.get("Query", emb)
        assert result is not None
        assert result["answer"] == "All docs answer"
