"""Tests for EmbeddingMatcher — preload cache + cached match.

Verifies that preload() embeds existing entities once, match() uses cached
embeddings instead of re-embedding all existing entities per call, and
clear() resets the cache.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from app.features.knowledge_graph.resolution.embedding_matcher import (
    EmbeddingMatcher,
)


@pytest.fixture
def mock_embedding_service():
    """Mock embedding service tracking call counts."""
    service = AsyncMock()

    async def mock_embed(texts):
        embeddings = []
        for t in texts:
            if "acme" in t.lower():
                embeddings.append([0.9, 0.1, 0.0] * 128)
            elif "john" in t.lower():
                embeddings.append([0.1, 0.9, 0.0] * 128)
            elif "new york" in t.lower():
                embeddings.append([0.0, 0.0, 0.9] * 128)
            else:
                # Unique per-text embedding
                import hashlib
                h = int(hashlib.md5(t.encode()).hexdigest()[:8], 16)
                vec = [0.0] * 384
                vec[h % 384] = 1.0
                embeddings.append(vec)
        return embeddings

    service.embed_batch = AsyncMock(side_effect=mock_embed)
    return service


@pytest.fixture
def existing_entities():
    """3 mock existing entities."""
    entities = []
    for name, etype in [
        ("Acme Corp", "ORGANIZATION"),
        ("John Smith", "PERSON"),
        ("New York", "LOCATION"),
    ]:
        e = MagicMock()
        e.id = str(uuid4())
        e.canonical_name = name
        e.entity_type = etype
        return_val = entities.append(e)
    return entities


@pytest.fixture
def matcher(mock_embedding_service):
    """EmbeddingMatcher with mock service."""
    return EmbeddingMatcher(
        embedding_service=mock_embedding_service,
        threshold=0.90,
    )


class TestPreload:
    """Tests for preload() — pre-embedding existing entities."""

    @pytest.mark.asyncio
    async def test_preload_embeds_existing_entities(
        self, matcher, mock_embedding_service, existing_entities
    ):
        """preload() calls embed_batch with existing entity names."""
        await matcher.preload(existing_entities)
        mock_embedding_service.embed_batch.assert_called()
        # Should have embedded the 3 existing entity names
        call_args = mock_embedding_service.embed_batch.call_args_list
        all_texts = []
        for call in call_args:
            all_texts.extend(call[0][0])
        assert "Acme Corp" in all_texts
        assert "John Smith" in all_texts
        assert "New York" in all_texts

    @pytest.mark.asyncio
    async def test_preload_populates_cache(
        self, matcher, existing_entities
    ):
        """preload() populates the internal cache dict."""
        await matcher.preload(existing_entities)
        assert hasattr(matcher, "_cache")
        assert len(matcher._cache) == 3
        assert "Acme Corp" in matcher._cache
        assert "John Smith" in matcher._cache
        assert "New York" in matcher._cache

    @pytest.mark.asyncio
    async def test_preload_empty_list_creates_empty_cache(self, matcher):
        """preload with empty existing list creates empty cache."""
        await matcher.preload([])
        assert matcher._cache == {}

    @pytest.mark.asyncio
    async def test_preload_filters_none_canonical_names(
        self, matcher, mock_embedding_service
    ):
        """preload() skips entities with None canonical_name."""
        e1 = MagicMock()
        e1.canonical_name = "Valid Name"
        e2 = MagicMock()
        e2.canonical_name = None
        e3 = MagicMock()
        e3.canonical_name = ""

        await matcher.preload([e1, e2, e3])
        call_args = mock_embedding_service.embed_batch.call_args[0][0]
        assert "Valid Name" in call_args
        assert None not in call_args
        assert "" not in call_args

    @pytest.mark.asyncio
    async def test_preload_batches_large_entity_sets(
        self, matcher, mock_embedding_service
    ):
        """preload() chunks >500 entities into multiple embed_batch calls."""
        # Create 1200 entities
        entities = []
        for i in range(1200):
            e = MagicMock()
            e.canonical_name = f"Entity {i}"
            e.entity_type = "THING"
            entities.append(e)

        await matcher.preload(entities)
        # Should make 3 calls: 500 + 500 + 200
        assert mock_embedding_service.embed_batch.call_count == 3
        assert len(matcher._cache) == 1200


class TestClear:
    """Tests for clear() — resetting the embedding cache."""

    @pytest.mark.asyncio
    async def test_clear_empties_cache(
        self, matcher, existing_entities
    ):
        """clear() removes all cached embeddings."""
        await matcher.preload(existing_entities)
        assert len(matcher._cache) == 3
        matcher.clear()
        assert matcher._cache == {}


class TestCachedMatch:
    """Tests for match() using preloaded cache."""

    @pytest.mark.asyncio
    async def test_match_uses_cache_instead_of_reembedding(
        self, matcher, mock_embedding_service, existing_entities
    ):
        """After preload, match() only embeds the query entity name."""
        await matcher.preload(existing_entities)
        mock_embedding_service.embed_batch.reset_mock()

        await matcher.match("Acme Industries", "ORGANIZATION", existing_entities)

        # Should only embed the query name, not all existing
        assert mock_embedding_service.embed_batch.call_count == 1
        call_texts = mock_embedding_service.embed_batch.call_args[0][0]
        assert len(call_texts) == 1
        assert call_texts[0] == "Acme Industries"

    @pytest.mark.asyncio
    async def test_match_falls_back_to_full_embed_without_preload(
        self, matcher, mock_embedding_service, existing_entities
    ):
        """Without preload, match() embeds query + type-filtered existing (legacy path)."""
        await matcher.match("Acme Industries", "ORGANIZATION", existing_entities)

        # Should embed query + same-type existing names (only Acme Corp is ORGANIZATION)
        call_texts = mock_embedding_service.embed_batch.call_args[0][0]
        assert len(call_texts) == 2  # 1 query + 1 ORGANIZATION

    @pytest.mark.asyncio
    async def test_match_returns_best_above_threshold(
        self, existing_entities
    ):
        """match() returns entity ID when similarity >= threshold."""
        service = AsyncMock()

        async def mock_embed(texts):
            return [[1.0, 0.0, 0.0]] * len(texts)

        service.embed_batch = AsyncMock(side_effect=mock_embed)
        m = EmbeddingMatcher(embedding_service=service, threshold=0.90)

        # Preload with identical embeddings
        await m.preload(existing_entities)
        result = await m.match("Acme Industries", "ORGANIZATION", existing_entities)
        assert result is not None

    @pytest.mark.asyncio
    async def test_match_returns_none_below_threshold(
        self, existing_entities
    ):
        """match() returns None when all similarities < threshold."""
        service = AsyncMock()
        preload_done = [False]

        async def mock_embed(texts):
            embeddings = []
            if not preload_done[0]:
                # Preload: existing entities get vectors in one subspace
                for i, t in enumerate(texts):
                    vec = [0.0] * 10
                    vec[i % 3] = 1.0  # indices 0, 1, 2
                    embeddings.append(vec)
                preload_done[0] = True
            else:
                # Query: completely orthogonal vector
                for t in texts:
                    vec = [0.0] * 10
                    vec[9] = 1.0  # index 9 — orthogonal to 0,1,2
                    embeddings.append(vec)
            return embeddings

        service.embed_batch = AsyncMock(side_effect=mock_embed)
        m = EmbeddingMatcher(embedding_service=service, threshold=0.99)

        await m.preload(existing_entities)
        result = await m.match("Completely Different", "OTHER", existing_entities)
        assert result is None

    @pytest.mark.asyncio
    async def test_match_handles_embedding_error_gracefully(
        self, existing_entities
    ):
        """match() returns None on embedding service failure."""
        service = AsyncMock()
        service.embed_batch = AsyncMock(side_effect=Exception("API error: 400"))
        m = EmbeddingMatcher(embedding_service=service, threshold=0.90)

        result = await m.match("Test", "THING", existing_entities)
        assert result is None

    @pytest.mark.asyncio
    async def test_match_empty_name_returns_none(self, matcher, existing_entities):
        """Empty name returns None without calling embeddings."""
        result = await matcher.match("", "THING", existing_entities)
        assert result is None

    @pytest.mark.asyncio
    async def test_match_empty_existing_returns_none(self, matcher):
        """Empty existing list returns None."""
        result = await matcher.match("Test", "THING", [])
        assert result is None


class TestLazyEmbedForType:
    """Tests for lazy_embed_for_type() — type-filtered embedding."""

    @pytest.mark.asyncio
    async def test_lazy_embed_for_type_only_embeds_matching_type(
        self, matcher, mock_embedding_service, existing_entities
    ):
        """Only embeds entities of the requested type, not all."""
        await matcher.lazy_embed_for_type("PERSON", existing_entities)

        # Should only embed "John Smith" (the PERSON), not Acme Corp or New York
        assert mock_embedding_service.embed_batch.call_count == 1
        call_texts = mock_embedding_service.embed_batch.call_args[0][0]
        assert call_texts == ["John Smith"]
        assert len(matcher._cache) == 1
        assert "John Smith" in matcher._cache

    @pytest.mark.asyncio
    async def test_lazy_embed_for_type_skips_already_cached(
        self, matcher, mock_embedding_service
    ):
        """Entities already in cache are not re-embedded."""
        # Pre-populate cache with one PERSON
        matcher._cache["Alice"] = [1.0, 0.0, 0.0]

        entities = []
        for name, etype in [("Alice", "PERSON"), ("Bob", "PERSON"), ("Carol", "PERSON")]:
            e = MagicMock()
            e.id = str(uuid4())
            e.canonical_name = name
            e.entity_type = etype
            entities.append(e)

        await matcher.lazy_embed_for_type("PERSON", entities)

        # Should only embed Bob and Carol (Alice is cached)
        call_texts = mock_embedding_service.embed_batch.call_args[0][0]
        assert "Alice" not in call_texts
        assert "Bob" in call_texts
        assert "Carol" in call_texts
        # Cache should now have all 3
        assert len(matcher._cache) == 3

    @pytest.mark.asyncio
    async def test_lazy_embed_for_type_no_matching_type_skips(
        self, matcher, mock_embedding_service, existing_entities
    ):
        """No entities of requested type → no API call."""
        await matcher.lazy_embed_for_type("DRUG", existing_entities)

        mock_embedding_service.embed_batch.assert_not_called()
        assert len(matcher._cache) == 0


class TestTypeFilteredMatch:
    """Tests for type-filtered match() behavior."""

    @pytest.mark.asyncio
    async def test_match_filters_by_entity_type(
        self, mock_embedding_service, existing_entities
    ):
        """match() only compares against entities of the same type."""
        service = AsyncMock()

        async def mock_embed(texts):
            # All embeddings identical → cosine=1.0
            return [[1.0, 0.0, 0.0]] * len(texts)

        service.embed_batch = AsyncMock(side_effect=mock_embed)
        m = EmbeddingMatcher(embedding_service=service, threshold=0.90)

        # Preload all 3 entities
        await m.preload(existing_entities)
        service.embed_batch.reset_mock()

        # Match with type=PERSON — should only compare against John Smith
        result = await m.match("Jon Smith", "PERSON", existing_entities)

        # Should return John Smith's ID (PERSON), not Acme Corp (ORG)
        assert result == existing_entities[1].id

    @pytest.mark.asyncio
    async def test_match_returns_none_when_no_entities_of_type(
        self, matcher, mock_embedding_service, existing_entities
    ):
        """Returns None without embedding when no entities match the type."""
        result = await matcher.match("Some Drug", "DRUG", existing_entities)

        assert result is None
        mock_embedding_service.embed_batch.assert_not_called()
