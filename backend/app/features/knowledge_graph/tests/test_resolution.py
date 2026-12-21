"""Tests for entity resolution — 3-tier matching chain.

Tests exact match (Tier 1), fuzzy match (Tier 2, RapidFuzz),
embedding similarity (Tier 3), resolution order, and batch operations.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from app.features.knowledge_graph.resolution.resolver import EntityResolver


@pytest.fixture
def existing_entities():
    """Mock existing entities for resolution matching."""
    e1 = MagicMock()
    e1.id = str(uuid4())
    e1.canonical_name = "Acme Corp"
    e1.entity_type = "ORGANIZATION"
    e1.aliases = ["Acme", "Acme Corporation"]

    e2 = MagicMock()
    e2.id = str(uuid4())
    e2.canonical_name = "John Smith"
    e2.entity_type = "PERSON"
    e2.aliases = ["J. Smith", "John D. Smith"]

    e3 = MagicMock()
    e3.id = str(uuid4())
    e3.canonical_name = "New York"
    e3.entity_type = "LOCATION"
    e3.aliases = ["NYC", "New York City"]

    return [e1, e2, e3]


@pytest.fixture
def mock_embedding_service():
    """Mock embedding service for Tier 3 resolution."""
    service = AsyncMock()

    async def mock_embed(texts):
        embeddings = []
        for i, t in enumerate(texts):
            if "acme" in t.lower():
                embeddings.append([0.9, 0.1, 0.0] * 128)
            elif "john" in t.lower() or "smith" in t.lower():
                embeddings.append([0.1, 0.9, 0.0] * 128)
            elif "new york" in t.lower() or "nyc" in t.lower():
                embeddings.append([0.0, 0.0, 0.9] * 128)
            else:
                # Unique embedding per unknown text to avoid false matches
                base = [0.0] * 384
                base[i % 384] = 1.0
                embeddings.append(base)
        return embeddings

    service.embed_batch = AsyncMock(side_effect=mock_embed)
    return service


@pytest.fixture
def resolver(mock_embedding_service):
    """EntityResolver with configurable thresholds."""
    return EntityResolver(
        embedding_service=mock_embedding_service,
        fuzzy_threshold=0.85,
        embedding_threshold=0.90,
    )


# --- Exact match (Tier 1) ---


class TestExactMatch:
    """Tests for exact name/alias matching."""

    def test_exact_match_does_not_cross_types(self, resolver):
        """Entity with same name but different type must NOT match."""
        apple_org = MagicMock()
        apple_org.id = str(uuid4())
        apple_org.canonical_name = "Apple"
        apple_org.entity_type = "ORGANIZATION"
        apple_org.aliases = []

        result = resolver.resolve_tiers_1_2("Apple", "PERSON", [apple_org])
        assert result is None

    def test_exact_match_same_type_resolves(self, resolver):
        """Entity with same name and same type matches."""
        apple_org = MagicMock()
        apple_org.id = "org-apple-1"
        apple_org.canonical_name = "Apple"
        apple_org.entity_type = "ORGANIZATION"
        apple_org.aliases = []

        result = resolver.resolve_tiers_1_2("Apple", "ORGANIZATION", [apple_org])
        assert result == "org-apple-1"

    def test_exact_alias_match_does_not_cross_types(self, resolver):
        """Alias match with wrong type must NOT match."""
        entity = MagicMock()
        entity.id = str(uuid4())
        entity.canonical_name = "International Business Machines"
        entity.entity_type = "ORGANIZATION"
        entity.aliases = ["IBM"]

        result = resolver.resolve_tiers_1_2("IBM", "PERSON", [entity])
        assert result is None

    @pytest.mark.asyncio
    async def test_resolve_exact_match_on_canonical_name(
        self, resolver, existing_entities
    ):
        """Exact match on canonical name returns entity."""
        result = await resolver.resolve(
            "Acme Corp", "ORGANIZATION", existing_entities
        )
        assert result == existing_entities[0].id

    @pytest.mark.asyncio
    async def test_resolve_exact_match_on_alias(
        self, resolver, existing_entities
    ):
        """Exact match on alias returns entity."""
        result = await resolver.resolve(
            "NYC", "LOCATION", existing_entities
        )
        assert result == existing_entities[2].id

    @pytest.mark.asyncio
    async def test_resolve_exact_match_is_case_insensitive(
        self, resolver, existing_entities
    ):
        """Exact match ignores case."""
        result = await resolver.resolve(
            "acme corp", "ORGANIZATION", existing_entities
        )
        assert result == existing_entities[0].id

    @pytest.mark.asyncio
    async def test_resolve_exact_match_returns_matched_entity_id(
        self, resolver, existing_entities
    ):
        """Returns the UUID of the matched entity."""
        result = await resolver.resolve(
            "John Smith", "PERSON", existing_entities
        )
        assert result is not None
        assert isinstance(result, str)


# --- Fuzzy match (Tier 2) ---


class TestFuzzyMatch:
    """Tests for RapidFuzz Jaro-Winkler matching."""

    def test_fuzzy_match_does_not_cross_types(self, resolver):
        """'John Smth' ORGANIZATION must NOT fuzzy-match 'John Smith' PERSON."""
        person = MagicMock()
        person.id = "person-john-1"
        person.canonical_name = "John Smith"
        person.entity_type = "PERSON"
        person.aliases = []

        # "John Smth" has 0.94 fuzzy score with "John Smith" — above 0.85
        result = resolver.resolve_tiers_1_2("John Smth", "ORGANIZATION", [person])
        assert result is None

    def test_fuzzy_match_same_type_resolves(self, resolver):
        """'John Smth' PERSON fuzzy-matches 'John Smith' PERSON."""
        person = MagicMock()
        person.id = "person-john-1"
        person.canonical_name = "John Smith"
        person.entity_type = "PERSON"
        person.aliases = []

        result = resolver.resolve_tiers_1_2("John Smth", "PERSON", [person])
        assert result == "person-john-1"

    @pytest.mark.asyncio
    async def test_resolve_fuzzy_match_above_threshold(
        self, resolver, existing_entities
    ):
        """Fuzzy match above threshold returns entity."""
        # "Acme Corporation" is an alias, "Acme Corporaton" is a typo (close)
        result = await resolver.resolve(
            "Acme Corporaton", "ORGANIZATION", existing_entities
        )
        assert result == existing_entities[0].id

    @pytest.mark.asyncio
    async def test_resolve_fuzzy_match_below_threshold(
        self, resolver, existing_entities
    ):
        """Fuzzy match below threshold returns None (falls through)."""
        result = await resolver.resolve(
            "Xyz International", "ORGANIZATION", existing_entities
        )
        # No exact or fuzzy match — falls through to embedding tier
        # But embedding won't match either with mock service
        assert result is None

    @pytest.mark.asyncio
    async def test_resolve_fuzzy_match_checks_aliases_too(
        self, resolver, existing_entities
    ):
        """Fuzzy matching also checks entity aliases."""
        # "J. Smithe" is close to alias "J. Smith"
        result = await resolver.resolve(
            "J. Smithe", "PERSON", existing_entities
        )
        assert result == existing_entities[1].id

    @pytest.mark.asyncio
    async def test_resolve_fuzzy_threshold_is_configurable(
        self, mock_embedding_service, existing_entities
    ):
        """Fuzzy threshold can be adjusted."""
        strict_resolver = EntityResolver(
            embedding_service=mock_embedding_service,
            fuzzy_threshold=0.99,
            embedding_threshold=1.01,
        )
        # With fuzzy threshold 0.99, typos won't match
        # Embedding threshold >1.0 ensures no embedding match either
        result = await strict_resolver.resolve(
            "Acme Corporaton", "ORGANIZATION", existing_entities
        )
        assert result is None


# --- Embedding similarity (Tier 3) ---


class TestEmbeddingMatch:
    """Tests for cosine similarity matching."""

    @pytest.mark.asyncio
    async def test_resolve_embedding_match_above_threshold(
        self, existing_entities
    ):
        """Embedding match above threshold returns entity."""
        service = AsyncMock()

        async def mock_embed(texts):
            # Same embedding for "Acme" and "Acme Corp" → cosine=1.0
            return [[1.0, 0.0, 0.0]] * len(texts)

        service.embed_batch = AsyncMock(side_effect=mock_embed)
        resolver = EntityResolver(
            embedding_service=service,
            fuzzy_threshold=0.99,
            embedding_threshold=0.90,
        )

        result = await resolver.resolve(
            "Acme Industries", "ORGANIZATION", existing_entities
        )
        assert result == existing_entities[0].id

    @pytest.mark.asyncio
    async def test_resolve_embedding_match_below_threshold(
        self, existing_entities
    ):
        """Embedding match below threshold returns None."""
        service = AsyncMock()

        async def mock_embed(texts):
            # Orthogonal embeddings → cosine similarity ≈ 0
            embeddings = []
            for i, t in enumerate(texts):
                vec = [0.0] * max(len(texts), 10)
                vec[i] = 1.0
                embeddings.append(vec)
            return embeddings

        service.embed_batch = AsyncMock(side_effect=mock_embed)
        resolver = EntityResolver(
            embedding_service=service,
            fuzzy_threshold=1.01,
            embedding_threshold=0.99,
        )

        result = await resolver.resolve(
            "Completely Different", "ORGANIZATION", existing_entities
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_resolve_embedding_called_only_when_exact_and_fuzzy_fail(
        self, resolver, existing_entities, mock_embedding_service
    ):
        """Embedding service not called for exact matches."""
        await resolver.resolve(
            "Acme Corp", "ORGANIZATION", existing_entities
        )
        # Exact match found — embedding service should NOT be called
        mock_embedding_service.embed_batch.assert_not_called()


# --- Resolution order ---


class TestResolutionOrder:
    """Tests for the exact → fuzzy → embedding resolution chain."""

    @pytest.mark.asyncio
    async def test_resolve_tries_exact_first(
        self, resolver, existing_entities, mock_embedding_service
    ):
        """Exact match short-circuits — no fuzzy or embedding needed."""
        result = await resolver.resolve(
            "Acme Corp", "ORGANIZATION", existing_entities
        )
        assert result == existing_entities[0].id
        mock_embedding_service.embed_batch.assert_not_called()

    @pytest.mark.asyncio
    async def test_resolve_returns_none_when_all_fail(
        self, resolver, existing_entities
    ):
        """Returns None when no tier matches."""
        result = await resolver.resolve(
            "Completely Unknown Entity", "UNKNOWN_TYPE", existing_entities
        )
        assert result is None


# --- Batch resolution ---


class TestBatchResolution:
    """Tests for batch entity resolution."""

    @pytest.mark.asyncio
    async def test_resolve_batch_handles_mixed_matches_and_new(
        self, resolver, existing_entities
    ):
        """Batch resolves some entities as matches, others as new."""
        entities = [
            {"name": "Acme Corp", "entity_type": "ORGANIZATION"},
            {"name": "Brand New Entity", "entity_type": "OTHER"},
        ]
        mapping = await resolver.resolve_batch(entities, existing_entities)

        # First should match, second should not
        assert mapping["Acme Corp"] == existing_entities[0].id
        assert mapping["Brand New Entity"] is None

    @pytest.mark.asyncio
    async def test_resolve_batch_returns_mapping(
        self, resolver, existing_entities
    ):
        """Returns dict mapping entity name to resolved UUID or None."""
        entities = [
            {"name": "John Smith", "entity_type": "PERSON"},
        ]
        mapping = await resolver.resolve_batch(entities, existing_entities)

        assert isinstance(mapping, dict)
        assert "John Smith" in mapping


# --- Edge cases ---


class TestEdgeCases:
    """Tests for edge cases in resolution."""

    @pytest.mark.asyncio
    async def test_resolve_empty_name_returns_none(
        self, resolver, existing_entities
    ):
        """Empty name returns None."""
        result = await resolver.resolve(
            "", "PERSON", existing_entities
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_resolve_against_empty_existing_list(self, resolver):
        """No existing entities means no match possible."""
        result = await resolver.resolve("Acme Corp", "ORGANIZATION", [])
        assert result is None

    @pytest.mark.asyncio
    async def test_resolve_handles_special_characters(
        self, resolver, existing_entities
    ):
        """Special characters in names don't cause errors."""
        result = await resolver.resolve(
            "Acme Corp (US)", "ORGANIZATION", existing_entities
        )
        # May or may not match depending on fuzzy threshold
        assert result is None or result == existing_entities[0].id

    @pytest.mark.asyncio
    async def test_resolve_handles_embedding_service_failure(
        self, existing_entities
    ):
        """Embedding failure degrades gracefully to None."""
        service = AsyncMock()
        service.embed_batch = AsyncMock(side_effect=Exception("API error"))
        resolver = EntityResolver(
            embedding_service=service,
            fuzzy_threshold=0.99,
            embedding_threshold=0.90,
        )

        result = await resolver.resolve(
            "Unknown Corp", "ORGANIZATION", existing_entities
        )
        assert result is None


# --- Tier 1+2 only resolution ---


class TestResolveTiers12:
    """Tests for resolve_tiers_1_2() — sync, no embedding calls."""

    def test_resolve_tiers_1_2_exact_match(
        self, resolver, existing_entities
    ):
        """Exact match returns entity ID."""
        result = resolver.resolve_tiers_1_2(
            "Acme Corp", "ORGANIZATION", existing_entities
        )
        assert result == existing_entities[0].id

    def test_resolve_tiers_1_2_fuzzy_match(
        self, resolver, existing_entities
    ):
        """Fuzzy match returns entity ID."""
        result = resolver.resolve_tiers_1_2(
            "Acme Corporaton", "ORGANIZATION", existing_entities
        )
        assert result == existing_entities[0].id

    def test_resolve_tiers_1_2_no_match_returns_none(
        self, resolver, existing_entities, mock_embedding_service
    ):
        """Returns None when no exact/fuzzy match, does NOT call embeddings."""
        result = resolver.resolve_tiers_1_2(
            "Completely Unknown Entity", "UNKNOWN_TYPE", existing_entities
        )
        assert result is None
        mock_embedding_service.embed_batch.assert_not_called()

    def test_resolve_tiers_1_2_empty_name_returns_none(
        self, resolver, existing_entities
    ):
        """Empty name returns None."""
        result = resolver.resolve_tiers_1_2("", "PERSON", existing_entities)
        assert result is None

    def test_resolve_tiers_1_2_empty_existing_returns_none(self, resolver):
        """No existing entities returns None."""
        result = resolver.resolve_tiers_1_2("Acme", "ORGANIZATION", [])
        assert result is None


# --- Batch Tier 3 resolution ---


class TestResolveTier3Batch:
    """Tests for resolve_tier_3_batch() — lazy type-filtered embedding."""

    @pytest.mark.asyncio
    async def test_resolve_tier_3_batch_groups_by_type(
        self, resolver, existing_entities, mock_embedding_service
    ):
        """Groups failures by entity_type, calls lazy_embed_for_type per type."""
        failures = [
            {"name": "Acme Industries", "type": "ORGANIZATION"},
            {"name": "Unknown Person", "type": "PERSON"},
        ]
        results = await resolver.resolve_tier_3_batch(failures, existing_entities)

        # Should return a dict with entries for both failures
        assert ("Acme Industries", "ORGANIZATION") in results
        assert ("Unknown Person", "PERSON") in results

    @pytest.mark.asyncio
    async def test_resolve_tier_3_batch_empty_failures(
        self, resolver, existing_entities, mock_embedding_service
    ):
        """Empty failures list returns empty dict, no API calls."""
        results = await resolver.resolve_tier_3_batch([], existing_entities)

        assert results == {}
        mock_embedding_service.embed_batch.assert_not_called()

    @pytest.mark.asyncio
    async def test_resolve_tier_3_batch_returns_match_ids(
        self, existing_entities
    ):
        """Returns resolved entity IDs for matches above threshold."""
        service = AsyncMock()

        async def mock_embed(texts):
            # Same embedding for everything → cosine=1.0
            return [[1.0, 0.0, 0.0]] * len(texts)

        service.embed_batch = AsyncMock(side_effect=mock_embed)
        resolver = EntityResolver(
            embedding_service=service,
            fuzzy_threshold=0.99,
            embedding_threshold=0.90,
        )

        failures = [{"name": "Acme Industries", "type": "ORGANIZATION"}]
        results = await resolver.resolve_tier_3_batch(failures, existing_entities)

        assert results[("Acme Industries", "ORGANIZATION")] == existing_entities[0].id
