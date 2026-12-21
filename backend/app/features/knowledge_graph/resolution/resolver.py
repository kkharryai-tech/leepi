"""Entity resolver — orchestrates 3-tier resolution chain.

Resolution order: exact hash (Tier 1) → RapidFuzz Jaro-Winkler (Tier 2)
→ embedding cosine similarity (Tier 3). Short-circuits on first match.
"""

from typing import Optional

from app.features.knowledge_graph.resolution.embedding_matcher import (
    EmbeddingMatcher,
)
from app.features.knowledge_graph.resolution.exact_matcher import (
    ExactMatcher,
)
from app.features.knowledge_graph.resolution.fuzzy_matcher import (
    FuzzyMatcher,
)
from app.platform.logging import get_logger

logger = get_logger(__name__)


class EntityResolver:
    """3-tier entity resolution: exact → fuzzy → embedding.

    Attributes:
        _exact: Tier 1 exact matcher.
        _fuzzy: Tier 2 fuzzy matcher.
        _embedding: Tier 3 embedding matcher.
    """

    def __init__(
        self,
        embedding_service: object,
        fuzzy_threshold: float = 0.85,
        embedding_threshold: float = 0.90,
    ) -> None:
        self._exact = ExactMatcher()
        self._fuzzy = FuzzyMatcher(threshold=fuzzy_threshold)
        self._embedding = EmbeddingMatcher(
            embedding_service=embedding_service,
            threshold=embedding_threshold,
        )

    async def resolve(
        self, name: str, entity_type: str, existing: list
    ) -> Optional[str]:
        """Resolve an entity name against existing entities.

        Tries exact match first, then fuzzy, then embedding similarity.
        Short-circuits on first match.

        Args:
            name: Entity name to resolve.
            entity_type: Entity type for matching.
            existing: List of existing entity objects.

        Returns:
            Entity ID if matched, None if no match found.
        """
        if not name or not existing:
            return None

        # Tier 1: Exact match
        result = self._exact.match(name, entity_type, existing)
        if result is not None:
            return result

        # Tier 2: Fuzzy match
        result = self._fuzzy.match(name, entity_type, existing)
        if result is not None:
            return result

        # Tier 3: Embedding similarity
        result = await self._embedding.match(name, entity_type, existing)
        return result

    async def preload_embeddings(self, existing: list) -> None:
        """Pre-embed existing entities for batch resolution.

        Call before a loop of resolve() calls to avoid re-embedding
        all existing entities on every match() call. Reduces API calls
        from N×(M+1) to M+N.

        Args:
            existing: List of existing entity objects.
        """
        await self._embedding.preload(existing)

    def clear_embeddings(self) -> None:
        """Clear the embedding cache after batch resolution."""
        self._embedding.clear()

    def resolve_tiers_1_2(
        self, name: str, entity_type: str, existing: list
    ) -> Optional[str]:
        """Tier 1+2 only — sync, no embedding API calls.

        Args:
            name: Entity name to resolve.
            entity_type: Entity type for matching.
            existing: List of existing entity objects.

        Returns:
            Entity ID if matched, None if no match at Tier 1 or 2.
        """
        if not name or not existing:
            return None

        # Tier 1: Exact match
        result = self._exact.match(name, entity_type, existing)
        if result is not None:
            return result

        # Tier 2: Fuzzy match
        return self._fuzzy.match(name, entity_type, existing)

    async def resolve_tier_3_batch(
        self, failures: list[dict], existing: list
    ) -> dict[tuple[str, str], Optional[str]]:
        """Lazy type-filtered Tier 3 for Tier 1+2 failures.

        Groups failures by entity_type, embeds only same-type existing
        entities per group, then matches.

        Args:
            failures: List of dicts with 'name' and 'type' keys.
            existing: List of existing entity objects.

        Returns:
            Dict mapping (name, type) to resolved entity ID or None.
        """
        if not failures:
            return {}

        from collections import defaultdict

        by_type: dict[str, list[dict]] = defaultdict(list)
        for f in failures:
            by_type[f["type"]].append(f)

        results: dict[tuple[str, str], Optional[str]] = {}
        for entity_type, entities in by_type.items():
            await self._embedding.lazy_embed_for_type(entity_type, existing)
            for entity in entities:
                result = await self._embedding.match(
                    entity["name"], entity_type, existing
                )
                results[(entity["name"], entity["type"])] = result

        return results

    async def resolve_batch(
        self, entities: list[dict], existing: list
    ) -> dict[str, Optional[str]]:
        """Resolve a batch of entities against existing entities.

        Args:
            entities: List of dicts with 'name' and 'entity_type' keys.
            existing: List of existing entity objects.

        Returns:
            Dict mapping entity name to resolved ID (or None for new).
        """
        mapping: dict[str, Optional[str]] = {}

        for entity in entities:
            name = entity["name"]
            entity_type = entity["entity_type"]
            resolved_id = await self.resolve(name, entity_type, existing)
            mapping[name] = resolved_id

        return mapping
