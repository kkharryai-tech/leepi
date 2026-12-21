"""Tier 3: Embedding cosine similarity for entity resolution.

Uses pre-computed embeddings for semantic matching. Only called when
exact and fuzzy matching both fail (~10% hit rate).

Performance: preload() embeds existing entities ONCE and caches them.
Subsequent match() calls only embed the single query entity name,
reducing API calls from N×(M+1) to M+N.
"""

import math
from typing import Optional

from app.platform.logging import get_logger

logger = get_logger(__name__)

_PRELOAD_BATCH_SIZE = 500


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        Cosine similarity in [-1, 1].
    """
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class EmbeddingMatcher:
    """Cosine similarity matching using embedding service.

    Supports two modes:
    1. Cached: call preload(existing) first, then match() uses cache.
    2. Legacy: match() embeds query + existing in one batch (no preload).
    """

    def __init__(
        self,
        embedding_service: object,
        threshold: float = 0.90,
    ) -> None:
        self._embedding_service = embedding_service
        self._threshold = threshold
        self._cache: dict[str, list[float]] = {}

    async def preload(self, existing: list) -> None:
        """Pre-embed all existing entity names into cache.

        Call once before a batch of match() calls. Embeds in chunks
        of 500 to stay within API batch limits.

        Args:
            existing: List of existing entity objects with canonical_name.
        """
        self._cache = {}
        if not existing:
            return

        names = [
            e.canonical_name for e in existing
            if e.canonical_name
        ]
        if not names:
            return

        for i in range(0, len(names), _PRELOAD_BATCH_SIZE):
            batch = names[i:i + _PRELOAD_BATCH_SIZE]
            try:
                embeddings = await self._embedding_service.embed_batch(batch)
                for name, emb in zip(batch, embeddings):
                    self._cache[name] = emb
            except Exception as e:
                logger.warning(
                    f"embedding_preload_batch_failed batch_start={i} error={e}"
                )

    def clear(self) -> None:
        """Clear the embedding cache."""
        self._cache = {}

    async def lazy_embed_for_type(
        self, entity_type: str, existing: list
    ) -> None:
        """Embed only existing entities of the given type, skipping cached.

        Called lazily per entity_type when Tier 1+2 failures need Tier 3.
        Only embeds the type-filtered subset that isn't already cached.

        Args:
            entity_type: Entity type to filter by.
            existing: List of existing entity objects.
        """
        same_type = [
            e for e in existing
            if e.entity_type == entity_type
            and e.canonical_name
            and e.canonical_name not in self._cache
        ]
        if not same_type:
            return

        names = [e.canonical_name for e in same_type]
        for i in range(0, len(names), _PRELOAD_BATCH_SIZE):
            batch = names[i:i + _PRELOAD_BATCH_SIZE]
            try:
                embeddings = await self._embedding_service.embed_batch(batch)
                for name, emb in zip(batch, embeddings):
                    self._cache[name] = emb
            except Exception as e:
                logger.warning(
                    f"lazy_embed_batch_failed type={entity_type} error={e}"
                )

    async def match(
        self, name: str, entity_type: str, existing: list
    ) -> Optional[str]:
        """Find semantic match via embedding cosine similarity.

        Filters existing entities by entity_type before comparing.
        If preload() or lazy_embed_for_type() was called, uses cached
        embeddings and only embeds the query name (1 API call).
        Otherwise falls back to embedding query + type-filtered existing.

        Args:
            name: Entity name to match.
            entity_type: Entity type for filtering.
            existing: List of existing entity objects.

        Returns:
            Entity ID of best match above threshold, None otherwise.
        """
        if not name or not existing:
            return None

        same_type = [e for e in existing if e.entity_type == entity_type]
        if not same_type:
            return None

        try:
            if self._cache:
                return await self._match_cached(name, same_type)
            return await self._match_uncached(name, same_type)
        except Exception as e:
            logger.warning(
                f"embedding_resolution_failed name={name} error={e}"
            )
            return None

    async def _match_cached(
        self, name: str, existing: list
    ) -> Optional[str]:
        """Match using preloaded cache — only embeds the query name."""
        query_embeddings = await self._embedding_service.embed_batch([name])
        query_embedding = query_embeddings[0]

        best_score = 0.0
        best_id = None

        for entity in existing:
            cached = self._cache.get(entity.canonical_name)
            if cached is None:
                continue
            score = _cosine_similarity(query_embedding, cached)
            if score > best_score:
                best_score = score
                best_id = entity.id

        if best_score >= self._threshold:
            return best_id
        return None

    async def _match_uncached(
        self, name: str, existing: list
    ) -> Optional[str]:
        """Legacy path — embeds query + all existing in one batch."""
        all_names = [name]
        for entity in existing:
            all_names.append(entity.canonical_name)

        embeddings = await self._embedding_service.embed_batch(all_names)

        query_embedding = embeddings[0]
        best_score = 0.0
        best_id = None

        for i, entity in enumerate(existing):
            entity_embedding = embeddings[i + 1]
            score = _cosine_similarity(query_embedding, entity_embedding)
            if score > best_score:
                best_score = score
                best_id = entity.id

        if best_score >= self._threshold:
            return best_id
        return None
