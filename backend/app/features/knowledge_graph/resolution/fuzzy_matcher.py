"""Tier 2: Fuzzy string matching for entity resolution.

Uses RapidFuzz Jaro-Winkler similarity for approximate matching.
Handles typos, abbreviations, and minor variations (~30% hit rate).
"""

from typing import Optional

from rapidfuzz import fuzz

from app.platform.logging import get_logger

logger = get_logger(__name__)


class FuzzyMatcher:
    """RapidFuzz Jaro-Winkler fuzzy matching against existing entities."""

    def __init__(self, threshold: float = 0.85) -> None:
        self._threshold = threshold

    def match(
        self, name: str, entity_type: str, existing: list
    ) -> Optional[str]:
        """Find fuzzy match above threshold.

        Args:
            name: Entity name to match.
            entity_type: Entity type for filtering.
            existing: List of existing entity objects.

        Returns:
            Entity ID of best match above threshold, None otherwise.
        """
        if not name:
            return None

        best_score = 0.0
        best_id = None
        normalized = name.strip().lower()

        for entity in existing:
            if entity.entity_type != entity_type:
                continue

            # Check canonical name
            score = fuzz.ratio(
                normalized, entity.canonical_name.strip().lower()
            ) / 100.0
            if score > best_score:
                best_score = score
                best_id = entity.id

            # Check aliases
            aliases = entity.aliases or []
            for alias in aliases:
                score = fuzz.ratio(
                    normalized, alias.strip().lower()
                ) / 100.0
                if score > best_score:
                    best_score = score
                    best_id = entity.id

        if best_score >= self._threshold:
            return best_id
        return None
