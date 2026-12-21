"""Tier 1: Exact name matching for entity resolution.

Normalized case-insensitive hash lookup. Checks canonical names and aliases.
Fastest tier (~60% hit rate).
"""

from typing import Optional

from app.platform.logging import get_logger

logger = get_logger(__name__)


class ExactMatcher:
    """Case-insensitive exact name matching against existing entities."""

    def match(
        self, name: str, entity_type: str, existing: list
    ) -> Optional[str]:
        """Find exact match by canonical name or alias.

        Args:
            name: Entity name to match.
            entity_type: Entity type for filtering.
            existing: List of existing entity objects.

        Returns:
            Entity ID if matched, None otherwise.
        """
        if not name:
            return None

        normalized = name.strip().lower()

        for entity in existing:
            if entity.entity_type != entity_type:
                continue

            # Match canonical name
            if entity.canonical_name.strip().lower() == normalized:
                return entity.id

            # Match aliases
            aliases = entity.aliases or []
            for alias in aliases:
                if alias.strip().lower() == normalized:
                    return entity.id

        return None
