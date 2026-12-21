"""
Base protocol for entity extractors.
"""

from typing import List, Optional, Protocol, runtime_checkable
from dataclasses import dataclass

from app.features.intelligence.models import EntityType


@dataclass
class ExtractedEntityData:
    """Data for an extracted entity before persistence."""

    entity_type: EntityType
    value: str
    confidence: float
    normalized_value: Optional[str] = None
    start_position: Optional[int] = None
    end_position: Optional[int] = None
    context: Optional[str] = None
    metadata: Optional[dict] = None


@runtime_checkable
class IEntityExtractor(Protocol):
    """Protocol for entity extraction implementations."""

    async def extract(
        self,
        text: str,
        entity_types: Optional[List[EntityType]] = None,
        include_context: bool = True,
        context_window: int = 50,
    ) -> List[ExtractedEntityData]:
        """
        Extract entities from text.

        Args:
            text: The text to extract entities from
            entity_types: Specific entity types to extract (None = all)
            include_context: Whether to include surrounding context
            context_window: Characters of context around each entity

        Returns:
            List of extracted entity data
        """
        ...

    @property
    def extractor_type(self) -> str:
        """Return the type identifier for this extractor."""
        ...

    def supports_entity_type(self, entity_type: EntityType) -> bool:
        """Check if this extractor supports the given entity type."""
        ...
