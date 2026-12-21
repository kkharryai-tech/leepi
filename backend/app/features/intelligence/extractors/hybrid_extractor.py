"""
Hybrid entity extractor.

Combines fast regex extraction for patterns, LLM for complex entities,
and spaCy NER as a reliable fallback when LLM fails.
"""

from typing import List, Optional, Dict, Any
import asyncio

from app.features.intelligence.models import EntityType
from app.features.intelligence.extractors.base import IEntityExtractor, ExtractedEntityData
from app.features.intelligence.extractors.llm_extractor import LLMEntityExtractor
from app.features.intelligence.extractors.regex_extractor import RegexEntityExtractor
from app.platform.logging import get_logger

logger = get_logger(__name__)


class HybridEntityExtractor(IEntityExtractor):
    """Hybrid entity extraction combining regex, LLM, and spaCy with deduplication."""

    def __init__(
        self,
        llm_provider: Optional[Any] = None,
        regex_extractor: Optional[RegexEntityExtractor] = None,
        llm_extractor: Optional[LLMEntityExtractor] = None,
        spacy_extractor: Optional[Any] = None,
    ):
        """
        Initialize the hybrid extractor.

        Args:
            llm_provider: LLM provider for complex entity extraction
            regex_extractor: Regex-based extractor for patterns
            llm_extractor: LLM-based extractor
            spacy_extractor: spaCy NER extractor (fallback when LLM fails)
        """
        self._regex_extractor = regex_extractor or RegexEntityExtractor()
        self._llm_extractor = llm_extractor or LLMEntityExtractor(llm_provider)
        self._spacy_extractor = spacy_extractor  # Lazy-loaded fallback

    @property
    def extractor_type(self) -> str:
        return "hybrid"

    def supports_entity_type(self, entity_type: EntityType) -> bool:
        """Check if either extractor supports the given entity type."""
        return (
            self._regex_extractor.supports_entity_type(entity_type) or
            self._llm_extractor.supports_entity_type(entity_type)
        )

    async def extract(
        self,
        text: str,
        entity_types: Optional[List[EntityType]] = None,
        include_context: bool = True,
        context_window: int = 50,
    ) -> List[ExtractedEntityData]:
        """
        Extract entities using regex, LLM, and spaCy (fallback) in parallel.

        Strategy:
        1. Run regex for pattern-based entities (fast, reliable)
        2. Run LLM for complex entities (slower, high quality)
        3. If LLM fails or returns empty, use spaCy as fallback
        4. Deduplicate results intelligently
        """
        if not text:
            return []

        # Determine which types to send to which extractor
        all_types = entity_types or list(EntityType)

        regex_types = [t for t in all_types if self._regex_extractor.supports_entity_type(t)]
        llm_types = [t for t in all_types if self._llm_extractor.supports_entity_type(t) and t not in regex_types]

        logger.info(
            "hybrid_extraction_started",
            regex_types=[t.value for t in regex_types],
            llm_types=[t.value for t in llm_types],
        )

        # Run extractors in parallel with error handling
        tasks = []
        if regex_types:
            tasks.append(("regex", self._regex_extractor.extract(
                text, regex_types, include_context, context_window
            )))

        if llm_types:
            tasks.append(("llm", self._extract_with_llm_fallback(
                text, llm_types, include_context, context_window
            )))

        # Gather results with exception handling
        results = await asyncio.gather(
            *[task[1] for task in tasks],
            return_exceptions=True
        )

        # Process results
        all_entities = []
        for i, result in enumerate(results):
            extractor_type = tasks[i][0] if i < len(tasks) else "unknown"

            if isinstance(result, Exception):
                logger.error(
                    "extractor_failed",
                    extractor=extractor_type,
                    error=str(result),
                )
                continue

            if isinstance(result, list):
                all_entities.extend(result)

        # Deduplicate entities intelligently
        deduplicated_entities = self._deduplicate_entities(all_entities)

        logger.info(
            "hybrid_extraction_complete",
            total_entities=len(all_entities),
            deduplicated_entities=len(deduplicated_entities),
            duplicates_removed=len(all_entities) - len(deduplicated_entities),
        )

        return deduplicated_entities

    async def _extract_with_llm_fallback(
        self,
        text: str,
        entity_types: List[EntityType],
        include_context: bool,
        context_window: int,
    ) -> List[ExtractedEntityData]:
        """
        Try LLM extraction, fall back to spaCy if LLM fails or returns empty.

        This prevents catastrophic failures when LLM is unavailable.
        """
        try:
            # Try LLM extraction
            llm_results = await self._llm_extractor.extract(
                text, entity_types, include_context, context_window
            )

            if llm_results:
                logger.info(
                    "llm_extraction_success",
                    entity_count=len(llm_results),
                )
                return llm_results

            logger.warning(
                "llm_extraction_empty",
                message="LLM returned no entities, falling back to spaCy",
            )

        except Exception as e:
            logger.error(
                "llm_extraction_failed",
                error=str(e),
                message="Falling back to spaCy NER",
            )

        # Fallback to spaCy
        if self._spacy_extractor:
            try:
                spacy_results = await self._spacy_extractor.extract(
                    text, entity_types, include_context, context_window
                )
                logger.info(
                    "spacy_fallback_success",
                    entity_count=len(spacy_results),
                )
                return spacy_results
            except Exception as e:
                logger.error(
                    "spacy_fallback_failed",
                    error=str(e),
                )
        else:
            logger.warning(
                "spacy_not_available",
                message="spaCy extractor not configured, no fallback available",
            )

        # Last resort: return empty
        return []

    def _deduplicate_entities(
        self,
        entities: List[ExtractedEntityData]
    ) -> List[ExtractedEntityData]:
        """
        Smart deduplication of entities from multiple extractors.

        Strategy:
        1. Exact match (type + value) → Keep highest confidence
        2. Overlapping positions (same type) → Keep longest span
        3. Case-insensitive match → Keep highest confidence
        """
        if not entities:
            return []

        # Sort by confidence (descending) to prioritize high-confidence extractions
        sorted_entities = sorted(entities, key=lambda e: e.confidence, reverse=True)

        deduplicated = []
        seen_keys = set()  # (type, normalized_value)

        for entity in sorted_entities:
            # Create deduplication key
            # Use normalized value if available, otherwise lowercase original
            key_value = (entity.normalized_value or entity.value).lower()
            key = (entity.entity_type, key_value)

            # Check if we've already seen this exact entity
            if key in seen_keys:
                continue

            # Check for overlapping positions (same entity type)
            if self._has_overlap(entity, deduplicated):
                continue

            # Add to deduplicated list
            seen_keys.add(key)
            deduplicated.append(entity)

        return deduplicated

    def _has_overlap(
        self,
        entity: ExtractedEntityData,
        existing: List[ExtractedEntityData]
    ) -> bool:
        """
        Check if entity overlaps with any existing entity of the same type.

        Returns True if there's significant overlap (> 50% of either span).
        """
        if entity.start_position is None or entity.end_position is None:
            return False

        entity_length = entity.end_position - entity.start_position

        for ex in existing:
            # Only check overlap for same entity type
            if ex.entity_type != entity.entity_type:
                continue

            if ex.start_position is None or ex.end_position is None:
                continue

            # Calculate overlap
            overlap_start = max(entity.start_position, ex.start_position)
            overlap_end = min(entity.end_position, ex.end_position)

            if overlap_start < overlap_end:
                overlap_length = overlap_end - overlap_start
                ex_length = ex.end_position - ex.start_position

                # Check if overlap is significant (> 50% of either span)
                if (overlap_length / entity_length > 0.5 or
                    overlap_length / ex_length > 0.5):
                    logger.debug(
                        "entity_overlap_detected",
                        entity_value=entity.value,
                        existing_value=ex.value,
                        overlap_percent=round(overlap_length / entity_length * 100, 2),
                    )
                    return True

        return False
