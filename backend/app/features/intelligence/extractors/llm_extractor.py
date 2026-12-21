"""
LLM-based entity extractor.

Uses language models for extracting complex entities like:
- Person names
- Organization names
- Locations
- Custom entities
"""

import json
import re
from typing import List, Optional, Dict, Any

from app.features.intelligence.models import EntityType
from app.features.intelligence.extractors.base import IEntityExtractor, ExtractedEntityData
from app.platform.logging import get_logger
from app.platform.llm.protocol import Message

logger = get_logger(__name__)


class LLMEntityExtractor(IEntityExtractor):
    """LLM-based entity extraction for complex entities."""

    EXTRACTION_PROMPT = """Extract entities from the following text. Return a JSON object with these categories:

- persons: People's names (first name, last name, full names)
- organizations: Company names, organizations, institutions
- dates: Dates in any format
- money: Monetary amounts with currency
- locations: Addresses, places (generic)
- cities: City names
- countries: Country names
- products: Product names, items, objects
- events: Event names, conferences, meetings
- skills: Professional skills, technologies, capabilities
- languages: Human languages (English, Spanish, etc.)
- quantities: Measurements with units (e.g., 5 kg, 10 meters)
- emails: Email addresses
- phones: Phone numbers
- urls: Website URLs

IMPORTANT: If no entities are found, return an empty JSON object immediately: {{"persons": [], "organizations": [], ...}}.

For each entity found, provide:
- value: The exact text as it appears
- confidence: A score from 0.0 to 1.0 indicating certainty
- start: Approximate character position where entity starts (estimate)

Only include entities you are confident about (confidence >= 0.5).

Text to analyze:
{text}

Return valid JSON only, with this exact structure:
{{
    "persons": [{{"value": "...", "confidence": 0.95, "start": 0}}],
    "organizations": [],
    "dates": [],
    "money": [],
    "locations": [],
    "cities": [],
    "countries": [],
    "products": [],
    "events": [],
    "skills": [],
    "languages": [],
    "quantities": [],
    "emails": [],
    "phones": [],
    "urls": []
}}"""

    # Mapping from JSON keys to EntityType
    TYPE_MAPPING = {
        "persons": EntityType.PERSON,
        "organizations": EntityType.ORGANIZATION,
        "dates": EntityType.DATE,
        "money": EntityType.MONEY,
        "locations": EntityType.LOCATION,
        "cities": EntityType.CITY,
        "countries": EntityType.COUNTRY,
        "products": EntityType.PRODUCT,
        "events": EntityType.EVENT,
        "skills": EntityType.SKILL,
        "languages": EntityType.LANGUAGE,
        "quantities": EntityType.QUANTITY,
        "emails": EntityType.EMAIL,
        "phones": EntityType.PHONE,
        "urls": EntityType.URL,
    }

    # All entity types supported by this extractor
    SUPPORTED_TYPES = set(TYPE_MAPPING.values())

    def __init__(self, llm_provider: Optional[Any] = None):
        """
        Initialize the LLM entity extractor.

        Args:
            llm_provider: LLM provider for generating responses
        """
        self._llm_provider = llm_provider

    @property
    def extractor_type(self) -> str:
        return "llm"

    def supports_entity_type(self, entity_type: EntityType) -> bool:
        """Check if this extractor supports the given entity type."""
        return entity_type in self.SUPPORTED_TYPES

    async def extract(
        self,
        text: str,
        entity_types: Optional[List[EntityType]] = None,
        include_context: bool = True,
        context_window: int = 50,
    ) -> List[ExtractedEntityData]:
        """
        Extract entities from text using LLM.

        Args:
            text: The text to extract entities from
            entity_types: Specific entity types to extract (None = all)
            include_context: Whether to include surrounding context
            context_window: Characters of context around each entity

        Returns:
            List of extracted entity data
        """
        if not text:
            return []

        if not self._llm_provider:
            logger.warning("LLM provider not configured, returning empty results")
            return []

        # Prepare the prompt
        prompt = self.EXTRACTION_PROMPT.format(text=text[:4000])  # Limit text length

        try:
            # Call LLM with Message object
            llm_response = await self._llm_provider.generate([Message.user(prompt)])
            response = llm_response.content

            # Parse response
            entities = self._parse_response(
                response,
                text,
                entity_types,
                include_context,
                context_window,
            )

            logger.info(
                "llm_extraction_complete",
                entity_count=len(entities),
            )

            return entities

        except Exception as e:
            logger.error(
                "llm_extraction_failed",
                error=str(e),
                error_type=type(e).__name__,
            )
            return []

    def _parse_response(
        self,
        response: str,
        original_text: str,
        entity_types: Optional[List[EntityType]],
        include_context: bool,
        context_window: int,
    ) -> List[ExtractedEntityData]:
        """Parse LLM response into entity data."""
        try:
            # Try to extract JSON from response
            json_str = self._extract_json(response)
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.warning("Failed to parse LLM response as JSON", error=str(e))
            return []

        entities = []
        seen_values = set()

        # Filter to requested types
        types_to_process = entity_types or list(self.SUPPORTED_TYPES)
        types_set = set(types_to_process)

        for key, entity_type in self.TYPE_MAPPING.items():
            if entity_type not in types_set:
                continue

            items = data.get(key, [])
            if not isinstance(items, list):
                continue

            for item in items:
                if not isinstance(item, dict):
                    continue

                value = item.get("value", "").strip()
                if not value:
                    continue

                # Skip duplicates
                if (entity_type, value) in seen_values:
                    continue
                seen_values.add((entity_type, value))

                confidence = float(item.get("confidence", 0.8))
                start_pos = item.get("start")

                # Use fuzzy position detection for better accuracy
                start_pos = self._find_entity_position_fuzzy(
                    original_text,
                    value,
                    hint_position=start_pos
                )

                end_pos = None
                if start_pos is not None and start_pos >= 0:
                    end_pos = start_pos + len(value)

                # Get context
                context = None
                if include_context and start_pos is not None and start_pos >= 0:
                    context_start = max(0, start_pos - context_window)
                    context_end = min(len(original_text), end_pos + context_window)
                    context = original_text[context_start:context_end].strip()

                # Normalize value
                normalized = self._normalize_value(entity_type, value)

                entities.append(ExtractedEntityData(
                    entity_type=entity_type,
                    value=value,
                    normalized_value=normalized,
                    confidence=confidence,
                    start_position=start_pos if start_pos is not None and start_pos >= 0 else None,
                    end_position=end_pos,
                    context=context,
                ))

        return entities

    def _extract_json(self, response: str) -> str:
        """Extract JSON from LLM response, handling markdown code blocks."""
        # Try to find JSON in code block
        if "```json" in response:
            start = response.find("```json") + 7
            end = response.find("```", start)
            if end > start:
                return response[start:end].strip()

        if "```" in response:
            start = response.find("```") + 3
            end = response.find("```", start)
            if end > start:
                return response[start:end].strip()

        # Try to find JSON object directly
        start = response.find("{")
        end = response.rfind("}") + 1
        if start >= 0 and end > start:
            return response[start:end]

        return response

    def _find_entity_position_fuzzy(
        self,
        text: str,
        value: str,
        hint_position: Optional[int] = None
    ) -> Optional[int]:
        """
        Find entity position using fuzzy matching to handle OCR errors and duplicates.

        Strategy:
        1. Use LLM hint if provided and valid
        2. Try exact case-sensitive match
        3. Try case-insensitive match
        4. Try fuzzy match (for OCR errors)
        5. Return closest match to hint position if multiple occurrences
        """
        # Strategy 1: Use hint if close enough
        if hint_position is not None and 0 <= hint_position < len(text):
            # Check if value is actually near the hint position
            snippet_start = max(0, hint_position - 10)
            snippet_end = min(len(text), hint_position + len(value) + 10)
            snippet = text[snippet_start:snippet_end]

            if value in snippet:
                # Adjust position relative to snippet
                local_pos = snippet.find(value)
                return snippet_start + local_pos
            elif value.lower() in snippet.lower():
                # Case-insensitive match near hint
                local_pos = snippet.lower().find(value.lower())
                return snippet_start + local_pos

        # Strategy 2: Exact match
        exact_pos = text.find(value)
        if exact_pos >= 0:
            # If multiple occurrences, find closest to hint
            if hint_position is not None and text.count(value) > 1:
                all_positions = [m.start() for m in re.finditer(re.escape(value), text)]
                return min(all_positions, key=lambda p: abs(p - hint_position))
            return exact_pos

        # Strategy 3: Case-insensitive
        lower_text = text.lower()
        lower_value = value.lower()
        case_insensitive_pos = lower_text.find(lower_value)
        if case_insensitive_pos >= 0:
            # If multiple occurrences, find closest to hint
            if hint_position is not None and lower_text.count(lower_value) > 1:
                all_positions = [
                    m.start() for m in re.finditer(re.escape(lower_value), lower_text)
                ]
                return min(all_positions, key=lambda p: abs(p - hint_position))
            return case_insensitive_pos

        # Strategy 4: Fuzzy match (for OCR errors, typos)
        # Only try fuzzy match for reasonably sized values
        if len(value) >= 3:
            best_ratio = 0.0
            best_pos = None
            window_size = len(value) + 2  # Allow for small variations

            # Slide window through text
            for i in range(0, len(text) - len(value) + 1, max(1, len(value) // 4)):
                snippet = text[i:i + window_size]

                # Use simple character-based similarity
                ratio = self._calculate_similarity(value.lower(), snippet.lower())

                if ratio > best_ratio and ratio > 0.80:  # 80% similarity threshold
                    best_ratio = ratio
                    best_pos = i

            if best_pos is not None:
                logger.debug(
                    "fuzzy_match_found",
                    value=value,
                    position=best_pos,
                    similarity=round(best_ratio, 2),
                )
                return best_pos

        # No match found
        logger.warning(
            "entity_position_not_found",
            value=value[:50],  # Truncate for logging
            hint_position=hint_position,
        )
        return None

    def _calculate_similarity(self, str1: str, str2: str) -> float:
        """
        Calculate character-level similarity between two strings.

        Uses a simple character overlap ratio (fast alternative to Levenshtein).
        """
        if not str1 or not str2:
            return 0.0

        # For short strings, require exact match
        if len(str1) < 4:
            return 1.0 if str1 == str2 else 0.0

        # Count matching characters in order
        matches = 0
        j = 0

        for i, char in enumerate(str1):
            if j < len(str2):
                # Look for char in remaining str2
                try:
                    pos = str2[j:].index(char)
                    matches += 1
                    j += pos + 1
                except ValueError:
                    pass

        # Calculate ratio
        ratio = matches / max(len(str1), len(str2))
        return ratio

    def _normalize_value(self, entity_type: EntityType, value: str) -> Optional[str]:
        """Normalize entity value based on type."""
        if entity_type == EntityType.EMAIL:
            return value.lower()

        elif entity_type == EntityType.PERSON:
            # Capitalize names
            return " ".join(word.capitalize() for word in value.split())

        elif entity_type == EntityType.ORGANIZATION:
            # Keep as-is for organizations
            return value

        elif entity_type == EntityType.LOCATION:
            # Capitalize location names
            return " ".join(word.capitalize() for word in value.split())

        elif entity_type in (EntityType.CITY, EntityType.COUNTRY, EntityType.EVENT, EntityType.LANGUAGE):
            # Capitalize these types
            return " ".join(word.capitalize() for word in value.split())

        elif entity_type == EntityType.SKILL:
            # Skills often have specific casing (e.g. Python, SQL), but title case is a safe default
            return value

        return None
