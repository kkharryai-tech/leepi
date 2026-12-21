"""
Regex-based entity extractor.

Fast extraction for pattern-based entities like:
- Email addresses
- Phone numbers
- URLs
- Dates (common formats)
- Money amounts
"""

import re
from typing import List, Optional, Dict, Any
from datetime import datetime

from app.features.intelligence.models import EntityType
from app.features.intelligence.extractors.base import IEntityExtractor, ExtractedEntityData
from app.platform.logging import get_logger

logger = get_logger(__name__)


class RegexEntityExtractor(IEntityExtractor):
    """Fast regex-based entity extraction for pattern entities."""

    # Regex patterns for various entity types
    PATTERNS = {
        EntityType.EMAIL: re.compile(
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            re.IGNORECASE
        ),
        EntityType.PHONE: re.compile(
            r'''
            (?:
                (?:\+\d{1,3}[-.\s]?)?  # Optional country code
                (?:\(?\d{3}\)?[-.\s]?)  # Area code
                \d{3}[-.\s]?\d{4}       # Main number
            )
            ''',
            re.VERBOSE
        ),
        EntityType.URL: re.compile(
            r'https?://(?:www\.)?[-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}'
            r'\b(?:[-a-zA-Z0-9()@:%_\+.~#?&//=]*)',
            re.IGNORECASE
        ),
        EntityType.MONEY: re.compile(
            r'''
            (?:
                [$€£¥]                           # Currency symbol
                \s?                               # Optional space
                \d{1,3}(?:,\d{3})*(?:\.\d{2})?   # Amount with commas
            |
                \d{1,3}(?:,\d{3})*(?:\.\d{2})?   # Amount first
                \s?                               # Optional space
                (?:USD|EUR|GBP|JPY|dollars?|euros?|pounds?)  # Currency name
            )
            ''',
            re.VERBOSE | re.IGNORECASE
        ),
        EntityType.DATE: re.compile(
            r'''
            (?:
                # MM/DD/YYYY or DD/MM/YYYY
                \d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}
            |
                # Month DD, YYYY
                (?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|
                Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|
                Nov(?:ember)?|Dec(?:ember)?)
                \s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}
            |
                # DD Month YYYY
                \d{1,2}(?:st|nd|rd|th)?\s+
                (?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|
                Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|
                Nov(?:ember)?|Dec(?:ember)?)
                ,?\s+\d{4}
            |
                # YYYY-MM-DD (ISO format)
                \d{4}[/\-]\d{2}[/\-]\d{2}
            )
            ''',
            re.VERBOSE | re.IGNORECASE
        ),
    }

    # Supported entity types
    SUPPORTED_TYPES = {
        EntityType.EMAIL,
        EntityType.PHONE,
        EntityType.URL,
        EntityType.MONEY,
        EntityType.DATE,
    }

    @property
    def extractor_type(self) -> str:
        return "regex"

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
        Extract pattern-based entities from text using regex.

        Args:
            text: The text to extract entities from
            entity_types: Specific entity types to extract (None = all supported)
            include_context: Whether to include surrounding context
            context_window: Characters of context around each entity

        Returns:
            List of extracted entity data
        """
        if not text:
            return []

        # Determine which types to extract
        types_to_extract = entity_types or list(self.SUPPORTED_TYPES)
        types_to_extract = [t for t in types_to_extract if t in self.SUPPORTED_TYPES]

        entities = []
        seen_values = set()  # Deduplicate

        for entity_type in types_to_extract:
            pattern = self.PATTERNS.get(entity_type)
            if not pattern:
                continue

            for match in pattern.finditer(text):
                value = match.group().strip()

                # Skip duplicates
                if (entity_type, value) in seen_values:
                    continue
                seen_values.add((entity_type, value))

                start_pos = match.start()
                end_pos = match.end()

                # Get context
                context = None
                if include_context:
                    context_start = max(0, start_pos - context_window)
                    context_end = min(len(text), end_pos + context_window)
                    context = text[context_start:context_end].strip()

                # Normalize value
                normalized = self._normalize_value(entity_type, value)

                entities.append(ExtractedEntityData(
                    entity_type=entity_type,
                    value=value,
                    normalized_value=normalized,
                    confidence=0.95,  # High confidence for regex matches
                    start_position=start_pos,
                    end_position=end_pos,
                    context=context,
                ))

        logger.info(
            "regex_extraction_complete",
            entity_count=len(entities),
            types_extracted=[t.value for t in types_to_extract],
        )

        return entities

    def _normalize_value(self, entity_type: EntityType, value: str) -> Optional[str]:
        """Normalize entity value to standard format."""
        if entity_type == EntityType.EMAIL:
            return value.lower()

        elif entity_type == EntityType.PHONE:
            # Remove non-digits
            digits = re.sub(r'\D', '', value)
            if len(digits) == 10:
                return f"+1{digits}"
            elif len(digits) == 11 and digits[0] == '1':
                return f"+{digits}"
            return digits

        elif entity_type == EntityType.DATE:
            # Try to parse and normalize to ISO format
            return self._normalize_date(value)

        elif entity_type == EntityType.MONEY:
            # Extract currency and amount
            return self._normalize_money(value)

        return None

    def _normalize_date(self, value: str) -> Optional[str]:
        """Normalize date to ISO format (YYYY-MM-DD)."""
        date_formats = [
            "%m/%d/%Y", "%d/%m/%Y", "%m-%d-%Y", "%d-%m-%Y",
            "%B %d, %Y", "%B %d %Y", "%d %B %Y", "%d %B, %Y",
            "%b %d, %Y", "%b %d %Y", "%d %b %Y", "%d %b, %Y",
            "%Y-%m-%d", "%Y/%m/%d",
        ]

        # Remove ordinal suffixes
        clean_value = re.sub(r'(\d)(st|nd|rd|th)', r'\1', value)

        for fmt in date_formats:
            try:
                dt = datetime.strptime(clean_value, fmt)
                return dt.strftime("%Y-%m-%d")
            except ValueError:
                continue

        return None

    def _normalize_money(self, value: str) -> Optional[str]:
        """Normalize money to standard format."""
        # Extract currency symbol/name
        currency = "USD"  # Default
        if "€" in value or "eur" in value.lower():
            currency = "EUR"
        elif "£" in value or "pound" in value.lower() or "gbp" in value.lower():
            currency = "GBP"
        elif "¥" in value or "yen" in value.lower() or "jpy" in value.lower():
            currency = "JPY"

        # Extract amount
        amount_match = re.search(r'[\d,]+(?:\.\d{2})?', value)
        if amount_match:
            amount = amount_match.group().replace(',', '')
            return f"{currency} {amount}"

        return None
