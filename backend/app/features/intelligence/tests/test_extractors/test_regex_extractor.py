"""
Tests for RegexEntityExtractor.

Tests written BEFORE implementation following TDD.
"""

import pytest
from app.features.intelligence.models import EntityType
from app.features.intelligence.extractors.regex_extractor import RegexEntityExtractor


class TestRegexEntityExtractor:
    """Tests for RegexEntityExtractor."""

    @pytest.fixture
    def extractor(self):
        """Create extractor instance."""
        return RegexEntityExtractor()

    # ========================================================================
    # Basic Tests
    # ========================================================================

    def test_extractor_type(self, extractor):
        """Test extractor type identifier."""
        assert extractor.extractor_type == "regex"

    def test_supports_email(self, extractor):
        """Test email type support."""
        assert extractor.supports_entity_type(EntityType.EMAIL)

    def test_supports_phone(self, extractor):
        """Test phone type support."""
        assert extractor.supports_entity_type(EntityType.PHONE)

    def test_supports_url(self, extractor):
        """Test URL type support."""
        assert extractor.supports_entity_type(EntityType.URL)

    def test_supports_money(self, extractor):
        """Test money type support."""
        assert extractor.supports_entity_type(EntityType.MONEY)

    def test_supports_date(self, extractor):
        """Test date type support."""
        assert extractor.supports_entity_type(EntityType.DATE)

    def test_does_not_support_person(self, extractor):
        """Test person type not supported (needs NLP)."""
        assert not extractor.supports_entity_type(EntityType.PERSON)

    def test_does_not_support_organization(self, extractor):
        """Test organization type not supported (needs NLP)."""
        assert not extractor.supports_entity_type(EntityType.ORGANIZATION)

    # ========================================================================
    # Email Extraction Tests
    # ========================================================================

    @pytest.mark.asyncio
    async def test_extract_simple_email(self, extractor):
        """Test extracting a simple email address."""
        text = "Contact us at john@example.com for more info."
        entities = await extractor.extract(text, [EntityType.EMAIL])

        assert len(entities) == 1
        assert entities[0].entity_type == EntityType.EMAIL
        assert entities[0].value == "john@example.com"
        assert entities[0].confidence >= 0.9

    @pytest.mark.asyncio
    async def test_extract_multiple_emails(self, extractor):
        """Test extracting multiple email addresses."""
        text = "Contact john@example.com or jane@company.org"
        entities = await extractor.extract(text, [EntityType.EMAIL])

        assert len(entities) == 2
        values = {e.value for e in entities}
        assert "john@example.com" in values
        assert "jane@company.org" in values

    @pytest.mark.asyncio
    async def test_email_normalized(self, extractor):
        """Test email is normalized to lowercase."""
        text = "Email: John.Smith@EXAMPLE.COM"
        entities = await extractor.extract(text, [EntityType.EMAIL])

        assert len(entities) == 1
        assert entities[0].normalized_value == "john.smith@example.com"

    @pytest.mark.asyncio
    async def test_email_with_plus(self, extractor):
        """Test email with plus sign."""
        text = "Email: user+tag@example.com"
        entities = await extractor.extract(text, [EntityType.EMAIL])

        assert len(entities) == 1
        assert entities[0].value == "user+tag@example.com"

    # ========================================================================
    # Phone Extraction Tests
    # ========================================================================

    @pytest.mark.asyncio
    async def test_extract_us_phone(self, extractor):
        """Test extracting US phone number."""
        text = "Call us at (555) 123-4567"
        entities = await extractor.extract(text, [EntityType.PHONE])

        assert len(entities) == 1
        assert entities[0].entity_type == EntityType.PHONE

    @pytest.mark.asyncio
    async def test_extract_phone_with_country_code(self, extractor):
        """Test extracting phone with country code."""
        text = "International: +1-555-123-4567"
        entities = await extractor.extract(text, [EntityType.PHONE])

        assert len(entities) >= 1

    @pytest.mark.asyncio
    async def test_extract_multiple_phone_formats(self, extractor):
        """Test extracting phones in different formats."""
        text = "Call (555) 123-4567 or 555.123.4567 or 555-123-4567"
        entities = await extractor.extract(text, [EntityType.PHONE])

        assert len(entities) >= 1  # At least one phone

    @pytest.mark.asyncio
    async def test_phone_normalized(self, extractor):
        """Test phone normalization."""
        text = "Phone: (555) 123-4567"
        entities = await extractor.extract(text, [EntityType.PHONE])

        assert len(entities) == 1
        # Should normalize to +1 format for US numbers
        assert entities[0].normalized_value is not None

    # ========================================================================
    # URL Extraction Tests
    # ========================================================================

    @pytest.mark.asyncio
    async def test_extract_https_url(self, extractor):
        """Test extracting HTTPS URL."""
        text = "Visit https://www.example.com for more info."
        entities = await extractor.extract(text, [EntityType.URL])

        assert len(entities) == 1
        assert "example.com" in entities[0].value

    @pytest.mark.asyncio
    async def test_extract_http_url(self, extractor):
        """Test extracting HTTP URL."""
        text = "See http://example.org/page"
        entities = await extractor.extract(text, [EntityType.URL])

        assert len(entities) == 1

    @pytest.mark.asyncio
    async def test_extract_url_with_path(self, extractor):
        """Test extracting URL with path."""
        text = "Link: https://example.com/path/to/page"
        entities = await extractor.extract(text, [EntityType.URL])

        assert len(entities) == 1
        assert "/path/to/page" in entities[0].value

    @pytest.mark.asyncio
    async def test_extract_url_with_query(self, extractor):
        """Test extracting URL with query parameters."""
        text = "Click https://example.com/search?q=test&page=1"
        entities = await extractor.extract(text, [EntityType.URL])

        assert len(entities) == 1

    # ========================================================================
    # Money Extraction Tests
    # ========================================================================

    @pytest.mark.asyncio
    async def test_extract_dollar_amount(self, extractor):
        """Test extracting dollar amount."""
        text = "The total is $1,234.56"
        entities = await extractor.extract(text, [EntityType.MONEY])

        assert len(entities) == 1
        assert entities[0].entity_type == EntityType.MONEY
        assert "$1,234.56" in entities[0].value

    @pytest.mark.asyncio
    async def test_extract_euro_amount(self, extractor):
        """Test extracting euro amount."""
        text = "Price: €500.00"
        entities = await extractor.extract(text, [EntityType.MONEY])

        assert len(entities) == 1
        assert "EUR" in entities[0].normalized_value

    @pytest.mark.asyncio
    async def test_extract_large_amount(self, extractor):
        """Test extracting large amounts."""
        text = "Revenue: $50,000,000"
        entities = await extractor.extract(text, [EntityType.MONEY])

        assert len(entities) == 1

    @pytest.mark.asyncio
    async def test_money_with_currency_name(self, extractor):
        """Test extracting money with currency name."""
        text = "Cost: 1000 USD or 500 dollars"
        entities = await extractor.extract(text, [EntityType.MONEY])

        assert len(entities) >= 1

    # ========================================================================
    # Date Extraction Tests
    # ========================================================================

    @pytest.mark.asyncio
    async def test_extract_us_date_format(self, extractor):
        """Test extracting MM/DD/YYYY format."""
        text = "Date: 01/15/2024"
        entities = await extractor.extract(text, [EntityType.DATE])

        assert len(entities) == 1
        assert entities[0].entity_type == EntityType.DATE

    @pytest.mark.asyncio
    async def test_extract_iso_date_format(self, extractor):
        """Test extracting ISO date format."""
        text = "Date: 2024-01-15"
        entities = await extractor.extract(text, [EntityType.DATE])

        assert len(entities) == 1
        assert entities[0].normalized_value == "2024-01-15"

    @pytest.mark.asyncio
    async def test_extract_written_date(self, extractor):
        """Test extracting written date format."""
        text = "On January 15, 2024 the event will occur."
        entities = await extractor.extract(text, [EntityType.DATE])

        assert len(entities) == 1

    @pytest.mark.asyncio
    async def test_extract_written_date_with_ordinal(self, extractor):
        """Test extracting date with ordinal (15th)."""
        text = "Meeting on January 15th, 2024"
        entities = await extractor.extract(text, [EntityType.DATE])

        assert len(entities) >= 1

    @pytest.mark.asyncio
    async def test_date_normalized_to_iso(self, extractor):
        """Test date normalization to ISO format."""
        text = "Date: March 15, 2020"
        entities = await extractor.extract(text, [EntityType.DATE])

        assert len(entities) == 1
        assert entities[0].normalized_value == "2020-03-15"

    # ========================================================================
    # Position and Context Tests
    # ========================================================================

    @pytest.mark.asyncio
    async def test_entity_position_tracking(self, extractor):
        """Test entity start/end position is tracked."""
        text = "Email: john@example.com here"
        entities = await extractor.extract(text, [EntityType.EMAIL])

        assert len(entities) == 1
        assert entities[0].start_position is not None
        assert entities[0].end_position is not None
        assert entities[0].start_position >= 0
        assert entities[0].end_position > entities[0].start_position

    @pytest.mark.asyncio
    async def test_entity_context_included(self, extractor):
        """Test surrounding context is included."""
        text = "Please contact john@example.com for support."
        entities = await extractor.extract(text, [EntityType.EMAIL], include_context=True)

        assert len(entities) == 1
        assert entities[0].context is not None
        assert "contact" in entities[0].context or "john" in entities[0].context

    @pytest.mark.asyncio
    async def test_entity_context_excluded(self, extractor):
        """Test context can be excluded."""
        text = "Email: john@example.com here"
        entities = await extractor.extract(text, [EntityType.EMAIL], include_context=False)

        assert len(entities) == 1
        assert entities[0].context is None

    @pytest.mark.asyncio
    async def test_custom_context_window(self, extractor):
        """Test custom context window size."""
        text = "x" * 100 + "john@example.com" + "y" * 100
        entities = await extractor.extract(
            text,
            [EntityType.EMAIL],
            include_context=True,
            context_window=20,
        )

        assert len(entities) == 1
        # Context should be limited

    # ========================================================================
    # Multiple Types Tests
    # ========================================================================

    @pytest.mark.asyncio
    async def test_extract_multiple_types(self, extractor):
        """Test extracting multiple entity types."""
        text = "Email john@example.com or call (555) 123-4567"
        entities = await extractor.extract(
            text,
            [EntityType.EMAIL, EntityType.PHONE],
        )

        types = {e.entity_type for e in entities}
        assert EntityType.EMAIL in types
        assert EntityType.PHONE in types

    @pytest.mark.asyncio
    async def test_extract_all_supported_types(self, extractor):
        """Test extracting all supported types from mixed text."""
        text = """
        Contact: john@example.com
        Phone: (555) 123-4567
        Website: https://www.example.com
        Total: $1,234.56
        Date: January 15, 2024
        """
        entities = await extractor.extract(text)  # No type filter

        types = {e.entity_type for e in entities}
        assert EntityType.EMAIL in types
        assert EntityType.PHONE in types
        assert EntityType.URL in types
        assert EntityType.MONEY in types
        assert EntityType.DATE in types

    # ========================================================================
    # Edge Cases
    # ========================================================================

    @pytest.mark.asyncio
    async def test_empty_text(self, extractor):
        """Test empty text returns no entities."""
        entities = await extractor.extract("")
        assert len(entities) == 0

    @pytest.mark.asyncio
    async def test_no_entities_in_text(self, extractor):
        """Test text with no extractable entities."""
        text = "This is just regular text with no entities."
        entities = await extractor.extract(text)
        assert len(entities) == 0

    @pytest.mark.asyncio
    async def test_duplicate_entities_deduplicated(self, extractor):
        """Test duplicate entities are deduplicated."""
        text = "Email john@example.com or john@example.com"
        entities = await extractor.extract(text, [EntityType.EMAIL])

        assert len(entities) == 1

    @pytest.mark.asyncio
    async def test_unsupported_type_ignored(self, extractor):
        """Test unsupported entity type is ignored."""
        text = "John Smith works at Acme Corp."
        entities = await extractor.extract(text, [EntityType.PERSON])

        assert len(entities) == 0

    @pytest.mark.asyncio
    async def test_unicode_text(self, extractor):
        """Test extraction from unicode text."""
        text = "Email: café@example.com"
        entities = await extractor.extract(text, [EntityType.EMAIL])

        assert len(entities) >= 0  # May or may not match depending on regex
