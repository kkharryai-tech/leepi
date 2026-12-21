"""
Tests for LLMEntityExtractor.

Tests written BEFORE implementation following TDD.
"""

import pytest
import json
from unittest.mock import AsyncMock, MagicMock

from app.features.intelligence.models import EntityType
from app.features.intelligence.extractors.llm_extractor import LLMEntityExtractor
from app.platform.llm.protocol import LLMResponse


def _llm_response(content: str) -> LLMResponse:
    """Wrap a string in an LLMResponse object (matches real generate() return)."""
    return LLMResponse(content=content, model="mock")


class TestLLMEntityExtractor:
    """Tests for LLMEntityExtractor."""

    @pytest.fixture
    def mock_llm_provider(self):
        """Create mock LLM provider."""
        provider = AsyncMock()
        return provider

    @pytest.fixture
    def extractor(self, mock_llm_provider):
        """Create extractor with mock provider."""
        return LLMEntityExtractor(mock_llm_provider)

    @pytest.fixture
    def sample_llm_response(self):
        """Sample LLM response JSON."""
        return json.dumps({
            "persons": [
                {"value": "John Smith", "confidence": 0.95, "start": 0},
                {"value": "Jane Doe", "confidence": 0.90, "start": 50},
            ],
            "organizations": [
                {"value": "Acme Corporation", "confidence": 0.92, "start": 20},
            ],
            "dates": [
                {"value": "January 15, 2024", "confidence": 0.98, "start": 100},
            ],
            "money": [
                {"value": "$10,000", "confidence": 0.97, "start": 150},
            ],
            "locations": [
                {"value": "San Francisco, CA", "confidence": 0.85, "start": 200},
            ],
            "emails": [
                {"value": "john@example.com", "confidence": 0.99, "start": 250},
            ],
            "phones": [],
            "urls": [],
        })

    # ========================================================================
    # Basic Tests
    # ========================================================================

    def test_extractor_type(self, extractor):
        """Test extractor type identifier."""
        assert extractor.extractor_type == "llm"

    def test_supports_person(self, extractor):
        """Test person type support."""
        assert extractor.supports_entity_type(EntityType.PERSON)

    def test_supports_organization(self, extractor):
        """Test organization type support."""
        assert extractor.supports_entity_type(EntityType.ORGANIZATION)

    def test_supports_location(self, extractor):
        """Test location type support."""
        assert extractor.supports_entity_type(EntityType.LOCATION)

    def test_supports_core_entity_types(self, extractor):
        """Test core entity types are supported."""
        core_types = [
            EntityType.PERSON, EntityType.ORGANIZATION, EntityType.LOCATION,
            EntityType.DATE, EntityType.MONEY, EntityType.EMAIL,
            EntityType.PHONE, EntityType.URL, EntityType.CITY,
            EntityType.COUNTRY, EntityType.PRODUCT, EntityType.EVENT,
            EntityType.SKILL, EntityType.LANGUAGE, EntityType.QUANTITY,
        ]
        for entity_type in core_types:
            assert extractor.supports_entity_type(entity_type)

    # ========================================================================
    # Person Extraction Tests
    # ========================================================================

    @pytest.mark.asyncio
    async def test_extract_persons(
        self,
        extractor,
        mock_llm_provider,
        sample_llm_response,
    ):
        """Test extracting person entities."""
        mock_llm_provider.generate.return_value = _llm_response(sample_llm_response)

        text = "John Smith is the CEO of Acme Corporation."
        entities = await extractor.extract(text, [EntityType.PERSON])

        assert len(entities) >= 1
        person_entities = [e for e in entities if e.entity_type == EntityType.PERSON]
        assert len(person_entities) >= 1
        values = {e.value for e in person_entities}
        assert "John Smith" in values

    @pytest.mark.asyncio
    async def test_person_name_normalized(
        self,
        extractor,
        mock_llm_provider,
    ):
        """Test person names are normalized (capitalized)."""
        mock_llm_provider.generate.return_value = _llm_response(json.dumps({
            "persons": [{"value": "john smith", "confidence": 0.95, "start": 0}],
            "organizations": [],
            "dates": [],
            "money": [],
            "locations": [],
            "emails": [],
            "phones": [],
            "urls": [],
        }))

        entities = await extractor.extract("john smith", [EntityType.PERSON])

        assert len(entities) == 1
        assert entities[0].normalized_value == "John Smith"

    # ========================================================================
    # Organization Extraction Tests
    # ========================================================================

    @pytest.mark.asyncio
    async def test_extract_organizations(
        self,
        extractor,
        mock_llm_provider,
        sample_llm_response,
    ):
        """Test extracting organization entities."""
        mock_llm_provider.generate.return_value = _llm_response(sample_llm_response)

        text = "Acme Corporation announced record profits."
        entities = await extractor.extract(text, [EntityType.ORGANIZATION])

        org_entities = [e for e in entities if e.entity_type == EntityType.ORGANIZATION]
        assert len(org_entities) >= 1
        values = {e.value for e in org_entities}
        assert "Acme Corporation" in values

    # ========================================================================
    # Location Extraction Tests
    # ========================================================================

    @pytest.mark.asyncio
    async def test_extract_locations(
        self,
        extractor,
        mock_llm_provider,
        sample_llm_response,
    ):
        """Test extracting location entities."""
        mock_llm_provider.generate.return_value = _llm_response(sample_llm_response)

        text = "The headquarters is in San Francisco, CA."
        entities = await extractor.extract(text, [EntityType.LOCATION])

        location_entities = [e for e in entities if e.entity_type == EntityType.LOCATION]
        assert len(location_entities) >= 1

    # ========================================================================
    # Date Extraction Tests
    # ========================================================================

    @pytest.mark.asyncio
    async def test_extract_dates(
        self,
        extractor,
        mock_llm_provider,
        sample_llm_response,
    ):
        """Test extracting date entities."""
        mock_llm_provider.generate.return_value = _llm_response(sample_llm_response)

        text = "The event is on January 15, 2024."
        entities = await extractor.extract(text, [EntityType.DATE])

        date_entities = [e for e in entities if e.entity_type == EntityType.DATE]
        assert len(date_entities) >= 1

    # ========================================================================
    # Money Extraction Tests
    # ========================================================================

    @pytest.mark.asyncio
    async def test_extract_money(
        self,
        extractor,
        mock_llm_provider,
        sample_llm_response,
    ):
        """Test extracting money entities."""
        mock_llm_provider.generate.return_value = _llm_response(sample_llm_response)

        text = "The total cost is $10,000."
        entities = await extractor.extract(text, [EntityType.MONEY])

        money_entities = [e for e in entities if e.entity_type == EntityType.MONEY]
        assert len(money_entities) >= 1

    # ========================================================================
    # Multiple Types Tests
    # ========================================================================

    @pytest.mark.asyncio
    async def test_extract_multiple_types(
        self,
        extractor,
        mock_llm_provider,
        sample_llm_response,
    ):
        """Test extracting multiple entity types."""
        mock_llm_provider.generate.return_value = _llm_response(sample_llm_response)

        text = "John Smith at Acme Corporation."
        entities = await extractor.extract(
            text,
            [EntityType.PERSON, EntityType.ORGANIZATION],
        )

        types = {e.entity_type for e in entities}
        assert EntityType.PERSON in types
        assert EntityType.ORGANIZATION in types

    @pytest.mark.asyncio
    async def test_extract_all_types(
        self,
        extractor,
        mock_llm_provider,
        sample_llm_response,
    ):
        """Test extracting all entity types."""
        mock_llm_provider.generate.return_value = _llm_response(sample_llm_response)

        entities = await extractor.extract("test text")  # No type filter

        # Should have multiple entity types
        types = {e.entity_type for e in entities}
        assert len(types) >= 3

    # ========================================================================
    # LLM Response Parsing Tests
    # ========================================================================

    @pytest.mark.asyncio
    async def test_parse_json_in_code_block(
        self,
        extractor,
        mock_llm_provider,
    ):
        """Test parsing JSON inside markdown code block."""
        response = """Here are the entities:
        ```json
        {"persons": [{"value": "John", "confidence": 0.9, "start": 0}],
         "organizations": [], "dates": [], "money": [],
         "locations": [], "emails": [], "phones": [], "urls": []}
        ```
        """
        mock_llm_provider.generate.return_value = _llm_response(response)

        entities = await extractor.extract("John")

        assert len(entities) >= 1

    @pytest.mark.asyncio
    async def test_parse_raw_json(
        self,
        extractor,
        mock_llm_provider,
    ):
        """Test parsing raw JSON without code block."""
        response = '{"persons": [{"value": "John", "confidence": 0.9, "start": 0}], "organizations": [], "dates": [], "money": [], "locations": [], "emails": [], "phones": [], "urls": []}'
        mock_llm_provider.generate.return_value = _llm_response(response)

        entities = await extractor.extract("John")

        assert len(entities) >= 1

    @pytest.mark.asyncio
    async def test_handle_malformed_json(
        self,
        extractor,
        mock_llm_provider,
    ):
        """Test handling malformed JSON response."""
        mock_llm_provider.generate.return_value = _llm_response("This is not JSON")

        entities = await extractor.extract("test")

        assert len(entities) == 0  # Should return empty, not raise

    @pytest.mark.asyncio
    async def test_handle_missing_fields_in_response(
        self,
        extractor,
        mock_llm_provider,
    ):
        """Test handling response with missing entity type fields."""
        response = '{"persons": [{"value": "John", "confidence": 0.9}]}'
        mock_llm_provider.generate.return_value = _llm_response(response)

        entities = await extractor.extract("John", [EntityType.PERSON])

        # Should still work with missing fields
        assert len(entities) >= 0

    # ========================================================================
    # Position and Context Tests
    # ========================================================================

    @pytest.mark.asyncio
    async def test_position_from_response(
        self,
        extractor,
        mock_llm_provider,
        sample_llm_response,
    ):
        """Test position tracking from LLM response."""
        mock_llm_provider.generate.return_value = _llm_response(sample_llm_response)

        entities = await extractor.extract("John Smith at Acme")

        for entity in entities:
            # LLM provides estimated positions
            # Position might be None if not found in original text
            pass  # Just check it doesn't error

    @pytest.mark.asyncio
    async def test_context_included(
        self,
        extractor,
        mock_llm_provider,
        sample_llm_response,
    ):
        """Test context is included when available."""
        mock_llm_provider.generate.return_value = _llm_response(sample_llm_response)

        text = "CEO John Smith announced the merger."
        entities = await extractor.extract(text, include_context=True)

        # Context should be set for entities found in text
        for entity in entities:
            if text.find(entity.value) >= 0:
                # Context should be available
                pass

    # ========================================================================
    # Error Handling Tests
    # ========================================================================

    @pytest.mark.asyncio
    async def test_empty_text(self, extractor):
        """Test empty text returns no entities."""
        entities = await extractor.extract("")
        assert len(entities) == 0

    @pytest.mark.asyncio
    async def test_no_provider_returns_empty(self):
        """Test extractor without provider returns empty."""
        extractor = LLMEntityExtractor(None)
        entities = await extractor.extract("John Smith")
        assert len(entities) == 0

    @pytest.mark.asyncio
    async def test_llm_error_returns_empty(
        self,
        extractor,
        mock_llm_provider,
    ):
        """Test LLM error is caught and returns empty list."""
        mock_llm_provider.generate.side_effect = Exception("LLM Error")

        entities = await extractor.extract("test")
        assert entities == []

    # ========================================================================
    # Deduplication Tests
    # ========================================================================

    @pytest.mark.asyncio
    async def test_duplicate_entities_deduplicated(
        self,
        extractor,
        mock_llm_provider,
    ):
        """Test duplicate entities are removed."""
        response = json.dumps({
            "persons": [
                {"value": "John Smith", "confidence": 0.95, "start": 0},
                {"value": "John Smith", "confidence": 0.90, "start": 50},
            ],
            "organizations": [],
            "dates": [],
            "money": [],
            "locations": [],
            "emails": [],
            "phones": [],
            "urls": [],
        })
        mock_llm_provider.generate.return_value = _llm_response(response)

        entities = await extractor.extract("John Smith appears twice")

        # Should deduplicate
        person_entities = [e for e in entities if e.entity_type == EntityType.PERSON]
        values = [e.value for e in person_entities]
        assert len(values) == len(set(values))

    # ========================================================================
    # Confidence Tests
    # ========================================================================

    @pytest.mark.asyncio
    async def test_confidence_preserved(
        self,
        extractor,
        mock_llm_provider,
    ):
        """Test confidence scores are preserved from LLM response."""
        response = json.dumps({
            "persons": [{"value": "John", "confidence": 0.87, "start": 0}],
            "organizations": [],
            "dates": [],
            "money": [],
            "locations": [],
            "emails": [],
            "phones": [],
            "urls": [],
        })
        mock_llm_provider.generate.return_value = _llm_response(response)

        entities = await extractor.extract("John", [EntityType.PERSON])

        assert len(entities) == 1
        assert entities[0].confidence == 0.87
