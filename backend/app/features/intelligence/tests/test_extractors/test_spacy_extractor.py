"""
Tests for spaCy-based entity extractor.
"""

import pytest
from app.features.intelligence.models import EntityType
from app.features.intelligence.extractors.spacy_extractor import SpacyEntityExtractor


@pytest.fixture
def extractor():
    """Create a spaCy extractor for testing."""
    try:
        return SpacyEntityExtractor()
    except Exception:
        pytest.skip("spaCy not installed or model not downloaded")


class TestSpacyExtractorInitialization:
    """Test spaCy extractor initialization."""

    def test_initialization_success(self):
        """Test successful initialization."""
        try:
            extractor = SpacyEntityExtractor()
            assert extractor.extractor_type == "spacy"
        except Exception:
            pytest.skip("spaCy not available")

    def test_initialization_without_spacy(self, monkeypatch):
        """Test initialization when spaCy not installed."""
        # Mock import error
        import sys
        monkeypatch.setitem(sys.modules, 'spacy', None)

        extractor = SpacyEntityExtractor()
        assert extractor._nlp is None


class TestSpacyExtractorSupports:
    """Test entity type support."""

    def test_supports_person(self, extractor):
        """Test person type support."""
        assert extractor.supports_entity_type(EntityType.PERSON)

    def test_supports_organization(self, extractor):
        """Test organization type support."""
        assert extractor.supports_entity_type(EntityType.ORGANIZATION)

    def test_supports_location(self, extractor):
        """Test location type support."""
        assert extractor.supports_entity_type(EntityType.LOCATION)

    def test_supports_date(self, extractor):
        """Test date type support."""
        assert extractor.supports_entity_type(EntityType.DATE)

    def test_supports_money(self, extractor):
        """Test money type support."""
        assert extractor.supports_entity_type(EntityType.MONEY)

    def test_does_not_support_email(self, extractor):
        """Test that email is not supported (regex is better)."""
        assert not extractor.supports_entity_type(EntityType.EMAIL)


class TestSpacyEntityExtraction:
    """Test entity extraction functionality."""

    @pytest.mark.asyncio
    async def test_extract_person(self, extractor):
        """Test extracting person names."""
        text = "John Smith works at Microsoft in Seattle."

        entities = await extractor.extract(text, [EntityType.PERSON])

        assert len(entities) >= 1
        assert any(e.value in ["John Smith", "John", "Smith"] for e in entities)
        assert all(e.entity_type == EntityType.PERSON for e in entities)
        assert all(e.confidence > 0.0 for e in entities)

    @pytest.mark.asyncio
    async def test_extract_organization(self, extractor):
        """Test extracting organization names."""
        text = "Apple Inc. and Microsoft Corporation are competing companies."

        entities = await extractor.extract(text, [EntityType.ORGANIZATION])

        assert len(entities) >= 2
        org_values = [e.value for e in entities]
        assert any("Apple" in v or "Microsoft" in v for v in org_values)
        assert all(e.entity_type == EntityType.ORGANIZATION for e in entities)

    @pytest.mark.asyncio
    async def test_extract_location(self, extractor):
        """Test extracting locations."""
        text = "Our offices are in New York, London, and Tokyo."

        entities = await extractor.extract(text, [EntityType.LOCATION])

        assert len(entities) >= 3
        location_values = [e.value for e in entities]
        assert any("New York" in v for v in location_values)
        assert all(e.entity_type == EntityType.LOCATION for e in entities)

    @pytest.mark.asyncio
    async def test_extract_multiple_types(self, extractor):
        """Test extracting multiple entity types."""
        text = "John Smith from Microsoft in Seattle earned $100,000 in 2023."

        entities = await extractor.extract(
            text,
            [EntityType.PERSON, EntityType.ORGANIZATION, EntityType.LOCATION, EntityType.MONEY, EntityType.DATE]
        )

        assert len(entities) >= 3
        entity_types = {e.entity_type for e in entities}
        assert EntityType.PERSON in entity_types or EntityType.ORGANIZATION in entity_types

    @pytest.mark.asyncio
    async def test_extract_with_context(self, extractor):
        """Test extraction with surrounding context."""
        text = "The CEO, Jane Doe, announced the merger at the conference."

        entities = await extractor.extract(
            text,
            [EntityType.PERSON],
            include_context=True,
            context_window=20
        )

        assert len(entities) >= 1
        person_entity = next((e for e in entities if "Jane" in e.value or "Doe" in e.value), None)
        assert person_entity is not None
        assert person_entity.context is not None
        assert len(person_entity.context) > 0

    @pytest.mark.asyncio
    async def test_extract_without_context(self, extractor):
        """Test extraction without context."""
        text = "Barack Obama was president."

        entities = await extractor.extract(
            text,
            [EntityType.PERSON],
            include_context=False
        )

        if entities:
            assert all(e.context is None for e in entities)

    @pytest.mark.asyncio
    async def test_position_detection(self, extractor):
        """Test that positions are correctly detected."""
        text = "Amazon Web Services is a subsidiary of Amazon."

        entities = await extractor.extract(text, [EntityType.ORGANIZATION])

        assert len(entities) >= 1
        for entity in entities:
            assert entity.start_position is not None
            assert entity.end_position is not None
            assert entity.start_position >= 0
            assert entity.end_position <= len(text)
            # Verify position is correct
            extracted_text = text[entity.start_position:entity.end_position]
            assert entity.value == extracted_text

    @pytest.mark.asyncio
    async def test_deduplication(self, extractor):
        """Test that duplicate entities are removed."""
        text = "Microsoft announced earnings. Later, Microsoft released a new product. Microsoft is a tech company."

        entities = await extractor.extract(text, [EntityType.ORGANIZATION])

        # Should deduplicate — at most one "Microsoft" entry
        org_values = [e.value for e in entities]
        assert org_values.count("Microsoft") <= 1

    @pytest.mark.asyncio
    async def test_empty_text(self, extractor):
        """Test extraction from empty text."""
        entities = await extractor.extract("", [EntityType.PERSON])
        assert entities == []

    @pytest.mark.asyncio
    async def test_no_entities_found(self, extractor):
        """Test when no entities are found."""
        text = "This text has no named entities whatsoever."

        entities = await extractor.extract(text, [EntityType.ORGANIZATION])

        # May or may not find entities depending on spaCy's interpretation
        assert isinstance(entities, list)


class TestSpacyNormalization:
    """Test value normalization."""

    @pytest.mark.asyncio
    async def test_person_name_capitalization(self, extractor):
        """Test that person names are properly capitalized."""
        text = "john smith works here."

        entities = await extractor.extract(text, [EntityType.PERSON])

        if entities:
            person = entities[0]
            # Normalized value should be capitalized
            if person.normalized_value:
                assert person.normalized_value[0].isupper()

    @pytest.mark.asyncio
    async def test_money_normalization(self, extractor):
        """Test money value normalization."""
        text = "The price is $1,234.56 USD."

        entities = await extractor.extract(text, [EntityType.MONEY])

        if entities:
            money = entities[0]
            if money.normalized_value:
                # Should be in format "CURRENCY AMOUNT"
                parts = money.normalized_value.split()
                assert len(parts) == 2
                assert parts[0] in ["USD", "EUR", "GBP", "JPY"]


class TestSpacyConfidenceScoring:
    """Test confidence score calculation."""

    @pytest.mark.asyncio
    async def test_confidence_range(self, extractor):
        """Test that confidence scores are in valid range."""
        text = "Apple Inc. is located in California. John Doe works there."

        entities = await extractor.extract(
            text,
            [EntityType.PERSON, EntityType.ORGANIZATION, EntityType.LOCATION]
        )

        for entity in entities:
            assert 0.0 <= entity.confidence <= 1.0

    @pytest.mark.asyncio
    async def test_high_confidence_types(self, extractor):
        """Test that high-confidence types get appropriate scores."""
        text = "Microsoft Corporation is based in Redmond."

        entities = await extractor.extract(text, [EntityType.ORGANIZATION])

        if entities:
            # Organizations should have high confidence (0.85)
            org_entity = next((e for e in entities if "Microsoft" in e.value), None)
            if org_entity:
                assert org_entity.confidence >= 0.80


class TestSpacyErrorHandling:
    """Test error handling."""

    @pytest.mark.asyncio
    async def test_model_not_loaded(self):
        """Test behavior when spaCy model not loaded."""
        extractor = SpacyEntityExtractor()
        extractor._nlp = None  # Simulate model not loaded

        entities = await extractor.extract("Test text", [EntityType.PERSON])

        # Should return empty list, not raise exception
        assert entities == []

    @pytest.mark.asyncio
    async def test_extraction_exception_handling(self, extractor, monkeypatch):
        """Test that extraction exceptions are handled gracefully."""
        # Simulate extraction failure
        def mock_nlp_error(text):
            raise RuntimeError("spaCy processing error")

        monkeypatch.setattr(extractor, "_nlp", mock_nlp_error)

        entities = await extractor.extract("Test text", [EntityType.PERSON])

        # Should return empty list, not propagate exception
        assert entities == []
