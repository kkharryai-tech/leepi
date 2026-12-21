"""
Tests for improved HybridEntityExtractor with deduplication and spaCy fallback.
"""

import pytest
from unittest.mock import Mock, AsyncMock, patch
from app.features.intelligence.models import EntityType
from app.features.intelligence.extractors.base import ExtractedEntityData
from app.features.intelligence.extractors.hybrid_extractor import HybridEntityExtractor
from app.features.intelligence.extractors.llm_extractor import LLMEntityExtractor
from app.features.intelligence.extractors.regex_extractor import RegexEntityExtractor


@pytest.fixture
def mock_llm_provider():
    """Create a mock LLM provider."""
    provider = AsyncMock()
    response = Mock()
    response.content = '{"persons": [], "organizations": [], "dates": [], "money": [], "locations": []}'
    provider.generate.return_value = response
    return provider


@pytest.fixture
def mock_spacy_extractor():
    """Create a mock spaCy extractor."""
    extractor = AsyncMock()
    extractor.extract.return_value = []
    extractor.supports_entity_type.return_value = True
    return extractor


@pytest.fixture
def hybrid_extractor(mock_llm_provider, mock_spacy_extractor):
    """Create a hybrid extractor with mock spaCy fallback."""
    regex_extractor = RegexEntityExtractor()
    llm_extractor = LLMEntityExtractor(mock_llm_provider)

    return HybridEntityExtractor(
        llm_provider=mock_llm_provider,
        regex_extractor=regex_extractor,
        llm_extractor=llm_extractor,
        spacy_extractor=mock_spacy_extractor,
    )


class TestHybridExtractorDeduplication:
    """Test deduplication logic."""

    @pytest.mark.asyncio
    async def test_exact_duplicate_removal(self, hybrid_extractor):
        """Test that exact duplicates are removed."""
        # Create duplicate entities
        entity1 = ExtractedEntityData(
            entity_type=EntityType.ORGANIZATION,
            value="Amazon",
            normalized_value="Amazon",
            confidence=0.95,
            start_position=0,
            end_position=6,
        )
        entity2 = ExtractedEntityData(
            entity_type=EntityType.ORGANIZATION,
            value="Amazon",
            normalized_value="Amazon",
            confidence=0.85,  # Lower confidence
            start_position=0,
            end_position=6,
        )

        entities = [entity1, entity2]
        deduplicated = hybrid_extractor._deduplicate_entities(entities)

        # Should keep only one, with highest confidence
        assert len(deduplicated) == 1
        assert deduplicated[0].confidence == 0.95

    @pytest.mark.asyncio
    async def test_case_insensitive_deduplication(self, hybrid_extractor):
        """Test case-insensitive deduplication."""
        entity1 = ExtractedEntityData(
            entity_type=EntityType.PERSON,
            value="John Smith",
            normalized_value="John Smith",
            confidence=0.90,
            start_position=0,
            end_position=10,
        )
        entity2 = ExtractedEntityData(
            entity_type=EntityType.PERSON,
            value="john smith",
            normalized_value="John Smith",
            confidence=0.80,
            start_position=20,
            end_position=30,
        )

        entities = [entity1, entity2]
        deduplicated = hybrid_extractor._deduplicate_entities(entities)

        # Should keep only one
        assert len(deduplicated) == 1
        assert deduplicated[0].confidence == 0.90

    @pytest.mark.asyncio
    async def test_overlapping_position_removal(self, hybrid_extractor):
        """Test that overlapping entities are removed."""
        # "Amazon Web Services" overlaps with "Amazon"
        entity1 = ExtractedEntityData(
            entity_type=EntityType.ORGANIZATION,
            value="Amazon Web Services",
            normalized_value="Amazon Web Services",
            confidence=0.90,
            start_position=0,
            end_position=20,
        )
        entity2 = ExtractedEntityData(
            entity_type=EntityType.ORGANIZATION,
            value="Amazon",
            normalized_value="Amazon",
            confidence=0.95,  # Higher confidence
            start_position=0,
            end_position=6,
        )

        entities = [entity1, entity2]  # Higher confidence first
        deduplicated = hybrid_extractor._deduplicate_entities(entities)

        # Should keep the one with highest confidence
        # Since sorted by confidence desc, entity2 (0.95) is checked first
        assert len(deduplicated) == 1
        assert deduplicated[0].value == "Amazon"

    @pytest.mark.asyncio
    async def test_different_types_not_deduplicated(self, hybrid_extractor):
        """Test that different entity types are not deduplicated."""
        entity1 = ExtractedEntityData(
            entity_type=EntityType.PERSON,
            value="Jordan",
            normalized_value="Jordan",
            confidence=0.85,
            start_position=0,
            end_position=6,
        )
        entity2 = ExtractedEntityData(
            entity_type=EntityType.LOCATION,
            value="Jordan",
            normalized_value="Jordan",
            confidence=0.85,
            start_position=0,
            end_position=6,
        )

        entities = [entity1, entity2]
        deduplicated = hybrid_extractor._deduplicate_entities(entities)

        # Should keep both (different types)
        assert len(deduplicated) == 2


class TestHybridExtractorSpacyFallback:
    """Test spaCy fallback when LLM fails."""

    @pytest.mark.asyncio
    async def test_llm_failure_triggers_spacy(self, mock_llm_provider, mock_spacy_extractor):
        """Test that LLM failure triggers spaCy fallback."""
        # Make LLM fail
        mock_llm_provider.generate.side_effect = Exception("LLM unavailable")

        # Configure spaCy to return results
        mock_spacy_extractor.extract.return_value = [
            ExtractedEntityData(
                entity_type=EntityType.PERSON,
                value="John Doe",
                normalized_value="John Doe",
                confidence=0.85,
                start_position=0,
                end_position=8,
            )
        ]

        hybrid_extractor = HybridEntityExtractor(
            llm_provider=mock_llm_provider,
            spacy_extractor=mock_spacy_extractor,
        )

        text = "John Doe works at Microsoft."
        entities = await hybrid_extractor.extract(text, [EntityType.PERSON])

        # Should have spaCy results
        assert len(entities) >= 1
        assert mock_spacy_extractor.extract.called

    @pytest.mark.asyncio
    async def test_llm_empty_triggers_spacy(self, mock_llm_provider, mock_spacy_extractor):
        """Test that LLM returning empty triggers spaCy fallback."""
        # Make LLM return empty JSON
        response = Mock()
        response.content = '{"persons": [], "organizations": [], "dates": [], "money": [], "locations": []}'
        mock_llm_provider.generate.return_value = response

        # Configure spaCy to return results
        mock_spacy_extractor.extract.return_value = [
            ExtractedEntityData(
                entity_type=EntityType.ORGANIZATION,
                value="Microsoft",
                normalized_value="Microsoft",
                confidence=0.85,
                start_position=13,
                end_position=22,
            )
        ]

        hybrid_extractor = HybridEntityExtractor(
            llm_provider=mock_llm_provider,
            spacy_extractor=mock_spacy_extractor,
        )

        text = "John Doe works at Microsoft."
        entities = await hybrid_extractor.extract(text, [EntityType.ORGANIZATION])

        # Should have spaCy results
        assert len(entities) >= 1
        assert mock_spacy_extractor.extract.called

    @pytest.mark.asyncio
    async def test_llm_success_skips_spacy(self, mock_llm_provider, mock_spacy_extractor):
        """Test that LLM success skips spaCy fallback."""
        # Make LLM return valid results
        response = Mock()
        response.content = '''{"persons": [{"value": "Jane Smith", "confidence": 0.9, "start": 0}],
                               "organizations": [], "dates": [], "money": [], "locations": []}'''
        mock_llm_provider.generate.return_value = response

        hybrid_extractor = HybridEntityExtractor(
            llm_provider=mock_llm_provider,
            spacy_extractor=mock_spacy_extractor,
        )

        text = "Jane Smith is the CEO."
        entities = await hybrid_extractor.extract(text, [EntityType.PERSON])

        # Should have LLM results, spaCy not called
        assert len(entities) >= 1
        assert not mock_spacy_extractor.extract.called


class TestHybridExtractorOverlapDetection:
    """Test overlap detection logic."""

    @pytest.mark.asyncio
    async def test_has_overlap_significant(self, hybrid_extractor):
        """Test detection of significant overlap."""
        entity = ExtractedEntityData(
            entity_type=EntityType.ORGANIZATION,
            value="Amazon Web",
            normalized_value="Amazon Web",
            confidence=0.85,
            start_position=0,
            end_position=10,
        )
        existing = [
            ExtractedEntityData(
                entity_type=EntityType.ORGANIZATION,
                value="Amazon Web Services",
                normalized_value="Amazon Web Services",
                confidence=0.90,
                start_position=0,
                end_position=20,
            )
        ]

        has_overlap = hybrid_extractor._has_overlap(entity, existing)

        # 100% overlap for "Amazon Web" with "Amazon Web Services"
        assert has_overlap is True

    @pytest.mark.asyncio
    async def test_has_overlap_no_overlap(self, hybrid_extractor):
        """Test no overlap detection."""
        entity = ExtractedEntityData(
            entity_type=EntityType.ORGANIZATION,
            value="Microsoft",
            normalized_value="Microsoft",
            confidence=0.85,
            start_position=30,
            end_position=39,
        )
        existing = [
            ExtractedEntityData(
                entity_type=EntityType.ORGANIZATION,
                value="Amazon",
                normalized_value="Amazon",
                confidence=0.90,
                start_position=0,
                end_position=6,
            )
        ]

        has_overlap = hybrid_extractor._has_overlap(entity, existing)

        assert has_overlap is False

    @pytest.mark.asyncio
    async def test_has_overlap_different_types(self, hybrid_extractor):
        """Test that different types don't trigger overlap."""
        entity = ExtractedEntityData(
            entity_type=EntityType.PERSON,
            value="Jordan",
            normalized_value="Jordan",
            confidence=0.85,
            start_position=0,
            end_position=6,
        )
        existing = [
            ExtractedEntityData(
                entity_type=EntityType.LOCATION,
                value="Jordan",
                normalized_value="Jordan",
                confidence=0.85,
                start_position=0,
                end_position=6,
            )
        ]

        has_overlap = hybrid_extractor._has_overlap(entity, existing)

        # Different types, no overlap
        assert has_overlap is False


class TestHybridExtractorErrorHandling:
    """Test error handling."""

    @pytest.mark.asyncio
    async def test_extractor_exception_handled(self, mock_llm_provider):
        """Test that extractor exceptions are handled gracefully."""
        # Make LLM throw exception
        mock_llm_provider.generate.side_effect = Exception("LLM error")

        hybrid_extractor = HybridEntityExtractor(
            llm_provider=mock_llm_provider,
            spacy_extractor=None,  # No fallback
        )

        text = "Test text with entities."

        # Should not raise exception
        entities = await hybrid_extractor.extract(text, [EntityType.PERSON])

        # Should return regex results only (email, phone, etc.)
        assert isinstance(entities, list)

    @pytest.mark.asyncio
    async def test_no_spacy_fallback_available(self, mock_llm_provider):
        """Test behavior when spaCy fallback not available."""
        # Make LLM return empty
        response = Mock()
        response.content = '{"persons": [], "organizations": []}'
        mock_llm_provider.generate.return_value = response

        hybrid_extractor = HybridEntityExtractor(
            llm_provider=mock_llm_provider,
            spacy_extractor=None,  # No spaCy
        )

        text = "John Doe works at Microsoft."
        entities = await hybrid_extractor.extract(text, [EntityType.PERSON])

        # Should return empty (no fallback)
        assert len(entities) == 0


class TestHybridExtractorIntegration:
    """Integration tests with real extractors."""

    @pytest.mark.asyncio
    async def test_regex_and_llm_deduplication(self, mock_llm_provider):
        """Test deduplication between regex and LLM extractions."""
        # Make LLM return email (also detected by regex)
        response = Mock()
        response.content = '''{"persons": [], "organizations": [], "dates": [], "money": [],
                               "locations": [], "emails": [{"value": "test@example.com", "confidence": 0.8, "start": 0}]}'''
        mock_llm_provider.generate.return_value = response

        hybrid_extractor = HybridEntityExtractor(
            llm_provider=mock_llm_provider,
        )

        text = "Contact us at test@example.com"
        entities = await hybrid_extractor.extract(text, [EntityType.EMAIL])

        # Should have only one email (deduplicated)
        assert len(entities) == 1
        assert entities[0].value == "test@example.com"
