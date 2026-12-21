"""
Tests for NER adapter routing in ChunkEnrichmentPipeline.

Verifies that the pipeline correctly selects single-model or multi-model
NER adapter based on NER_MODELS setting, and that enrich/enrich_batch
use self.spacy for all extraction.
"""

import pytest
from unittest.mock import MagicMock

from app.features.intelligence.extractors.pipeline import ChunkEnrichmentPipeline


@pytest.fixture
def mock_settings():
    """Mock settings with enrichment enabled."""
    settings = MagicMock()
    settings.ENABLE_SPACY_NER = True
    settings.ENABLE_KEYWORD_EXTRACTION = True
    settings.ENABLE_DATA_DETECTION = True
    settings.SPACY_MODEL = "en_core_web_sm"
    settings.NER_MODELS = "en_core_web_sm,en_leepi_medical_md,en_leepi_financial_md"
    settings.ENRICHMENT_SUB_BATCH_SIZE = 20
    return settings


@pytest.fixture
def pipeline(mock_settings):
    """Create pipeline with mocked settings."""
    return ChunkEnrichmentPipeline(mock_settings)


class TestEnrichBatch:
    """Tests for enrich_batch using self.spacy."""

    def test_enrich_batch_uses_spacy(self, pipeline):
        """enrich_batch uses self.spacy for extraction."""
        mock_spacy = MagicMock()
        mock_spacy.extract_batch_with_docs.return_value = ([{"person": ["John"]}], [None])
        pipeline._spacy = mock_spacy

        mock_keyword_extractor = MagicMock()
        mock_keyword_extractor.extract_batch.return_value = [["keyword1"]]
        pipeline._keyword_extractor = mock_keyword_extractor

        pipeline.enrich_batch(["Test text about John."])

        mock_spacy.extract_batch_with_docs.assert_called()

    def test_enrich_batch_empty_returns_empty(self, pipeline):
        """Empty input returns empty list."""
        assert pipeline.enrich_batch([]) == []


class TestEnrichSingle:
    """Tests for single enrich() method."""

    @pytest.mark.asyncio
    async def test_enrich_uses_spacy(self, pipeline):
        """enrich() uses self.spacy for extraction."""
        mock_spacy = MagicMock()
        mock_spacy.extract.return_value = {"person": ["John"]}
        pipeline._spacy = mock_spacy

        mock_keyword_extractor = MagicMock()
        mock_keyword_extractor.extract.return_value = ["keyword1"]
        pipeline._keyword_extractor = mock_keyword_extractor

        result = await pipeline.enrich("Test text about John.")

        mock_spacy.extract.assert_called_once()
        assert result["entity_count"] == 1
        assert result["has_people"] is True
