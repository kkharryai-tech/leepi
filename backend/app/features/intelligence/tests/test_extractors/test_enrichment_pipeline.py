"""
Tests for the chunk enrichment pipeline.
"""

import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from app.features.intelligence.extractors.pipeline import ChunkEnrichmentPipeline


class MockSettings:
    """Mock settings with all enrichment flags."""

    ENABLE_SPACY_NER = True
    SPACY_MODEL = "en_core_web_sm"
    ENABLE_KEYWORD_EXTRACTION = True
    ENABLE_DATA_DETECTION = True
    ENRICHMENT_TIMEOUT_MS = 500


class MockSettingsMinimal:
    """Mock settings with only spaCy + regex enabled."""

    ENABLE_SPACY_NER = True
    SPACY_MODEL = "en_core_web_sm"
    ENABLE_KEYWORD_EXTRACTION = False
    ENABLE_DATA_DETECTION = True
    ENRICHMENT_TIMEOUT_MS = 500


class MockSettingsAllOff:
    """Mock settings with everything disabled."""

    ENABLE_SPACY_NER = False
    SPACY_MODEL = "en_core_web_sm"
    ENABLE_KEYWORD_EXTRACTION = False
    ENABLE_DATA_DETECTION = False
    ENRICHMENT_TIMEOUT_MS = 500


@pytest.fixture
def pipeline():
    """Pipeline with all features enabled and mocked extractors."""
    p = ChunkEnrichmentPipeline(MockSettings())
    # Pre-set mocked extractors to avoid loading real models
    p._spacy = MagicMock()
    p._keyword_extractor = MagicMock()
    return p


@pytest.fixture
def pipeline_minimal():
    """Pipeline with minimal features (spaCy + regex only)."""
    p = ChunkEnrichmentPipeline(MockSettingsMinimal())
    p._spacy = MagicMock()
    return p


@pytest.fixture
def pipeline_all_off():
    """Pipeline with everything disabled."""
    return ChunkEnrichmentPipeline(MockSettingsAllOff())


class TestPipelineInit:
    """Tests for pipeline initialization."""

    def test_stores_settings(self):
        settings = MockSettings()
        pipeline = ChunkEnrichmentPipeline(settings)
        assert pipeline._settings is settings

    def test_extractors_initially_none(self):
        pipeline = ChunkEnrichmentPipeline(MockSettings())
        assert pipeline._spacy is None
        assert pipeline._keyword_extractor is None

    def test_detector_always_created(self):
        pipeline = ChunkEnrichmentPipeline(MockSettings())
        assert pipeline._detector is not None


class TestPipelineLazyLoading:
    """Tests for lazy property loading."""

    def test_spacy_property_creates_adapter(self):
        pipeline = ChunkEnrichmentPipeline(MockSettings())
        with patch(
            "app.features.intelligence.extractors.pipeline.SpacyNERAdapter"
        ) as MockAdapter:
            mock_instance = MagicMock()
            MockAdapter.return_value = mock_instance
            result = pipeline.spacy
            MockAdapter.assert_called_once_with("en_core_web_sm")
            assert result is mock_instance

    def test_spacy_property_cached(self):
        pipeline = ChunkEnrichmentPipeline(MockSettings())
        with patch(
            "app.features.intelligence.extractors.pipeline.SpacyNERAdapter"
        ) as MockAdapter:
            MockAdapter.return_value = MagicMock()
            first = pipeline.spacy
            second = pipeline.spacy
            assert first is second
            MockAdapter.assert_called_once()

    def test_keyword_extractor_property_creates_extractor(self):
        pipeline = ChunkEnrichmentPipeline(MockSettings())
        with patch(
            "app.features.intelligence.extractors.pipeline.KeywordExtractor"
        ) as MockExtractor:
            mock_instance = MagicMock()
            MockExtractor.return_value = mock_instance
            result = pipeline.keyword_extractor
            MockExtractor.assert_called_once_with()
            assert result is mock_instance


class TestEnrichAllEnabled:
    """Tests for the enrich method with all extractors enabled."""

    @pytest.mark.asyncio
    async def test_returns_entity_metadata(self, pipeline):
        pipeline._spacy.extract.return_value = {"person": ["Alice"], "product": ["iPhone"]}
        pipeline._keyword_extractor.extract.return_value = ["machine learning"]

        result = await pipeline.enrich("Alice uses an iPhone for machine learning")

        assert result["entities_person"] == ["Alice"]
        assert result["entities_product"] == ["iPhone"]

    @pytest.mark.asyncio
    async def test_returns_entity_count(self, pipeline):
        pipeline._spacy.extract.return_value = {
            "person": ["Alice", "Bob"],
            "organization": ["Google"],
        }
        pipeline._keyword_extractor.extract.return_value = []

        result = await pipeline.enrich("Alice and Bob work at Google")
        assert result["entity_count"] == 3

    @pytest.mark.asyncio
    async def test_returns_boolean_flags(self, pipeline):
        pipeline._spacy.extract.return_value = {
            "person": ["Alice"],
            "money": ["$100"],
            "date": ["2024"],
            "location": ["NYC"],
            "organization": ["Google"],
        }
        pipeline._keyword_extractor.extract.return_value = []

        result = await pipeline.enrich("test")
        assert result["has_people"] is True
        assert result["has_organizations"] is True
        assert result["has_dates"] is True
        assert result["has_money"] is True
        assert result["has_locations"] is True

    @pytest.mark.asyncio
    async def test_false_flags_when_no_entities(self, pipeline):
        pipeline._spacy.extract.return_value = {}
        pipeline._keyword_extractor.extract.return_value = []

        result = await pipeline.enrich("plain text without entities")
        assert result["has_people"] is False
        assert result["has_organizations"] is False
        assert result["has_dates"] is False
        assert result["has_money"] is False
        assert result["has_locations"] is False
        assert result["entity_count"] == 0

    @pytest.mark.asyncio
    async def test_returns_keywords(self, pipeline):
        pipeline._spacy.extract.return_value = {}
        pipeline._keyword_extractor.extract.return_value = ["deep learning", "AI"]

        result = await pipeline.enrich("Deep learning and AI research")
        assert result["meta_keywords"] == ["deep learning", "AI"]

    @pytest.mark.asyncio
    async def test_returns_data_patterns(self, pipeline):
        pipeline._spacy.extract.return_value = {}
        pipeline._keyword_extractor.extract.return_value = []

        result = await pipeline.enrich("Revenue increased by 15% to $2.5M compared to last year")
        assert result["meta_has_percentages"] is True
        assert result["meta_has_statistics"] is True  # has_currency
        assert result["meta_has_trends"] is True
        assert result["meta_has_comparisons"] is True
        assert "meta_numerical_density" in result


class TestEnrichFeatureFlags:
    """Tests for feature flag behavior."""

    @pytest.mark.asyncio
    async def test_spacy_disabled(self, pipeline_all_off):
        pipeline_all_off._spacy = MagicMock()
        result = await pipeline_all_off.enrich("Alice at Google")
        # spaCy should NOT be called
        pipeline_all_off._spacy.extract.assert_not_called()
        assert result["entity_count"] == 0

    @pytest.mark.asyncio
    async def test_keybert_disabled(self, pipeline_minimal):
        pipeline_minimal._spacy.extract.return_value = {}
        pipeline_minimal._keybert = MagicMock()
        result = await pipeline_minimal.enrich("machine learning")
        pipeline_minimal._keybert.extract.assert_not_called()
        assert result["meta_keywords"] == []

    @pytest.mark.asyncio
    async def test_data_detection_disabled(self, pipeline_all_off):
        result = await pipeline_all_off.enrich("15% growth")
        assert "meta_has_percentages" not in result
        assert "meta_has_statistics" not in result

    @pytest.mark.asyncio
    async def test_only_regex_enabled(self):
        """When only regex is enabled, entity count is 0 but data patterns work."""

        class RegexOnlySettings:
            ENABLE_SPACY_NER = False
            SPACY_MODEL = "en_core_web_sm"
            ENABLE_KEYWORD_EXTRACTION = False
            ENABLE_DATA_DETECTION = True
            ENRICHMENT_TIMEOUT_MS = 500

        pipeline = ChunkEnrichmentPipeline(RegexOnlySettings())
        result = await pipeline.enrich("Revenue grew 15% to $10M")
        assert result["entity_count"] == 0
        assert result["meta_has_percentages"] is True
        assert result["meta_has_statistics"] is True


class TestEnrichBatch:
    """Tests for batched enrichment via enrich_batch()."""

    def test_empty_list_returns_empty(self, pipeline):
        result = pipeline.enrich_batch([])
        assert result == []

    def test_returns_one_result_per_text(self, pipeline):
        pipeline._spacy.extract_batch_with_docs.return_value = ([{}, {}, {}], [None, None, None])
        pipeline._keyword_extractor.extract_batch.return_value = [[], [], []]
        result = pipeline.enrich_batch(["a", "b", "c"])
        assert len(result) == 3

    def test_uses_extract_batch_with_docs(self, pipeline):
        """Must call extract_batch_with_docs to get NER + Doc objects."""
        pipeline._spacy.extract_batch_with_docs.return_value = (
            [{"person": ["Alice"]}, {"organization": ["Google"]}],
            [MagicMock(), MagicMock()],
        )
        pipeline._keyword_extractor.extract_batch.return_value = [["kw1"], ["kw2"]]
        pipeline.enrich_batch(["text1", "text2"])
        pipeline._spacy.extract_batch_with_docs.assert_called()
        pipeline._spacy.extract.assert_not_called()

    def test_entity_metadata_flattened(self, pipeline):
        pipeline._spacy.extract_batch_with_docs.return_value = (
            [{"person": ["Alice"], "organization": ["Google"]}],
            [None],
        )
        pipeline._keyword_extractor.extract_batch.return_value = [["ml"]]
        result = pipeline.enrich_batch(["Alice at Google"])
        assert result[0]["entities_person"] == ["Alice"]
        assert result[0]["entities_organization"] == ["Google"]
        assert result[0]["entity_count"] == 2
        assert result[0]["has_people"] is True
        assert result[0]["has_organizations"] is True

    def test_keywords_from_batch(self, pipeline):
        pipeline._spacy.extract_batch_with_docs.return_value = ([{}], [None])
        pipeline._keyword_extractor.extract_batch.return_value = [["deep learning", "AI"]]
        result = pipeline.enrich_batch(["deep learning text"])
        assert result[0]["meta_keywords"] == ["deep learning", "AI"]

    def test_keyword_extractor_receives_ner_and_docs(self, pipeline):
        """Keyword extractor must receive NER entities and spaCy Docs."""
        mock_doc = MagicMock()
        pipeline._spacy.extract_batch_with_docs.return_value = (
            [{"organization": ["Google"]}],
            [mock_doc],
        )
        pipeline._keyword_extractor.extract_batch.return_value = [["Google"]]
        pipeline.enrich_batch(["Google announced AI features."])
        pipeline._keyword_extractor.extract_batch.assert_called_once()
        call_kwargs = pipeline._keyword_extractor.extract_batch.call_args
        assert call_kwargs.kwargs["ner_entities_list"] == [{"organization": ["Google"]}]
        assert call_kwargs.kwargs["spacy_docs"] == [mock_doc]

    def test_data_detection_per_chunk(self, pipeline):
        pipeline._spacy.extract_batch_with_docs.return_value = ([{}], [None])
        pipeline._keyword_extractor.extract_batch.return_value = [[]]
        result = pipeline.enrich_batch(["Revenue grew 15% to $10M"])
        assert result[0]["meta_has_percentages"] is True
        assert result[0]["meta_has_statistics"] is True

    def test_spacy_disabled_skips_ner(self, pipeline_all_off):
        pipeline_all_off._spacy = MagicMock()
        pipeline_all_off._keyword_extractor = MagicMock()
        pipeline_all_off._keyword_extractor.extract_batch.return_value = [[]]
        result = pipeline_all_off.enrich_batch(["test"])
        pipeline_all_off._spacy.extract_batch_with_docs.assert_not_called()
        pipeline_all_off._spacy.extract.assert_not_called()
        assert result[0]["entity_count"] == 0

    def test_falls_back_to_per_chunk_without_extract_batch_with_docs(self):
        """If adapter lacks extract_batch_with_docs AND extract_batch, falls back to extract()."""
        settings = MockSettings()
        p = ChunkEnrichmentPipeline(settings)
        mock_adapter = MagicMock(spec=["extract"])  # no extract_batch_with_docs or extract_batch
        mock_adapter.extract.return_value = {"person": ["Alice"]}
        p._spacy = mock_adapter
        p._keyword_extractor = MagicMock()
        p._keyword_extractor.extract_batch.return_value = [[]]
        result = p.enrich_batch(["text"])
        mock_adapter.extract.assert_called_once_with("text")
        assert result[0]["entities_person"] == ["Alice"]

    def test_sub_batching_respects_batch_size(self):
        """NER extract_batch_with_docs called once per sub-batch, not once for all."""
        settings = MockSettings()
        settings.ENRICHMENT_SUB_BATCH_SIZE = 2
        p = ChunkEnrichmentPipeline(settings)
        mock_adapter = MagicMock()
        mock_adapter.extract_batch_with_docs.side_effect = [
            ([{"person": ["A"]}, {"person": ["B"]}], [None, None]),
            ([{"person": ["C"]}], [None]),
        ]
        p._spacy = mock_adapter
        p._keyword_extractor = MagicMock()
        p._keyword_extractor.extract_batch.return_value = [[], [], []]
        result = p.enrich_batch(["t1", "t2", "t3"])
        assert mock_adapter.extract_batch_with_docs.call_count == 2
        assert result[0]["entities_person"] == ["A"]
        assert result[1]["entities_person"] == ["B"]
        assert result[2]["entities_person"] == ["C"]


