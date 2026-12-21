"""
Unit tests for MultiModelNERAdapter.

Tests multi-model NER extraction with merging, deduplication,
graceful degradation on model failures, and backward compatibility
with single-model mode.
"""

import pytest
from unittest.mock import MagicMock, patch

from app.features.intelligence.extractors.multi_model_ner import MultiModelNERAdapter


# =============================================================================
# Fixtures — Mock SpacyNERAdapter instances returning domain-specific entities
# =============================================================================


@pytest.fixture
def mock_model_general():
    """Mock SpacyNERAdapter returning general entities."""
    adapter = MagicMock()
    adapter.extract.return_value = {
        "person": ["Dr. Sarah Chen"],
        "organization": ["Mayo Clinic", "Pfizer Inc."],
        "date": ["January 2025"],
        "money": ["$2.5M"],
    }
    adapter._load_failed = False
    return adapter


@pytest.fixture
def mock_model_medical():
    """Mock SpacyNERAdapter returning medical entities."""
    adapter = MagicMock()
    adapter.extract.return_value = {
        "drug": ["Metformin"],
        "disease": ["Type 2 Diabetes"],
    }
    adapter._load_failed = False
    return adapter


@pytest.fixture
def mock_model_legal():
    """Mock SpacyNERAdapter returning legal entities."""
    adapter = MagicMock()
    adapter.extract.return_value = {
        "case_name": ["Smith v FDA"],
        "provision": ["Section 4.2"],
        "legal_instrument": ["Clinical Trial Agreement"],
    }
    adapter._load_failed = False
    return adapter


@pytest.fixture
def mock_model_medical_overlap():
    """Mock model returning entities that overlap with general model."""
    adapter = MagicMock()
    adapter.extract.return_value = {
        "drug": ["Metformin", "Aspirin"],
        "organization": ["Mayo Clinic"],  # duplicate from general
        "person": ["dr. sarah chen"],     # case-insensitive duplicate
    }
    adapter._load_failed = False
    return adapter


@pytest.fixture
def mock_model_failing():
    """Mock model that raises on extract."""
    adapter = MagicMock()
    adapter.extract.side_effect = RuntimeError("Model crashed")
    adapter._load_failed = False
    return adapter


# =============================================================================
# Test Classes
# =============================================================================


class TestMultiModelNERAdapterInit:
    """Test initialization and configuration."""

    def test_single_model_backward_compatible(self):
        """Single model name works like SpacyNERAdapter."""
        adapter = MultiModelNERAdapter(["en_custom_ner"])
        assert len(adapter._model_names) == 1

    def test_multiple_models_stored(self):
        """Multiple model names are stored for lazy loading."""
        adapter = MultiModelNERAdapter(["en_custom_ner", "en_ner_bc5cdr_md"])
        assert len(adapter._model_names) == 2

    def test_empty_model_list_accepted(self):
        """Empty list is accepted (returns empty on extract)."""
        adapter = MultiModelNERAdapter([])
        assert len(adapter._model_names) == 0

    def test_adapters_not_loaded_at_init(self):
        """Models are NOT loaded during __init__ (lazy loading)."""
        adapter = MultiModelNERAdapter(["en_custom_ner", "en_ner_bc5cdr_md"])
        assert adapter._adapters is None or len(adapter._adapters) == 0


class TestMultiModelNERAdapterExtract:
    """Test entity extraction with multiple models."""

    def test_single_model_returns_entities(self, mock_model_general):
        """Single model returns its entities unchanged."""
        adapter = MultiModelNERAdapter(["general"])
        adapter._adapters = [mock_model_general]
        adapter._loaded = True

        result = adapter.extract("test text")

        assert result["person"] == ["Dr. Sarah Chen"]
        assert result["organization"] == ["Mayo Clinic", "Pfizer Inc."]
        assert result["date"] == ["January 2025"]

    def test_two_models_merge_disjoint_entities(
        self, mock_model_general, mock_model_medical
    ):
        """Disjoint entity types from two models are merged (union)."""
        adapter = MultiModelNERAdapter(["general", "medical"])
        adapter._adapters = [mock_model_general, mock_model_medical]
        adapter._loaded = True

        result = adapter.extract("test text")

        # General model entities
        assert result["person"] == ["Dr. Sarah Chen"]
        assert result["organization"] == ["Mayo Clinic", "Pfizer Inc."]
        # Medical model entities
        assert result["drug"] == ["Metformin"]
        assert result["disease"] == ["Type 2 Diabetes"]

    def test_three_models_merge_all_domains(
        self, mock_model_general, mock_model_medical, mock_model_legal
    ):
        """Three models: general + medical + legal all merged."""
        adapter = MultiModelNERAdapter(["general", "medical", "legal"])
        adapter._adapters = [
            mock_model_general,
            mock_model_medical,
            mock_model_legal,
        ]
        adapter._loaded = True

        result = adapter.extract("test text")

        assert "person" in result
        assert "drug" in result
        assert "case_name" in result
        assert "provision" in result
        assert len(result) >= 7  # at least 7 distinct entity types

    def test_duplicate_entity_deduped_case_insensitive(
        self, mock_model_general, mock_model_medical_overlap
    ):
        """Same entity from multiple models is deduplicated (case-insensitive)."""
        adapter = MultiModelNERAdapter(["general", "medical"])
        adapter._adapters = [mock_model_general, mock_model_medical_overlap]
        adapter._loaded = True

        result = adapter.extract("test text")

        # "Mayo Clinic" from both models → only once
        mayo_count = sum(
            1 for v in result.get("organization", [])
            if v.lower() == "mayo clinic"
        )
        assert mayo_count == 1

        # "Dr. Sarah Chen" / "dr. sarah chen" → only once
        chen_count = sum(
            1 for v in result.get("person", [])
            if v.lower() == "dr. sarah chen"
        )
        assert chen_count == 1

    def test_same_entity_different_type_both_kept(self):
        """Same text tagged as different types → both kept."""
        model_a = MagicMock()
        model_a.extract.return_value = {"drug": ["Metformin"]}
        model_a._load_failed = False

        model_b = MagicMock()
        model_b.extract.return_value = {"chemical": ["Metformin"]}
        model_b._load_failed = False

        adapter = MultiModelNERAdapter(["a", "b"])
        adapter._adapters = [model_a, model_b]
        adapter._loaded = True

        result = adapter.extract("test text")

        assert "Metformin" in result.get("drug", [])
        assert "Metformin" in result.get("chemical", [])

    def test_model_failure_returns_partial_results(
        self, mock_model_general, mock_model_failing, mock_model_medical
    ):
        """If one model throws, other models' results are still returned."""
        adapter = MultiModelNERAdapter(["general", "failing", "medical"])
        adapter._adapters = [
            mock_model_general,
            mock_model_failing,
            mock_model_medical,
        ]
        adapter._loaded = True

        result = adapter.extract("test text")

        # General model results present
        assert "person" in result
        # Medical model results present
        assert "drug" in result
        # No crash

    def test_empty_text_returns_empty(self, mock_model_general):
        """Empty string returns empty dict."""
        mock_model_general.extract.return_value = {}

        adapter = MultiModelNERAdapter(["general"])
        adapter._adapters = [mock_model_general]
        adapter._loaded = True

        result = adapter.extract("")
        assert result == {}

    def test_extract_returns_dict_of_lists(
        self, mock_model_general, mock_model_medical
    ):
        """Return type is Dict[str, List[str]]."""
        adapter = MultiModelNERAdapter(["general", "medical"])
        adapter._adapters = [mock_model_general, mock_model_medical]
        adapter._loaded = True

        result = adapter.extract("test text")

        assert isinstance(result, dict)
        for key, values in result.items():
            assert isinstance(key, str)
            assert isinstance(values, list)
            for v in values:
                assert isinstance(v, str)


class TestMultiModelNERAdapterMerge:
    """Test the static _merge_all method directly."""

    def test_merge_empty_list(self):
        """Empty results list → empty dict."""
        assert MultiModelNERAdapter._merge_all([]) == {}

    def test_merge_single_result(self):
        """Single result passed through unchanged."""
        result = {"person": ["John"], "organization": ["Acme"]}
        merged = MultiModelNERAdapter._merge_all([result])
        assert merged == result

    def test_merge_two_disjoint(self):
        """Two disjoint results → union."""
        a = {"person": ["John"]}
        b = {"drug": ["Aspirin"]}
        merged = MultiModelNERAdapter._merge_all([a, b])
        assert merged["person"] == ["John"]
        assert merged["drug"] == ["Aspirin"]

    def test_merge_overlapping_deduplicates(self):
        """Same value in same type → kept once."""
        a = {"person": ["John Smith"]}
        b = {"person": ["John Smith", "Jane Doe"]}
        merged = MultiModelNERAdapter._merge_all([a, b])
        assert merged["person"].count("John Smith") == 1
        assert "Jane Doe" in merged["person"]

    def test_merge_preserves_order_first_model_wins(self):
        """First model's values appear first in the merged list."""
        a = {"person": ["Alice"]}
        b = {"person": ["Bob"]}
        merged = MultiModelNERAdapter._merge_all([a, b])
        assert merged["person"][0] == "Alice"
        assert merged["person"][1] == "Bob"

    def test_merge_case_insensitive_dedup(self):
        """'metformin' and 'Metformin' → kept once (first wins)."""
        a = {"drug": ["Metformin"]}
        b = {"drug": ["metformin", "Aspirin"]}
        merged = MultiModelNERAdapter._merge_all([a, b])
        drug_lower = [d.lower() for d in merged["drug"]]
        assert drug_lower.count("metformin") == 1
        assert "aspirin" in drug_lower

    def test_merge_empty_plus_populated(self):
        """{} + populated → populated."""
        a: dict = {}
        b = {"person": ["John"]}
        merged = MultiModelNERAdapter._merge_all([a, b])
        assert merged["person"] == ["John"]

    def test_merge_three_results(self):
        """Three results merged correctly."""
        a = {"person": ["Alice"]}
        b = {"drug": ["Aspirin"]}
        c = {"case_name": ["Smith v Jones"]}
        merged = MultiModelNERAdapter._merge_all([a, b, c])
        assert len(merged) == 3


class TestMultiModelNERAdapterLazyLoading:
    """Test lazy loading and caching of models."""

    @patch(
        "app.features.intelligence.extractors.multi_model_ner.SpacyNERAdapter"
    )
    def test_models_lazy_loaded_on_first_extract(self, MockAdapter):
        """Models are loaded on first extract(), not at __init__."""
        mock_instance = MagicMock()
        mock_instance.extract.return_value = {"person": ["Test"]}
        mock_instance._load_failed = False
        MockAdapter.return_value = mock_instance

        adapter = MultiModelNERAdapter(["en_custom_ner"])
        # Not loaded yet
        MockAdapter.assert_not_called()

        # First extract triggers load
        adapter.extract("test")
        MockAdapter.assert_called_once_with("en_custom_ner")

    @patch(
        "app.features.intelligence.extractors.multi_model_ner.SpacyNERAdapter"
    )
    def test_models_cached_after_first_extract(self, MockAdapter):
        """Second extract doesn't reload models."""
        mock_instance = MagicMock()
        mock_instance.extract.return_value = {}
        mock_instance._load_failed = False
        MockAdapter.return_value = mock_instance

        adapter = MultiModelNERAdapter(["en_custom_ner"])
        adapter.extract("first")
        adapter.extract("second")

        # Only loaded once
        MockAdapter.assert_called_once()

    @patch(
        "app.features.intelligence.extractors.multi_model_ner.SpacyNERAdapter"
    )
    def test_failed_model_skipped_gracefully(self, MockAdapter):
        """Model that fails to load is skipped, others still work."""
        good = MagicMock()
        good.extract.return_value = {"person": ["Test"]}
        good._load_failed = False

        bad = MagicMock()
        bad._load_failed = True

        MockAdapter.side_effect = [good, bad]

        adapter = MultiModelNERAdapter(["good_model", "bad_model"])
        result = adapter.extract("test")

        assert "person" in result


class TestMultiModelNERAdapterBatch:
    """Test batch extraction."""

    def test_extract_batch_returns_list_of_dicts(self, mock_model_general):
        """extract_batch returns one dict per input text."""
        adapter = MultiModelNERAdapter(["general"])
        adapter._adapters = [mock_model_general]
        adapter._loaded = True

        results = adapter.extract_batch(["text1", "text2", "text3"])

        assert isinstance(results, list)
        assert len(results) == 3
        for r in results:
            assert isinstance(r, dict)

    def test_extract_batch_empty_list(self, mock_model_general):
        """Empty input list → empty output list."""
        adapter = MultiModelNERAdapter(["general"])
        adapter._adapters = [mock_model_general]
        adapter._loaded = True

        results = adapter.extract_batch([])
        assert results == []


class TestMultiModelNERAdapterThreadSafety:
    """Tests for thread-safe extraction via threading.Lock."""

    def test_has_lock_attribute(self):
        """MultiModelNERAdapter must have a threading.Lock."""
        adapter = MultiModelNERAdapter(["model_a"])
        assert hasattr(adapter, "_lock"), "MultiModelNERAdapter must have a _lock attribute"
        import threading
        assert isinstance(adapter._lock, type(threading.Lock()))

    def test_concurrent_extract_no_crash(self, mock_model_general, mock_model_medical):
        """Multiple threads calling extract() concurrently produce valid results."""
        import concurrent.futures

        adapter = MultiModelNERAdapter(["general", "medical"])
        adapter._adapters = [mock_model_general, mock_model_medical]
        adapter._loaded = True

        results = []
        errors = []

        def worker(i):
            try:
                result = adapter.extract(f"Text {i}")
                results.append(result)
            except Exception as e:
                errors.append(e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(worker, i) for i in range(8)]
            concurrent.futures.wait(futures)

        assert len(errors) == 0, f"Errors during concurrent extraction: {errors}"
        assert len(results) == 8

    @patch(
        "app.features.intelligence.extractors.multi_model_ner.SpacyNERAdapter"
    )
    def test_concurrent_ensure_loaded_no_double_load(self, MockAdapter):
        """Concurrent extract() calls must load models only once."""
        import concurrent.futures
        import threading
        import time

        load_count = 0
        load_lock = threading.Lock()

        def slow_adapter_factory(name):
            nonlocal load_count
            with load_lock:
                load_count += 1
            time.sleep(0.05)  # Simulate slow model load
            mock = MagicMock()
            mock.extract.return_value = {"person": ["Test"]}
            mock._load_failed = False
            return mock

        MockAdapter.side_effect = slow_adapter_factory

        adapter = MultiModelNERAdapter(["model_a"])

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(adapter.extract, f"text {i}") for i in range(4)]
            concurrent.futures.wait(futures)

        # Model should only be loaded once despite 4 concurrent calls
        assert load_count == 1, f"Model loaded {load_count} times (expected 1)"


# =============================================================================
# TestSelectNERModels — Classification-aware NER model routing
# =============================================================================

from app.features.intelligence.extractors.multi_model_ner import (
    select_ner_models,
    CATEGORY_TO_DOMAIN_MODELS,
)

ALL_MODELS = [
    "en_core_web_sm",
    "en_leepi_medical_md",
    "en_leepi_financial_md",
    "en_leepi_legal_md",
    "en_leepi_scitech_md",
    "en_leepi_culture_md",
]


class TestSelectNERModels:
    """Test classification-aware NER model selection."""

    def test_medical_high_confidence(self):
        """Medical doc → core + medical + scitech."""
        result = select_ner_models("medical", 0.9, ALL_MODELS)
        assert result[0] == "en_core_web_sm"
        assert "en_leepi_medical_md" in result
        assert "en_leepi_scitech_md" in result
        assert len(result) == 3

    def test_low_confidence_returns_all(self):
        """Low confidence → all models (can't trust classification)."""
        result = select_ner_models("medical", 0.3, ALL_MODELS)
        assert result == ALL_MODELS

    def test_unknown_category_returns_all(self):
        """Unknown category → all models."""
        result = select_ner_models("unknown_xyz", 0.95, ALL_MODELS)
        assert result == ALL_MODELS

    def test_other_returns_all(self):
        """'other' category → all models (can't narrow)."""
        result = select_ner_models("other", 0.99, ALL_MODELS)
        assert result == ALL_MODELS

    def test_contract_maps_to_legal_and_financial(self):
        """Contract → core + legal + financial."""
        result = select_ner_models("contract", 0.85, ALL_MODELS)
        assert result[0] == "en_core_web_sm"
        assert "en_leepi_legal_md" in result
        assert "en_leepi_financial_md" in result

    def test_report_multi_domain(self):
        """Report → core + financial + scitech."""
        result = select_ner_models("report", 0.8, ALL_MODELS)
        assert result[0] == "en_core_web_sm"
        assert "en_leepi_financial_md" in result
        assert "en_leepi_scitech_md" in result

    def test_email_core_only(self):
        """Email → core only (no domain models)."""
        result = select_ner_models("email", 0.9, ALL_MODELS)
        assert result == ["en_core_web_sm"]

    def test_always_starts_with_core(self):
        """Every category starts with en_core_web_sm."""
        for cat in CATEGORY_TO_DOMAIN_MODELS:
            result = select_ner_models(cat, 0.9, ALL_MODELS)
            assert result[0] == "en_core_web_sm", f"Category '{cat}' doesn't start with en_core_web_sm"

    def test_respects_available_models(self):
        """Only selects models that are in all_model_names."""
        limited = ["en_core_web_sm", "en_leepi_legal_md"]
        result = select_ner_models("medical", 0.9, limited)
        assert "en_core_web_sm" in result
        assert "en_leepi_medical_md" not in result

    def test_custom_confidence_threshold(self):
        """Confidence threshold is configurable."""
        result = select_ner_models("medical", 0.5, ALL_MODELS, confidence_threshold=0.4)
        assert len(result) < len(ALL_MODELS)
        result2 = select_ner_models("medical", 0.5, ALL_MODELS, confidence_threshold=0.6)
        assert result2 == ALL_MODELS

    def test_financial_maps_correctly(self):
        """Financial doc → core + financial only."""
        result = select_ner_models("financial", 0.9, ALL_MODELS)
        assert result == ["en_core_web_sm", "en_leepi_financial_md"]


# =============================================================================
# TestPipelineModelOverride — ChunkEnrichmentPipeline ner_model_names param
# =============================================================================


class TestPipelineModelOverride:
    """Test that ChunkEnrichmentPipeline respects ner_model_names override."""

    @patch("app.features.intelligence.extractors.multi_model_ner.MultiModelNERAdapter")
    def test_pipeline_uses_override_models(self, MockMultiNER):
        """When ner_model_names provided, pipeline uses those models."""
        from app.features.intelligence.extractors.pipeline import ChunkEnrichmentPipeline

        settings = MagicMock()
        settings.NER_MODELS = "en_core_web_sm,en_leepi_medical_md,en_leepi_financial_md"
        settings.ENABLE_SPACY_NER = True

        override = ["en_core_web_sm", "en_leepi_medical_md"]
        pipeline = ChunkEnrichmentPipeline(settings, ner_model_names=override)

        _ = pipeline.spacy

        MockMultiNER.assert_called_once_with(override)

    @patch("app.features.intelligence.extractors.multi_model_ner.MultiModelNERAdapter")
    def test_pipeline_none_override_uses_settings(self, MockMultiNER):
        """When ner_model_names=None, falls back to settings.NER_MODELS."""
        from app.features.intelligence.extractors.pipeline import ChunkEnrichmentPipeline

        settings = MagicMock()
        settings.NER_MODELS = "en_core_web_sm,en_leepi_medical_md"
        settings.ENABLE_SPACY_NER = True

        pipeline = ChunkEnrichmentPipeline(settings, ner_model_names=None)

        _ = pipeline.spacy

        MockMultiNER.assert_called_once_with(["en_core_web_sm", "en_leepi_medical_md"])
