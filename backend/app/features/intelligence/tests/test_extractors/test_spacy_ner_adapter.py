"""
Tests for the spaCy NER adapter.
"""

import pytest
from unittest.mock import patch, MagicMock

from app.features.intelligence.extractors.spacy_ner_adapter import SpacyNERAdapter


class MockEntity:
    """Mock spaCy entity."""

    def __init__(self, text: str, label: str):
        self.text = text
        self.label_ = label


class MockDoc:
    """Mock spaCy Doc object."""

    def __init__(self, entities):
        self.ents = [MockEntity(t, l) for t, l in entities]


@pytest.fixture
def mock_nlp():
    """Create a mock spaCy nlp pipeline."""
    nlp = MagicMock()
    return nlp


@pytest.fixture
def adapter_with_mock(mock_nlp):
    """Create a SpacyNERAdapter with a pre-loaded mock nlp."""
    adapter = SpacyNERAdapter(model_name="en_core_web_sm")
    adapter._nlp = mock_nlp
    return adapter


class TestSpacyNERAdapterInit:
    """Tests for adapter initialization."""

    def test_default_model_name(self):
        adapter = SpacyNERAdapter()
        assert adapter._model_name == "en_core_web_sm"

    def test_custom_model_name(self):
        adapter = SpacyNERAdapter("en_core_web_lg")
        assert adapter._model_name == "en_core_web_lg"

    def test_nlp_not_loaded_initially(self):
        adapter = SpacyNERAdapter()
        assert adapter._nlp is None

    def test_load_failed_initially_false(self):
        adapter = SpacyNERAdapter()
        assert adapter._load_failed is False


class TestSpacyNERAdapterLabelMap:
    """Tests for the entity label mapping."""

    def test_person_mapped(self):
        assert SpacyNERAdapter.LABEL_MAP["PERSON"] == "person"

    def test_org_mapped(self):
        assert SpacyNERAdapter.LABEL_MAP["ORG"] == "organization"

    def test_gpe_mapped_to_location(self):
        assert SpacyNERAdapter.LABEL_MAP["GPE"] == "location"

    def test_loc_mapped_to_location(self):
        assert SpacyNERAdapter.LABEL_MAP["LOC"] == "location"

    def test_date_mapped(self):
        assert SpacyNERAdapter.LABEL_MAP["DATE"] == "date"

    def test_money_mapped(self):
        assert SpacyNERAdapter.LABEL_MAP["MONEY"] == "money"

    def test_product_mapped(self):
        assert SpacyNERAdapter.LABEL_MAP["PRODUCT"] == "product"

    def test_event_mapped(self):
        assert SpacyNERAdapter.LABEL_MAP["EVENT"] == "event"


class TestSpacyNERAdapterExtraction:
    """Tests for entity extraction."""

    def test_extracts_person(self, adapter_with_mock, mock_nlp):
        mock_nlp.return_value = MockDoc([("John Smith", "PERSON")])
        result = adapter_with_mock.extract("John Smith is a developer")
        assert result == {"person": ["John Smith"]}

    def test_extracts_organization(self, adapter_with_mock, mock_nlp):
        mock_nlp.return_value = MockDoc([("Acme Corp", "ORG")])
        result = adapter_with_mock.extract("Acme Corp announced results")
        assert result == {"organization": ["Acme Corp"]}

    def test_extracts_location_from_gpe(self, adapter_with_mock, mock_nlp):
        mock_nlp.return_value = MockDoc([("New York", "GPE")])
        result = adapter_with_mock.extract("Meeting in New York")
        assert result == {"location": ["New York"]}

    def test_extracts_location_from_loc(self, adapter_with_mock, mock_nlp):
        mock_nlp.return_value = MockDoc([("Mount Everest", "LOC")])
        result = adapter_with_mock.extract("Climbed Mount Everest")
        assert result == {"location": ["Mount Everest"]}

    def test_merges_gpe_and_loc_into_location(self, adapter_with_mock, mock_nlp):
        mock_nlp.return_value = MockDoc([
            ("Paris", "GPE"),
            ("The Alps", "LOC"),
        ])
        result = adapter_with_mock.extract("Paris and The Alps")
        assert "location" in result
        assert "Paris" in result["location"]
        assert "The Alps" in result["location"]

    def test_extracts_date(self, adapter_with_mock, mock_nlp):
        mock_nlp.return_value = MockDoc([("January 2025", "DATE")])
        result = adapter_with_mock.extract("In January 2025")
        assert result == {"date": ["January 2025"]}

    def test_extracts_money(self, adapter_with_mock, mock_nlp):
        mock_nlp.return_value = MockDoc([("$5 million", "MONEY")])
        result = adapter_with_mock.extract("Revenue of $5 million")
        assert result == {"money": ["$5 million"]}

    def test_multiple_entity_types(self, adapter_with_mock, mock_nlp):
        mock_nlp.return_value = MockDoc([
            ("Alice", "PERSON"),
            ("Google", "ORG"),
            ("2024", "DATE"),
        ])
        result = adapter_with_mock.extract("Alice at Google in 2024")
        assert "person" in result
        assert "organization" in result
        assert "date" in result

    def test_deduplicates_entities(self, adapter_with_mock, mock_nlp):
        mock_nlp.return_value = MockDoc([
            ("Alice", "PERSON"),
            ("Alice", "PERSON"),
        ])
        result = adapter_with_mock.extract("Alice met Alice")
        assert result["person"] == ["Alice"]

    def test_skips_unmapped_labels(self, adapter_with_mock, mock_nlp):
        mock_nlp.return_value = MockDoc([
            ("something", "UNKNOWN_LABEL"),
            ("another", "NOT_IN_MAP"),
        ])
        result = adapter_with_mock.extract("something another")
        assert result == {}

    def test_skips_empty_entity_text(self, adapter_with_mock, mock_nlp):
        mock_nlp.return_value = MockDoc([
            ("  ", "PERSON"),
        ])
        result = adapter_with_mock.extract("empty entity")
        assert result == {}

    def test_empty_text(self, adapter_with_mock, mock_nlp):
        mock_nlp.return_value = MockDoc([])
        result = adapter_with_mock.extract("")
        assert result == {}


class TestSpacyNERAdapterLoading:
    """Tests for lazy loading behavior."""

    def test_lazy_loads_on_first_extract(self):
        adapter = SpacyNERAdapter()
        mock_spacy_mod = MagicMock()
        mock_nlp = MagicMock(return_value=MockDoc([]))
        mock_spacy_mod.load.return_value = mock_nlp

        with patch.dict("sys.modules", {"spacy": mock_spacy_mod}):
            adapter._load()
            mock_spacy_mod.load.assert_called_once_with("en_core_web_sm")
            assert adapter._nlp is mock_nlp

    def test_returns_empty_when_spacy_not_installed(self):
        adapter = SpacyNERAdapter()
        adapter._load_failed = True
        result = adapter.extract("John Smith works at Google")
        assert result == {}

    def test_returns_empty_when_model_not_found(self):
        adapter = SpacyNERAdapter("nonexistent_model")
        adapter._load_failed = True
        result = adapter.extract("test text")
        assert result == {}

    def test_does_not_retry_after_failure(self):
        adapter = SpacyNERAdapter()
        adapter._load_failed = True
        # Should not attempt to load again
        adapter._load()
        assert adapter._nlp is None

    def test_graceful_on_extraction_error(self, adapter_with_mock, mock_nlp):
        mock_nlp.side_effect = RuntimeError("Processing failed")
        result = adapter_with_mock.extract("some text")
        assert result == {}


class TestSpacyNERAdapterThreadSafety:
    """Tests for thread-safe extraction via threading.Lock."""

    def test_has_lock_attribute(self):
        """Adapter must have a threading.Lock for thread safety."""
        adapter = SpacyNERAdapter()
        assert hasattr(adapter, "_lock"), "SpacyNERAdapter must have a _lock attribute"
        import threading
        assert isinstance(adapter._lock, type(threading.Lock()))

    def test_concurrent_extract_no_corruption(self, mock_nlp):
        """Multiple threads calling extract() concurrently produce valid results."""
        import concurrent.futures
        import threading

        adapter = SpacyNERAdapter()
        adapter._nlp = mock_nlp

        call_count = 0
        count_lock = threading.Lock()

        def mock_nlp_call(text):
            nonlocal call_count
            with count_lock:
                call_count += 1
            return MockDoc([("Alice", "PERSON"), ("Acme", "ORG")])

        mock_nlp.side_effect = mock_nlp_call

        results = []
        errors = []

        def worker(i):
            try:
                result = adapter.extract(f"Text {i} about Alice at Acme")
                results.append(result)
            except Exception as e:
                errors.append(e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(worker, i) for i in range(8)]
            concurrent.futures.wait(futures)

        assert len(errors) == 0, f"Errors during concurrent extraction: {errors}"
        assert len(results) == 8
        for result in results:
            assert "person" in result
            assert "Alice" in result["person"]

    def test_lock_serializes_load(self):
        """Concurrent calls to extract() must not double-load the model."""
        import concurrent.futures
        import threading

        load_count = 0
        load_lock = threading.Lock()

        adapter = SpacyNERAdapter()

        original_load = adapter._load

        def counting_load():
            nonlocal load_count
            with load_lock:
                load_count += 1
            # Simulate slow load
            import time
            time.sleep(0.05)
            adapter._nlp = MagicMock(return_value=MockDoc([]))
            adapter._load_failed = False

        adapter._load = counting_load

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(adapter.extract, f"text {i}") for i in range(4)]
            concurrent.futures.wait(futures)

        # With proper locking, load should only be called once
        assert load_count == 1, f"Model loaded {load_count} times (expected 1)"


class TestSpacyNERAdapterExtractBatch:
    """Tests for batched entity extraction via nlp.pipe()."""

    def test_empty_list_returns_empty(self, adapter_with_mock):
        result = adapter_with_mock.extract_batch([])
        assert result == []

    def test_returns_one_result_per_text(self, adapter_with_mock, mock_nlp):
        mock_nlp.pipe.return_value = [
            MockDoc([("Alice", "PERSON")]),
            MockDoc([("Google", "ORG")]),
            MockDoc([]),
        ]
        result = adapter_with_mock.extract_batch(["text1", "text2", "text3"])
        assert len(result) == 3

    def test_extracts_entities_per_text(self, adapter_with_mock, mock_nlp):
        mock_nlp.pipe.return_value = [
            MockDoc([("Alice", "PERSON"), ("Google", "ORG")]),
            MockDoc([("$100", "MONEY")]),
        ]
        result = adapter_with_mock.extract_batch(["text1", "text2"])
        assert result[0] == {"person": ["Alice"], "organization": ["Google"]}
        assert result[1] == {"money": ["$100"]}

    def test_uses_nlp_pipe_not_nlp_call(self, adapter_with_mock, mock_nlp):
        """Must use nlp.pipe() for batching, not nlp() per text."""
        mock_nlp.pipe.return_value = [MockDoc([]), MockDoc([])]
        adapter_with_mock.extract_batch(["a", "b"])
        mock_nlp.pipe.assert_called_once_with(["a", "b"], batch_size=32)
        mock_nlp.assert_not_called()  # nlp(text) should NOT be called

    def test_returns_empty_dicts_when_model_not_loaded(self):
        adapter = SpacyNERAdapter()
        adapter._load_failed = True
        result = adapter.extract_batch(["text1", "text2"])
        assert result == [{}, {}]

    def test_returns_empty_dicts_on_pipe_error(self, adapter_with_mock, mock_nlp):
        mock_nlp.pipe.side_effect = RuntimeError("pipe failed")
        result = adapter_with_mock.extract_batch(["text1", "text2"])
        assert result == [{}, {}]

    def test_deduplicates_within_each_doc(self, adapter_with_mock, mock_nlp):
        mock_nlp.pipe.return_value = [
            MockDoc([("Alice", "PERSON"), ("Alice", "PERSON")]),
        ]
        result = adapter_with_mock.extract_batch(["text"])
        assert result[0]["person"] == ["Alice"]

    def test_lowercase_entityruler_labels_pass_through(self, adapter_with_mock, mock_nlp):
        mock_nlp.pipe.return_value = [
            MockDoc([("aspirin", "drug")]),
        ]
        result = adapter_with_mock.extract_batch(["aspirin text"])
        assert "drug" in result[0]  # lowercase EntityRuler label passes through LABEL_MAP
