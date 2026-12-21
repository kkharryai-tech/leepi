"""
TDD tests for FastFit document classifier and embedding provider.

All tests mock the fastfit import — no real model needed.
Tests follow the same pattern as test_enrichment_pipeline.py.
"""

import gc
import sys
import pytest
import json
import threading
from typing import NamedTuple
from unittest.mock import MagicMock, patch, PropertyMock


# ---------------------------------------------------------------------------
# TestFastFitClassifier — Core classification logic
# ---------------------------------------------------------------------------
class TestFastFitClassifier:
    """Tests for FastFitClassifier lazy-load, classify, and encode."""

    def _make_classifier(self, model_path: str = "models/test", confidence_threshold: float = 0.7):
        """Helper to create a classifier instance without triggering _load()."""
        from app.features.intelligence.extractors.fastfit_classifier import FastFitClassifier
        return FastFitClassifier(model_path=model_path, confidence_threshold=confidence_threshold)

    def test_classify_returns_category_and_confidence(self):
        """FastFit.classify() returns a ClassificationResult NamedTuple with category + confidence."""
        import torch
        from app.features.intelligence.extractors.fastfit_classifier import FastFitClassifier, ClassificationResult

        clf = self._make_classifier()

        # Mock the loaded model and tokenizer
        mock_model = MagicMock()
        # inference_forward returns logits — softmax([0.1, 0.05, 0.02, 2.5]) → medical wins
        mock_model.inference_forward.return_value = torch.tensor([[0.1, 0.05, 0.02, 2.5]])
        mock_model.eval = MagicMock()

        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

        clf._model = mock_model
        clf._tokenizer = mock_tokenizer
        clf._labels = ["contract", "financial", "invoice", "medical"]

        result = clf.classify("Patient presented with chest pain")

        assert isinstance(result, ClassificationResult)
        assert result.category == "medical"
        assert result.confidence > 0.7  # softmax of 2.5 vs low values
        mock_model.inference_forward.assert_called_once()

    def test_classify_graceful_degradation_when_model_not_loaded(self):
        """Returns ('other', 0.0) when model is not loaded (e.g., model file missing)."""
        clf = self._make_classifier()
        clf._load_failed = True

        result = clf.classify("Some document text")

        assert result.category == "other"
        assert result.confidence == 0.0

    def test_classify_graceful_degradation_on_inference_error(self):
        """Returns ('other', 0.0) when inference_forward() raises an exception."""
        clf = self._make_classifier()
        mock_model = MagicMock()
        mock_model.inference_forward.side_effect = RuntimeError("CUDA out of memory")
        mock_tokenizer = MagicMock()
        import torch
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1]]),
            "attention_mask": torch.tensor([[1]]),
        }
        clf._model = mock_model
        clf._tokenizer = mock_tokenizer
        clf._labels = ["other"]

        result = clf.classify("Some document text")

        assert result.category == "other"
        assert result.confidence == 0.0

    def test_load_sets_load_failed_on_import_error(self):
        """_load() sets _load_failed=True when fastfit package is not installed."""
        clf = self._make_classifier()

        with patch.dict("sys.modules", {"fastfit": None, "fastfit.modeling": None}):
            clf._load()

        assert clf._load_failed is True
        assert clf._model is None

    def test_load_sets_load_failed_on_missing_model_path(self):
        """_load() sets _load_failed=True when model path doesn't exist."""
        clf = self._make_classifier(model_path="/nonexistent/path/to/model")

        mock_fastfit_module = MagicMock()
        mock_fastfit_module.FastFit.from_pretrained.side_effect = OSError("No such file or directory")

        with patch.dict("sys.modules", {"fastfit": MagicMock(), "fastfit.modeling": mock_fastfit_module}):
            with patch("transformers.AutoTokenizer.from_pretrained", side_effect=OSError("No such file")):
                clf._load()

        assert clf._load_failed is True
        assert clf._model is None

    def test_lazy_load_only_triggers_once(self):
        """Second classify() call does NOT re-attempt _load() after first failure."""
        clf = self._make_classifier()
        clf._load_failed = True

        with patch.object(clf, "_load") as mock_load:
            clf.classify("text 1")
            clf.classify("text 2")
            mock_load.assert_not_called()

    def test_classify_respects_max_chars_truncation(self):
        """Text is truncated to max_chars before being sent to model."""
        import torch
        clf = self._make_classifier()

        mock_model = MagicMock()
        mock_model.inference_forward.return_value = torch.tensor([[0.85, 0.1, 0.05]])
        mock_model.eval = MagicMock()

        captured_texts = []
        mock_tokenizer = MagicMock()

        def capture_tokenize(texts, **kwargs):
            captured_texts.extend(texts)
            return {
                "input_ids": torch.tensor([[1, 2]]),
                "attention_mask": torch.tensor([[1, 1]]),
            }

        mock_tokenizer.side_effect = capture_tokenize
        clf._model = mock_model
        clf._tokenizer = mock_tokenizer
        clf._labels = ["report", "invoice", "other"]

        long_text = "x" * 5000
        clf.classify(long_text, max_chars=100)

        # The query text (second call to tokenizer) should be truncated
        # First call is for labels, second is for query
        query_text = captured_texts[-1]
        assert len(query_text) == 100

    def test_load_reads_labels_from_json(self):
        """_load() reads labels.json from model directory."""
        import tempfile
        import os

        with tempfile.TemporaryDirectory() as tmpdir:
            # Write labels.json
            labels = ["contract", "financial", "medical", "other"]
            with open(os.path.join(tmpdir, "labels.json"), "w") as f:
                json.dump(labels, f)

            clf = self._make_classifier(model_path=tmpdir)

            mock_fastfit_mod = MagicMock()
            mock_model = MagicMock()
            mock_fastfit_mod.FastFit.from_pretrained.return_value = mock_model

            mock_tokenizer = MagicMock()

            mock_transformers = MagicMock()
            mock_transformers.AutoTokenizer.from_pretrained.return_value = mock_tokenizer

            with patch.dict("sys.modules", {
                "fastfit": MagicMock(),
                "fastfit.modeling": mock_fastfit_mod,
                "transformers": mock_transformers,
            }):
                clf._load()

            assert clf._labels == labels
            assert clf._model is mock_model
            assert clf._tokenizer is mock_tokenizer

    def test_encode_returns_embedding_vector(self):
        """encode() returns a list of floats from the model body."""
        import numpy as np
        clf = self._make_classifier()

        mock_model = MagicMock()
        mock_model.get_model_body.return_value.encode.return_value = np.array([0.1, 0.2, 0.3, 0.4])
        clf._model = mock_model

        result = clf.encode("test text")

        assert isinstance(result, list)
        assert len(result) == 4
        assert all(isinstance(x, float) for x in result)

    def test_encode_returns_zeros_when_model_not_loaded(self):
        """encode() returns zero vector when model unavailable."""
        clf = self._make_classifier()
        clf._load_failed = True

        result = clf.encode("test text")

        assert isinstance(result, list)
        assert all(x == 0.0 for x in result)

    def test_encode_batch_returns_list_of_vectors(self):
        """encode_batch() returns list of embedding vectors."""
        import numpy as np
        clf = self._make_classifier()

        mock_model = MagicMock()
        mock_model.get_model_body.return_value.encode.return_value = np.array([
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ])
        clf._model = mock_model

        result = clf.encode_batch(["text 1", "text 2"])

        assert isinstance(result, list)
        assert len(result) == 2
        assert all(isinstance(v, list) for v in result)


# ---------------------------------------------------------------------------
# TestFastFitEmbeddingProvider — IEmbeddingProvider protocol implementation
# ---------------------------------------------------------------------------
class TestFastFitEmbeddingProvider:
    """Tests for FastFitEmbeddingProvider that wraps FastFitClassifier for SemanticDiffEngine."""

    def _make_provider(self, classifier=None):
        """Helper to create a provider with optional mock classifier."""
        from app.features.intelligence.extractors.fastfit_classifier import FastFitEmbeddingProvider
        return FastFitEmbeddingProvider(classifier=classifier)

    def test_embed_returns_list_of_floats(self):
        """embed() delegates to classifier.encode() and returns list[float]."""
        mock_clf = MagicMock()
        mock_clf.encode.return_value = [0.1, 0.2, 0.3, 0.4]

        provider = self._make_provider(classifier=mock_clf)
        result = provider.embed("test text")

        assert result == [0.1, 0.2, 0.3, 0.4]
        mock_clf.encode.assert_called_once_with("test text")

    def test_embed_batch_returns_list_of_lists(self):
        """embed_batch() delegates to classifier.encode_batch()."""
        mock_clf = MagicMock()
        mock_clf.encode_batch.return_value = [[0.1, 0.2], [0.3, 0.4]]

        provider = self._make_provider(classifier=mock_clf)
        result = provider.embed_batch(["text 1", "text 2"])

        assert result == [[0.1, 0.2], [0.3, 0.4]]
        mock_clf.encode_batch.assert_called_once_with(["text 1", "text 2"])

    def test_embed_falls_back_to_zeros_when_classifier_unavailable(self):
        """Returns zero vectors when classifier is None (graceful degradation)."""
        provider = self._make_provider(classifier=None)
        result = provider.embed("test text")

        assert isinstance(result, list)
        assert len(result) > 0
        assert all(x == 0.0 for x in result)

    def test_implements_iembedding_provider_protocol(self):
        """FastFitEmbeddingProvider satisfies the IEmbeddingProvider protocol."""
        from app.features.diff.engines.semantic_diff import IEmbeddingProvider
        from app.features.intelligence.extractors.fastfit_classifier import FastFitEmbeddingProvider

        mock_clf = MagicMock()
        mock_clf.encode.return_value = [0.1]
        mock_clf.encode_batch.return_value = [[0.1]]
        provider = FastFitEmbeddingProvider(classifier=mock_clf)

        assert isinstance(provider, IEmbeddingProvider)


# ---------------------------------------------------------------------------
# TestSingleton — Module-level singleton management
# ---------------------------------------------------------------------------
class TestSingleton:
    """Tests for get_fastfit_classifier() / release_fastfit_classifier() singleton."""

    def setup_method(self):
        """Reset singleton before each test."""
        import app.features.intelligence.extractors.fastfit_classifier as mod
        mod._classifier_instance = None

    def test_get_returns_none_when_disabled(self):
        """get_fastfit_classifier() returns None when ENABLE_FASTFIT_CLASSIFICATION=False."""
        mock_settings = MagicMock()
        mock_settings.ENABLE_FASTFIT_CLASSIFICATION = False

        with patch("app.features.intelligence.extractors.fastfit_classifier._get_settings", return_value=mock_settings):
            from app.features.intelligence.extractors.fastfit_classifier import get_fastfit_classifier
            result = get_fastfit_classifier()

        assert result is None

    def test_get_returns_instance_when_enabled(self):
        """get_fastfit_classifier() returns a FastFitClassifier when enabled."""
        mock_settings = MagicMock()
        mock_settings.ENABLE_FASTFIT_CLASSIFICATION = True
        mock_settings.FASTFIT_MODEL_PATH = "models/test"
        mock_settings.FASTFIT_CONFIDENCE_THRESHOLD = 0.7

        with patch("app.features.intelligence.extractors.fastfit_classifier._get_settings", return_value=mock_settings):
            from app.features.intelligence.extractors.fastfit_classifier import (
                get_fastfit_classifier,
                FastFitClassifier,
            )
            result = get_fastfit_classifier()

        assert isinstance(result, FastFitClassifier)

    def test_release_sets_to_none(self):
        """release_fastfit_classifier() clears the singleton and calls gc.collect()."""
        import app.features.intelligence.extractors.fastfit_classifier as mod

        mod._classifier_instance = MagicMock()

        with patch("app.features.intelligence.extractors.fastfit_classifier.gc.collect") as mock_gc:
            mod.release_fastfit_classifier()

        assert mod._classifier_instance is None
        mock_gc.assert_called_once()


# ---------------------------------------------------------------------------
# TestThreadSafety — threading.Lock on classify/encode/encode_batch
# ---------------------------------------------------------------------------
class TestThreadSafety:
    """Tests that FastFitClassifier uses threading.Lock for thread safety.

    PyTorch predict() is NOT thread-safe. Concurrent asyncio.to_thread()
    calls cause SIGSEGV. threading.Lock serializes all PyTorch operations.
    """

    def _make_classifier(self, model_path: str = "models/test"):
        from app.features.intelligence.extractors.fastfit_classifier import FastFitClassifier
        return FastFitClassifier(model_path=model_path)

    def test_classifier_has_lock_attribute(self):
        """FastFitClassifier.__init__ creates a threading.Lock."""
        clf = self._make_classifier()
        assert hasattr(clf, "_lock")
        assert isinstance(clf._lock, type(threading.Lock()))

    def test_classify_acquires_lock(self):
        """classify() acquires the lock before calling inference_forward()."""
        import torch
        clf = self._make_classifier()

        lock_was_held = []

        mock_model = MagicMock()

        def recording_inference(input_ids, attention_mask):
            lock_was_held.append(clf._lock.locked())
            return torch.tensor([[0.9, 0.1]])

        mock_model.inference_forward = recording_inference
        mock_model.eval = MagicMock()

        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.tensor([[1, 1]]),
        }

        clf._model = mock_model
        clf._tokenizer = mock_tokenizer
        clf._labels = ["medical", "other"]

        clf.classify("test text")

        assert len(lock_was_held) >= 1
        assert all(lock_was_held), "Lock must be held during inference_forward()"

    def test_encode_acquires_lock(self):
        """encode() acquires the lock before calling model body encode()."""
        import numpy as np
        clf = self._make_classifier()

        lock_was_held = []

        mock_model = MagicMock()

        def recording_encode(text):
            lock_was_held.append(clf._lock.locked())
            return np.array([0.1, 0.2])

        mock_model.get_model_body.return_value.encode = recording_encode
        clf._model = mock_model

        clf.encode("test text")

        assert len(lock_was_held) == 1
        assert lock_was_held[0] is True, "Lock must be held during encode()"

    def test_lock_released_on_classify_error(self):
        """Lock is released even when inference_forward() raises an exception."""
        import torch
        clf = self._make_classifier()

        mock_model = MagicMock()
        mock_model.inference_forward.side_effect = RuntimeError("CUDA error")
        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1]]),
            "attention_mask": torch.tensor([[1]]),
        }
        clf._model = mock_model
        clf._tokenizer = mock_tokenizer
        clf._labels = ["other"]

        result = clf.classify("test text")

        assert result.category == "other"
        assert result.confidence == 0.0
        assert not clf._lock.locked()
