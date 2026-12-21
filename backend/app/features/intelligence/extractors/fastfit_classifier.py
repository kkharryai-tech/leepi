"""
FastFit-based document classifier and embedding provider.

Provides two reusable capabilities from a single model:
1. **Classification**: Fast few-shot document classification (~16ms/doc, local, $0)
2. **Embeddings**: Real semantic embeddings for SemanticDiffEngine

Architecture:
    FastFitClassifier — lazy-loaded singleton, classifies text into DocumentCategory values
    FastFitEmbeddingProvider — implements IEmbeddingProvider protocol for SemanticDiffEngine
    Module singleton — get_fastfit_classifier() / release_fastfit_classifier()

Feature-flagged via ENABLE_FASTFIT_CLASSIFICATION in settings.py.
When disabled (default), all functions return graceful defaults — zero impact on existing behavior.

Follows the exact lazy-load pattern from keyword_extractor.py:
    _model = None, _load_failed = False, guarded import in _load()

Typical usage:
    classifier = get_fastfit_classifier()
    if classifier is not None:
        result = classifier.classify("Patient diagnosed with pneumonia")
        # ClassificationResult(category='medical', confidence=0.94)
"""

import gc
import json
import os
import sys
import threading
from typing import List, Optional, NamedTuple

from app.platform.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# ClassificationResult — return type for classify()
# ---------------------------------------------------------------------------
class ClassificationResult(NamedTuple):
    """Result of a FastFit classification.

    Attributes:
        category: Document category string matching DocumentCategory enum values.
        confidence: Prediction confidence from 0.0 to 1.0.
    """

    category: str
    confidence: float


# Default embedding dimension for BAAI/bge-small-en-v1.5 (FastFit base)
DEFAULT_EMBEDDING_DIM = 384

# Safe fallback result when model is unavailable
_FALLBACK_RESULT = ClassificationResult(category="other", confidence=0.0)


# ---------------------------------------------------------------------------
# FastFitClassifier — lazy-loaded few-shot classifier
# ---------------------------------------------------------------------------
class FastFitClassifier:
    """Few-shot document classifier using FastFit (token-level contrastive).

    Lazy-loads a trained FastFit model from disk on first use. If the model or
    the fastfit package is unavailable, gracefully degrades to returning
    ClassificationResult("other", 0.0) — never crashes.

    Attributes:
        _model: The loaded FastFit instance (None until first use).
        _tokenizer: The AutoTokenizer for the model.
        _model_path: Path to the saved model directory.
        _confidence_threshold: Minimum confidence for a valid classification.
        _load_failed: True if _load() failed — prevents retry.
        _labels: Ordered label list from labels.json.
        _embedding_dim: Dimension of the model body's embeddings.
    """

    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.7,
    ):
        self._model = None
        self._tokenizer = None
        self._model_path = model_path
        self._confidence_threshold = confidence_threshold
        self._load_failed = False
        self._labels: List[str] = []
        self._embedding_dim: int = DEFAULT_EMBEDDING_DIM
        self._lock = threading.Lock()

    def _load(self) -> None:
        """Lazy-load the FastFit model, tokenizer, and labels from disk.

        Uses manual weight loading instead of FastFit.from_pretrained() because
        FastFit's config __init__ requires an `encoder` kwarg, and transformers'
        from_pretrained() crashes when it tries to instantiate a default config
        for __repr__ logging. The workaround: load config dict → build FastFitConfig
        with encoder → instantiate model → load state_dict from safetensors.
        """
        if self._load_failed:
            return

        try:
            # Monkey-patch datasets.load_metric if missing (removed in newer versions)
            import datasets
            if not hasattr(datasets, "load_metric"):
                datasets.load_metric = lambda *a, **k: None

            from fastfit.modeling import FastFit, FastFitConfig
            from transformers import AutoTokenizer
            from safetensors.torch import load_file
            import torch

            # 1. Load config with encoder kwarg (bypasses from_pretrained crash)
            config_path = os.path.join(self._model_path, "config.json")
            with open(config_path) as f:
                config_dict = json.load(f)

            # FastFitConfig.__init__ expects encoder as a raw dict — it calls
            # encoder_config.pop("model_type") internally to build AutoConfig.
            encoder_dict = config_dict.get("encoder", {})
            if isinstance(encoder_dict, str):
                encoder_dict = {"model_type": "bert", "_name_or_path": encoder_dict}

            skip_keys = {
                "encoder", "_name_or_path", "model_type", "transformers_version",
                "architectures", "auto_map", "torch_dtype", "_commit_hash",
                "_attn_implementation_internal",
            }
            config = FastFitConfig(encoder=encoder_dict, **{
                k: v for k, v in config_dict.items()
                if k not in skip_keys
            })

            # 2. Instantiate model from config, then load weights
            self._model = FastFit(config)
            weights_path = os.path.join(self._model_path, "model.safetensors")
            state_dict = load_file(weights_path)
            self._model.load_state_dict(state_dict, strict=False)
            self._model.eval()

            # 3. Load tokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_path)

            # 4. Read ordered labels from labels.json
            labels_path = os.path.join(self._model_path, "labels.json")
            if os.path.exists(labels_path):
                with open(labels_path) as f:
                    self._labels = json.load(f)
            else:
                self._labels = []
                logger.warning(f"fastfit_labels_missing path={labels_path}")

            # 5. Detect embedding dimension from model body
            try:
                body = self._model.get_model_body()
                dim = body.get_sentence_embedding_dimension()
                if dim:
                    self._embedding_dim = dim
            except (AttributeError, TypeError):
                pass

            logger.info(
                f"fastfit_model_loaded model_path={self._model_path} "
                f"labels={len(self._labels)} embedding_dim={self._embedding_dim}"
            )

        except ImportError as e:
            self._load_failed = True
            logger.warning(f"fastfit_package_unavailable error={e}")

        except (OSError, Exception) as e:
            self._load_failed = True
            logger.warning(
                f"fastfit_model_load_failed model_path={self._model_path} error={e}"
            )

    def classify(
        self,
        text: str,
        max_chars: int = 2000,
    ) -> ClassificationResult:
        """Classify a document text into a category.

        Args:
            text: Document text to classify.
            max_chars: Maximum characters to send to model (truncates longer texts).

        Returns:
            ClassificationResult with category string and confidence float.
            Returns ("other", 0.0) on any failure (graceful degradation).
        """
        if self._model is None and not self._load_failed:
            self._load()

        if self._model is None or self._tokenizer is None or not self._labels:
            return _FALLBACK_RESULT

        try:
            import torch

            truncated = text[:max_chars] if len(text) > max_chars else text

            with self._lock:
                # Tokenize labels and set as documents
                doc_tokens = self._tokenizer(
                    self._labels, padding=True, truncation=True,
                    max_length=256, return_tensors="pt",
                )
                self._model.set_documetns(
                    (doc_tokens["input_ids"], doc_tokens["attention_mask"])
                )

                # Tokenize query text
                query_tokens = self._tokenizer(
                    [truncated], padding=True, truncation=True,
                    max_length=256, return_tensors="pt",
                )

                # Run inference
                logits = self._model.inference_forward(
                    query_tokens["input_ids"],
                    query_tokens["attention_mask"],
                )

            # Convert logits to probabilities
            probs = torch.softmax(logits, dim=-1)
            confidence = float(probs.max())
            pred_idx = int(probs.argmax())
            category = self._labels[pred_idx]

            return ClassificationResult(category=category, confidence=confidence)

        except Exception as e:
            logger.error(f"fastfit_classify_failed error={e}")
            return _FALLBACK_RESULT

    def encode(self, text: str) -> List[float]:
        """Get semantic embedding for text using the FastFit model body.

        Args:
            text: Text to encode.

        Returns:
            List of floats (embedding vector). Returns zero vector if model unavailable.
        """
        if self._model is None and not self._load_failed:
            self._load()

        if self._model is None:
            return [0.0] * self._embedding_dim

        try:
            with self._lock:
                body = self._model.get_model_body()
                embedding = body.encode(text)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"fastfit_encode_failed error={e}")
            return [0.0] * self._embedding_dim

    def encode_batch(self, texts: List[str]) -> List[List[float]]:
        """Get semantic embeddings for multiple texts in one call.

        Args:
            texts: List of texts to encode.

        Returns:
            List of embedding vectors. Returns zero vectors if model unavailable.
        """
        if not texts:
            return []

        if self._model is None and not self._load_failed:
            self._load()

        if self._model is None:
            return [[0.0] * self._embedding_dim for _ in texts]

        try:
            with self._lock:
                body = self._model.get_model_body()
                embeddings = body.encode(texts)
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"fastfit_encode_batch_failed error={e}")
            return [[0.0] * self._embedding_dim for _ in texts]


# ---------------------------------------------------------------------------
# FastFitEmbeddingProvider — IEmbeddingProvider for SemanticDiffEngine
# ---------------------------------------------------------------------------
class FastFitEmbeddingProvider:
    """Embedding provider that wraps FastFitClassifier for SemanticDiffEngine.

    Implements the IEmbeddingProvider protocol defined in
    app.features.diff.engines.semantic_diff (embed + embed_batch).

    Falls back to zero vectors when the classifier is not loaded.

    Attributes:
        _classifier: The FastFitClassifier instance to delegate encoding to.
        _dimension: Embedding dimension (default 384 for bge-small-en-v1.5).
    """

    def __init__(self, classifier: Optional[FastFitClassifier] = None):
        self._classifier = classifier
        self._dimension = (
            classifier._embedding_dim if classifier else DEFAULT_EMBEDDING_DIM
        )

    def embed(self, text: str) -> List[float]:
        if self._classifier is None:
            return [0.0] * self._dimension
        return self._classifier.encode(text)

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        if self._classifier is None:
            return [[0.0] * self._dimension for _ in texts]
        return self._classifier.encode_batch(texts)


# ---------------------------------------------------------------------------
# Module-level singleton (following pipeline.py:253-283 pattern)
# ---------------------------------------------------------------------------
_classifier_instance: Optional[FastFitClassifier] = None


def _get_settings():
    """Import and return settings (isolated for testability)."""
    from app.platform.config import get_settings
    return get_settings()


def get_fastfit_classifier() -> Optional[FastFitClassifier]:
    """Get or create the global FastFitClassifier singleton.

    Returns None if ENABLE_FASTFIT_CLASSIFICATION is False.
    The classifier is lazy-loaded — the model only loads on first classify() call.

    Returns:
        FastFitClassifier instance, or None if feature is disabled.
    """
    global _classifier_instance

    if _classifier_instance is not None:
        return _classifier_instance

    settings = _get_settings()

    if not getattr(settings, "ENABLE_FASTFIT_CLASSIFICATION", False):
        return None

    _classifier_instance = FastFitClassifier(
        model_path=getattr(settings, "FASTFIT_MODEL_PATH", "models/doc_classifier_fastfit"),
        confidence_threshold=getattr(settings, "FASTFIT_CONFIDENCE_THRESHOLD", 0.7),
    )

    return _classifier_instance


def release_fastfit_classifier() -> None:
    """Drop the singleton so GC can collect the model and free memory."""
    global _classifier_instance

    if _classifier_instance is None:
        return

    _classifier_instance = None
    gc.collect()

    # On Linux, force allocator to return freed pages to OS
    if sys.platform == "linux":
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass

    logger.info("fastfit_classifier_released")
