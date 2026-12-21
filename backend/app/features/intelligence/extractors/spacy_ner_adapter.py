"""
spaCy NER adapter for the chunk enrichment pipeline.

Thin wrapper that returns {entity_type: [values]} dict format
suitable for Qdrant metadata payloads.
"""

import threading
from typing import Dict, List, Optional

from app.platform.logging import get_logger

logger = get_logger(__name__)


class SpacyNERAdapter:
    """Adapter for spaCy NER in enrichment pipeline.

    Uses NER_LABEL_MAP from platform/constants/ner_labels.py as the
    single source of truth for label normalization. The same map is
    used by the query-time metadata filter in query_router.py to
    ensure Qdrant filter values match enrichment payload keys.

    DO NOT define a local LABEL_MAP here — import from shared constants.
    """

    # ── SINGLE SOURCE OF TRUTH ────────────────────────────────────────
    # Imported from platform/constants/ner_labels.py.
    # Both this adapter (enrichment, celery-worker) and the query-time
    # metadata filter (query_router.py, API workers) use this SAME dict.
    # If you need to add/change a label mapping, update ner_labels.py.
    from app.platform.constants.ner_labels import NER_LABEL_MAP
    LABEL_MAP = NER_LABEL_MAP

    def __init__(
        self,
        model_name: str = "en_core_web_sm",
        allowed_types: Optional[set] = None,
    ):
        self._nlp = None
        self._model_name = model_name
        self._load_failed = False
        self._lock = threading.Lock()
        self._allowed_types = allowed_types

    def _load(self):
        """Lazy-load spaCy model."""
        if self._load_failed:
            return
        try:
            import spacy
            self._nlp = spacy.load(self._model_name)
            logger.info("spacy_ner_adapter_loaded", model=self._model_name)
        except (ImportError, OSError) as e:
            self._load_failed = True
            logger.warning(
                "spacy_ner_adapter_unavailable",
                model=self._model_name,
                error=str(e),
            )

    def _extract_from_doc(self, doc) -> Dict[str, List[str]]:
        """Extract and deduplicate entities from a spaCy Doc object."""
        result: Dict[str, List[str]] = {}
        for ent in doc.ents:
            normalized = self.LABEL_MAP.get(ent.label_)
            if normalized is None and ent.label_[0:1].islower():
                # Domain-specific lowercase labels from trained NER
                # pass through as-is (they're already normalized)
                normalized = ent.label_
            if not normalized:
                continue
            if self._allowed_types and normalized not in self._allowed_types:
                continue
            value = ent.text.strip()
            if not value:
                continue
            result.setdefault(normalized, [])
            if value not in result[normalized]:
                result[normalized].append(value)
        return result

    def extract(self, text: str) -> Dict[str, List[str]]:
        """
        Extract named entities from text.

        Thread-safe: serializes nlp() calls via lock to prevent
        Cython segfaults from concurrent access (spaCy #3690).

        Returns:
            Dict mapping entity type to list of unique values.
            e.g. {"person": ["John Smith"], "organization": ["Acme Corp"]}
        """
        with self._lock:
            if self._nlp is None and not self._load_failed:
                self._load()

            if self._nlp is None:
                return {}

            try:
                doc = self._nlp(text)
                return self._extract_from_doc(doc)

            except Exception as e:
                logger.error("spacy_ner_extraction_failed", error=str(e))
                return {}

    def extract_batch(self, texts: List[str]) -> List[Dict[str, List[str]]]:
        """
        Batch extract entities using nlp.pipe().

        Thread-safe: holds lock during nlp.pipe() (Cython not thread-safe),
        then extracts entities outside the lock (read-only on Doc objects).

        ~2-3x faster than calling extract() per text because spaCy
        pipelines tokenization, vectors, and NER across the batch.
        """
        if not texts:
            return []

        with self._lock:
            if self._nlp is None and not self._load_failed:
                self._load()

            if self._nlp is None:
                return [{} for _ in texts]

            try:
                docs = list(self._nlp.pipe(texts, batch_size=32))
            except Exception as e:
                logger.error("spacy_ner_batch_extraction_failed", error=str(e))
                return [{} for _ in texts]

        # Entity extraction outside lock — Doc objects are read-only
        return [self._extract_from_doc(doc) for doc in docs]

    def extract_batch_with_docs(self, texts: List[str]):
        """Batch extract entities AND return spaCy Doc objects for noun chunk reuse.

        Returns:
            Tuple of (entity_dicts, doc_objects) — docs can be passed to
            KeywordExtractor for zero-cost noun chunk extraction.
        """
        if not texts:
            return [], []

        with self._lock:
            if self._nlp is None and not self._load_failed:
                self._load()

            if self._nlp is None:
                return [{} for _ in texts], [None for _ in texts]

            try:
                docs = list(self._nlp.pipe(texts, batch_size=32))
            except Exception as e:
                logger.error("spacy_ner_batch_with_docs_failed", error=str(e))
                return [{} for _ in texts], [None for _ in texts]

        entities = [self._extract_from_doc(doc) for doc in docs]
        return entities, docs
