"""
Chunk enrichment pipeline.

Layered extraction: spaCy NER → YAKE Hybrid keywords → regex.
All extractors are lazy-loaded singletons with graceful degradation.

Sub-batching: Processes chunks in configurable groups to prevent memory spikes.

Total: ~50-70ms/chunk, ~750MB RAM baseline, $0 cost.
"""

import gc
import sys
from typing import Any, Dict, List

from app.platform.logging import get_logger
from app.features.intelligence.extractors.spacy_ner_adapter import SpacyNERAdapter
from app.features.intelligence.extractors.keyword_extractor import KeywordExtractor
from app.features.intelligence.extractors.data_detector import DataDetector

logger = get_logger(__name__)


class ChunkEnrichmentPipeline:
    """
    Layered enrichment pipeline for chunk metadata.

    Active extractors (production):
    - spaCy: en_leepi_ner model with 200 entity types across 18 domains
      (PERSON, ORG, GPE, DATE, MONEY, disease, drug, lab_test, stock_ticker, etc.)
    - YAKE Hybrid: Keyword extraction (NER entities + noun chunks + YAKE_Smart)
    - Regex: Data pattern detection (percentages, currency, trends)

    All extractors are lazy-loaded and feature-flagged.
    """

    def __init__(self, settings, ner_model_names: "Optional[List[str]]" = None):
        self._spacy = None
        self._keyword_extractor = None
        self._detector = DataDetector()
        self._settings = settings
        self._sub_batch_size = getattr(settings, "ENRICHMENT_SUB_BATCH_SIZE", 20)
        self._ner_model_names = ner_model_names

    @property
    def spacy(self):
        """Lazy-load NER adapter — single or multi-model based on NER_MODELS setting."""
        if self._spacy is None:
            if self._ner_model_names is not None:
                model_names = self._ner_model_names
            else:
                ner_models_str = getattr(self._settings, "NER_MODELS", "")
                model_names = [m.strip() for m in ner_models_str.split(",") if m.strip()]

            if len(model_names) > 1:
                from app.features.intelligence.extractors.multi_model_ner import MultiModelNERAdapter
                self._spacy = MultiModelNERAdapter(model_names)
                logger.info(f"enrichment_pipeline_multi_model_ner models={model_names}")
            else:
                model_name = model_names[0] if model_names else self._settings.SPACY_MODEL
                self._spacy = SpacyNERAdapter(model_name)
        return self._spacy

    def _get_model_names(self) -> List[str]:
        """Return the list of NER model names used by this pipeline."""
        if self._ner_model_names is not None:
            return self._ner_model_names
        ner_models_str = getattr(self._settings, "NER_MODELS", "")
        return [m.strip() for m in ner_models_str.split(",") if m.strip()]

    @property
    def keyword_extractor(self) -> KeywordExtractor:
        if self._keyword_extractor is None:
            self._keyword_extractor = KeywordExtractor()
        return self._keyword_extractor

    async def enrich(self, text: str) -> Dict[str, Any]:
        """
        Run the full enrichment pipeline on a text chunk.

        Args:
            text: Text chunk to enrich.

        Returns a flat metadata dict suitable for Qdrant payload.
        """
        metadata: Dict[str, Any] = {}

        # Step 1: Entity extraction (spaCy NER)
        ner_adapter = self.spacy
        all_ents = (
            ner_adapter.extract(text)
            if self._settings.ENABLE_SPACY_NER
            else {}
        )

        # Flatten entities into metadata fields
        for etype, values in all_ents.items():
            metadata[f"entities_{etype}"] = values

        metadata["entity_count"] = sum(len(v) for v in all_ents.values())
        metadata["has_people"] = bool(all_ents.get("person"))
        metadata["has_organizations"] = bool(all_ents.get("organization"))
        metadata["has_dates"] = bool(all_ents.get("date"))
        metadata["has_money"] = bool(all_ents.get("money"))
        metadata["has_locations"] = bool(all_ents.get("location"))

        # Track which NER models were used
        metadata["ner_models_used"] = self._get_model_names()

        # Step 2: Keyword extraction (YAKE Hybrid — NER entities + noun chunks + YAKE_Smart)
        if self._settings.ENABLE_KEYWORD_EXTRACTION:
            metadata["meta_keywords"] = self.keyword_extractor.extract(
                text, ner_entities=all_ents,
            )
        else:
            metadata["meta_keywords"] = []

        # Step 3: Data pattern detection (regex, always on)
        if self._settings.ENABLE_DATA_DETECTION:
            data = self._detector.detect(text)
            metadata["meta_has_statistics"] = data["has_currency"]
            metadata["meta_has_percentages"] = data["has_percentages"]
            metadata["meta_has_trends"] = data["has_trends"]
            metadata["meta_has_comparisons"] = data["has_comparisons"]
            metadata["meta_numerical_density"] = data["numerical_density"]

        return metadata

    def enrich_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Enrich multiple texts using batched model calls with sub-batching.

        Sub-batching prevents memory spikes by processing chunks in groups
        instead of all at once.

        Args:
            texts: List of text chunks to enrich.

        Returns:
            List of metadata dicts, one per input text.
        """
        if not texts:
            return []

        import time as _time

        results: List[Dict[str, Any]] = [{} for _ in texts]

        # Step 1: Sub-batched spaCy NER with Doc objects for noun chunk reuse
        ner_adapter = self.spacy
        ner_results: List[Dict] = [{} for _ in texts]
        spacy_docs = [None] * len(texts)
        _t_spacy_start = _time.perf_counter()
        if self._settings.ENABLE_SPACY_NER and hasattr(ner_adapter, "extract_batch_with_docs"):
            for start in range(0, len(texts), self._sub_batch_size):
                end = min(start + self._sub_batch_size, len(texts))
                batch = texts[start:end]
                batch_ents, batch_docs = ner_adapter.extract_batch_with_docs(batch)
                for i, (ents, doc) in enumerate(zip(batch_ents, batch_docs)):
                    ner_results[start + i] = ents
                    spacy_docs[start + i] = doc
                gc.collect()
        elif self._settings.ENABLE_SPACY_NER and hasattr(ner_adapter, "extract_batch"):
            for start in range(0, len(texts), self._sub_batch_size):
                end = min(start + self._sub_batch_size, len(texts))
                batch = texts[start:end]
                batch_ents = ner_adapter.extract_batch(batch)
                for i, ents in enumerate(batch_ents):
                    ner_results[start + i] = ents
                gc.collect()
        elif self._settings.ENABLE_SPACY_NER:
            for i, text in enumerate(texts):
                ner_results[i] = ner_adapter.extract(text)
        _t_spacy_ms = int((_time.perf_counter() - _t_spacy_start) * 1000)

        # Step 2: YAKE Hybrid keyword extraction (uses NER entities + spaCy Docs)
        keyword_results: List[List[str]] = [[] for _ in texts]
        _t_keyword_start = _time.perf_counter()
        if self._settings.ENABLE_KEYWORD_EXTRACTION:
            keyword_results = self.keyword_extractor.extract_batch(
                texts,
                ner_entities_list=ner_results,
                spacy_docs=spacy_docs,
            )
        _t_keyword_ms = int((_time.perf_counter() - _t_keyword_start) * 1000)

        # Step 3: Assemble metadata per chunk
        for i, text in enumerate(texts):
            metadata = results[i]
            all_ents = ner_results[i]

            for etype, values in all_ents.items():
                metadata[f"entities_{etype}"] = values

            metadata["entity_count"] = sum(len(v) for v in all_ents.values())
            metadata["has_people"] = bool(all_ents.get("person"))
            metadata["has_organizations"] = bool(all_ents.get("organization"))
            metadata["has_dates"] = bool(all_ents.get("date"))
            metadata["has_money"] = bool(all_ents.get("money"))
            metadata["has_locations"] = bool(all_ents.get("location"))

            metadata["meta_keywords"] = keyword_results[i]
            metadata["ner_models_used"] = self._get_model_names()

            if self._settings.ENABLE_DATA_DETECTION:
                data = self._detector.detect(text)
                metadata["meta_has_statistics"] = data["has_currency"]
                metadata["meta_has_percentages"] = data["has_percentages"]
                metadata["meta_has_trends"] = data["has_trends"]
                metadata["meta_has_comparisons"] = data["has_comparisons"]
                metadata["meta_numerical_density"] = data["numerical_density"]

        logger.info(
            "enrich_batch_timing",
            text_count=len(texts),
            keyword_ms=_t_keyword_ms,
            spacy_ner_ms=_t_spacy_ms,
            total_ms=_t_keyword_ms + _t_spacy_ms,
        )

        logger.info(
            "batch_enrichment_complete",
            text_count=len(texts),
            total_entities=sum(r.get("entity_count", 0) for r in results),
            sub_batch_size=self._sub_batch_size,
        )

        return results


# Module-level singleton with idle TTL release
_pipeline_instance = None
_idle_timer = None


def get_enrichment_pipeline() -> ChunkEnrichmentPipeline:
    """Get or create the global enrichment pipeline singleton.

    Resets the idle release timer on every call so models stay loaded
    while uploads are active, then release after idle TTL (default 5 min).
    """
    global _pipeline_instance, _idle_timer
    import threading

    if _pipeline_instance is None:
        import time as _time
        _t_load = _time.perf_counter()
        from app.platform.config import get_settings
        _pipeline_instance = ChunkEnrichmentPipeline(get_settings())
        _load_ms = int((_time.perf_counter() - _t_load) * 1000)
        logger.info("enrichment_pipeline_cold_load", load_ms=_load_ms)

    # Reset idle timer — models stay loaded while uploads are active
    if _idle_timer is not None:
        _idle_timer.cancel()

    from app.platform.config import get_settings
    ttl = getattr(get_settings(), "ENRICHMENT_PIPELINE_IDLE_TTL_SECONDS", 300)
    _idle_timer = threading.Timer(ttl, _idle_release)
    _idle_timer.daemon = True
    _idle_timer.start()

    return _pipeline_instance


def _idle_release() -> None:
    """Release pipeline after idle period to free ~780MB RAM."""
    global _pipeline_instance, _idle_timer
    if _pipeline_instance is None:
        return

    _pipeline_instance = None
    _idle_timer = None
    gc.collect()

    if sys.platform == "linux":
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass

    logger.info("enrichment_pipeline_idle_released")


def release_enrichment_pipeline() -> None:
    """Drop singleton so GC can collect pipeline + all ML models, then return memory to OS.

    Called on shutdown or explicit release. Cancels any pending idle timer.
    """
    global _pipeline_instance, _idle_timer
    if _idle_timer is not None:
        _idle_timer.cancel()
        _idle_timer = None

    if _pipeline_instance is None:
        return

    _pipeline_instance = None
    gc.collect()

    if sys.platform == "linux":
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass

    logger.info("enrichment_pipeline_released")
