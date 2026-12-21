"""Multi-model NER adapter for the chunk enrichment pipeline.

Loads N spaCy NER models and runs them in parallel via ThreadPoolExecutor.
Each model specializes in different entity types (core OntoNotes, biomedical,
legal, financial, scitech, culture). First model's Doc objects are preserved
for noun chunk keyword extraction reuse.

Domain models are filtered by DOMAIN_ALLOWED_TYPES to prevent cross-domain
noise (e.g., a financial model tagging "AAPL" as protein).

Pipeline integration:
    When NER_MODELS setting contains >1 model name, the enrichment pipeline
    uses this adapter instead of the single-model SpacyNERAdapter. Both
    expose the same ``extract(text) -> Dict[str, List[str]]`` interface.

Threading model:
    spaCy releases GIL during Cython operations (tokenization, tok2vec,
    NER transition parsing), so ThreadPoolExecutor achieves real parallelism.
    Each SpacyNERAdapter has its own threading.Lock. Celery prefork pool
    gives each worker process its own GIL, so threads within one process
    don't affect other tasks.
"""

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Set

from app.platform.logging import get_logger
from app.features.intelligence.extractors.spacy_ner_adapter import SpacyNERAdapter

logger = get_logger(__name__)

# Domain models only keep entities from their trained types.
# Models NOT in this dict (e.g., en_core_web_sm) have no filtering.
DOMAIN_ALLOWED_TYPES: Dict[str, Set[str]] = {
    "en_leepi_medical_md": {
        "disease", "drug", "gene", "protein", "anatomy",
        "cell", "cell_type", "medical_procedure", "symptom",
        "chemical_compound",
    },
    "en_leepi_financial_md": {
        "stock_ticker", "stock_exchange", "currency",
        "financial_metric", "fiscal_period", "financial_instrument",
        "financial_ratio", "financial_event", "insurance_term",
    },
    "en_leepi_legal_md": {
        "legal_citation", "statute", "judge", "legal_precedent",
        "provision", "indian_court",
    },
    "en_leepi_scitech_md": {
        "scientific_term", "scientific_journal", "species",
        "natural_phenomenon", "chemical_element",
        "programming_language", "software", "algorithm",
        "academic_field",
    },
    "en_leepi_culture_md": {
        "media", "book_title", "film", "music_genre", "artist",
        "cultural_heritage", "degree", "university",
        "island", "mountain", "ocean", "national_park",
        "battle", "federal_agency",
    },
}

# Maps FastFit classification categories → domain NER models to run.
# en_core_web_sm ALWAYS runs (not listed here — added by select_ner_models).
# Relaxed mappings — generous assignment to avoid missing entities.
CATEGORY_TO_DOMAIN_MODELS: Dict[str, List[str]] = {
    "medical": ["en_leepi_medical_md", "en_leepi_scitech_md"],
    "financial": ["en_leepi_financial_md"],
    "receipt": ["en_leepi_financial_md"],
    "invoice": ["en_leepi_financial_md", "en_leepi_legal_md"],
    "spreadsheet": ["en_leepi_financial_md"],
    "legal": ["en_leepi_legal_md", "en_leepi_financial_md"],
    "contract": ["en_leepi_legal_md", "en_leepi_financial_md"],
    "technical": ["en_leepi_scitech_md"],
    "report": ["en_leepi_financial_md", "en_leepi_scitech_md"],
    "presentation": ["en_leepi_culture_md", "en_leepi_scitech_md"],
    "resume": ["en_leepi_culture_md"],
    "letter": ["en_leepi_culture_md"],
    "email": [],
    "form": ["en_leepi_financial_md"],
    "other": [],
}


def select_ner_models(
    category: str,
    confidence: float,
    all_model_names: List[str],
    confidence_threshold: float = 0.7,
) -> List[str]:
    """Select NER models based on FastFit document classification.

    Args:
        category: FastFit classification category.
        confidence: Classification confidence (0.0 - 1.0).
        all_model_names: Full list of configured NER model names.
        confidence_threshold: Below this, run all models.

    Returns:
        List of model names to run (always includes en_core_web_sm first).
    """
    if confidence < confidence_threshold or category not in CATEGORY_TO_DOMAIN_MODELS:
        return list(all_model_names)

    if category == "other":
        return list(all_model_names)

    domain_models = CATEGORY_TO_DOMAIN_MODELS[category]
    selected = ["en_core_web_sm"]
    for m in domain_models:
        if m in all_model_names and m not in selected:
            selected.append(m)
    return selected


class MultiModelNERAdapter:
    """Loads multiple spaCy NER models and runs them in parallel.

    Models are lazy-loaded on first use. Extraction runs all models
    concurrently via ThreadPoolExecutor, then merges results with
    case-insensitive deduplication.
    """

    def __init__(self, model_names: List[str]) -> None:
        self._model_names = list(model_names)
        self._adapters: List[SpacyNERAdapter] = []
        self._loaded = False
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        """Lazy-load all spaCy models on first use."""
        if self._loaded:
            return

        for name in self._model_names:
            try:
                allowed = DOMAIN_ALLOWED_TYPES.get(name)
                adapter = SpacyNERAdapter(name, allowed_types=allowed)
                adapter._load()
                if not adapter._load_failed:
                    self._adapters.append(adapter)
                    logger.info(f"multi_model_ner_loaded model={name}")
                else:
                    logger.warning(f"multi_model_ner_skip_failed model={name}")
            except Exception as e:
                logger.warning(f"multi_model_ner_load_error model={name} error={e}")

        self._loaded = True
        logger.info(
            f"multi_model_ner_ready models_requested={len(self._model_names)} "
            f"models_loaded={len(self._adapters)}"
        )

    def extract(self, text: str) -> Dict[str, List[str]]:
        """Extract entities from text using all models in parallel.

        Each model runs in its own thread via ThreadPoolExecutor.
        spaCy releases GIL during Cython ops, so threads achieve
        real parallelism (~160ms for 6 models vs ~800ms sequential).
        """
        with self._lock:
            self._ensure_loaded()

        if not self._adapters:
            return {}

        results: List[Dict[str, List[str]]] = []

        with ThreadPoolExecutor(max_workers=len(self._adapters)) as executor:
            futures = {
                executor.submit(adapter.extract, text): adapter
                for adapter in self._adapters
            }
            for future in as_completed(futures):
                try:
                    ents = future.result()
                    if ents:
                        results.append(ents)
                except Exception as e:
                    adapter = futures[future]
                    logger.warning(
                        f"multi_model_ner_extract_error "
                        f"model={adapter._model_name} error={e}"
                    )

        return self._merge_all(results)

    def extract_batch(self, texts: List[str]) -> List[Dict[str, List[str]]]:
        """Batch extract entities using all models in parallel.

        Each model processes the full batch via nlp.pipe(), and all
        models run concurrently via ThreadPoolExecutor.
        """
        with self._lock:
            self._ensure_loaded()

        if not self._adapters:
            return [{} for _ in texts]

        all_model_results: List[List[Dict[str, List[str]]]] = []

        with ThreadPoolExecutor(max_workers=len(self._adapters)) as executor:
            futures = {
                executor.submit(a.extract_batch, texts): a
                for a in self._adapters
            }
            for future in as_completed(futures):
                try:
                    all_model_results.append(future.result())
                except Exception as e:
                    a = futures[future]
                    logger.warning(
                        f"multi_model_ner_batch_error "
                        f"model={a._model_name} error={e}"
                    )

        merged = []
        for i in range(len(texts)):
            per_text = [r[i] for r in all_model_results if i < len(r)]
            merged.append(self._merge_all(per_text))
        return merged

    def extract_batch_with_docs(self, texts: List[str]):
        """Batch extract with Doc objects from the first (core) model.

        First adapter runs extract_batch_with_docs() → entities + Docs.
        Remaining adapters run extract_batch() in parallel → entities only.
        All entities merged. Docs returned from first model only (for noun chunks).

        Returns:
            Tuple of (merged_entity_dicts, doc_objects).
        """
        with self._lock:
            self._ensure_loaded()

        if not self._adapters:
            return [{} for _ in texts], [None for _ in texts]

        first = self._adapters[0]
        rest = self._adapters[1:]

        # First model: get docs for keyword reuse
        first_ents, docs = first.extract_batch_with_docs(texts)

        # Remaining models: parallel batch extraction
        all_model_results: List[List[Dict[str, List[str]]]] = [first_ents]
        if rest:
            with ThreadPoolExecutor(max_workers=len(rest)) as executor:
                futures = {
                    executor.submit(a.extract_batch, texts): a
                    for a in rest
                }
                for future in as_completed(futures):
                    try:
                        batch_ents = future.result()
                        all_model_results.append(batch_ents)
                    except Exception as e:
                        a = futures[future]
                        logger.warning(
                            f"multi_model_ner_batch_error "
                            f"model={a._model_name} error={e}"
                        )

        # Merge per-text across models (case-insensitive dedup)
        merged = []
        for i in range(len(texts)):
            per_text = [r[i] for r in all_model_results if i < len(r)]
            merged.append(self._merge_all(per_text))

        return merged, docs

    @staticmethod
    def _merge_all(results: List[Dict[str, List[str]]]) -> Dict[str, List[str]]:
        """Merge entity results from N models with case-insensitive dedup."""
        if not results:
            return {}

        merged: Dict[str, List[str]] = {}

        for result in results:
            for etype, values in result.items():
                if etype not in merged:
                    merged[etype] = []

                existing_lower = {v.lower() for v in merged[etype]}
                for val in values:
                    if val.lower() not in existing_lower:
                        merged[etype].append(val)
                        existing_lower.add(val.lower())

        return merged
