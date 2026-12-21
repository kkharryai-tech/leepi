"""Entity extractors for the Document Intelligence module."""

from app.features.intelligence.extractors.base import IEntityExtractor
from app.features.intelligence.extractors.llm_extractor import LLMEntityExtractor
from app.features.intelligence.extractors.regex_extractor import RegexEntityExtractor
from app.features.intelligence.extractors.hybrid_extractor import HybridEntityExtractor
from app.features.intelligence.extractors.factory import ExtractorFactory, get_extractor
from app.features.intelligence.extractors.spacy_ner_adapter import SpacyNERAdapter
from app.features.intelligence.extractors.multi_model_ner import MultiModelNERAdapter
from app.features.intelligence.extractors.keyword_extractor import KeywordExtractor
from app.features.intelligence.extractors.data_detector import DataDetector
from app.features.intelligence.extractors.pipeline import (
    ChunkEnrichmentPipeline,
    get_enrichment_pipeline,
    release_enrichment_pipeline,
)
from app.features.intelligence.extractors.fastfit_classifier import (
    FastFitClassifier,
    FastFitEmbeddingProvider,
    ClassificationResult,
    get_fastfit_classifier,
    release_fastfit_classifier,
)

__all__ = [
    "IEntityExtractor",
    "LLMEntityExtractor",
    "RegexEntityExtractor",
    "HybridEntityExtractor",
    "ExtractorFactory",
    "get_extractor",
    "SpacyNERAdapter",
    "MultiModelNERAdapter",
    "KeywordExtractor",
    "DataDetector",
    "ChunkEnrichmentPipeline",
    "get_enrichment_pipeline",
    "release_enrichment_pipeline",
    "FastFitClassifier",
    "FastFitEmbeddingProvider",
    "ClassificationResult",
    "get_fastfit_classifier",
    "release_fastfit_classifier",
]
