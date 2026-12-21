"""
Factory for creating entity extractors.
"""

from typing import Optional, List
from functools import lru_cache

from app.features.intelligence.models import EntityType
from app.features.intelligence.extractors.base import IEntityExtractor
from app.features.intelligence.extractors.llm_extractor import LLMEntityExtractor
from app.features.intelligence.extractors.regex_extractor import RegexEntityExtractor
from app.features.intelligence.extractors.hybrid_extractor import HybridEntityExtractor
from app.platform.logging import get_logger

logger = get_logger(__name__)


class ExtractorFactory:
    """Factory for creating and managing entity extractors."""

    def __init__(self, llm_provider: Optional[object] = None, enable_spacy: bool = True, enable_llm: bool = False):
        """
        Initialize the extractor factory.

        Args:
            llm_provider: LLM provider for LLM-based extraction
            enable_spacy: Whether to enable spaCy NER as fallback (default: True)
            enable_llm: Whether to enable LLM-based extraction (default: False)
        """
        self._llm_provider = llm_provider
        self._enable_spacy = enable_spacy
        self._enable_llm = enable_llm
        self._extractors = {}
        self._init_extractors()

    def _init_extractors(self) -> None:
        """Initialize available extractors."""
        # Regex extractor is always available
        self._extractors["regex"] = RegexEntityExtractor()

        # spaCy extractor (optional, for NER fallback)
        spacy_extractor = None
        if self._enable_spacy:
            try:
                from app.features.intelligence.extractors.spacy_extractor import SpacyEntityExtractor
                spacy_extractor = SpacyEntityExtractor()
                self._extractors["spacy"] = spacy_extractor
                logger.info("spacy_extractor_initialized")
            except ImportError:
                logger.warning(
                    "spacy_import_failed",
                    message="spaCy not available. Install with: pip install spacy && python -m spacy download en_core_web_sm"
                )
            except Exception as e:
                logger.warning(
                    "spacy_initialization_failed",
                    error=str(e),
                )

        # LLM extractor only if explicitly enabled AND provider is configured
        if self._enable_llm and self._llm_provider:
            self._extractors["llm"] = LLMEntityExtractor(self._llm_provider)
            # Hybrid extractor combines all three
            self._extractors["hybrid"] = HybridEntityExtractor(
                llm_provider=self._llm_provider,
                regex_extractor=self._extractors["regex"],
                llm_extractor=self._extractors["llm"],
                spacy_extractor=spacy_extractor,  # Pass spaCy as fallback
            )
            logger.info(
                "hybrid_extractor_initialized",
                has_spacy_fallback=spacy_extractor is not None,
            )
        elif self._llm_provider:
            logger.info("llm_extraction_disabled", message="LLM provider available but enable_llm=False")

    def get_extractor(self, extractor_type: str) -> Optional[IEntityExtractor]:
        """
        Get an extractor by type.

        Args:
            extractor_type: Type of extractor ("llm", "regex", "auto")

        Returns:
            The requested extractor or None if not available
        """
        if extractor_type == "auto":
            # NLP-first: spaCy → regex (no LLM unless explicitly enabled)
            return (
                self._extractors.get("spacy") or
                self._extractors.get("regex")
            )

        return self._extractors.get(extractor_type)

    def get_best_extractor_for_types(
        self,
        entity_types: List[EntityType],
    ) -> IEntityExtractor:
        """
        Get the best extractor for the given entity types.

        Strategy (NLP-first):
        1. Use regex if all types are pattern-based (fastest)
        2. Use spaCy for NER types (person, org, location, etc.)
        3. Use hybrid if enabled (LLM + regex + spaCy fallback)
        4. Use LLM alone if enabled
        5. Fallback to regex

        Args:
            entity_types: Entity types to extract

        Returns:
            The most suitable extractor
        """
        # Check if all types can be handled by regex (fastest)
        regex_extractor = self._extractors.get("regex")
        if regex_extractor and all(
            regex_extractor.supports_entity_type(t) for t in entity_types
        ):
            logger.debug("using_regex_extractor", reason="all_types_pattern_based")
            return regex_extractor

        # Prefer spaCy for NER types (pure NLP, no API calls)
        spacy_extractor = self._extractors.get("spacy")
        if spacy_extractor:
            logger.debug("using_spacy_extractor", reason="nlp_ner")
            return spacy_extractor

        # Use hybrid if enabled (LLM + regex + spaCy fallback)
        hybrid_extractor = self._extractors.get("hybrid")
        if hybrid_extractor:
            logger.debug("using_hybrid_extractor", reason="llm_with_fallbacks")
            return hybrid_extractor

        # Use LLM alone if enabled
        llm_extractor = self._extractors.get("llm")
        if llm_extractor:
            logger.debug("using_llm_extractor", reason="complex_types")
            return llm_extractor

        # Last resort: regex for what it can do
        logger.debug("using_regex_extractor", reason="fallback")
        return regex_extractor

    def is_available(self, extractor_type: str) -> bool:
        """Check if an extractor type is available."""
        if extractor_type == "auto":
            return bool(self._extractors)
        return extractor_type in self._extractors

    @property
    def available_extractors(self) -> List[str]:
        """Get list of available extractor types."""
        return list(self._extractors.keys())


# Module-level factory instance
_factory: Optional[ExtractorFactory] = None


def get_extractor_factory(
    llm_provider: Optional[object] = None,
    enable_llm: bool = False,
) -> ExtractorFactory:
    """
    Get the extractor factory instance.

    Args:
        llm_provider: LLM provider to use (only used on first call)
        enable_llm: Whether to enable LLM extraction (default: False)

    Returns:
        The extractor factory
    """
    global _factory
    if _factory is None:
        _factory = ExtractorFactory(llm_provider, enable_llm=enable_llm)
    return _factory


def get_extractor(extractor_type: str = "auto") -> Optional[IEntityExtractor]:
    """
    Get an extractor by type.

    Args:
        extractor_type: Type of extractor

    Returns:
        The requested extractor
    """
    factory = get_extractor_factory()
    return factory.get_extractor(extractor_type)
