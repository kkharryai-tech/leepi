"""
Tests for OCR-aware routing in the processing pipeline.

TDD: Written BEFORE implementation.
"""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.identity.tenants.models import SubscriptionTier
from app.platform.processing.pipeline import (
    EngineRegistry,
    ProcessingCharacteristics,
    RouterStrategy,
    TierConfig,
)


def _make_engine(name: str, cost: float = 0.0, tier=None, supports_ocr: bool = False):
    """Create a mock engine with given attributes."""
    engine = MagicMock()
    engine.name = name
    engine.cost_per_page = cost
    engine.requires_tier = tier
    engine.supports_ocr = supports_ocr
    engine.extract = AsyncMock(return_value=MagicMock(text="extracted text"))
    return engine


class TestOCRRouting:
    """Tests for _route_ocr() in RouterStrategy."""

    def test_route_ocr_prefers_free_engines(self):
        """OCR routing prefers free engines (DocLing cost=0) over paid ones."""
        tier_config = TierConfig(SubscriptionTier.PRO)
        registry = EngineRegistry(tier_config)

        docling = _make_engine("docling", cost=0.0, supports_ocr=True)
        llamaparse = _make_engine("llamaparse", cost=0.003, tier=SubscriptionTier.STARTER, supports_ocr=True)
        vision_ocr = _make_engine("vision_ocr", cost=0.01, tier=SubscriptionTier.STARTER, supports_ocr=True)
        pymupdf = _make_engine("pymupdf", cost=0.0, supports_ocr=False)

        registry.register(docling)
        registry.register(llamaparse)
        registry.register(vision_ocr)
        registry.register(pymupdf)

        router = RouterStrategy(tier_config, registry)
        chars = ProcessingCharacteristics(
            file_type="pdf", page_count=5,
            expected_features={"requires_ocr": True, "min_chars": 500},
            complexity_score=0.8,
        )

        decision = router.route(chars)
        # Primary should be free OCR engine (docling)
        assert decision.primary.name == "docling"

    def test_route_ocr_free_tier_only_docling(self):
        """FREE tier only has DocLing for OCR (no paid engines)."""
        tier_config = TierConfig(SubscriptionTier.FREE)
        registry = EngineRegistry(tier_config)

        docling = _make_engine("docling", cost=0.0, supports_ocr=True)
        pymupdf = _make_engine("pymupdf", cost=0.0, supports_ocr=False)

        registry.register(docling)
        registry.register(pymupdf)

        router = RouterStrategy(tier_config, registry)
        chars = ProcessingCharacteristics(
            file_type="pdf", page_count=5,
            expected_features={"requires_ocr": True, "min_chars": 500},
            complexity_score=0.8,
        )

        decision = router.route(chars)
        assert decision.primary.name == "docling"
        # No paid fallback for FREE tier
        assert decision.secondary.cost_per_page == 0.0

    def test_route_ocr_starter_three_engines(self):
        """STARTER tier gets DocLing → LlamaParse → VisionOCR for OCR."""
        tier_config = TierConfig(SubscriptionTier.STARTER)
        registry = EngineRegistry(tier_config)

        docling = _make_engine("docling", cost=0.0, supports_ocr=True)
        llamaparse = _make_engine("llamaparse", cost=0.003, tier=SubscriptionTier.STARTER, supports_ocr=True)
        vision_ocr = _make_engine("vision_ocr", cost=0.01, tier=SubscriptionTier.STARTER, supports_ocr=True)
        pymupdf = _make_engine("pymupdf", cost=0.0, supports_ocr=False)

        registry.register(docling)
        registry.register(llamaparse)
        registry.register(vision_ocr)
        registry.register(pymupdf)

        router = RouterStrategy(tier_config, registry)
        chars = ProcessingCharacteristics(
            file_type="pdf", page_count=5,
            expected_features={"requires_ocr": True, "min_chars": 500},
            complexity_score=0.8,
        )

        decision = router.route(chars)
        assert decision.primary.name == "docling"
        assert decision.secondary.name == "llamaparse"
        assert decision.tertiary.name == "vision_ocr"

    def test_route_ocr_fallback_to_standard(self):
        """When no OCR engines available, falls back to standard routing."""
        tier_config = TierConfig(SubscriptionTier.FREE)
        registry = EngineRegistry(tier_config)

        pymupdf = _make_engine("pymupdf", cost=0.0, supports_ocr=False)
        pdfplumber = _make_engine("pdfplumber", cost=0.0, supports_ocr=False)

        registry.register(pymupdf)
        registry.register(pdfplumber)

        router = RouterStrategy(tier_config, registry)
        chars = ProcessingCharacteristics(
            file_type="pdf", page_count=5,
            expected_features={"requires_ocr": True, "min_chars": 500},
            complexity_score=0.8,
        )

        # Should still return a decision (graceful degradation)
        decision = router.route(chars)
        assert decision.primary is not None

    def test_route_detects_requires_ocr(self):
        """When requires_ocr=True, delegates to _route_ocr()."""
        tier_config = TierConfig(SubscriptionTier.PRO)
        registry = EngineRegistry(tier_config)

        docling = _make_engine("docling", cost=0.0, supports_ocr=True)
        pymupdf = _make_engine("pymupdf", cost=0.0, supports_ocr=False)

        registry.register(docling)
        registry.register(pymupdf)

        router = RouterStrategy(tier_config, registry)

        # OCR required
        chars_ocr = ProcessingCharacteristics(
            file_type="pdf", page_count=5,
            expected_features={"requires_ocr": True, "min_chars": 500},
            complexity_score=0.8,
        )
        decision = router.route(chars_ocr)
        # Should prefer OCR-capable engine
        assert decision.primary.name == "docling"

    def test_route_normal_pdf_unchanged(self):
        """Non-scanned PDFs use standard tier-based routing (not OCR routing)."""
        tier_config = TierConfig(SubscriptionTier.FREE)
        registry = EngineRegistry(tier_config)

        docling = _make_engine("docling", cost=0.0, supports_ocr=True)
        pymupdf = _make_engine("pymupdf", cost=0.0, supports_ocr=False)
        pdfplumber = _make_engine("pdfplumber", cost=0.0, supports_ocr=False)

        registry.register(docling)
        registry.register(pymupdf)
        registry.register(pdfplumber)

        router = RouterStrategy(tier_config, registry)

        # Normal PDF (not scanned)
        chars_normal = ProcessingCharacteristics(
            file_type="pdf", page_count=5,
            expected_features={"requires_ocr": False, "min_chars": 500},
            complexity_score=0.3,
        )
        decision = router.route(chars_normal)
        # Standard routing — any engine is fine, just verify it returns
        assert decision.primary is not None


class TestTierConfigVisionOCR:
    """Tests for can_use_vision_ocr() on TierConfig."""

    def test_free_tier_no_vision_ocr(self):
        """FREE tier cannot use Vision OCR."""
        config = TierConfig(SubscriptionTier.FREE)
        assert config.can_use_vision_ocr() is False

    def test_starter_tier_has_vision_ocr(self):
        """STARTER tier can use Vision OCR."""
        config = TierConfig(SubscriptionTier.STARTER)
        assert config.can_use_vision_ocr() is True

    def test_pro_tier_has_vision_ocr(self):
        """PRO tier can use Vision OCR."""
        config = TierConfig(SubscriptionTier.PRO)
        assert config.can_use_vision_ocr() is True

    def test_business_tier_has_vision_ocr(self):
        """BUSINESS tier can use Vision OCR."""
        config = TierConfig(SubscriptionTier.BUSINESS)
        assert config.can_use_vision_ocr() is True
