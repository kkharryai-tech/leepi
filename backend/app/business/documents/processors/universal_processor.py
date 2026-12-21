"""
Document processor using generic processing pipeline.

This is a THIN ADAPTER - all routing logic is in the generic pipeline!

✅ NO DUPLICATION - reuses ProcessingPipeline
✅ CONFIGURABLE - all limits from limits.py
✅ SAFE - returns ExtractedContent (won't break RAG pipeline)
✅ Tesseract ALWAYS first for images
"""

from pathlib import Path
from typing import Dict, Any, Optional

from app.platform.processing.pipeline import (
    ProcessingPipeline,
    ProcessingEngine,
    ProcessingCharacteristics,
    QualityChecker,
    TierConfig,
    EngineRegistry,
    RouterStrategy,
)
from app.identity.tenants.models import SubscriptionTier
from app.platform.logging import get_logger

from .base import ExtractedContent
from .pdf_processor import PDFProcessor, _docling_available
from .pdfplumber_processor import PDFPlumberProcessor
from .image_processor import ImageProcessor

logger = get_logger(__name__)

# Check if LlamaParse is available
_llamaparse_available = False
try:
    from .llamaparse_processor import LlamaParseProcessor
    _llamaparse_available = True
except (ImportError, AttributeError, TypeError):
    # TypeError: Python 3.9 can't handle `str | bytes` union syntax in banks package
    logger.warning("llamaparse_unavailable", message="LlamaParseProcessor not available")


# === ENGINE ADAPTERS ===

class DoclingEngine:
    """
    Adapter: DocLing → ProcessingEngine protocol.

    Primary extraction engine with Tesseract OCR support.
    97.9% table accuracy, 100% text fidelity (Procycons 2025 benchmark).
    Free, supports OCR for scanned PDFs.
    """

    name = "docling"
    cost_per_page = 0.0
    requires_tier = None  # Available for all tiers
    supports_ocr = True

    def __init__(self):
        self.processor = PDFProcessor(use_docling=True)

    async def extract(self, file_path: Path, **kwargs) -> ExtractedContent:
        use_ocr = kwargs.get("use_ocr", False)
        if use_ocr:
            self.processor.force_full_page_ocr = True
        return await self.processor.extract(file_path)


class PyMuPDFEngine:
    """
    Adapter: PyMuPDF → ProcessingEngine protocol.

    Fast, free, 90%+ accuracy for plain text PDFs.
    """

    name = "pymupdf"
    cost_per_page = 0.0
    requires_tier = None  # Available for all tiers
    supports_ocr = False

    def __init__(self):
        self.processor = PDFProcessor(use_docling=False)

    async def extract(self, file_path: Path, **kwargs) -> ExtractedContent:
        return await self.processor.extract(file_path)


class PDFPlumberEngine:
    """
    Adapter: pdfplumber → ProcessingEngine protocol.

    Free, 70% table accuracy, converts tables to markdown.
    """

    name = "pdfplumber"
    cost_per_page = 0.0
    requires_tier = None
    supports_ocr = False

    def __init__(self):
        self.processor = PDFPlumberProcessor()

    async def extract(self, file_path: Path, **kwargs) -> ExtractedContent:
        return await self.processor.extract(file_path)


class LlamaParseEngine:
    """
    Adapter: LlamaParse → ProcessingEngine protocol.

    Paid, 95% table accuracy, 88% OCR accuracy.
    Cost: $0.003/page
    """

    name = "llamaparse"
    cost_per_page = 0.003
    requires_tier = SubscriptionTier.STARTER  # Minimum STARTER tier
    supports_ocr = True

    def __init__(self):
        if not _llamaparse_available:
            raise ImportError("LlamaParse not available")
        self.processor = LlamaParseProcessor()

    async def extract(self, file_path: Path, **kwargs) -> ExtractedContent:
        use_ocr = kwargs.get("use_ocr", False)
        return await self.processor.extract(file_path, use_ocr=use_ocr)


class VisionOCREngine:
    """
    Adapter: GPT-4o Vision OCR → ProcessingEngine protocol.

    Highest quality paid OCR fallback for scanned PDFs.
    Cost: ~$0.01/page (GPT-4o vision tokens)
    """

    name = "vision_ocr"
    cost_per_page = 0.01
    requires_tier = SubscriptionTier.STARTER
    supports_ocr = True

    def __init__(self, settings=None):
        self._settings = settings
        self._service = None

    def _get_service(self):
        """Lazy-initialize VisionOCRService."""
        if self._service is None:
            from app.platform.llm.vision_ocr_service import VisionOCRService
            self._service = VisionOCRService(
                api_key=self._settings.openai_api_key,
                model=getattr(self._settings, "vision_model", "gpt-4o"),
                max_pages=getattr(self._settings, "vision_ocr_max_pages", 50),
                dpi=getattr(self._settings, "vision_ocr_dpi", 150),
            )
        return self._service

    async def extract(self, file_path: Path, **kwargs) -> ExtractedContent:
        service = self._get_service()
        return await service.extract_text(file_path)


class TesseractEngine:
    """
    Adapter: Tesseract → ProcessingEngine protocol.

    Free OCR, good for clean scans.
    ALWAYS used first for images (all tiers)!
    """

    name = "tesseract"
    cost_per_page = 0.0
    requires_tier = None
    supports_ocr = True

    def __init__(self):
        self.processor = ImageProcessor()

    async def extract(self, file_path: Path, **kwargs) -> ExtractedContent:
        return await self.processor.extract(file_path)


# === QUALITY CHECKER ===

class DocumentQualityChecker:
    """
    Quality checker for ExtractedContent.

    Validates extraction results to decide if fallback is needed.
    """

    def is_good(self, result: ExtractedContent, expected_features: Dict[str, Any]) -> bool:
        """
        Check extraction quality.

        Args:
            result: ExtractedContent from engine
            expected_features: Expected features dict

        Returns:
            True if quality is acceptable, False to trigger fallback
        """
        # Check minimum text length
        min_chars = expected_features.get("min_chars", 100)
        if len(result.text) < min_chars:
            logger.debug(
                "quality_check_failed",
                reason="low_text",
                text_length=len(result.text),
                min_expected=min_chars,
            )
            return False

        # Check table extraction (if expected)
        if expected_features.get("has_tables", False):
            # Check if tables were actually extracted
            if result.tables and len(result.tables) > 0:
                logger.debug(
                    "quality_check_passed",
                    reason="tables_found",
                    table_count=len(result.tables),
                )
                return True

            # Tables expected but not found
            logger.debug(
                "quality_check_failed",
                reason="missing_tables",
                expected_tables=True,
                found_tables=False,
            )
            return False

        # Check OCR quality (if expected)
        if expected_features.get("requires_ocr", False):
            words = result.text.split()
            if len(words) < 10:
                logger.debug(
                    "quality_check_failed",
                    reason="low_ocr_quality",
                    word_count=len(words),
                )
                return False

        # All checks passed
        return True


# === UNIVERSAL PROCESSOR (THIN ADAPTER) ===

class UniversalDocumentProcessor:
    """
    Document processor using generic processing pipeline.

    ✅ NO DUPLICATION - uses generic ProcessingPipeline
    ✅ CONFIGURABLE - all limits from limits.py
    ✅ SAFE - returns ExtractedContent (won't break RAG pipeline)
    ✅ Tesseract ALWAYS first for images

    Usage:
        processor = UniversalDocumentProcessor(tier=SubscriptionTier.PRO, org_id="...")
        result = await processor.extract(file_path, mime_type="application/pdf")
    """

    def __init__(self, tier: SubscriptionTier, org_id: str):
        """
        Initialize processor with tier-based configuration.

        Args:
            tier: User's subscription tier (FREE, STARTER, PRO, BUSINESS)
            org_id: Organization ID for logging
        """
        self.org_id = org_id

        # Create tier config (reads from limits.py)
        tier_config = TierConfig(tier)

        # Read settings for DocLing and VisionOCR configuration
        try:
            from app.platform.config import get_settings
            settings = get_settings()
            docling_enabled = getattr(settings, 'ENABLE_DOCLING_EXTRACTION', False)
            vision_ocr_enabled = getattr(settings, 'enable_vision_ocr', False)
        except Exception as e:
            logger.error(
                "universal_processor_settings_failed",
                error=str(e),
                error_type=type(e).__name__,
                message="Settings load failed — DocLing and VisionOCR disabled",
            )
            settings = None
            docling_enabled = False
            vision_ocr_enabled = False

        # Create registry and register engines
        registry = EngineRegistry(tier_config)

        # DocLing first (primary for PDFs when available and enabled)
        if _docling_available and docling_enabled:
            registry.register(DoclingEngine())
            logger.info(
                "docling_engine_enabled",
                tier=tier.value,
                org_id=org_id,
                message="DocLing registered as primary extraction engine",
            )

        # Free fallbacks
        registry.register(PyMuPDFEngine())
        registry.register(PDFPlumberEngine())
        registry.register(TesseractEngine())

        # Register LlamaParse if tier allows AND it's available
        if tier_config.can_use_llamaparse() and _llamaparse_available:
            registry.register(LlamaParseEngine())
            logger.info(
                "llamaparse_enabled",
                tier=tier.value,
                org_id=org_id,
                monthly_limit=tier_config.get_llamaparse_monthly_limit(),
            )

        # Register VisionOCR if tier allows AND settings enable it
        if (tier_config.can_use_vision_ocr()
                and vision_ocr_enabled
                and settings
                and getattr(settings, 'openai_api_key', None)):
            registry.register(VisionOCREngine(settings))
            logger.info(
                "vision_ocr_enabled",
                tier=tier.value,
                org_id=org_id,
                max_pages=getattr(settings, 'vision_ocr_max_pages', 50),
            )

        # Create router
        router = RouterStrategy(tier_config, registry)

        # Create quality checker
        quality_checker = DocumentQualityChecker()

        # Create generic pipeline (REUSABLE!)
        self.pipeline = ProcessingPipeline(
            tier_config=tier_config,
            registry=registry,
            router=router,
            quality_checker=quality_checker,
        )

        self.tier_config = tier_config

    async def extract(self, file_path: Path, mime_type: str) -> ExtractedContent:
        """
        Extract using generic pipeline with intelligent routing.

        Args:
            file_path: Path to file
            mime_type: MIME type (e.g., "application/pdf", "image/jpeg")

        Returns:
            ExtractedContent - SAFE for RAG pipeline ✅

        Raises:
            Exception: If all extraction engines fail
        """
        # Quick classification (simplified - will improve in next step)
        characteristics = await self._analyze_quick(file_path, mime_type)

        # Log routing decision
        logger.info(
            "document_extraction_started",
            file_path=str(file_path),
            mime_type=mime_type,
            tier=self.tier_config.tier.value,
            org_id=self.org_id,
            file_type=characteristics.file_type,
            page_count=characteristics.page_count,
        )

        # Use generic pipeline (handles all routing and fallback!)
        result = await self.pipeline.process(
            file_path,
            characteristics,
            use_ocr=characteristics.expected_features.get("requires_ocr", False),
        )

        # Some engines return a raw dict instead of ExtractedContent —
        # normalize to ExtractedContent so downstream code (.page_count, .word_count) works.
        if isinstance(result, dict):
            from .base import PageContent
            text = result.get("text", "")
            pages_val = result.get("pages", 1)
            # Build PageContent list if only a count was returned
            if isinstance(pages_val, int):
                page_list = [PageContent(page_number=i + 1, text="") for i in range(pages_val)]
            elif isinstance(pages_val, list):
                page_list = pages_val
            else:
                page_list = []
            result = ExtractedContent(
                text=text,
                pages=page_list,
                tables=result.get("tables", []),
                metadata={
                    "extraction_method": result.get("extraction_method", "unknown"),
                },
            )

        logger.info(
            "document_extraction_completed",
            file_path=str(file_path),
            page_count=result.page_count,
            word_count=result.word_count,
            table_count=len(result.tables) if result.tables else 0,
        )

        return result

    async def _analyze_quick(
        self, file_path: Path, mime_type: str
    ) -> ProcessingCharacteristics:
        """
        Quick document analysis for routing.

        TODO: Replace with improved classifier in next step.

        Args:
            file_path: Path to file
            mime_type: MIME type

        Returns:
            ProcessingCharacteristics for routing
        """
        # Determine file type
        if "pdf" in mime_type.lower():
            file_type = "pdf"
        elif "image" in mime_type.lower():
            file_type = "image"
        else:
            file_type = "other"

        # For now, use simple heuristics (will improve with distributed sampling)
        if file_type == "pdf":
            # Use existing classifier
            from .classifier import DocumentClassifier
            classifier = DocumentClassifier()
            chars = await classifier.analyze(file_path)

            return ProcessingCharacteristics(
                file_type="pdf",
                page_count=chars.page_count,
                expected_features={
                    "has_tables": chars.has_tables,
                    "requires_ocr": chars.is_scanned,
                    "min_chars": chars.page_count * 100,
                },
                complexity_score=chars.complexity_score,
            )

        elif file_type == "image":
            # Image: Always requires OCR
            return ProcessingCharacteristics(
                file_type="image",
                page_count=1,
                expected_features={
                    "has_tables": False,
                    "requires_ocr": True,
                    "min_chars": 100,
                },
                complexity_score=0.8,
            )

        else:
            # Other file types (will add in next steps)
            return ProcessingCharacteristics(
                file_type="other",
                page_count=1,
                expected_features={"min_chars": 100},
                complexity_score=0.5,
            )
