"""
PDF extraction engine router.

Routes documents to optimal engine based on characteristics and user tier.
Supports: PyMuPDF (fast), pdfplumber (tables), LlamaParse (premium).
"""

from dataclasses import dataclass
from enum import Enum

from app.platform.logging import get_logger

from .classifier import DocumentCharacteristics

logger = get_logger(__name__)


class ExtractionEngine(str, Enum):
    """Available PDF extraction engines."""

    PYMUPDF = "pymupdf"  # Fast, basic text extraction
    PDFPLUMBER = "pdfplumber"  # Good table extraction, free
    LLAMAPARSE = "llamaparse"  # Best quality, paid (Pro+ only)
    DOCLING = "docling"  # Advanced layout analysis, free, requires docling package


@dataclass
class RoutingDecision:
    """Routing decision with fallback chain."""

    primary: ExtractionEngine
    secondary: ExtractionEngine
    tertiary: ExtractionEngine
    reasoning: str
    estimated_cost: float  # USD
    estimated_time: float  # seconds


class PDFRouter:
    """Routes documents to optimal extraction engine."""

    # Pricing (per page)
    LLAMAPARSE_COST_PER_PAGE = 0.003  # 3 credits/page = $0.003
    LLAMAPARSE_OCR_COST_PER_PAGE = 0.01  # 10 credits/page = $0.01

    def __init__(self, user_tier: str):
        """
        Initialize router.

        Args:
            user_tier: User's subscription tier (free, starter, pro, business)
        """
        self.user_tier = user_tier.lower()
        # Enable LlamaParse for ALL tiers (testing phase)
        self.enable_llamaparse = True

    def route(self, characteristics: DocumentCharacteristics) -> RoutingDecision:
        """
        Determine optimal extraction strategy.

        Args:
            characteristics: Document analysis results

        Returns:
            RoutingDecision with engine selection and fallback chain
        """

        # DocLing takes priority when enabled (best quality, free, layout-aware)
        # Feature-flagged via ENABLE_DOCLING_EXTRACTION in settings.py
        try:
            from app.platform.config import get_settings
            settings = get_settings()
            if getattr(settings, 'ENABLE_DOCLING_EXTRACTION', False):
                return RoutingDecision(
                    primary=ExtractionEngine.DOCLING,
                    secondary=ExtractionEngine.LLAMAPARSE if self.enable_llamaparse else ExtractionEngine.PDFPLUMBER,
                    tertiary=ExtractionEngine.PYMUPDF,
                    reasoning=f"DocLing enabled -> advanced layout analysis (free, {self.user_tier.upper()} tier)",
                    estimated_cost=0,
                    estimated_time=characteristics.page_count * 2,
                )
        except Exception:
            pass  # Settings unavailable, fall through to existing routing

        # Category 1: Scanned documents (OCR required)
        if characteristics.is_scanned:
            return self._route_scanned(characteristics)

        # Category 2: Financial/tables (your Bookkeeper use case)
        if characteristics.has_tables:
            return self._route_tables(characteristics)

        # Category 3: Text-heavy (no tables)
        return self._route_text_heavy(characteristics)

    def _route_scanned(self, chars: DocumentCharacteristics) -> RoutingDecision:
        """Route scanned/image-based PDFs."""

        # LlamaParse has OCR mode (88% accuracy) - enabled for all tiers
        return RoutingDecision(
            primary=ExtractionEngine.LLAMAPARSE,
            secondary=ExtractionEngine.PDFPLUMBER,
            tertiary=ExtractionEngine.PYMUPDF,
            reasoning=f"Scanned document → LlamaParse OCR ({self.user_tier.upper()} tier)",
            estimated_cost=chars.page_count * self.LLAMAPARSE_OCR_COST_PER_PAGE,
            estimated_time=chars.page_count * 3,
        )

    def _route_tables(self, chars: DocumentCharacteristics) -> RoutingDecision:
        """Route documents with tables (financial, invoices, etc)."""

        # LlamaParse (95% accuracy) - enabled for all tiers
        return RoutingDecision(
            primary=ExtractionEngine.LLAMAPARSE,
            secondary=ExtractionEngine.PDFPLUMBER,
            tertiary=ExtractionEngine.PYMUPDF,
            reasoning=f"Document with tables → LlamaParse (95% accuracy, {self.user_tier.upper()} tier)",
            estimated_cost=chars.page_count * self.LLAMAPARSE_COST_PER_PAGE,
            estimated_time=chars.page_count * 3,
        )

    def _route_text_heavy(self, chars: DocumentCharacteristics) -> RoutingDecision:
        """Route text-heavy documents (no tables)."""

        # PyMuPDF is fastest and best for plain text (all tiers)
        return RoutingDecision(
            primary=ExtractionEngine.PYMUPDF,
            secondary=ExtractionEngine.PDFPLUMBER,
            tertiary=ExtractionEngine.PYMUPDF,
            reasoning="Text-only document → PyMuPDF (fast, 90%+ accuracy)",
            estimated_cost=0,
            estimated_time=chars.page_count * 0.5,
        )
