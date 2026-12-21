"""
Unified PDF processor with intelligent routing and fallback.

Orchestrates classification, routing, and extraction with 3-tier fallback.
"""

from pathlib import Path
from typing import Dict, Optional

from app.platform.logging import get_logger

from .classifier import DocumentCharacteristics, DocumentClassifier
from .llamaparse_processor import LlamaParseProcessor
from .pdf_processor import PDFProcessor as PyMuPDFProcessor
from .pdfplumber_processor import PDFPlumberProcessor
from .router import ExtractionEngine, PDFRouter, RoutingDecision

logger = get_logger(__name__)


class UnifiedPDFProcessor:
    """
    Unified PDF processor with intelligent routing and fallback.

    Routes documents to optimal engine based on:
    - Document characteristics (tables, scanned, text-heavy)
    - User subscription tier (free, starter, pro, business)
    - Automatic 3-tier fallback chain
    """

    def __init__(self, user_tier: str, org_id: str):
        """
        Initialize unified processor.

        Args:
            user_tier: User's subscription tier (free, starter, pro, business)
            org_id: Organization ID for logging
        """
        self.user_tier = user_tier
        self.org_id = org_id

        # Initialize components
        self.classifier = DocumentClassifier()
        self.router = PDFRouter(user_tier=user_tier)

        # Initialize processors
        self.pymupdf = PyMuPDFProcessor(use_docling=False)  # PyMuPDF only
        self.pdfplumber = PDFPlumberProcessor()

        # Initialize LlamaParse if tier allows
        self.llamaparse: Optional[LlamaParseProcessor] = None
        if self.router.enable_llamaparse:
            try:
                self.llamaparse = LlamaParseProcessor()
            except (ImportError, ValueError) as e:
                logger.warning(
                    "llamaparse_init_failed",
                    org_id=org_id,
                    tier=user_tier,
                    error=str(e),
                )

    async def extract(self, file_path: Path) -> Dict:
        """
        Extract PDF with intelligent routing and fallback.

        Args:
            file_path: Path to PDF file

        Returns:
            Dict with extracted text and metadata

        Raises:
            Exception: If all extraction engines fail
        """

        # Step 1: Quick document analysis (< 1 second)
        characteristics = await self.classifier.analyze(file_path)

        # Step 2: Routing decision
        decision = self.router.route(characteristics)

        logger.info(
            "pdf_routing_decision",
            org_id=self.org_id,
            file=file_path.name,
            tier=self.user_tier,
            primary=decision.primary,
            reasoning=decision.reasoning,
            estimated_cost=decision.estimated_cost,
            has_tables=characteristics.has_tables,
            is_scanned=characteristics.is_scanned,
            complexity=round(characteristics.complexity_score, 2),
        )

        # Step 3: Try primary engine
        try:
            result = await self._extract_with_engine(
                file_path, decision.primary, characteristics
            )

            # Verify extraction quality
            if self._is_good_extraction(result, characteristics):
                logger.info(
                    "pdf_extraction_success",
                    engine=decision.primary,
                    file=file_path.name,
                    pages=characteristics.page_count,
                    cost=decision.estimated_cost,
                    text_length=len(result.get("text", "")),
                )
                return result

            logger.warning(
                "pdf_extraction_poor_quality",
                engine=decision.primary,
                file=file_path.name,
                text_length=len(result.get("text", "")),
                falling_back_to=decision.secondary,
            )

        except Exception as e:
            logger.warning(
                "pdf_extraction_failed",
                engine=decision.primary,
                file=file_path.name,
                error=str(e),
                falling_back_to=decision.secondary,
            )

        # Step 4: Fallback to secondary
        try:
            result = await self._extract_with_engine(
                file_path, decision.secondary, characteristics
            )

            logger.info(
                "pdf_extraction_fallback_success",
                engine=decision.secondary,
                file=file_path.name,
                text_length=len(result.get("text", "")),
            )
            return result

        except Exception as e:
            logger.error(
                "pdf_extraction_secondary_failed",
                engine=decision.secondary,
                file=file_path.name,
                error=str(e),
                falling_back_to=decision.tertiary,
            )

        # Step 5: Last resort (usually PyMuPDF)
        try:
            result = await self._extract_with_engine(
                file_path, decision.tertiary, characteristics
            )

            logger.warning(
                "pdf_extraction_tertiary_used",
                engine=decision.tertiary,
                file=file_path.name,
                message="Using fallback extraction, quality may be poor",
                text_length=len(result.get("text", "")),
            )

            return result

        except Exception as e:
            logger.error(
                "pdf_extraction_all_failed",
                file=file_path.name,
                error=str(e),
                exc_info=True,
            )
            raise Exception(
                f"All PDF extraction engines failed for {file_path.name}"
            ) from e

    async def _extract_with_engine(
        self,
        file_path: Path,
        engine: ExtractionEngine,
        characteristics: DocumentCharacteristics,
    ) -> Dict:
        """
        Extract using specific engine.

        Args:
            file_path: Path to PDF file
            engine: Engine to use
            characteristics: Document characteristics

        Returns:
            Extraction result dict

        Raises:
            Exception: If extraction fails
        """
        if engine == ExtractionEngine.PYMUPDF:
            return await self.pymupdf.extract(file_path)

        elif engine == ExtractionEngine.PDFPLUMBER:
            return await self.pdfplumber.extract(file_path)

        elif engine == ExtractionEngine.LLAMAPARSE:
            if self.llamaparse is None:
                raise ValueError(
                    f"LlamaParse not available for tier: {self.user_tier}"
                )

            # Enable OCR for scanned documents
            use_ocr = characteristics.is_scanned
            return await self.llamaparse.extract(file_path, use_ocr=use_ocr)

        else:
            raise ValueError(f"Unknown engine: {engine}")

    def _is_good_extraction(
        self, result: Dict, characteristics: DocumentCharacteristics
    ) -> bool:
        """
        Verify extraction quality.

        Args:
            result: Extraction result
            characteristics: Document characteristics

        Returns:
            True if extraction quality is acceptable
        """
        text = result.get("text", "")

        # Minimum text threshold (100 chars per page)
        min_chars = characteristics.page_count * 100
        if len(text) < min_chars:
            logger.debug(
                "extraction_quality_low_text",
                text_length=len(text),
                min_expected=min_chars,
            )
            return False

        # If document should have tables, verify we got some structure
        if characteristics.has_tables:
            # Check for table-like markers in extracted text
            has_table_markers = any(
                marker in text for marker in ["\t", "|", "  ", "$", "Total", "Subtotal"]
            )
            if not has_table_markers:
                logger.debug(
                    "extraction_quality_missing_tables",
                    expected_tables=True,
                    found_markers=False,
                )
                return False

        return True
