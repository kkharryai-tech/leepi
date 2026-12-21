"""
LlamaParse-based PDF processor.

Best table extraction (95% accuracy), paid ($0.003-0.01/page), Railway free tier compatible.
Cloud-based processing via LlamaIndex API.
"""

import asyncio
from pathlib import Path
from typing import Dict

from app.platform.config import get_settings
from app.platform.logging import get_logger

logger = get_logger(__name__)

# Check if llama-parse is available
_llamaparse_available = False
try:
    from llama_parse import LlamaParse

    _llamaparse_available = True
except (ImportError, TypeError):
    # TypeError: Python 3.9 can't handle `str | bytes` union syntax in banks package
    logger.warning(
        "llamaparse_not_installed",
        message="llama-parse not available - install with: pip install llama-parse",
    )


class LlamaParseProcessor:
    """PDF processor using LlamaParse for premium extraction."""

    def __init__(self):
        """Initialize processor with API key from settings."""
        if not _llamaparse_available:
            raise ImportError(
                "llama-parse is not installed. Install with: pip install llama-parse"
            )

        settings = get_settings()
        self.api_key = settings.llamaparse_api_key

        if not self.api_key:
            raise ValueError(
                "LLAMAPARSE_API_KEY not set in environment. Get key from: https://cloud.llamaindex.ai"
            )

    async def extract(self, file_path: Path, use_ocr: bool = False) -> Dict:
        """
        Extract text and tables from PDF using LlamaParse.

        Args:
            file_path: Path to PDF file
            use_ocr: Enable OCR for scanned documents (10 credits/page vs 3 credits/page)

        Returns:
            Dict with extracted text and metadata
        """
        # Run in thread pool (LlamaParse has sync API) with 120s timeout
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._extract_sync, file_path, use_ocr),
                timeout=120,
            )
        except asyncio.TimeoutError:
            logger.error(
                "llamaparse_extraction_timeout",
                file=str(file_path),
                timeout_seconds=120,
            )
            raise TimeoutError(f"LlamaParse extraction timed out after 120s for {file_path.name}")

    def _extract_sync(self, file_path: Path, use_ocr: bool) -> Dict:
        """Synchronous extraction (runs in thread pool)."""
        try:
            # Initialize parser with optimal settings for RAG
            parser = LlamaParse(
                api_key=self.api_key,
                result_type="markdown",  # Markdown format preserves structure
                use_vendor_multimodal_model=use_ocr,  # Enable OCR if needed
                vendor_multimodal_model_name="openai-gpt4o" if use_ocr else None,
                verbose=False,
                language="en",
            )

            # Parse document
            documents = parser.load_data(str(file_path))

            # Combine all pages
            full_text = "\n\n".join(doc.text for doc in documents)

            # Extract metadata
            page_count = len(documents)

            # Estimate cost (3 or 10 credits per page)
            credits_per_page = 10 if use_ocr else 3
            estimated_cost = (credits_per_page * page_count) / 1000  # 1000 credits = $1

            logger.info(
                "llamaparse_extraction_success",
                file=file_path.name,
                pages=page_count,
                ocr_enabled=use_ocr,
                text_length=len(full_text),
                estimated_cost=round(estimated_cost, 4),
            )

            return {
                "text": full_text,
                "pages": page_count,
                "extraction_method": "llamaparse",
                "ocr_enabled": use_ocr,
                "estimated_cost": estimated_cost,
            }

        except Exception as e:
            logger.error(
                "llamaparse_extraction_failed",
                file=str(file_path),
                error=str(e),
                exc_info=True,
            )
            raise
