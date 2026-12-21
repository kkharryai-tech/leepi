"""
Vision OCR service using OpenAI GPT-4o for scanned PDF text extraction.

Renders PDF pages as images via PyMuPDF, then sends each to GPT-4o
for text extraction. Highest quality paid fallback for scanned documents.

Pattern follows VisionCaptionService (vision_service.py).
"""

import asyncio
import base64
from pathlib import Path
from typing import List

from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
    retry_if_exception,
)

from app.platform.logging import get_logger
from app.business.documents.processors.base import ExtractedContent, PageContent

logger = get_logger(__name__)


def _should_retry_openai(e: BaseException) -> bool:
    """Retry on rate limits (429) and server errors (5xx)."""
    err_type = type(e).__name__
    err_msg = str(e)
    if "RateLimitError" in err_type or "429" in err_msg:
        return True
    if "APIStatusError" in err_type and ("500" in err_msg or "502" in err_msg or "503" in err_msg):
        return True
    return False


_OCR_RETRY = retry(
    wait=wait_random_exponential(multiplier=1, max=60),
    stop=stop_after_attempt(3),
    retry=retry_if_exception(_should_retry_openai),
    reraise=True,
)

# Max concurrent GPT-4o calls for OCR
_MAX_CONCURRENT_OCR = 3

_OCR_PROMPT = (
    "Extract ALL text from this document page exactly as written. "
    "Preserve layout, tables, headers, and formatting. "
    "Return only the extracted text, nothing else."
)


class VisionOCRService:
    """Extract text from scanned PDFs using GPT-4o Vision.

    Renders each PDF page as a PNG image via PyMuPDF, then sends to
    GPT-4o for text extraction. Used as a paid fallback when free
    OCR (DocLing+Tesseract) fails to produce adequate results.

    Args:
        api_key: OpenAI API key
        model: Vision model name (default: gpt-4o)
        max_pages: Maximum pages to process per document
        dpi: DPI for PDF page rendering (higher = better OCR, more tokens)
        timeout: API call timeout in seconds
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o",
        max_pages: int = 50,
        dpi: int = 150,
        timeout: int = 30,
    ):
        self._api_key = api_key
        self._model = model
        self._max_pages = max_pages
        self._dpi = dpi
        self._timeout = timeout

    async def extract_text(self, file_path: Path) -> ExtractedContent:
        """Extract text from a scanned PDF using GPT-4o Vision.

        Args:
            file_path: Path to the PDF file

        Returns:
            ExtractedContent with per-page text and metadata
        """
        import fitz

        doc = fitz.open(str(file_path))
        try:
            total_pages = min(doc.page_count, self._max_pages)

            if total_pages == 0:
                return ExtractedContent(
                    text="",
                    pages=[],
                    metadata={
                        "extraction_method": "vision_ocr_gpt4o",
                        "page_count": 0,
                        "processed_pages": 0,
                    },
                )

            # Render pages to PNG in executor (sync PyMuPDF)
            loop = asyncio.get_event_loop()
            page_images: List[bytes] = []
            for page_num in range(total_pages):
                img_bytes = await loop.run_in_executor(
                    None, self._render_page_sync, doc, page_num
                )
                page_images.append(img_bytes)

            # OCR pages concurrently with semaphore
            semaphore = asyncio.Semaphore(_MAX_CONCURRENT_OCR)

            async def _ocr_with_limit(page_num: int, img_bytes: bytes) -> str:
                async with semaphore:
                    return await self._ocr_page(page_num, img_bytes)

            tasks = [
                _ocr_with_limit(i + 1, img_bytes)
                for i, img_bytes in enumerate(page_images)
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Assemble pages
            pages: List[PageContent] = []
            text_parts: List[str] = []

            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    page_text = f"[Page {i + 1}: OCR unavailable]"
                    logger.warning(
                        f"vision_ocr_page_failed page={i + 1} error={result}"
                    )
                else:
                    page_text = result

                pages.append(PageContent(
                    page_number=i + 1,
                    text=page_text,
                ))
                text_parts.append(page_text)

            full_text = "\n\n".join(text_parts)

            logger.info(
                f"vision_ocr_complete file={file_path.name} "
                f"pages={total_pages} words={len(full_text.split())}"
            )

            return ExtractedContent(
                text=full_text,
                pages=pages,
                metadata={
                    "extraction_method": "vision_ocr_gpt4o",
                    "page_count": doc.page_count,
                    "processed_pages": total_pages,
                    "model": self._model,
                    "dpi": self._dpi,
                    "word_count": len(full_text.split()),
                },
            )
        finally:
            doc.close()

    def _render_page_sync(self, doc, page_num: int) -> bytes:
        """Render a PDF page to PNG bytes (synchronous, run in executor).

        Args:
            doc: PyMuPDF document
            page_num: 0-based page number

        Returns:
            PNG image bytes
        """
        page = doc[page_num]
        pixmap = page.get_pixmap(dpi=self._dpi)
        return pixmap.tobytes("png")

    @_OCR_RETRY
    async def _ocr_page(self, page_num: int, image_bytes: bytes) -> str:
        """Send a page image to GPT-4o for text extraction.

        Args:
            page_num: 1-based page number (for logging)
            image_bytes: PNG image data

        Returns:
            Extracted text from the page
        """
        try:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(api_key=self._api_key, timeout=self._timeout)

            b64 = base64.b64encode(image_bytes).decode("utf-8")
            data_url = f"data:image/png;base64,{b64}"

            response = await client.chat.completions.create(
                model=self._model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _OCR_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }],
                max_tokens=4096,
                temperature=0.0,
            )

            text = response.choices[0].message.content or ""
            logger.debug(
                f"vision_ocr_page_done page={page_num} "
                f"chars={len(text)} "
                f"input_tokens={response.usage.prompt_tokens if response.usage else 0} "
                f"output_tokens={response.usage.completion_tokens if response.usage else 0}"
            )
            return text.strip()

        except ImportError:
            logger.error("openai package not installed for Vision OCR")
            return f"[Page {page_num}: OCR unavailable]"
        except Exception as e:
            err_type = type(e).__name__
            # Re-raise retryable errors for tenacity
            if _should_retry_openai(e):
                raise
            logger.warning(
                f"vision_ocr_page_failed page={page_num} error_type={err_type} error={e}"
            )
            return f"[Page {page_num}: OCR unavailable]"
