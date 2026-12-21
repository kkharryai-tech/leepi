"""
Tests for VisionOCRService — GPT-4o Vision OCR for scanned PDFs.

TDD: Written BEFORE implementation.
"""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture
def mock_openai_response():
    """Mock OpenAI chat completion response."""
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = "Extracted text from page"
    response.usage = MagicMock()
    response.usage.prompt_tokens = 500
    response.usage.completion_tokens = 100
    return response


@pytest.fixture
def mock_fitz_page():
    """Mock PyMuPDF page with get_pixmap()."""
    page = MagicMock()
    pixmap = MagicMock()
    pixmap.tobytes.return_value = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100  # Fake PNG
    page.get_pixmap.return_value = pixmap
    return page


@pytest.fixture
def mock_fitz_doc(mock_fitz_page):
    """Mock PyMuPDF document."""
    doc = MagicMock()
    doc.page_count = 3
    doc.__getitem__ = MagicMock(return_value=mock_fitz_page)
    doc.__len__ = MagicMock(return_value=3)
    return doc


class TestVisionOCRService:
    """Tests for VisionOCRService."""

    @pytest.mark.asyncio
    async def test_extract_text_single_page(self, mock_openai_response, mock_fitz_doc):
        """Single-page PDF: renders page → GPT-4o → ExtractedContent."""
        mock_fitz_doc.page_count = 1
        mock_fitz_doc.__len__.return_value = 1

        with patch("fitz.open", return_value=mock_fitz_doc):
            from app.platform.llm.vision_ocr_service import VisionOCRService

            service = VisionOCRService(api_key="test-key", max_pages=50, dpi=150)

            with patch.object(service, "_ocr_page", new_callable=AsyncMock) as mock_ocr:
                mock_ocr.return_value = "Extracted text from page 1"
                result = await service.extract_text(Path("/fake/test.pdf"))

        assert result.text == "Extracted text from page 1"
        assert len(result.pages) == 1
        assert result.pages[0].page_number == 1
        assert result.pages[0].text == "Extracted text from page 1"

    @pytest.mark.asyncio
    async def test_extract_text_multi_page(self, mock_fitz_doc):
        """Multi-page PDF: renders N pages, assembles content."""
        mock_fitz_doc.page_count = 3

        with patch("fitz.open", return_value=mock_fitz_doc):
            from app.platform.llm.vision_ocr_service import VisionOCRService

            service = VisionOCRService(api_key="test-key", max_pages=50, dpi=150)

            with patch.object(service, "_ocr_page", new_callable=AsyncMock) as mock_ocr:
                mock_ocr.side_effect = [
                    "Page 1 text",
                    "Page 2 text",
                    "Page 3 text",
                ]
                result = await service.extract_text(Path("/fake/test.pdf"))

        assert len(result.pages) == 3
        assert "Page 1 text" in result.text
        assert "Page 2 text" in result.text
        assert "Page 3 text" in result.text

    @pytest.mark.asyncio
    async def test_max_pages_limit(self, mock_fitz_doc):
        """Stops after max_pages even if PDF has more."""
        mock_fitz_doc.page_count = 10
        mock_fitz_doc.__len__.return_value = 10

        with patch("fitz.open", return_value=mock_fitz_doc):
            from app.platform.llm.vision_ocr_service import VisionOCRService

            service = VisionOCRService(api_key="test-key", max_pages=2, dpi=150)

            with patch.object(service, "_ocr_page", new_callable=AsyncMock) as mock_ocr:
                mock_ocr.side_effect = ["Page 1", "Page 2"]
                result = await service.extract_text(Path("/fake/test.pdf"))

        assert len(result.pages) == 2
        assert result.metadata.get("processed_pages") == 2

    @pytest.mark.asyncio
    async def test_empty_pdf(self, mock_fitz_doc):
        """Empty PDF (0 pages) returns empty ExtractedContent gracefully."""
        mock_fitz_doc.page_count = 0
        mock_fitz_doc.__len__.return_value = 0

        with patch("fitz.open", return_value=mock_fitz_doc):
            from app.platform.llm.vision_ocr_service import VisionOCRService

            service = VisionOCRService(api_key="test-key", max_pages=50, dpi=150)
            result = await service.extract_text(Path("/fake/empty.pdf"))

        assert result.text == ""
        assert len(result.pages) == 0

    @pytest.mark.asyncio
    async def test_ocr_page_api_failure(self, mock_openai_response, mock_fitz_doc):
        """API failure on a page returns fallback text, doesn't crash."""
        mock_fitz_doc.page_count = 2

        with patch("fitz.open", return_value=mock_fitz_doc):
            from app.platform.llm.vision_ocr_service import VisionOCRService

            service = VisionOCRService(api_key="test-key", max_pages=50, dpi=150)

            with patch.object(service, "_ocr_page", new_callable=AsyncMock) as mock_ocr:
                mock_ocr.side_effect = [
                    "Good text from page 1",
                    "[Page 2: OCR unavailable]",
                ]
                result = await service.extract_text(Path("/fake/test.pdf"))

        assert "Good text from page 1" in result.text
        assert "[Page 2: OCR unavailable]" in result.text

    @pytest.mark.asyncio
    async def test_concurrent_limit(self, mock_fitz_doc):
        """Semaphore limits parallel GPT-4o calls to 3."""
        mock_fitz_doc.page_count = 6

        with patch("fitz.open", return_value=mock_fitz_doc):
            from app.platform.llm.vision_ocr_service import VisionOCRService

            service = VisionOCRService(api_key="test-key", max_pages=50, dpi=150)

            concurrent_count = 0
            max_concurrent = 0

            original_semaphore = asyncio.Semaphore(3)

            async def tracked_ocr(page_num, img_bytes):
                nonlocal concurrent_count, max_concurrent
                concurrent_count += 1
                max_concurrent = max(max_concurrent, concurrent_count)
                await asyncio.sleep(0.01)  # Simulate API call
                concurrent_count -= 1
                return f"Page {page_num} text"

            with patch.object(service, "_ocr_page", side_effect=tracked_ocr):
                result = await service.extract_text(Path("/fake/test.pdf"))

        # Semaphore(3) should limit concurrency
        assert max_concurrent <= 3

    @pytest.mark.asyncio
    async def test_metadata_includes_method(self, mock_fitz_doc):
        """Metadata includes extraction_method = vision_ocr_gpt4o."""
        mock_fitz_doc.page_count = 1

        with patch("fitz.open", return_value=mock_fitz_doc):
            from app.platform.llm.vision_ocr_service import VisionOCRService

            service = VisionOCRService(api_key="test-key", max_pages=50, dpi=150)

            with patch.object(service, "_ocr_page", new_callable=AsyncMock) as mock_ocr:
                mock_ocr.return_value = "Some text"
                result = await service.extract_text(Path("/fake/test.pdf"))

        assert result.metadata.get("extraction_method") == "vision_ocr_gpt4o"

    @pytest.mark.asyncio
    async def test_ocr_page_calls_openai(self, mock_openai_response):
        """_ocr_page sends base64 image to GPT-4o and returns text."""
        from app.platform.llm.vision_ocr_service import VisionOCRService

        service = VisionOCRService(api_key="test-key", max_pages=50, dpi=150)

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_openai_response)

        with patch("openai.AsyncOpenAI", return_value=mock_client):
            text = await service._ocr_page(1, b"\x89PNG" + b"\x00" * 100)

        assert text == "Extracted text from page"
        mock_client.chat.completions.create.assert_called_once()
