"""TDD tests for DocLing integration in OfficeProcessor.

Tests written FIRST — all RED until office_processor.py DocLing path is implemented.
Verifies: complexity-based routing, DocLing extraction, fallback to legacy, metadata.
"""

import asyncio
import zipfile
from pathlib import Path
from typing import Dict, Optional
from unittest.mock import MagicMock, patch, AsyncMock

import pytest

from app.business.documents.processors.base import ExtractedContent, PageContent, TableContent
from app.business.documents.processors.complexity_scanner import ComplexityResult
from app.business.documents.processors.office_processor import OfficeProcessor


# ---------------------------------------------------------------------------
# Helpers: create minimal Office zip files in-memory
# ---------------------------------------------------------------------------

def _make_docx(tmp_path: Path, name: str, xml: str) -> Path:
    """Create a minimal .docx for testing."""
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", xml)
        zf.writestr("[Content_Types].xml", "<Types/>")
    return path


DOCX_SIMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>Hello world</w:t></w:r></w:p>
  </w:body>
</w:document>"""


DOCX_WITH_TABLES = """<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>Col1</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>Col2</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"""


# ---------------------------------------------------------------------------
# Fake DocLing result for mocking
# ---------------------------------------------------------------------------

def _make_mock_docling_result(text: str = "DocLing extracted text"):
    """Create a mock docling conversion result."""
    mock_result = MagicMock()
    mock_result.document.export_to_markdown.return_value = text
    mock_result.document.pages = []
    mock_result.document.tables = []
    mock_result.document.pictures = []
    return mock_result


# ===========================================================================
# Tests: DocLing routing in OfficeProcessor
# ===========================================================================

class TestOfficeDoclingRouting:
    """Test complexity-based DocLing routing in OfficeProcessor."""

    def test_use_docling_defaults_to_false(self):
        """Default OfficeProcessor does not use DocLing."""
        processor = OfficeProcessor()
        assert processor.use_docling is False

    @patch("app.business.documents.processors.office_processor._docling_available", True)
    def test_use_docling_true_when_set(self):
        """OfficeProcessor accepts use_docling=True."""
        processor = OfficeProcessor(use_docling=True)
        assert processor.use_docling is True

    @pytest.mark.asyncio
    async def test_extract_docx_uses_legacy_when_docling_disabled(self, tmp_path: Path):
        """When use_docling=False, always uses legacy python-docx path."""
        # Create a real .docx that python-docx can parse
        from docx import Document as DocxDocument
        real_docx = tmp_path / "simple.docx"
        doc = DocxDocument()
        doc.add_paragraph("Hello world")
        doc.save(str(real_docx))

        processor = OfficeProcessor(use_docling=False)
        result = await processor.extract(real_docx)

        assert isinstance(result, ExtractedContent)
        assert "Hello world" in result.text
        assert result.metadata.get("extraction_method") == "python-docx"

    @patch("app.business.documents.processors.office_processor._docling_available", True)
    @pytest.mark.asyncio
    async def test_extract_docx_uses_docling_even_for_simple(self, tmp_path: Path):
        """When use_docling=True, even simple docs go through DocLing first (no scanner gate)."""
        from docx import Document as DocxDocument
        real_docx = tmp_path / "simple.docx"
        doc = DocxDocument()
        doc.add_paragraph("Simple paragraph")
        doc.save(str(real_docx))

        processor = OfficeProcessor(use_docling=True)

        # Mock DocLing extraction
        with patch.object(
            processor, "_extract_with_docling_sync", return_value=ExtractedContent(
                text="Simple paragraph via DocLing",
                pages=[PageContent(page_number=1, text="Simple paragraph via DocLing")],
                tables=[],
                metadata={},
            )
        ) as mock_docling:
            result = await processor.extract(real_docx)

        assert isinstance(result, ExtractedContent)
        assert result.metadata.get("extraction_method") == "docling"
        mock_docling.assert_called_once()

    @patch("app.business.documents.processors.office_processor._docling_available", True)
    @pytest.mark.asyncio
    async def test_extract_docx_uses_docling_with_complexity_metrics(self, tmp_path: Path):
        """When use_docling=True, DocLing extracts + scanner logs complexity metrics."""
        from docx import Document as DocxDocument
        real_docx = tmp_path / "complex.docx"
        doc = DocxDocument()
        doc.add_paragraph("Complex content with tables")
        doc.save(str(real_docx))

        processor = OfficeProcessor(use_docling=True)

        # Mock scanner for complexity metrics (not gating)
        mock_scanner = MagicMock()
        mock_scanner.scan.return_value = ComplexityResult(
            is_complex=True,
            table_count=3,
            reasoning="docx: 3 tables",
        )
        processor._scanner = mock_scanner

        # Mock DocLing extraction
        with patch.object(
            processor, "_extract_with_docling_sync", return_value=ExtractedContent(
                text="DocLing markdown output",
                pages=[PageContent(page_number=1, text="DocLing markdown output")],
                tables=[],
                metadata={"processor": "docling"},
            )
        ) as mock_docling:
            result = await processor.extract(real_docx)

        assert isinstance(result, ExtractedContent)
        assert "DocLing" in result.text
        assert result.metadata.get("extraction_method") == "docling"
        assert "complexity" in result.metadata
        mock_docling.assert_called_once()

    @patch("app.business.documents.processors.office_processor._docling_available", True)
    @pytest.mark.asyncio
    async def test_extract_docx_falls_back_on_docling_failure(self, tmp_path: Path):
        """When DocLing fails → falls back to legacy python-docx."""
        from docx import Document as DocxDocument
        real_docx = tmp_path / "fallback.docx"
        doc = DocxDocument()
        doc.add_paragraph("Fallback content")
        doc.save(str(real_docx))

        processor = OfficeProcessor(use_docling=True)

        # Mock DocLing to FAIL
        with patch.object(
            processor, "_extract_with_docling_sync", side_effect=Exception("DocLing crashed")
        ):
            result = await processor.extract(real_docx)

        # Should fallback to legacy
        assert isinstance(result, ExtractedContent)
        assert "Fallback content" in result.text
        assert result.metadata.get("extraction_method") == "python-docx"


class TestOfficeDoclingMetadata:
    """Test extraction_method metadata tagging."""

    @pytest.mark.asyncio
    async def test_legacy_xlsx_has_extraction_method(self, tmp_path: Path):
        """Legacy XLSX extraction sets extraction_method=openpyxl."""
        from openpyxl import Workbook
        real_xlsx = tmp_path / "test.xlsx"
        wb = Workbook()
        ws = wb.active
        ws["A1"] = "Header"
        ws["A2"] = "Data"
        wb.save(str(real_xlsx))

        processor = OfficeProcessor(use_docling=False)
        result = await processor.extract(real_xlsx)

        assert isinstance(result, ExtractedContent)
        assert result.metadata.get("extraction_method") == "openpyxl"

    @pytest.mark.asyncio
    async def test_legacy_pptx_has_extraction_method(self, tmp_path: Path):
        """Legacy PPTX extraction sets extraction_method=python-pptx."""
        from pptx import Presentation
        real_pptx = tmp_path / "test.pptx"
        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[0])
        slide.shapes.title.text = "Test Slide"
        prs.save(str(real_pptx))

        processor = OfficeProcessor(use_docling=False)
        result = await processor.extract(real_pptx)

        assert isinstance(result, ExtractedContent)
        assert result.metadata.get("extraction_method") == "python-pptx"


class TestOfficeDoclingExtraction:
    """Test the _extract_with_docling_sync method."""

    def test_extract_with_docling_sync_exists(self):
        """OfficeProcessor has _extract_with_docling_sync method."""
        processor = OfficeProcessor(use_docling=True)
        assert hasattr(processor, "_extract_with_docling_sync")
        assert callable(processor._extract_with_docling_sync)

    @pytest.mark.skipif(
        not hasattr(OfficeProcessor, "_extract_with_docling_sync"),
        reason="DocLing not installed — cannot test internal sync method",
    )
    def test_extract_with_docling_sync_returns_extracted_content(self, tmp_path: Path):
        """_extract_with_docling_sync returns ExtractedContent (requires docling installed)."""
        try:
            import docling  # noqa: F401
        except ImportError:
            pytest.skip("DocLing not installed")

        from docx import Document as DocxDocument
        real_docx = tmp_path / "test.docx"
        doc = DocxDocument()
        doc.add_paragraph("Test content")
        doc.save(str(real_docx))

        processor = OfficeProcessor(use_docling=True)

        # Mock at the source import path (function does `from docling...`)
        mock_result = _make_mock_docling_result("Converted markdown")
        with patch("docling.document_converter.DocumentConverter") as MockConverter:
            mock_converter_instance = MagicMock()
            mock_converter_instance.convert.return_value = mock_result
            MockConverter.return_value = mock_converter_instance

            result = processor._extract_with_docling_sync(real_docx)

        assert isinstance(result, ExtractedContent)
        assert result.text == "Converted markdown"
        assert result.metadata.get("processor") == "docling"
