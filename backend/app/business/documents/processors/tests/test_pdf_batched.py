"""
Tests for batched PDF extraction (DocLing page_range) and memory leak fix.

Covers: dispatcher routing, single-pass vs batched paths, page numbering,
table/image page offset, backend unload calls, gc.collect calls, per-batch
error handling, partial batch failure recovery, settings override, and
lock acquire/release per batch.
"""

import gc
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch, call

import pytest

from app.business.documents.processors.base import (
    ExtractedContent,
    PageContent,
    TableContent,
    ImageContent,
)
from app.business.documents.processors.pdf_processor import PDFProcessor


# ---------------------------------------------------------------------------
# Helpers to build mock DocLing results
# ---------------------------------------------------------------------------

def _make_mock_result(
    text: str = "page text",
    pages: int = 5,
    tables: int = 0,
    images: int = 0,
    page_texts: list = None,
) -> MagicMock:
    """Build a minimal mock DocLing ConversionResult."""
    result = MagicMock()
    result.document.export_to_markdown.return_value = text

    # Pages
    mock_pages = []
    for i in range(pages):
        p = MagicMock()
        p.text = page_texts[i] if page_texts and i < len(page_texts) else f"page {i+1} text"
        mock_pages.append(p)
    result.document.pages = mock_pages

    # Tables
    mock_tables = []
    for i in range(tables):
        t = MagicMock()
        t.page_number = i + 1
        t.caption = f"Table {i+1}"
        t.data = [["H1", "H2"], ["r1c1", "r1c2"]]
        mock_tables.append(t)
    result.document.tables = mock_tables

    # Images
    mock_pictures = []
    for i in range(images):
        pic = MagicMock()
        pic.page_number = i + 1
        pic.caption = f"Figure {i+1}"
        mock_pictures.append(pic)
    result.document.pictures = mock_pictures

    # Backend for unload
    result.input._backend = MagicMock()
    result.input._backend.unload = MagicMock()

    return result


def _make_settings(**overrides) -> MagicMock:
    """Build a mock settings object with DocLing defaults."""
    defaults = {
        "DOCLING_OCR_ENABLED": True,
        "DOCLING_TABLE_MODE": "fast",
        "DOCLING_NUM_THREADS": 4,
        "DOCLING_OCR_BATCH_SIZE": 4,
        "DOCLING_BATCH_ENABLED": True,
        "DOCLING_BATCH_PAGE_SIZE": 30,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def processor() -> PDFProcessor:
    """PDFProcessor with tables and images enabled."""
    return PDFProcessor(extract_tables=True, extract_images=True)


@pytest.fixture
def processor_no_tables() -> PDFProcessor:
    """PDFProcessor with tables disabled."""
    return PDFProcessor(extract_tables=False, extract_images=True)


# ---------------------------------------------------------------------------
# Part A: _unload_docling_result tests
# ---------------------------------------------------------------------------

class TestUnloadDoclingResult:
    """Tests for the memory leak fix (GitHub #2209)."""

    def test_calls_backend_unload(self):
        """Unload should be called on result.input._backend."""
        result = _make_mock_result()
        PDFProcessor._unload_docling_result(result)
        result.input._backend.unload.assert_called_once()

    def test_none_result_does_not_raise(self):
        """Passing None should not raise."""
        PDFProcessor._unload_docling_result(None)

    def test_missing_input_attr_does_not_raise(self):
        """Result without .input should not raise."""
        result = MagicMock(spec=[])
        PDFProcessor._unload_docling_result(result)

    def test_missing_backend_attr_does_not_raise(self):
        """result.input without ._backend should not raise."""
        result = MagicMock()
        del result.input._backend
        PDFProcessor._unload_docling_result(result)

    def test_unload_exception_is_swallowed(self):
        """If unload() raises, it should be swallowed."""
        result = _make_mock_result()
        result.input._backend.unload.side_effect = RuntimeError("boom")
        PDFProcessor._unload_docling_result(result)  # Should not raise


# ---------------------------------------------------------------------------
# _get_page_count_fast tests
# ---------------------------------------------------------------------------

class TestGetPageCountFast:
    """Tests for fast PyMuPDF page count."""

    @patch("app.business.documents.processors.pdf_processor._pymupdf_available", True)
    def test_returns_page_count(self):
        """Should return the page count from PyMuPDF."""
        mock_fitz = MagicMock()
        mock_doc = MagicMock()
        mock_doc.page_count = 42
        mock_fitz.open.return_value = mock_doc

        with patch.dict(sys.modules, {"fitz": mock_fitz}):
            count = PDFProcessor._get_page_count_fast(Path("/test.pdf"))
        assert count == 42
        mock_doc.close.assert_called_once()

    @patch("app.business.documents.processors.pdf_processor._pymupdf_available", False)
    def test_returns_zero_when_pymupdf_unavailable(self):
        """Should return 0 when PyMuPDF not installed."""
        count = PDFProcessor._get_page_count_fast(Path("/test.pdf"))
        assert count == 0

    @patch("app.business.documents.processors.pdf_processor._pymupdf_available", True)
    def test_returns_zero_on_error(self):
        """Should return 0 (disables batching) if PyMuPDF fails."""
        mock_fitz = MagicMock()
        mock_fitz.open.side_effect = RuntimeError("corrupted")

        with patch.dict(sys.modules, {"fitz": mock_fitz}):
            count = PDFProcessor._get_page_count_fast(Path("/test.pdf"))
        assert count == 0


# ---------------------------------------------------------------------------
# Dispatcher tests — _docling_extract_sync
# ---------------------------------------------------------------------------

class TestDispatcher:
    """Tests for _docling_extract_sync routing to single_pass vs batched."""

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    def test_routes_to_batched_when_enabled_and_page_count_known(self, _mock_reset, processor):
        """When batch_enabled=True and page_count > 0, should use batched path."""
        settings = _make_settings(DOCLING_BATCH_ENABLED=True, DOCLING_BATCH_PAGE_SIZE=10)
        mock_converter = MagicMock()

        with patch.object(processor, "_get_docling_settings", return_value=(
            settings, True, "fast", 4, 4, True, 10
        )), patch.object(processor, "_get_docling_converter", return_value=mock_converter), \
             patch.object(processor, "_get_page_count_fast", return_value=50), \
             patch.object(processor, "_docling_extract_batched") as mock_batched, \
             patch.object(processor, "_docling_extract_single_pass") as mock_single:

            mock_batched.return_value = ExtractedContent(text="batched")
            processor._docling_extract_sync(Path("/test.pdf"))

            mock_batched.assert_called_once_with(
                Path("/test.pdf"), mock_converter, 50, 10, True, "fast"
            )
            mock_single.assert_not_called()

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    def test_routes_to_single_pass_when_disabled(self, _mock_reset, processor):
        """When batch_enabled=False, should use single-pass path."""
        settings = _make_settings(DOCLING_BATCH_ENABLED=False)
        mock_converter = MagicMock()

        with patch.object(processor, "_get_docling_settings", return_value=(
            settings, True, "fast", 4, 4, False, 30
        )), patch.object(processor, "_get_docling_converter", return_value=mock_converter), \
             patch.object(processor, "_docling_extract_single_pass") as mock_single, \
             patch.object(processor, "_docling_extract_batched") as mock_batched:

            mock_single.return_value = ExtractedContent(text="single")
            processor._docling_extract_sync(Path("/test.pdf"))

            mock_single.assert_called_once()
            mock_batched.assert_not_called()

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    def test_routes_to_single_pass_when_page_count_unknown(self, _mock_reset, processor):
        """When PyMuPDF returns 0, should fall back to single-pass."""
        settings = _make_settings(DOCLING_BATCH_ENABLED=True)
        mock_converter = MagicMock()

        with patch.object(processor, "_get_docling_settings", return_value=(
            settings, True, "fast", 4, 4, True, 30
        )), patch.object(processor, "_get_docling_converter", return_value=mock_converter), \
             patch.object(processor, "_get_page_count_fast", return_value=0), \
             patch.object(processor, "_docling_extract_single_pass") as mock_single, \
             patch.object(processor, "_docling_extract_batched") as mock_batched:

            mock_single.return_value = ExtractedContent(text="single")
            processor._docling_extract_sync(Path("/test.pdf"))

            mock_single.assert_called_once()
            mock_batched.assert_not_called()


# ---------------------------------------------------------------------------
# Single-pass tests — _docling_extract_single_pass
# ---------------------------------------------------------------------------

class TestSinglePass:
    """Tests for the single-pass path (existing logic + memory leak fix)."""

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    def test_returns_extracted_content(self, _mock_reset, processor):
        """Single pass should return valid ExtractedContent."""
        result = _make_mock_result(text="Hello world", pages=3, tables=1, images=1)
        converter = MagicMock()
        converter.convert.return_value = result

        content = processor._docling_extract_single_pass(
            Path("/test.pdf"), converter, True, "fast"
        )

        assert isinstance(content, ExtractedContent)
        assert content.text == "Hello world"
        assert content.metadata["processor"] == "docling"
        assert content.metadata["page_count"] == 3

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    def test_calls_unload_and_gc(self, _mock_reset, processor):
        """Single pass should unload backend and call gc.collect."""
        result = _make_mock_result(text="text", pages=1)
        converter = MagicMock()
        converter.convert.return_value = result

        with patch("gc.collect") as mock_gc:
            processor._docling_extract_single_pass(
                Path("/test.pdf"), converter, True, "fast"
            )
            result.input._backend.unload.assert_called_once()
            mock_gc.assert_called()

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    def test_raises_on_invalid_result(self, _mock_reset, processor):
        """Should raise ProcessingError if converter returns None."""
        converter = MagicMock()
        converter.convert.return_value = None

        with pytest.raises(Exception):  # ProcessingError
            processor._docling_extract_single_pass(
                Path("/test.pdf"), converter, True, "fast"
            )

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    def test_metadata_includes_timing(self, _mock_reset, processor):
        """Metadata should include convert_ms and export_ms."""
        result = _make_mock_result(text="text", pages=2)
        converter = MagicMock()
        converter.convert.return_value = result

        content = processor._docling_extract_single_pass(
            Path("/test.pdf"), converter, True, "fast"
        )

        assert "convert_ms" in content.metadata
        assert "export_ms" in content.metadata


# ---------------------------------------------------------------------------
# Batched extraction tests — _docling_extract_batched
# ---------------------------------------------------------------------------

class TestBatchedExtraction:
    """Tests for the core batched extraction loop."""

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    @patch("app.business.documents.processors.pdf_processor._cached_converter", None)
    def test_single_batch_for_small_pdf(self, _mock_reset, processor):
        """A 10-page PDF with batch_size=30 should produce exactly 1 batch."""
        result = _make_mock_result(text="small pdf text", pages=10)
        converter = MagicMock()
        converter.convert.return_value = result

        content = processor._docling_extract_batched(
            Path("/test.pdf"), converter, total_pages=10, batch_page_size=30,
            ocr_enabled=True, table_mode="fast",
        )

        assert content.metadata["batch_count"] == 1
        converter.convert.assert_called_once_with(str(Path("/test.pdf")), page_range=(1, 10))

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    @patch("app.business.documents.processors.pdf_processor._cached_converter", None)
    def test_multi_batch_correct_page_ranges(self, _mock_reset, processor):
        """100-page PDF at batch_size=30 → 4 batches: 1-30, 31-60, 61-90, 91-100."""
        results = [
            _make_mock_result(text=f"batch {i+1}", pages=30 if i < 3 else 10)
            for i in range(4)
        ]
        converter = MagicMock()
        converter.convert.side_effect = results

        content = processor._docling_extract_batched(
            Path("/test.pdf"), converter, total_pages=100, batch_page_size=30,
            ocr_enabled=True, table_mode="fast",
        )

        assert content.metadata["batch_count"] == 4
        calls = converter.convert.call_args_list
        assert calls[0] == call(str(Path("/test.pdf")), page_range=(1, 30))
        assert calls[1] == call(str(Path("/test.pdf")), page_range=(31, 60))
        assert calls[2] == call(str(Path("/test.pdf")), page_range=(61, 90))
        assert calls[3] == call(str(Path("/test.pdf")), page_range=(91, 100))

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    @patch("app.business.documents.processors.pdf_processor._cached_converter", None)
    def test_text_parts_joined_with_double_newline(self, _mock_reset, processor):
        """Text from multiple batches should be joined with \\n\\n."""
        results = [
            _make_mock_result(text="batch one text", pages=5),
            _make_mock_result(text="batch two text", pages=5),
        ]
        converter = MagicMock()
        converter.convert.side_effect = results

        content = processor._docling_extract_batched(
            Path("/test.pdf"), converter, total_pages=10, batch_page_size=5,
            ocr_enabled=True, table_mode="fast",
        )

        assert "batch one text" in content.text
        assert "batch two text" in content.text
        assert "\n\n" in content.text

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    @patch("app.business.documents.processors.pdf_processor._cached_converter", None)
    def test_page_numbers_offset_correctly(self, _mock_reset, processor):
        """Pages from batch 2 should have offset page numbers (31, 32, ...)."""
        result_batch1 = _make_mock_result(text="b1", pages=3)
        result_batch2 = _make_mock_result(text="b2", pages=3)
        converter = MagicMock()
        converter.convert.side_effect = [result_batch1, result_batch2]

        content = processor._docling_extract_batched(
            Path("/test.pdf"), converter, total_pages=6, batch_page_size=3,
            ocr_enabled=True, table_mode="fast",
        )

        assert len(content.pages) == 6
        # Batch 1: pages 1,2,3
        assert content.pages[0].page_number == 1
        assert content.pages[1].page_number == 2
        assert content.pages[2].page_number == 3
        # Batch 2: pages 4,5,6
        assert content.pages[3].page_number == 4
        assert content.pages[4].page_number == 5
        assert content.pages[5].page_number == 6

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    @patch("app.business.documents.processors.pdf_processor._cached_converter", None)
    def test_table_page_numbers_adjusted(self, _mock_reset, processor):
        """Tables from batch 2 (pages 31-60) should have absolute page numbers."""
        result_batch1 = _make_mock_result(text="b1", pages=3, tables=1)
        result_batch2 = _make_mock_result(text="b2", pages=3, tables=1)
        converter = MagicMock()
        converter.convert.side_effect = [result_batch1, result_batch2]

        content = processor._docling_extract_batched(
            Path("/test.pdf"), converter, total_pages=6, batch_page_size=3,
            ocr_enabled=True, table_mode="fast",
        )

        assert len(content.tables) == 2
        # Batch 1 table: page_number = 1 (original) + 0 offset = 1
        # Batch 2 table: page_number = 1 (original) + 3 offset = 4
        assert content.tables[0].page_number == 1
        assert content.tables[1].page_number == 4

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    @patch("app.business.documents.processors.pdf_processor._cached_converter", None)
    def test_image_page_numbers_adjusted(self, _mock_reset, processor):
        """Images from later batches should have absolute page numbers."""
        result_batch1 = _make_mock_result(text="b1", pages=5, images=1)
        result_batch2 = _make_mock_result(text="b2", pages=5, images=1)
        converter = MagicMock()
        converter.convert.side_effect = [result_batch1, result_batch2]

        content = processor._docling_extract_batched(
            Path("/test.pdf"), converter, total_pages=10, batch_page_size=5,
            ocr_enabled=True, table_mode="fast",
        )

        assert len(content.images) == 2
        assert content.images[0].page_number == 1
        assert content.images[1].page_number == 6

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    @patch("app.business.documents.processors.pdf_processor._cached_converter", None)
    def test_unload_called_per_batch(self, _mock_reset, processor):
        """_unload_docling_result should be called once per successful batch."""
        results = [_make_mock_result(text=f"b{i}", pages=5) for i in range(3)]
        converter = MagicMock()
        converter.convert.side_effect = results

        with patch.object(processor, "_unload_docling_result") as mock_unload:
            processor._docling_extract_batched(
                Path("/test.pdf"), converter, total_pages=15, batch_page_size=5,
                ocr_enabled=True, table_mode="fast",
            )
            assert mock_unload.call_count == 3

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    @patch("app.business.documents.processors.pdf_processor._cached_converter", None)
    def test_gc_collect_called_per_batch(self, _mock_reset, processor):
        """gc.collect should be called once per batch to reclaim memory."""
        results = [_make_mock_result(text=f"b{i}", pages=5) for i in range(2)]
        converter = MagicMock()
        converter.convert.side_effect = results

        with patch("gc.collect") as mock_gc:
            processor._docling_extract_batched(
                Path("/test.pdf"), converter, total_pages=10, batch_page_size=5,
                ocr_enabled=True, table_mode="fast",
            )
            assert mock_gc.call_count == 2

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    @patch("app.business.documents.processors.pdf_processor._cached_converter", None)
    def test_metadata_includes_batch_info(self, _mock_reset, processor):
        """Metadata should include batch_count, batch_page_size, fallback_batches."""
        result = _make_mock_result(text="text", pages=10)
        converter = MagicMock()
        converter.convert.return_value = result

        content = processor._docling_extract_batched(
            Path("/test.pdf"), converter, total_pages=10, batch_page_size=10,
            ocr_enabled=True, table_mode="fast",
        )

        assert content.metadata["batch_count"] == 1
        assert content.metadata["batch_page_size"] == 10
        assert content.metadata["fallback_batches"] == []

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    @patch("app.business.documents.processors.pdf_processor._cached_converter", None)
    def test_max_pages_respected(self, _mock_reset):
        """If max_pages is set, effective pages should be capped."""
        proc = PDFProcessor(extract_tables=False, extract_images=False, max_pages=20)
        result = _make_mock_result(text="text", pages=10)
        converter = MagicMock()
        converter.convert.return_value = result

        content = proc._docling_extract_batched(
            Path("/test.pdf"), converter, total_pages=200, batch_page_size=30,
            ocr_enabled=True, table_mode="fast",
        )

        # Should only process 20 pages (max_pages), not 200
        assert content.metadata["page_count"] == 20


# ---------------------------------------------------------------------------
# Error handling and fallback tests
# ---------------------------------------------------------------------------

class TestBatchedErrorHandling:
    """Tests for per-batch error handling and PyMuPDF fallback."""

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    @patch("app.business.documents.processors.pdf_processor._cached_converter", None)
    def test_first_batch_failure_raises(self, _mock_reset, processor):
        """If batch 1 fails, the exception should propagate (systemic issue)."""
        converter = MagicMock()
        converter.convert.side_effect = RuntimeError("DocLing crashed")

        with pytest.raises(RuntimeError, match="DocLing crashed"):
            processor._docling_extract_batched(
                Path("/test.pdf"), converter, total_pages=10, batch_page_size=5,
                ocr_enabled=True, table_mode="fast",
            )

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    @patch("app.business.documents.processors.pdf_processor._cached_converter", None)
    @patch("app.business.documents.processors.pdf_processor._pymupdf_available", True)
    def test_later_batch_failure_falls_back_to_pymupdf(self, _mock_reset, processor):
        """If batch 2+ fails, should fall back to PyMuPDF for those pages."""
        result_ok = _make_mock_result(text="batch 1 ok", pages=5)
        converter = MagicMock()
        converter.convert.side_effect = [result_ok, RuntimeError("batch 2 fail")]

        with patch.object(processor, "_pymupdf_extract_range") as mock_fallback:
            content = processor._docling_extract_batched(
                Path("/test.pdf"), converter, total_pages=10, batch_page_size=5,
                ocr_enabled=True, table_mode="fast",
            )

            mock_fallback.assert_called_once()
            # Check fallback was called for pages 6-10
            args = mock_fallback.call_args
            assert args[0][1] == 6   # start_page
            assert args[0][2] == 10  # end_page

            assert content.metadata["fallback_batches"] == [2]

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    @patch("app.business.documents.processors.pdf_processor._cached_converter", None)
    @patch("app.business.documents.processors.pdf_processor._pymupdf_available", False)
    def test_later_batch_failure_no_pymupdf_continues(self, _mock_reset, processor):
        """If later batch fails and PyMuPDF unavailable, batch is skipped."""
        result_ok = _make_mock_result(text="batch 1 ok", pages=5)
        converter = MagicMock()
        converter.convert.side_effect = [result_ok, RuntimeError("batch 2 fail")]

        content = processor._docling_extract_batched(
            Path("/test.pdf"), converter, total_pages=10, batch_page_size=5,
            ocr_enabled=True, table_mode="fast",
        )

        # Should still have batch 1 content
        assert "batch 1 ok" in content.text
        assert content.metadata["fallback_batches"] == [2]
        assert content.metadata["batch_count"] == 2

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    @patch("app.business.documents.processors.pdf_processor._cached_converter", None)
    @patch("app.business.documents.processors.pdf_processor._pymupdf_available", True)
    def test_multiple_batch_failures_all_fall_back(self, _mock_reset, processor):
        """Multiple failed batches should each independently fall back."""
        result_ok = _make_mock_result(text="batch 1 ok", pages=5)
        converter = MagicMock()
        converter.convert.side_effect = [
            result_ok,                        # batch 1: ok
            RuntimeError("batch 2 fail"),     # batch 2: fail
            RuntimeError("batch 3 fail"),     # batch 3: fail
        ]

        with patch.object(processor, "_pymupdf_extract_range") as mock_fallback:
            content = processor._docling_extract_batched(
                Path("/test.pdf"), converter, total_pages=15, batch_page_size=5,
                ocr_enabled=True, table_mode="fast",
            )

            assert mock_fallback.call_count == 2
            assert content.metadata["fallback_batches"] == [2, 3]

    @patch("app.business.documents.processors.pdf_processor._reset_idle_timer")
    @patch("app.business.documents.processors.pdf_processor._converter_lock", MagicMock())
    @patch("app.business.documents.processors.pdf_processor._cached_converter", None)
    def test_empty_batch_result_skipped(self, _mock_reset, processor):
        """Batch returning None/no document should be skipped without error."""
        result_ok = _make_mock_result(text="batch 1 ok", pages=5)
        result_empty = MagicMock()
        result_empty.document = None
        result_empty.input._backend = MagicMock()
        converter = MagicMock()
        converter.convert.side_effect = [result_ok, result_empty]

        content = processor._docling_extract_batched(
            Path("/test.pdf"), converter, total_pages=10, batch_page_size=5,
            ocr_enabled=True, table_mode="fast",
        )

        assert "batch 1 ok" in content.text
        assert content.metadata["batch_count"] == 2


# ---------------------------------------------------------------------------
# _pymupdf_extract_range tests
# ---------------------------------------------------------------------------

class TestPyMuPDFExtractRange:
    """Tests for the per-batch PyMuPDF fallback."""

    def test_appends_to_accumulator_lists(self, processor):
        """Should append text, pages, tables, images to provided lists."""
        mock_fitz = MagicMock()
        mock_page = MagicMock()
        mock_page.get_text.return_value = "Page text here"
        mock_page.find_tables.return_value = MagicMock(tables=[])
        mock_page.get_images.return_value = []

        mock_doc = MagicMock()
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_fitz.open.return_value = mock_doc

        text_parts, pages, tables, images = [], [], [], []

        with patch.dict(sys.modules, {"fitz": mock_fitz}):
            processor._pymupdf_extract_range(
                Path("/test.pdf"), start_page=1, end_page=1,
                text_parts=text_parts, pages=pages, tables=tables, images=images,
            )

        assert len(text_parts) == 1
        assert "Page text here" in text_parts[0]
        assert len(pages) == 1
        assert pages[0].page_number == 1

    def test_page_numbers_are_absolute(self, processor):
        """Pages should have absolute page numbers (1-based)."""
        mock_fitz = MagicMock()
        pages_data = []
        for i in range(3):
            p = MagicMock()
            p.get_text.return_value = f"page {i+5} text"
            p.find_tables.return_value = MagicMock(tables=[])
            p.get_images.return_value = []
            pages_data.append(p)

        mock_doc = MagicMock()
        mock_doc.__getitem__ = MagicMock(side_effect=lambda idx: pages_data[idx - 4])
        mock_fitz.open.return_value = mock_doc

        text_parts, pages, tables, images = [], [], [], []

        with patch.dict(sys.modules, {"fitz": mock_fitz}):
            processor._pymupdf_extract_range(
                Path("/test.pdf"), start_page=5, end_page=7,
                text_parts=text_parts, pages=pages, tables=tables, images=images,
            )

        assert len(pages) == 3
        assert pages[0].page_number == 5
        assert pages[1].page_number == 6
        assert pages[2].page_number == 7

    def test_doc_closed_even_on_error(self, processor):
        """Document should be closed in the finally block."""
        mock_fitz = MagicMock()
        mock_doc = MagicMock()
        mock_doc.__getitem__ = MagicMock(side_effect=RuntimeError("page error"))
        mock_fitz.open.return_value = mock_doc

        text_parts, pages, tables, images = [], [], [], []

        with patch.dict(sys.modules, {"fitz": mock_fitz}):
            with pytest.raises(RuntimeError):
                processor._pymupdf_extract_range(
                    Path("/test.pdf"), start_page=1, end_page=1,
                    text_parts=text_parts, pages=pages, tables=tables, images=images,
                )

        mock_doc.close.assert_called_once()


# ---------------------------------------------------------------------------
# Helper extraction tests
# ---------------------------------------------------------------------------

class TestExtractDoclingPages:
    """Tests for _extract_docling_pages with page_offset."""

    def test_page_offset_applied(self, processor):
        """Page numbers should be offset by page_offset."""
        result = _make_mock_result(pages=3)
        pages = processor._extract_docling_pages(result, page_offset=30)

        assert len(pages) == 3
        assert pages[0].page_number == 31
        assert pages[1].page_number == 32
        assert pages[2].page_number == 33

    def test_zero_offset_gives_1_based_pages(self, processor):
        """With offset=0, pages should be 1-based."""
        result = _make_mock_result(pages=2)
        pages = processor._extract_docling_pages(result, page_offset=0)

        assert pages[0].page_number == 1
        assert pages[1].page_number == 2

    def test_no_pages_attribute(self, processor):
        """Should return empty list if result.document has no pages."""
        result = MagicMock()
        del result.document.pages
        pages = processor._extract_docling_pages(result)
        assert pages == []


class TestExtractDoclingTables:
    """Tests for _extract_docling_tables."""

    def test_extracts_tables_with_data(self, processor):
        """Should extract table headers and rows."""
        result = _make_mock_result(tables=1)
        tables = processor._extract_docling_tables(result)

        assert len(tables) == 1
        assert tables[0].headers == ["H1", "H2"]
        assert tables[0].rows == [["r1c1", "r1c2"]]

    def test_returns_empty_when_disabled(self, processor_no_tables):
        """Should return empty list when extract_tables=False."""
        result = _make_mock_result(tables=3)
        tables = processor_no_tables._extract_docling_tables(result)
        assert tables == []


class TestExtractDoclingImages:
    """Tests for _extract_docling_images."""

    def test_extracts_images(self, processor):
        """Should extract image page numbers and captions."""
        result = _make_mock_result(images=2)
        images = processor._extract_docling_images(result)

        assert len(images) == 2
        assert images[0].caption == "Figure 1"
        assert images[1].caption == "Figure 2"


# ---------------------------------------------------------------------------
# Settings tests
# ---------------------------------------------------------------------------

class TestGetDoclingSettings:
    """Tests for _get_docling_settings loading."""

    @patch("app.platform.config.get_settings")
    def test_loads_all_settings(self, mock_get_settings, processor):
        """Should return all 7 settings values."""
        mock_get_settings.return_value = _make_settings(
            DOCLING_BATCH_ENABLED=False, DOCLING_BATCH_PAGE_SIZE=50,
        )

        result = processor._get_docling_settings()

        assert len(result) == 7
        settings, ocr_enabled, table_mode, num_threads, ocr_batch_size, batch_enabled, batch_page_size = result
        assert batch_enabled is False
        assert batch_page_size == 50
        assert ocr_enabled is True
        assert table_mode == "fast"

    def test_defaults_on_settings_failure(self, processor):
        """Should use safe defaults if settings import fails."""
        with patch(
            "app.platform.config.get_settings",
            side_effect=ImportError("no settings"),
        ):
            result = processor._get_docling_settings()
            _, ocr_enabled, table_mode, num_threads, ocr_batch_size, batch_enabled, batch_page_size = result
            assert ocr_enabled is True
            assert table_mode == "fast"
            assert batch_enabled is True
            assert batch_page_size == 30
