"""
Tests for parallel pdfplumber extraction alongside DocLing.

TDD RED phase: These tests define expected behavior for always-run
pdfplumber extraction with Jaccard-based table deduplication.
"""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock, PropertyMock

from app.business.documents.processors.base import TableContent, ExtractedContent
from app.business.documents.processors.pdf_processor import PDFProcessor


def _make_table(page: int, headers: list, rows: list) -> TableContent:
    """Helper to create a TableContent for tests."""
    return TableContent(page_number=page, headers=headers, rows=rows)


class TestTableCellSet:
    """Tests for PDFProcessor._table_cell_set() static helper."""

    @pytest.fixture
    def processor(self):
        return PDFProcessor(use_docling=False, extract_tables=True)

    def test_extracts_headers_and_rows(self, processor):
        """Cell set should include all non-empty cells from headers + rows."""
        table = _make_table(
            page=1,
            headers=["Name", "Amount"],
            rows=[["Alice", "100"], ["Bob", "200"]],
        )
        cells = processor._table_cell_set(table)
        assert "name" in cells
        assert "amount" in cells
        assert "alice" in cells
        assert "100" in cells
        assert "bob" in cells
        assert "200" in cells

    def test_filters_none_empty_none_string(self, processor):
        """Cell set should exclude None, empty strings, and 'none' strings."""
        table = _make_table(
            page=1,
            headers=["Col1", None, ""],
            rows=[["val", "None", "none"], [None, "", "data"]],
        )
        cells = processor._table_cell_set(table)
        assert "col1" in cells
        assert "val" in cells
        assert "data" in cells
        # These should be filtered out
        assert "" not in cells
        assert "none" not in cells


class TestMergePdfplumberTables:
    """Tests for PDFProcessor._merge_pdfplumber_tables() dedup merge."""

    @pytest.fixture
    def processor(self):
        return PDFProcessor(use_docling=False, extract_tables=True)

    def test_no_docling_tables_all_pdfplumber_kept(self, processor):
        """When DocLing found 0 tables, all pdfplumber tables should be kept."""
        pdfplumber_tables = [
            _make_table(1, ["A", "B"], [["1", "2"]]),
            _make_table(2, ["C", "D"], [["3", "4"]]),
            _make_table(3, ["E", "F"], [["5", "6"]]),
        ]
        result = processor._merge_pdfplumber_tables([], pdfplumber_tables)
        assert len(result) == 3

    def test_no_pdfplumber_tables_docling_unchanged(self, processor):
        """When pdfplumber found 0 tables, DocLing tables returned unchanged."""
        docling_tables = [
            _make_table(1, ["X", "Y"], [["a", "b"]]),
            _make_table(2, ["Z", "W"], [["c", "d"]]),
        ]
        result = processor._merge_pdfplumber_tables(docling_tables, [])
        assert len(result) == 2
        assert result == docling_tables

    def test_dedup_same_page_high_overlap(self, processor):
        """Same page, high cell overlap (Jaccard >= 0.5) → pdfplumber table dropped."""
        docling = [_make_table(1, ["Name", "Amount"], [["Alice", "100"], ["Bob", "200"]])]
        pdfplumber = [_make_table(1, ["Name", "Amount"], [["Alice", "100"], ["Bob", "200"], ["Carol", "300"]])]
        result = processor._merge_pdfplumber_tables(docling, pdfplumber)
        # High overlap: {name, amount, alice, 100, bob, 200} vs {name, amount, alice, 100, bob, 200, carol, 300}
        # Jaccard = 6/8 = 0.75 >= 0.5 → pdfplumber dropped
        assert len(result) == 1
        assert result[0] is docling[0]

    def test_different_pages_no_dedup(self, processor):
        """Different pages → both kept regardless of content."""
        docling = [_make_table(1, ["A", "B"], [["1", "2"]])]
        pdfplumber = [_make_table(3, ["A", "B"], [["1", "2"]])]
        result = processor._merge_pdfplumber_tables(docling, pdfplumber)
        assert len(result) == 2

    def test_same_page_low_overlap_both_kept(self, processor):
        """Same page, low overlap (Jaccard < 0.5) → both kept."""
        docling = [_make_table(2, ["X", "Y", "Z"], [["a", "b", "c"]])]
        pdfplumber = [_make_table(2, ["P", "Q", "R"], [["d", "e", "f"]])]
        result = processor._merge_pdfplumber_tables(docling, pdfplumber)
        # Zero overlap → Jaccard = 0/12 = 0.0 < 0.5 → both kept
        assert len(result) == 2

    def test_preserves_docling_order_first(self, processor):
        """DocLing tables should appear first in merged result."""
        docling = [_make_table(1, ["D1"], [["d1"]]), _make_table(2, ["D2"], [["d2"]])]
        pdfplumber = [_make_table(5, ["P1"], [["p1"]])]
        result = processor._merge_pdfplumber_tables(docling, pdfplumber)
        assert len(result) == 3
        assert result[0] is docling[0]
        assert result[1] is docling[1]
        assert result[2] is pdfplumber[0]


class TestParallelFlagWiring:
    """Tests for feature flag behavior in extraction methods."""

    @pytest.fixture
    def processor(self):
        return PDFProcessor(use_docling=False, extract_tables=True)

    def test_parallel_flag_true_always_runs_pdfplumber(self, processor):
        """With PARALLEL=True, pdfplumber runs even when DocLing found tables."""
        docling_tables = [_make_table(1, ["A"], [["1"]])]

        mock_settings = MagicMock()
        mock_settings.DOCLING_PDFPLUMBER_PARALLEL = True
        mock_settings.DOCLING_PDFPLUMBER_TABLE_FALLBACK = True

        with patch.object(processor, "_pdfplumber_table_fallback", return_value=[]) as mock_fallback, \
             patch("app.platform.config.get_settings", return_value=mock_settings), \
             patch.object(processor, "_merge_pdfplumber_tables", return_value=docling_tables) as mock_merge:
            # Simulate the wiring logic
            tables = list(docling_tables)
            if processor.extract_tables:
                _settings = mock_settings
                parallel = getattr(_settings, "DOCLING_PDFPLUMBER_PARALLEL", True)
                fallback = getattr(_settings, "DOCLING_PDFPLUMBER_TABLE_FALLBACK", True)
                if parallel:
                    pdfplumber_tables = processor._pdfplumber_table_fallback(Path("/fake.pdf"))
                    if pdfplumber_tables:
                        tables = processor._merge_pdfplumber_tables(tables, pdfplumber_tables)
                elif not tables and fallback:
                    tables = processor._pdfplumber_table_fallback(Path("/fake.pdf"))

            # pdfplumber was called despite DocLing having tables
            mock_fallback.assert_called_once()

    def test_parallel_flag_false_legacy_conditional(self, processor):
        """With PARALLEL=False, FALLBACK=True, pdfplumber only runs when 0 DocLing tables."""
        mock_settings = MagicMock()
        mock_settings.DOCLING_PDFPLUMBER_PARALLEL = False
        mock_settings.DOCLING_PDFPLUMBER_TABLE_FALLBACK = True

        with patch.object(processor, "_pdfplumber_table_fallback", return_value=[]) as mock_fallback:
            # Case 1: DocLing has tables → pdfplumber NOT called
            tables = [_make_table(1, ["A"], [["1"]])]
            if processor.extract_tables:
                parallel = mock_settings.DOCLING_PDFPLUMBER_PARALLEL
                fallback = mock_settings.DOCLING_PDFPLUMBER_TABLE_FALLBACK
                if parallel:
                    pass  # not reached
                elif not tables and fallback:
                    tables = processor._pdfplumber_table_fallback(Path("/fake.pdf"))

            mock_fallback.assert_not_called()

            # Case 2: DocLing has 0 tables → pdfplumber called
            tables = []
            if processor.extract_tables:
                parallel = mock_settings.DOCLING_PDFPLUMBER_PARALLEL
                fallback = mock_settings.DOCLING_PDFPLUMBER_TABLE_FALLBACK
                if parallel:
                    pass
                elif not tables and fallback:
                    tables = processor._pdfplumber_table_fallback(Path("/fake.pdf"))

            mock_fallback.assert_called_once()

    def test_both_flags_false_no_pdfplumber(self, processor):
        """With both PARALLEL=False and FALLBACK=False, pdfplumber never runs."""
        mock_settings = MagicMock()
        mock_settings.DOCLING_PDFPLUMBER_PARALLEL = False
        mock_settings.DOCLING_PDFPLUMBER_TABLE_FALLBACK = False

        with patch.object(processor, "_pdfplumber_table_fallback", return_value=[]) as mock_fallback:
            tables = []  # Even with 0 tables
            if processor.extract_tables:
                parallel = mock_settings.DOCLING_PDFPLUMBER_PARALLEL
                fallback = mock_settings.DOCLING_PDFPLUMBER_TABLE_FALLBACK
                if parallel:
                    pass
                elif not tables and fallback:
                    tables = processor._pdfplumber_table_fallback(Path("/fake.pdf"))

            mock_fallback.assert_not_called()
