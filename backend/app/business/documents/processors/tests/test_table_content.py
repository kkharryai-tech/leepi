"""
Tests for TableContent row-linearized format and ExtractedContent table markers.

TDD RED phase: These tests define expected behavior for table-preserving extraction.
"""

import pytest

from app.business.documents.processors.base import TableContent, ExtractedContent


class TestTableContentAsText:
    """Tests for TableContent.as_text row-linearized key-value format."""

    def test_basic_table_produces_kv_format(self):
        """Each row should produce Header: Value pairs."""
        table = TableContent(
            headers=["Name", "Age", "City"],
            rows=[["Alice", "30", "London"], ["Bob", "25", "Paris"]],
        )
        text = table.as_text
        assert "--- Row 1 ---" in text
        assert "Name: Alice" in text
        assert "Age: 30" in text
        assert "City: London" in text
        assert "--- Row 2 ---" in text
        assert "Name: Bob" in text
        assert "Age: 25" in text
        assert "City: Paris" in text
        # Should NOT contain pipe-separated format
        assert " | " not in text

    def test_none_cells_filtered_out(self):
        """None cells should be skipped, not converted to 'None' string."""
        table = TableContent(
            headers=["A", "B", "C"],
            rows=[["val1", None, "val3"]],
        )
        text = table.as_text
        assert "A: val1" in text
        assert "C: val3" in text
        assert "None" not in text
        assert "B:" not in text

    def test_none_string_cells_filtered_out(self):
        """String 'None' cells should be filtered same as actual None."""
        table = TableContent(
            headers=["A", "B"],
            rows=[["val1", "None"]],
        )
        text = table.as_text
        assert "A: val1" in text
        assert "None" not in text.split("A: val1")[1]  # No "None" after the value

    def test_empty_string_cells_filtered_out(self):
        """Empty string cells should be skipped."""
        table = TableContent(
            headers=["A", "B", "C"],
            rows=[["val1", "", "val3"]],
        )
        text = table.as_text
        assert "A: val1" in text
        assert "C: val3" in text
        assert "B:" not in text

    def test_none_headers_get_column_fallback(self):
        """None headers should get 'Column N' fallback label."""
        table = TableContent(
            headers=["Name", None, "City"],
            rows=[["Alice", "30", "London"]],
        )
        text = table.as_text
        assert "Name: Alice" in text
        assert "Column 2: 30" in text
        assert "City: London" in text

    def test_empty_table_returns_empty(self):
        """Table with no headers and no rows returns empty string."""
        table = TableContent(headers=[], rows=[])
        assert table.as_text == ""

    def test_caption_included(self):
        """Table caption should appear as [Table: caption]."""
        table = TableContent(
            caption="Tax Summary",
            headers=["Quarter", "Amount"],
            rows=[["Q1", "1000"]],
        )
        text = table.as_text
        assert "[Table: Tax Summary]" in text
        assert text.startswith("[Table: Tax Summary]")

    def test_single_row_table(self):
        """Single row table should produce exactly one row block."""
        table = TableContent(
            headers=["Key", "Value"],
            rows=[["name", "test"]],
        )
        text = table.as_text
        assert text.count("--- Row") == 1
        assert "Key: name" in text
        assert "Value: test" in text

    def test_numeric_values_preserved_exactly(self):
        """Numeric values like currency should be preserved without modification."""
        table = TableContent(
            headers=["Amount paid/credited", "Tax deducted at source"],
            rows=[["3,808", "1,188.10"]],
        )
        text = table.as_text
        assert "Amount paid/credited: 3,808" in text
        assert "Tax deducted at source: 1,188.10" in text

    def test_special_characters_preserved(self):
        """Special characters in headers and values should be preserved."""
        table = TableContent(
            headers=["Name (Legal)", "Amount $"],
            rows=[["O'Brien & Co.", "1,500.00"]],
        )
        text = table.as_text
        assert "Name (Legal): O'Brien & Co." in text
        assert "Amount $: 1,500.00" in text

    def test_table_without_headers_uses_column_numbers(self):
        """Rows without headers should use Column N labels."""
        table = TableContent(
            headers=[],
            rows=[["val1", "val2", "val3"]],
        )
        text = table.as_text
        assert "Column 1: val1" in text
        assert "Column 2: val2" in text
        assert "Column 3: val3" in text

    def test_row_with_more_cells_than_headers(self):
        """Extra cells beyond header count should get Column N fallback."""
        table = TableContent(
            headers=["A", "B"],
            rows=[["val1", "val2", "val3"]],
        )
        text = table.as_text
        assert "A: val1" in text
        assert "B: val2" in text
        assert "Column 3: val3" in text

    def test_as_markdown_unchanged(self):
        """as_markdown should still produce pipe-separated markdown format."""
        table = TableContent(
            headers=["Name", "Age"],
            rows=[["Alice", "30"]],
        )
        md = table.as_markdown
        assert "| Name | Age |" in md
        assert "| Alice | 30 |" in md


class TestExtractedContentGetFullText:
    """Tests for ExtractedContent.get_full_text() table markers."""

    def test_tables_wrapped_with_markers(self):
        """Tables should be wrapped with <TABLE_START>/<TABLE_END> markers."""
        content = ExtractedContent(
            text="Some document text.",
            tables=[TableContent(
                headers=["A", "B"],
                rows=[["1", "2"]],
            )],
        )
        full = content.get_full_text()
        assert "<TABLE_START>" in full
        assert "<TABLE_END>" in full
        assert "Some document text." in full
        # Table content should be between markers
        start_idx = full.index("<TABLE_START>")
        end_idx = full.index("<TABLE_END>")
        between = full[start_idx:end_idx]
        assert "A: 1" in between

    def test_no_tables_no_markers(self):
        """Text without tables should have no markers."""
        content = ExtractedContent(text="Just plain text.")
        full = content.get_full_text()
        assert "<TABLE_START>" not in full
        assert "<TABLE_END>" not in full
        assert "Just plain text." in full

    def test_multiple_tables_each_wrapped(self):
        """Each table should get its own marker pair."""
        content = ExtractedContent(
            text="Intro text.",
            tables=[
                TableContent(headers=["A"], rows=[["1"]]),
                TableContent(headers=["B"], rows=[["2"]]),
            ],
        )
        full = content.get_full_text()
        assert full.count("<TABLE_START>") == 2
        assert full.count("<TABLE_END>") == 2

    def test_empty_table_not_included(self):
        """Empty tables should not produce markers."""
        content = ExtractedContent(
            text="Some text.",
            tables=[TableContent(headers=[], rows=[])],
        )
        full = content.get_full_text()
        assert "<TABLE_START>" not in full

    def test_get_full_text_with_tables_also_has_markers(self):
        """get_full_text_with_tables() should also wrap tables with markers."""
        content = ExtractedContent(
            text="Doc text.",
            tables=[TableContent(headers=["X"], rows=[["Y"]])],
        )
        full = content.get_full_text_with_tables()
        assert "<TABLE_START>" in full
        assert "<TABLE_END>" in full
