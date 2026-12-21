"""
Tests for table-aware chunking in RecursiveChunker.

TDD RED phase: These tests define expected behavior for table-preserving chunking.
"""

import pytest

from app.business.documents.chunking.recursive_chunker import RecursiveChunker


class TestTableSegmentation:
    """Tests for _segment_text_and_tables() splitting text and table regions."""

    @pytest.fixture
    def chunker(self):
        return RecursiveChunker()

    def test_text_only_single_segment(self, chunker):
        """Text without table markers should return single text segment."""
        text = "This is plain text without any tables."
        segments = chunker._segment_text_and_tables(text)
        assert len(segments) == 1
        assert segments[0]["type"] == "text"
        assert segments[0]["content"] == text

    def test_single_table_extracted(self, chunker):
        """Table between markers should be extracted as table segment."""
        text = (
            "Before text.\n"
            "<TABLE_START>\n"
            "[Table: Test]\n\n--- Row 1 ---\nA: 1\nB: 2\n"
            "<TABLE_END>\n"
            "After text."
        )
        segments = chunker._segment_text_and_tables(text)
        types = [s["type"] for s in segments]
        assert "text" in types
        assert "table" in types
        table_seg = [s for s in segments if s["type"] == "table"][0]
        assert "--- Row 1 ---" in table_seg["content"]
        assert "<TABLE_START>" not in table_seg["content"]
        assert "<TABLE_END>" not in table_seg["content"]

    def test_multiple_tables_extracted(self, chunker):
        """Multiple tables should each be separate segments."""
        text = (
            "Intro.\n"
            "<TABLE_START>\nTable1 content\n<TABLE_END>\n"
            "Middle text.\n"
            "<TABLE_START>\nTable2 content\n<TABLE_END>\n"
            "End."
        )
        segments = chunker._segment_text_and_tables(text)
        table_segs = [s for s in segments if s["type"] == "table"]
        assert len(table_segs) == 2
        assert "Table1" in table_segs[0]["content"]
        assert "Table2" in table_segs[1]["content"]

    def test_text_between_tables_preserved(self, chunker):
        """Text between tables should be preserved as text segments."""
        text = (
            "Before.\n"
            "<TABLE_START>\nT1\n<TABLE_END>\n"
            "Between tables.\n"
            "<TABLE_START>\nT2\n<TABLE_END>\n"
            "After."
        )
        segments = chunker._segment_text_and_tables(text)
        text_segs = [s for s in segments if s["type"] == "text"]
        text_contents = " ".join(s["content"] for s in text_segs)
        assert "Before" in text_contents
        assert "Between tables" in text_contents
        assert "After" in text_contents


class TestTableChunking:
    """Tests for _chunk_table() splitting tables at row boundaries."""

    @pytest.fixture
    def chunker(self):
        return RecursiveChunker()

    def test_small_table_single_chunk(self, chunker):
        """Table that fits within chunk_size should be a single chunk."""
        table_text = (
            "[Table: Test]\n\n"
            "--- Row 1 ---\nA: 1\nB: 2\n\n"
            "--- Row 2 ---\nA: 3\nB: 4"
        )
        chunks = chunker._chunk_table(table_text, chunk_size=500)
        assert len(chunks) == 1
        assert "A: 1" in chunks[0].content
        assert "A: 3" in chunks[0].content

    def test_large_table_splits_at_row_boundaries(self, chunker):
        """Large table should split at --- Row N --- markers, never mid-row."""
        rows = []
        for i in range(20):
            rows.append(
                f"--- Row {i+1} ---\n"
                f"Name: Person {i+1}\n"
                f"Amount: {(i+1) * 1000}\n"
                f"Description: A longer description for row {i+1} to add size"
            )
        table_text = "[Table: Large]\n\n" + "\n\n".join(rows)
        chunks = chunker._chunk_table(table_text, chunk_size=300)
        assert len(chunks) > 1
        # Each chunk should contain complete rows only
        for chunk in chunks:
            # If it has a row start, it should have the full row data
            if "--- Row" in chunk.content and "Name:" in chunk.content:
                # Count row starts and Name entries - should match
                row_starts = chunk.content.count("--- Row")
                name_entries = chunk.content.count("Name:")
                assert row_starts == name_entries

    def test_never_splits_mid_row(self, chunker):
        """No chunk should contain a partial row (header: without value)."""
        table_text = (
            "[Table: Test]\n\n"
            "--- Row 1 ---\nQuarter: Q1\nAmount: 5000\nTax: 500\n\n"
            "--- Row 2 ---\nQuarter: Q2\nAmount: 6000\nTax: 600\n\n"
            "--- Row 3 ---\nQuarter: Q3\nAmount: 7000\nTax: 700"
        )
        chunks = chunker._chunk_table(table_text, chunk_size=120)
        for chunk in chunks:
            content = chunk.content
            # Every "Quarter:" should be followed by a value on the same line
            for line in content.split("\n"):
                if line.startswith("Quarter:"):
                    assert len(line) > len("Quarter:")  # Has a value

    def test_caption_prepended_each_chunk(self, chunker):
        """Table caption should appear in every chunk for context."""
        rows = []
        for i in range(10):
            rows.append(
                f"--- Row {i+1} ---\n"
                f"Key: value{i+1}\n"
                f"Description: A long description to push chunk over limit"
            )
        table_text = "[Table: Tax Summary]\n\n" + "\n\n".join(rows)
        chunks = chunker._chunk_table(table_text, chunk_size=200)
        if len(chunks) > 1:
            # All chunks should have the caption
            for chunk in chunks:
                assert "[Table: Tax Summary]" in chunk.content

    def test_metadata_has_table_type(self, chunker):
        """Table chunks should have chunk_type='table' in metadata."""
        table_text = "--- Row 1 ---\nA: 1"
        chunks = chunker._chunk_table(table_text, chunk_size=500)
        assert len(chunks) >= 1
        for chunk in chunks:
            assert chunk.metadata.get("chunk_type") == "table"


class TestMixedContentChunking:
    """Tests for chunking mixed text + table content end-to-end."""

    @pytest.fixture
    def chunker(self):
        return RecursiveChunker()

    def test_text_and_table_produce_separate_chunks(self, chunker):
        """Text and table regions should be chunked independently."""
        text = (
            "This is a paragraph of regular text. It contains sentences.\n\n"
            "<TABLE_START>\n"
            "--- Row 1 ---\nKey: value1\n\n"
            "--- Row 2 ---\nKey: value2\n"
            "<TABLE_END>\n\n"
            "More regular text after the table."
        )
        chunks = chunker.chunk(text, chunk_size=500, chunk_overlap=0)
        assert len(chunks) >= 1
        # At least one chunk should contain table data
        table_chunks = [c for c in chunks if "Key: value1" in c.content]
        assert len(table_chunks) >= 1

    def test_plain_text_unchanged(self, chunker):
        """Plain text without markers should chunk exactly as before."""
        text = "First paragraph of text.\n\nSecond paragraph of text."
        chunks = chunker.chunk(text, chunk_size=100, chunk_overlap=0)
        assert len(chunks) >= 1
        all_content = " ".join(c.content for c in chunks)
        assert "First paragraph" in all_content
        assert "Second paragraph" in all_content

    def test_chunk_indices_sequential(self, chunker):
        """All chunks should have sequential chunk_index values."""
        text = (
            "Some text.\n\n"
            "<TABLE_START>\n--- Row 1 ---\nA: 1\n<TABLE_END>\n\n"
            "More text."
        )
        chunks = chunker.chunk(text, chunk_size=500, chunk_overlap=0)
        indices = [c.metadata["chunk_index"] for c in chunks]
        assert indices == list(range(len(indices)))


class TestHDFCForm16AScenario:
    """Integration test using actual HDFC Form 16A table structure."""

    @pytest.fixture
    def chunker(self):
        return RecursiveChunker()

    def test_form16a_table_preserves_column_mapping(self, chunker):
        """HDFC Form 16A table should keep interest and TDS values with their headers."""
        # Simulate what DocLing extracts from HDFC Form 16A
        table_text = (
            "<TABLE_START>\n"
            "[Table: Summary of tax deducted at source]\n\n"
            "--- Row 1 ---\n"
            "Quarter(s): Q4 (January - March)\n"
            "Amount paid/credited: 3,808\n"
            "Tax deducted at source: 1,188.10\n"
            "Tax deposited/remitted: 1,188.10\n\n"
            "--- Row 2 ---\n"
            "Quarter(s): Q1 (April - June)\n"
            "Amount paid/credited: 3,561\n"
            "Tax deducted at source: 1,111.03\n"
            "Tax deposited/remitted: 1,111.03\n"
            "<TABLE_END>"
        )
        chunks = chunker.chunk(table_text, chunk_size=500, chunk_overlap=0)
        assert len(chunks) >= 1

        # Critical: "Amount paid/credited: 3,808" and "Tax deducted at source: 1,188.10"
        # must appear in the SAME chunk — not separated
        found_q4_chunk = False
        for chunk in chunks:
            if "3,808" in chunk.content:
                assert "Amount paid/credited: 3,808" in chunk.content
                assert "Tax deducted at source: 1,188.10" in chunk.content
                found_q4_chunk = True
        assert found_q4_chunk, "Q4 data should appear in at least one chunk with full column labels"
