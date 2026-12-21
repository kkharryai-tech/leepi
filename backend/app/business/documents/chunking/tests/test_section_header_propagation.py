"""
Tests for section header propagation in RecursiveChunker.

TDD RED phase: These tests define expected behavior for detecting section
headers (ALL-CAPS, markdown ##, [Section: ...] tags) and prepending them
to subsequent chunks so RAG can connect section-level queries to data chunks.
"""

import pytest
from unittest.mock import patch, MagicMock

from app.business.documents.chunking.recursive_chunker import RecursiveChunker


class TestSectionHeaderDetection:
    """Tests for _propagate_section_headers() detecting and prepending headers."""

    @pytest.fixture
    def chunker(self):
        return RecursiveChunker()

    def test_allcaps_header_prepended_to_following_chunks(self, chunker):
        """ALL-CAPS section header should be prepended to chunks that follow it."""
        text = (
            "SHORT TERM TRANSACTIONS FOR COVERED TAX LOTS\n\n"
            "DAL 03/21/2025 CALL $75.00 proceeds 0.00 cost 144.16 loss -144.16 Option expiration\n\n"
            "INTC 08/29/2025 CALL $26.50 proceeds 314.60 cost 469.36 loss -154.76 Option sale\n\n"
            "MARA 12/19/2025 CALL $25.00 proceeds 429.91 cost 500.08 loss -70.17 Option sale"
        )
        chunks = chunker.chunk(text, chunk_size=200, chunk_overlap=0)
        # At least some chunks after the header should have the section prefix
        prefixed_chunks = [c for c in chunks if "[Section:" in c.content]
        assert len(prefixed_chunks) > 0, "No chunks received section header prefix"
        # Verify the prefix contains the header text
        for c in prefixed_chunks:
            assert "SHORT TERM TRANSACTIONS FOR COVERED TAX LOTS" in c.content

    def test_markdown_header_detected_and_propagated(self, chunker):
        """Markdown ## headers should be detected and propagated."""
        text = (
            "## Financial Summary\n\n"
            "The total revenue for Q4 was $1.2M, driven by strong growth in "
            "the enterprise segment. Operating expenses decreased by 15% "
            "year-over-year, reflecting improved operational efficiency across "
            "all business units. The company achieved positive EBITDA for the "
            "first time in three quarters.\n\n"
            "Key metrics include customer acquisition cost of $45, lifetime "
            "value of $890, and net promoter score of 72."
        )
        chunks = chunker.chunk(text, chunk_size=200, chunk_overlap=0)
        prefixed_chunks = [c for c in chunks if "[Section:" in c.content]
        assert len(prefixed_chunks) > 0, "Markdown header not propagated"
        for c in prefixed_chunks:
            assert "Financial Summary" in c.content

    def test_multiple_sections_correct_assignment(self, chunker):
        """Chunks should get the correct section header based on position."""
        text = (
            "SECTION ALPHA HEADING\n\n"
            "Data for section alpha. This is the first section with some content "
            "that should be tagged with section alpha heading information.\n\n"
            "SECTION BETA HEADING\n\n"
            "Data for section beta. This is the second section with different content "
            "that should be tagged with section beta heading information."
        )
        chunks = chunker.chunk(text, chunk_size=150, chunk_overlap=0)
        # Find chunks with section prefixes
        alpha_chunks = [c for c in chunks if "SECTION ALPHA" in c.content and "section alpha" in c.content.lower()]
        beta_chunks = [c for c in chunks if "SECTION BETA" in c.content and "section beta" in c.content.lower()]
        assert len(alpha_chunks) > 0, "No chunks tagged with SECTION ALPHA"
        assert len(beta_chunks) > 0, "No chunks tagged with SECTION BETA"

    def test_table_chunks_never_modified(self, chunker):
        """Chunks with chunk_type='table' should NOT get section headers."""
        text = (
            "IMPORTANT SECTION HEADER\n\n"
            "<TABLE_START>\n"
            "Table: Financial Data\n"
            "--- Row 1 ---\nName: Alice\nAmount: 100\n"
            "--- Row 2 ---\nName: Bob\nAmount: 200\n"
            "<TABLE_END>\n\n"
            "Some text after the table that is not part of the table structure."
        )
        chunks = chunker.chunk(text, chunk_size=500, chunk_overlap=0)
        table_chunks = [c for c in chunks if c.metadata.get("chunk_type") == "table"]
        for tc in table_chunks:
            assert "[Section:" not in tc.content, (
                f"Table chunk should not have section prefix: {tc.content[:80]}"
            )

    def test_no_headers_in_plain_text(self, chunker):
        """Plain text without section structure should produce no [Section:] prefixes."""
        text = (
            "This is just a normal paragraph about cats and dogs. "
            "The quick brown fox jumps over the lazy dog. "
            "Lorem ipsum dolor sit amet, consectetur adipiscing elit. "
            "Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua."
        )
        chunks = chunker.chunk(text, chunk_size=100, chunk_overlap=0)
        for c in chunks:
            assert "[Section:" not in c.content, (
                f"Plain text should have no section prefix: {c.content[:80]}"
            )

    def test_header_not_duplicated_when_already_present(self, chunker):
        """If a chunk already starts with the header text, don't prepend again."""
        text = (
            "DOCUMENT OVERVIEW SECTION\n\n"
            "DOCUMENT OVERVIEW SECTION is an important part of this filing. "
            "It contains critical information about the overall structure and "
            "purpose of the document being submitted."
        )
        chunks = chunker.chunk(text, chunk_size=500, chunk_overlap=0)
        for c in chunks:
            # Should not have double headers
            count = c.content.count("[Section:")
            assert count <= 1, f"Header duplicated {count} times in chunk"

    def test_single_word_allcaps_rejected(self, chunker):
        """Short single-word ALL-CAPS like 'TOTAL' or 'NOTES' should NOT be headers."""
        text = (
            "TOTAL\n\n"
            "The total amount is calculated by summing all individual entries.\n\n"
            "NOTES\n\n"
            "Please review all notes carefully before signing the document."
        )
        chunks = chunker.chunk(text, chunk_size=200, chunk_overlap=0)
        for c in chunks:
            assert "[Section: TOTAL]" not in c.content
            assert "[Section: NOTES]" not in c.content

    def test_data_rows_with_dollar_signs_rejected(self, chunker):
        """Lines with $ amounts should NOT be detected as section headers."""
        text = (
            "FINANCIAL TRANSACTIONS REPORT\n\n"
            "$1,234.56 PROCEEDS FROM SALE\n\n"
            "The proceeds were distributed according to the agreement terms."
        )
        chunks = chunker.chunk(text, chunk_size=300, chunk_overlap=0)
        # FINANCIAL TRANSACTIONS REPORT should be a header
        # $1,234.56 PROCEEDS FROM SALE should NOT be a header
        for c in chunks:
            if "[Section:" in c.content:
                assert "$1,234.56" not in c.content.split("\n")[0], (
                    "Dollar amount line incorrectly detected as header"
                )

    def test_feature_flag_false_no_propagation(self, chunker):
        """With rag_section_header_propagation=False, chunks should be unchanged."""
        text = (
            "IMPORTANT SECTION TITLE\n\n"
            "Data under the section that would normally get a prefix."
        )
        mock_settings = MagicMock()
        mock_settings.rag_section_header_propagation = False

        with patch("app.platform.config.get_settings", return_value=mock_settings):
            chunks = chunker.chunk(text, chunk_size=300, chunk_overlap=0)
            for c in chunks:
                assert "[Section:" not in c.content, (
                    "Feature flag False but section headers still propagated"
                )

    def test_security_names_rejected_as_headers(self, chunker):
        """ALL-CAPS security names (ETF, CORP, etc.) should NOT be section headers."""
        text = (
            "DIVIDENDS AND DISTRIBUTIONS\n\n"
            "Some dividend info about our funds.\n\n"
            "YIELDMAX ULTRA OPTION INCOME STRATEGY ETF\n"
            "88636J527\n"
            "07/25/25\n"
            "33.49\n\n"
            "NVIDIA CORPORATION COMMON STOCK\n"
            "67066G104\n"
            "04/02/25\n"
            "1.00\n\n"
            "More information about the investments and their performance."
        )
        chunks = chunker.chunk(text, chunk_size=200, chunk_overlap=0)
        for c in chunks:
            if "[Section:" in c.content:
                # Should only have DIVIDENDS section, never YIELDMAX or NVIDIA
                assert "YIELDMAX" not in c.content.split("\n")[0], (
                    "YIELDMAX security name wrongly detected as section header"
                )
                assert "NVIDIA" not in c.content.split("\n")[0], (
                    "NVIDIA security name wrongly detected as section header"
                )

    def test_truncated_last_word_rejected(self, chunker):
        """ALL-CAPS line ending in single char (truncated word) should NOT be a header."""
        text = (
            "SUMMARY OF PROCEEDS\n\n"
            "Some summary information about total proceeds.\n\n"
            "YIELDMAX ULTRA OPTION INCOME S\n"
            "TRATEGY ETF\n"
            "88636J527\n"
            "Data after the truncated name."
        )
        chunks = chunker.chunk(text, chunk_size=300, chunk_overlap=0)
        for c in chunks:
            if "[Section:" in c.content:
                assert "YIELDMAX ULTRA OPTION INCOME S]" not in c.content, (
                    "Truncated security name wrongly detected as section header"
                )

    def test_allcaps_prefix_with_bracket_descriptor(self, chunker):
        """ALL-CAPS prefix followed by [description] should be detected (IRS form pattern)."""
        text = (
            "Some preamble text about the document and general filing instructions.\n\n"
            "SHORT TERM TRANSACTIONS FOR COVERED TAX LOTS [Ordinary gains or losses are "
            "identified in the Additional information column] (Lines 2 & 5) Report on "
            "Form 8949, Part I with Box A checked.\n\n"
            "AMD 02/07/2025 CALL $130.00 proceeds 291.82 cost 596.16 loss -304.34\n\n"
            "AVGO 03/07/2025 CALL $250.00 proceeds 889.88 cost 588.08 gain 301.80\n\n"
            "NVDA 02/21/2025 CALL $125.00 proceeds 2131.77 cost 1160.12 gain 971.65"
        )
        chunks = chunker.chunk(text, chunk_size=200, chunk_overlap=0)
        # Data chunks after the header should have the section prefix
        data_chunks = [
            c for c in chunks
            if ("AMD" in c.content or "AVGO" in c.content or "NVDA" in c.content)
            and "[Section:" in c.content
        ]
        assert len(data_chunks) > 0, (
            "ALL-CAPS prefix header with [bracket] not detected"
        )
        for c in data_chunks:
            assert "SHORT TERM TRANSACTIONS FOR COVERED TAX LOTS" in c.content

    def test_section_tag_pattern_self_reinforcing(self, chunker):
        """[Section: X] tags in text should be re-detected for two-stage child chunks."""
        # Simulates a parent chunk that already has a section tag
        text = (
            "[Section: SHORT TERM TRANSACTIONS]\n"
            "DAL CALL $75.00 proceeds 0.00 cost 144.16 loss -144.16 expiration\n\n"
            "INTC CALL $26.50 proceeds 314.60 cost 469.36 loss -154.76 sale\n\n"
            "MARA CALL $25.00 proceeds 429.91 cost 500.08 loss -70.17 sale"
        )
        chunks = chunker.chunk(text, chunk_size=150, chunk_overlap=0)
        # Chunks that don't start with the tag should get it prepended
        for c in chunks:
            if "DAL" in c.content or "INTC" in c.content or "MARA" in c.content:
                assert "SHORT TERM TRANSACTIONS" in c.content, (
                    f"Child chunk missing propagated section tag: {c.content[:80]}"
                )
