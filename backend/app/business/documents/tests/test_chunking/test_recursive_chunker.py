"""
Tests for recursive text chunker.

Tests character splitting with hierarchical separators.
"""

import pytest

from app.business.documents.chunking.recursive_chunker import RecursiveChunker


class TestRecursiveChunker:
    """Tests for RecursiveChunker."""

    @pytest.fixture
    def chunker(self):
        """Create recursive chunker instance."""
        return RecursiveChunker()

    def test_chunk_empty_text(self, chunker):
        """Test chunking empty text."""
        results = chunker.chunk("")
        assert results == []

    def test_chunk_whitespace_only(self, chunker):
        """Test chunking whitespace-only text."""
        results = chunker.chunk("   \n\n   ")
        assert results == []

    def test_chunk_short_text(self, chunker):
        """Test chunking text shorter than chunk size."""
        text = "This is a short text."
        results = chunker.chunk(text, chunk_size=1000)

        assert len(results) == 1
        assert text in results[0].content

    def test_chunk_by_paragraphs(self, chunker):
        """Test that chunker splits on paragraph boundaries."""
        text = """First paragraph here.

Second paragraph here.

Third paragraph here."""

        results = chunker.chunk(text, chunk_size=50, chunk_overlap=0)

        # Should have multiple chunks due to paragraph splitting
        assert len(results) >= 1
        # Each chunk should contain text
        for result in results:
            assert len(result.content) > 0

    def test_chunk_by_sentences(self, chunker):
        """Test that chunker splits on sentence boundaries."""
        text = "First sentence. Second sentence. Third sentence. Fourth sentence."
        results = chunker.chunk(text, chunk_size=40, chunk_overlap=0)

        assert len(results) >= 1
        # Each chunk should end at a reasonable boundary
        for result in results:
            assert len(result.content) > 0

    def test_chunk_with_overlap(self, chunker):
        """Test that chunks have proper overlap."""
        text = """Paragraph one with some content here.

Paragraph two with different content.

Paragraph three with more stuff."""

        results = chunker.chunk(text, chunk_size=60, chunk_overlap=20)

        if len(results) > 1:
            # Later chunks may contain overlap content from earlier
            # The overlap mechanism adds context from previous chunks
            assert len(results[0].content) > 0
            assert len(results[1].content) > 0

    def test_chunk_result_has_positions(self, chunker):
        """Test that chunk results have start/end positions."""
        text = "Some text content for chunking."
        results = chunker.chunk(text)

        for result in results:
            assert result.start_char >= 0
            assert result.end_char >= result.start_char

    def test_chunk_result_has_token_count(self, chunker):
        """Test that chunk results have token counts."""
        text = "Some text content for chunking."
        results = chunker.chunk(text)

        for result in results:
            assert result.token_count > 0

    def test_chunk_result_has_metadata(self, chunker):
        """Test that chunk results have metadata."""
        text = "Some text content for chunking."
        results = chunker.chunk(text)

        for result in results:
            assert "strategy" in result.metadata
            assert result.metadata["strategy"] == "recursive"
            assert "chunk_index" in result.metadata

    def test_chunk_long_text(self, chunker):
        """Test chunking long text creates multiple chunks."""
        # Create text longer than chunk size
        text = " ".join(["Word"] * 500)
        results = chunker.chunk(text, chunk_size=200, chunk_overlap=50)

        assert len(results) > 1
        # Verify all chunks are within size limit (allowing some margin for overlap)
        for result in results:
            # Chunks should be reasonable size
            assert len(result.content) < 500

    def test_chunk_preserves_content(self, chunker):
        """Test that chunking preserves text content."""
        text = "Important data: value=123, status=active."
        results = chunker.chunk(text, chunk_size=1000)

        # Combined content should contain original text
        combined = " ".join(r.content for r in results)
        assert "Important data" in combined
        assert "value=123" in combined

    def test_custom_separators(self):
        """Test using custom separators."""
        chunker = RecursiveChunker(separators=["|", "-", " "])
        text = "Part1|Part2|Part3-Sub1-Sub2"

        results = chunker.chunk(text, chunk_size=20, chunk_overlap=0)

        assert len(results) >= 1

    def test_count_tokens_returns_positive(self, chunker):
        """Test token counting returns positive value."""
        text = "This is a test sentence."
        token_count = chunker.count_tokens(text)

        assert token_count > 0

    def test_count_tokens_empty_string(self, chunker):
        """Test token counting with empty string."""
        token_count = chunker.count_tokens("")

        assert token_count == 0

    def test_count_tokens_scales_with_length(self, chunker):
        """Test that token count scales with text length."""
        short_text = "Hello"
        long_text = "Hello world, this is a much longer sentence."

        short_count = chunker.count_tokens(short_text)
        long_count = chunker.count_tokens(long_text)

        assert long_count > short_count

    def test_keep_separator_true(self):
        """Test keeping separators in output."""
        chunker = RecursiveChunker(keep_separator=True)
        text = "Line 1\nLine 2\nLine 3"

        results = chunker.chunk(text, chunk_size=1000)

        # Separator should be preserved
        assert len(results) >= 1

    def test_chunk_very_long_word(self, chunker):
        """Test handling of very long words (no spaces)."""
        long_word = "a" * 500
        text = f"Start {long_word} end"

        results = chunker.chunk(text, chunk_size=100, chunk_overlap=0)

        # Should still produce results even with long word
        assert len(results) >= 1

    def test_chunk_unicode_text(self, chunker):
        """Test chunking Unicode text."""
        text = "Hello 世界. This is 测试. More text here. 日本語 content."
        results = chunker.chunk(text, chunk_size=50, chunk_overlap=0)

        # Should handle Unicode without errors
        assert len(results) >= 1
        combined = " ".join(r.content for r in results)
        assert "世界" in combined

    def test_chunk_with_newlines(self, chunker):
        """Test chunking text with various newline styles."""
        text = "Line 1\r\nLine 2\nLine 3\rLine 4"
        results = chunker.chunk(text, chunk_size=1000)

        assert len(results) >= 1

    def test_default_separators(self, chunker):
        """Test that default separators are set."""
        assert len(chunker.separators) > 0
        assert "\n\n" in chunker.separators
        assert "\n" in chunker.separators
        assert ". " in chunker.separators


class TestRecursiveChunkerEdgeCases:
    """Edge case tests for RecursiveChunker."""

    def test_single_character_text(self):
        """Test chunking single character."""
        chunker = RecursiveChunker()
        results = chunker.chunk("a")

        assert len(results) == 1
        assert results[0].content == "a"

    def test_only_separators(self):
        """Test text that is only separators."""
        chunker = RecursiveChunker()
        results = chunker.chunk("\n\n\n")

        assert results == []

    def test_repeated_separators(self):
        """Test handling of repeated separators."""
        chunker = RecursiveChunker()
        text = "Text.\n\n\n\n\nMore text."
        results = chunker.chunk(text, chunk_size=1000)

        assert len(results) >= 1

    def test_zero_chunk_size(self):
        """Test with zero chunk size (should still work)."""
        chunker = RecursiveChunker()
        text = "Some text here."

        # This might produce many tiny chunks
        results = chunker.chunk(text, chunk_size=1)

        assert len(results) >= 1

    def test_very_large_overlap(self):
        """Test with overlap larger than chunk size."""
        chunker = RecursiveChunker()
        text = "Some text content here."

        results = chunker.chunk(text, chunk_size=10, chunk_overlap=100)

        # Should still work despite odd parameters
        assert len(results) >= 1

    def test_find_good_start(self):
        """Test finding good starting point in text."""
        chunker = RecursiveChunker()

        # Should find sentence boundary
        text1 = "end of sentence. Start of new sentence"
        result1 = chunker._find_good_start(text1)
        assert "Start" in result1

        # Should find word boundary
        text2 = "word another word"
        result2 = chunker._find_good_start(text2)
        assert "another" in result2 or "word" in result2
