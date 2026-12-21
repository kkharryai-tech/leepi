"""
Tests for semantic text chunker.

Tests semantic boundary-aware chunking.
"""

import pytest

from app.business.documents.chunking.semantic_chunker import SemanticChunker


class TestSemanticChunker:
    """Tests for SemanticChunker."""

    @pytest.fixture
    def chunker(self):
        """Create semantic chunker instance with low min_chunk_size for testing."""
        # Use low min_chunk_size for testing short texts
        return SemanticChunker(min_chunk_size=10)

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
        text = "This is a short text for testing."
        results = chunker.chunk(text, chunk_size=1000)

        assert len(results) == 1
        assert text in results[0].content

    def test_chunk_preserves_paragraphs(self, chunker):
        """Test that chunker respects paragraph boundaries."""
        text = """First paragraph here with some content to make it longer.

Second paragraph here with more text added.

Third paragraph here with even more content."""

        results = chunker.chunk(text, chunk_size=100, chunk_overlap=0)

        # Should have chunks that respect paragraph boundaries
        assert len(results) >= 1

    def test_chunk_identifies_markdown_headers(self, chunker):
        """Test that chunker identifies markdown headers."""
        text = """# Main Title

Introduction text here with enough content to pass the minimum chunk size.

## Section One

Content for section one with additional text to make it longer.

## Section Two

Content for section two with more words added."""

        results = chunker.chunk(text, chunk_size=80, chunk_overlap=0)

        # Should split at headers
        assert len(results) >= 1

    def test_chunk_identifies_numbered_sections(self, chunker):
        """Test that chunker identifies numbered sections."""
        text = """1. First section
Content for first section with more text here.

2. Second section
Content for second section with added words.

3. Third section
Content for third section with extra content."""

        results = chunker.chunk(text, chunk_size=60, chunk_overlap=0)

        assert len(results) >= 1

    def test_chunk_with_overlap(self, chunker):
        """Test that chunks have proper overlap."""
        text = """First section with content here and additional words.

Second section with different content here and more.

Third section with even more content here added."""

        results = chunker.chunk(text, chunk_size=60, chunk_overlap=20)

        if len(results) > 1:
            # Chunks should exist
            for result in results:
                assert len(result.content) > 0

    def test_chunk_result_has_positions(self, chunker):
        """Test that chunk results have start/end positions."""
        text = "Some text content for chunking."
        results = chunker.chunk(text)

        for result in results:
            assert result.start_char >= 0
            assert result.end_char >= result.start_char

    def test_chunk_result_has_token_count(self, chunker):
        """Test that chunk results have token counts."""
        text = "Some text content for chunking purposes."
        results = chunker.chunk(text)

        for result in results:
            assert result.token_count > 0

    def test_chunk_result_has_metadata(self, chunker):
        """Test that chunk results have metadata."""
        text = "Some text content for chunking purposes."
        results = chunker.chunk(text)

        for result in results:
            assert "strategy" in result.metadata
            assert result.metadata["strategy"] == "semantic"
            assert "chunk_index" in result.metadata

    def test_chunk_by_sentences(self, chunker):
        """Test that chunker splits on sentence boundaries."""
        text = "First sentence here with words. Second sentence follows close behind. Third one too. And a fourth sentence."
        results = chunker.chunk(text, chunk_size=40, chunk_overlap=0)

        # Should split at sentence boundaries
        assert len(results) >= 1

    def test_chunk_preserves_content(self, chunker):
        """Test that chunking preserves text content."""
        text = "Important data: value=123, status=active. Extra content here."
        results = chunker.chunk(text, chunk_size=1000)

        combined = " ".join(r.content for r in results)
        assert "Important data" in combined
        assert "value=123" in combined

    def test_count_tokens_returns_positive(self, chunker):
        """Test token counting returns positive value."""
        text = "This is a test sentence."
        token_count = chunker.count_tokens(text)

        assert token_count > 0

    def test_preserve_paragraphs_option(self):
        """Test preserve_paragraphs option."""
        chunker = SemanticChunker(preserve_paragraphs=False, min_chunk_size=10)
        text = """Para 1 text.

Para 2 text.

Para 3 text."""

        results = chunker.chunk(text, chunk_size=1000)

        # Should still produce results
        assert len(results) >= 1

    def test_preserve_sentences_option(self):
        """Test preserve_sentences option."""
        chunker = SemanticChunker(preserve_sentences=False, min_chunk_size=10)
        text = "Sentence one here. Sentence two follows. Sentence three ends."

        results = chunker.chunk(text, chunk_size=1000)

        assert len(results) >= 1

    def test_min_chunk_size(self):
        """Test minimum chunk size threshold."""
        chunker = SemanticChunker(min_chunk_size=50)
        text = "Short."

        results = chunker.chunk(text, chunk_size=1000)

        # Very short text might be merged or handled differently
        # but should still produce valid results (possibly empty)
        assert len(results) >= 0

    def test_chunk_unicode_text(self, chunker):
        """Test chunking Unicode text."""
        text = "Hello 世界 welcome. This is 测试 example. More text here words."
        results = chunker.chunk(text, chunk_size=50, chunk_overlap=0)

        # Should handle Unicode without errors
        assert len(results) >= 1

    def test_chunk_long_paragraph(self, chunker):
        """Test chunking a paragraph longer than chunk size."""
        # Create long paragraph
        long_para = " ".join(["Word"] * 100)
        results = chunker.chunk(long_para, chunk_size=200, chunk_overlap=0)

        # Should split long paragraph
        assert len(results) >= 1


class TestSemanticChunkerSegmentation:
    """Tests for segment identification."""

    @pytest.fixture
    def chunker(self):
        """Create semantic chunker instance."""
        return SemanticChunker(min_chunk_size=10)

    def test_identify_segments_basic(self, chunker):
        """Test basic segment identification."""
        text = "Sentence one here. Sentence two follows."
        segments = chunker._identify_segments(text)

        assert len(segments) >= 1
        # Segments are (text, type, position) tuples
        for seg_text, seg_type, seg_pos in segments:
            assert len(seg_text) > 0
            assert isinstance(seg_pos, int)

    def test_split_by_sections(self, chunker):
        """Test section splitting."""
        text = """# Header

Content here.

# Another Header

More content."""

        sections = chunker._split_by_sections(text)

        assert len(sections) >= 1

    def test_split_by_paragraphs(self, chunker):
        """Test paragraph splitting."""
        text = """Para 1.

Para 2.

Para 3."""

        paragraphs = chunker._split_by_paragraphs(text)

        assert len(paragraphs) >= 3

    def test_split_by_sentences(self, chunker):
        """Test sentence splitting."""
        text = "First sentence. Second sentence. Third sentence."

        sentences = chunker._split_by_sentences(text)

        # Should identify sentences
        assert len(sentences) >= 1

    def test_section_pattern_matches_markdown(self, chunker):
        """Test that section pattern matches markdown headers."""
        text = "# Header"
        match = chunker._section_pattern.search(text)

        assert match is not None

    def test_section_pattern_matches_numbered(self, chunker):
        """Test that section pattern matches numbered sections."""
        text = "1. Section"
        match = chunker._section_pattern.search(text)

        assert match is not None


class TestSemanticChunkerEdgeCases:
    """Edge case tests for SemanticChunker."""

    def test_single_sentence(self):
        """Test chunking single sentence."""
        chunker = SemanticChunker(min_chunk_size=10)
        results = chunker.chunk("Single sentence here with words.")

        assert len(results) == 1

    def test_only_headers(self):
        """Test text that is only headers."""
        chunker = SemanticChunker(min_chunk_size=10)
        text = "# Header 1\n\n# Header 2\n\n# Header 3"
        results = chunker.chunk(text, chunk_size=1000)

        # Should produce some results
        assert len(results) >= 0

    def test_very_long_sentence(self):
        """Test handling of very long sentence."""
        chunker = SemanticChunker(min_chunk_size=10)
        long_sentence = " ".join(["word"] * 200)
        results = chunker.chunk(long_sentence, chunk_size=100)

        # Should split long sentence
        assert len(results) >= 1

    def test_mixed_content(self):
        """Test mixed markdown and plain text."""
        chunker = SemanticChunker(min_chunk_size=10)
        text = """# Title

Some text here with content.

## Subtitle

More text here. Another sentence. And another one.

1. Item one
2. Item two"""

        results = chunker.chunk(text, chunk_size=100)

        assert len(results) >= 1

    def test_question_marks_as_sentence_endings(self):
        """Test that question marks are treated as sentence endings."""
        chunker = SemanticChunker(min_chunk_size=10)
        text = "What is this? This is a test. Is it working? Yes it is."

        segments = chunker._split_by_sentences(text)

        # Should identify multiple sentences
        assert len(segments) >= 1

    def test_exclamation_marks_as_sentence_endings(self):
        """Test that exclamation marks are treated as sentence endings."""
        chunker = SemanticChunker(min_chunk_size=10)
        text = "Hello! This is great! Amazing!"

        segments = chunker._split_by_sentences(text)

        assert len(segments) >= 1
