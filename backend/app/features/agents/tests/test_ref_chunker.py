"""Tests for RefPackChunker.

Verifies text splitting at configurable chunk_size with overlap,
short text passthrough, metadata propagation, and chunk_index generation.
"""

import pytest

from app.features.agents.reference.chunker import RefPackChunker


@pytest.fixture
def chunker():
    return RefPackChunker(chunk_size=500, chunk_overlap=50)


@pytest.fixture
def small_chunker():
    """Small chunker for easier test assertions."""
    return RefPackChunker(chunk_size=20, chunk_overlap=5)


class TestRefPackChunker:
    """RefPackChunker splits text into overlapping chunks."""

    def test_short_text_not_split(self, chunker):
        """Text shorter than chunk_size returned as single chunk."""
        result = chunker.chunk("Short text", {"pack_name": "test"})
        assert len(result) == 1
        assert result[0]["content"] == "Short text"

    def test_short_text_metadata_preserved(self, chunker):
        """Short text chunk preserves all original metadata."""
        metadata = {"pack_name": "icd10", "code": "A00.1"}
        result = chunker.chunk("Short text", metadata)
        assert result[0]["metadata"]["pack_name"] == "icd10"
        assert result[0]["metadata"]["code"] == "A00.1"

    def test_short_text_has_chunk_index_zero(self, chunker):
        """Short text chunk gets chunk_index=0."""
        result = chunker.chunk("Short text", {"pack_name": "test"})
        assert result[0]["metadata"]["chunk_index"] == 0

    def test_long_text_split_into_multiple_chunks(self, small_chunker):
        """Text longer than chunk_size split into multiple chunks."""
        text = "A" * 50  # 50 chars, chunk_size=20
        result = small_chunker.chunk(text, {"pack_name": "test"})
        assert len(result) > 1

    def test_chunks_have_sequential_chunk_index(self, small_chunker):
        """Each chunk gets a sequential chunk_index starting from 0."""
        text = "A" * 50
        result = small_chunker.chunk(text, {"pack_name": "test"})
        for i, chunk in enumerate(result):
            assert chunk["metadata"]["chunk_index"] == i

    def test_chunks_preserve_all_metadata(self, small_chunker):
        """All original metadata fields present in every chunk."""
        metadata = {"pack_name": "cfr", "section": "24.1", "part": "100"}
        text = "A" * 50
        result = small_chunker.chunk(text, metadata)
        for chunk in result:
            assert chunk["metadata"]["pack_name"] == "cfr"
            assert chunk["metadata"]["section"] == "24.1"
            assert chunk["metadata"]["part"] == "100"

    def test_chunks_content_covers_full_text(self, small_chunker):
        """Concatenating all chunk contents (minus overlaps) covers the full text."""
        text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmn"
        result = small_chunker.chunk(text, {"pack_name": "test"})
        # First chunk starts at 0, last chunk ends at or past len(text)
        assert result[0]["content"].startswith("A")
        assert text[-1] in result[-1]["content"]

    def test_chunk_content_not_empty(self, small_chunker):
        """No chunk should have empty content."""
        text = "A" * 50
        result = small_chunker.chunk(text, {"pack_name": "test"})
        for chunk in result:
            assert len(chunk["content"]) > 0

    def test_empty_text_returns_single_empty_chunk(self, chunker):
        """Empty text returns single chunk with empty content."""
        result = chunker.chunk("", {"pack_name": "test"})
        assert len(result) == 1
        assert result[0]["content"] == ""

    def test_exact_chunk_size_text_not_split(self, small_chunker):
        """Text exactly equal to chunk_size returned as single chunk."""
        text = "A" * 20  # exactly chunk_size
        result = small_chunker.chunk(text, {"pack_name": "test"})
        assert len(result) == 1

    def test_default_chunk_size_is_500(self):
        """Default chunk_size is 500."""
        chunker = RefPackChunker()
        assert chunker._chunk_size == 500

    def test_default_chunk_overlap_is_50(self):
        """Default chunk_overlap is 50."""
        chunker = RefPackChunker()
        assert chunker._chunk_overlap == 50
