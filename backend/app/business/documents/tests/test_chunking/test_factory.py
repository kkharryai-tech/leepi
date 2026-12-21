"""
Tests for chunker factory.

Tests chunker selection and creation.
"""

import pytest

from app.business.documents.chunking.factory import (
    ChunkerFactory,
    get_chunker_factory,
)
from app.business.documents.chunking.recursive_chunker import RecursiveChunker
from app.business.documents.chunking.semantic_chunker import SemanticChunker


class TestChunkerFactory:
    """Tests for ChunkerFactory."""

    @pytest.fixture
    def factory(self):
        """Create chunker factory instance."""
        return ChunkerFactory()

    def test_get_chunker_recursive(self, factory):
        """Test getting recursive chunker."""
        chunker = factory.get_chunker(strategy="recursive")

        assert isinstance(chunker, RecursiveChunker)

    def test_get_chunker_semantic(self, factory):
        """Test getting semantic chunker."""
        chunker = factory.get_chunker(strategy="semantic")

        assert isinstance(chunker, SemanticChunker)

    def test_get_chunker_default(self, factory):
        """Test getting default chunker."""
        chunker = factory.get_chunker()

        # Default should be recursive
        assert isinstance(chunker, RecursiveChunker)

    def test_get_chunker_case_insensitive(self, factory):
        """Test that strategy names are case-insensitive."""
        chunker1 = factory.get_chunker(strategy="RECURSIVE")
        chunker2 = factory.get_chunker(strategy="Recursive")
        chunker3 = factory.get_chunker(strategy="recursive")

        assert isinstance(chunker1, RecursiveChunker)
        assert isinstance(chunker2, RecursiveChunker)
        assert isinstance(chunker3, RecursiveChunker)

    def test_get_chunker_unknown_strategy(self, factory):
        """Test getting chunker with unknown strategy."""
        with pytest.raises(ValueError) as exc_info:
            factory.get_chunker(strategy="unknown")

        assert "Unknown chunking strategy" in str(exc_info.value)

    def test_get_recursive_chunker_with_options(self, factory):
        """Test getting recursive chunker with options."""
        chunker = factory.get_recursive_chunker(
            separators=["\n", " "],
            keep_separator=False,
        )

        assert isinstance(chunker, RecursiveChunker)
        assert chunker.separators == ["\n", " "]
        assert chunker.keep_separator is False

    def test_get_semantic_chunker_with_options(self, factory):
        """Test getting semantic chunker with options."""
        chunker = factory.get_semantic_chunker(
            min_chunk_size=200,
            preserve_paragraphs=False,
            preserve_sentences=False,
        )

        assert isinstance(chunker, SemanticChunker)
        assert chunker.min_chunk_size == 200
        assert chunker.preserve_paragraphs is False
        assert chunker.preserve_sentences is False

    def test_get_available_strategies(self, factory):
        """Test getting list of available strategies."""
        strategies = factory.get_available_strategies()

        assert "recursive" in strategies
        assert "semantic" in strategies
        assert len(strategies) == 2

    def test_factory_uses_default_encoding(self, factory):
        """Test that factory passes default encoding to chunkers."""
        chunker = factory.get_chunker(strategy="recursive")

        assert chunker.encoding_name == "cl100k_base"

    def test_factory_custom_encoding(self):
        """Test factory with custom encoding."""
        factory = ChunkerFactory(encoding_name="p50k_base")
        chunker = factory.get_chunker()

        assert chunker.encoding_name == "p50k_base"

    def test_get_chunker_with_kwargs(self, factory):
        """Test passing extra kwargs to chunker."""
        chunker = factory.get_chunker(
            strategy="recursive",
            keep_separator=False,
        )

        assert isinstance(chunker, RecursiveChunker)
        assert chunker.keep_separator is False


class TestGetChunkerFactory:
    """Tests for global factory instance."""

    def test_get_chunker_factory_returns_instance(self):
        """Test that get_chunker_factory returns an instance."""
        factory = get_chunker_factory()
        assert isinstance(factory, ChunkerFactory)

    def test_get_chunker_factory_singleton(self):
        """Test that get_chunker_factory returns same instance."""
        factory1 = get_chunker_factory()
        factory2 = get_chunker_factory()
        assert factory1 is factory2


class TestChunkerFactoryIntegration:
    """Integration tests for chunker factory."""

    @pytest.fixture
    def factory(self):
        """Create chunker factory instance."""
        return ChunkerFactory()

    def test_recursive_chunker_can_chunk(self, factory):
        """Test that created recursive chunker works."""
        chunker = factory.get_chunker(strategy="recursive")
        text = "This is a test. Another sentence. And more."

        results = chunker.chunk(text, chunk_size=50)

        assert len(results) >= 1

    def test_semantic_chunker_can_chunk(self, factory):
        """Test that created semantic chunker works."""
        # Use min_chunk_size=10 for short test text
        chunker = factory.get_semantic_chunker(min_chunk_size=10)
        text = "This is a test. Another sentence. And more text here."

        results = chunker.chunk(text, chunk_size=50)

        assert len(results) >= 1

    def test_both_chunkers_produce_valid_results(self, factory):
        """Test that both chunkers produce valid ChunkResult objects."""
        text = """# Header

Paragraph one with content and more words here.

Paragraph two with more content and extra text."""

        recursive_chunker = factory.get_chunker(strategy="recursive")
        semantic_chunker = factory.get_semantic_chunker(min_chunk_size=10)

        recursive_results = recursive_chunker.chunk(text, chunk_size=50)
        semantic_results = semantic_chunker.chunk(text, chunk_size=50)

        # Both should produce valid results
        for result in recursive_results:
            assert result.content
            assert result.token_count >= 0

        # Semantic chunker may produce results for longer text
        for result in semantic_results:
            assert result.content
            assert result.token_count >= 0
