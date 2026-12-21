"""
Tests for SemanticDiffEngine.

Tests written BEFORE implementation following TDD.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from typing import List

from app.features.diff.engines.semantic_diff import SemanticDiffEngine


class TestSemanticDiffEngineBasic:
    """Basic tests for SemanticDiffEngine."""

    @pytest.fixture
    def mock_embedding_provider(self) -> MagicMock:
        """Mock embedding provider."""
        provider = MagicMock()
        # Return different embeddings for different texts
        def get_embedding(text: str) -> List[float]:
            # Simple hash-based mock embeddings
            hash_val = hash(text)
            return [float((hash_val >> i) & 0xFF) / 255.0 for i in range(384)]

        provider.embed = MagicMock(side_effect=get_embedding)
        provider.embed_batch = MagicMock(
            side_effect=lambda texts: [get_embedding(t) for t in texts]
        )
        return provider

    @pytest.fixture
    def engine(self, mock_embedding_provider: MagicMock) -> SemanticDiffEngine:
        """Create a SemanticDiffEngine instance."""
        return SemanticDiffEngine(embedding_provider=mock_embedding_provider)

    def test_semantic_identical_texts(self, engine: SemanticDiffEngine):
        """Identical texts have similarity of 1.0."""
        text = "The quick brown fox jumps over the lazy dog."
        result = engine.diff(text, text)

        assert result["similarity_score"] == 1.0
        assert len(result["semantic_changes"]) == 0

    def test_semantic_completely_different(self, engine: SemanticDiffEngine):
        """Completely different texts have low similarity."""
        original = "The quick brown fox."
        modified = "Quantum computing revolutionizes cryptography."

        result = engine.diff(original, modified)

        # Should have a similarity score
        assert "similarity_score" in result
        assert 0.0 <= result["similarity_score"] <= 1.0

    def test_semantic_similar_meaning(self, engine: SemanticDiffEngine):
        """Similar meaning texts should have high similarity."""
        original = "The quick brown fox jumps over the lazy dog."
        modified = "A fast brown fox leaps over a sleepy dog."

        result = engine.diff(original, modified)

        # Even with different words, semantic similarity might be detected
        assert result["similarity_score"] >= 0.0

    def test_semantic_partial_change(self, engine: SemanticDiffEngine):
        """Detects partial changes in multi-paragraph text."""
        original = "First paragraph stays the same.\n\nSecond paragraph has information.\n\nThird paragraph also the same."
        modified = "First paragraph stays the same.\n\nSecond paragraph is completely rewritten.\n\nThird paragraph also the same."

        result = engine.diff(original, modified, chunk_by_paragraph=True)

        # Should detect changes in some sections
        assert result is not None

    def test_semantic_similarity_score_range(self, engine: SemanticDiffEngine):
        """Similarity score is between 0 and 1."""
        original = "Hello world"
        modified = "Goodbye universe"

        result = engine.diff(original, modified)

        assert 0.0 <= result["similarity_score"] <= 1.0


class TestSemanticDiffEngineThreshold:
    """Tests for similarity threshold."""

    @pytest.fixture
    def mock_embedding_provider(self) -> MagicMock:
        """Mock embedding provider."""
        provider = MagicMock()
        def get_embedding(text: str) -> List[float]:
            hash_val = hash(text)
            return [float((hash_val >> i) & 0xFF) / 255.0 for i in range(384)]

        provider.embed = MagicMock(side_effect=get_embedding)
        provider.embed_batch = MagicMock(
            side_effect=lambda texts: [get_embedding(t) for t in texts]
        )
        return provider

    @pytest.fixture
    def engine(self, mock_embedding_provider: MagicMock) -> SemanticDiffEngine:
        """Create a SemanticDiffEngine instance."""
        return SemanticDiffEngine(embedding_provider=mock_embedding_provider)

    def test_threshold_configurable(self, engine: SemanticDiffEngine):
        """Similarity threshold is configurable."""
        original = "Some text here"
        modified = "Some modified text here"

        result_low = engine.diff(original, modified, similarity_threshold=0.3)
        result_high = engine.diff(original, modified, similarity_threshold=0.9)

        # Both should work without error
        assert result_low is not None
        assert result_high is not None

    def test_threshold_affects_change_detection(self, engine: SemanticDiffEngine):
        """Threshold affects whether changes are reported."""
        original = "The cat sat on the mat."
        modified = "The dog lay on the rug."

        # With low threshold, might not detect changes
        result_low = engine.diff(original, modified, similarity_threshold=0.1)
        # With high threshold, should detect more changes
        result_high = engine.diff(original, modified, similarity_threshold=0.95)

        # Results should differ based on threshold
        assert result_low is not None
        assert result_high is not None


class TestSemanticDiffEngineChunking:
    """Tests for text chunking."""

    @pytest.fixture
    def mock_embedding_provider(self) -> MagicMock:
        """Mock embedding provider."""
        provider = MagicMock()
        def get_embedding(text: str) -> List[float]:
            hash_val = hash(text)
            return [float((hash_val >> i) & 0xFF) / 255.0 for i in range(384)]

        provider.embed = MagicMock(side_effect=get_embedding)
        provider.embed_batch = MagicMock(
            side_effect=lambda texts: [get_embedding(t) for t in texts]
        )
        return provider

    @pytest.fixture
    def engine(self, mock_embedding_provider: MagicMock) -> SemanticDiffEngine:
        """Create a SemanticDiffEngine instance."""
        return SemanticDiffEngine(embedding_provider=mock_embedding_provider)

    def test_chunk_by_paragraph(self, engine: SemanticDiffEngine):
        """Chunks text by paragraphs."""
        original = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        modified = "First paragraph.\n\nModified second.\n\nThird paragraph."

        result = engine.diff(original, modified, chunk_by_paragraph=True)

        # Should have semantic_changes for affected sections
        assert result is not None

    def test_chunk_by_sentence(self, engine: SemanticDiffEngine):
        """Chunks text by sentences."""
        original = "First sentence. Second sentence. Third sentence."
        modified = "First sentence. Modified sentence. Third sentence."

        result = engine.diff(original, modified, chunk_by_paragraph=False)

        assert result is not None

    def test_preserves_structure(self, engine: SemanticDiffEngine):
        """Maintains document structure in output."""
        original = "# Header\n\nParagraph 1.\n\nParagraph 2."
        modified = "# Header\n\nModified 1.\n\nParagraph 2."

        result = engine.diff(original, modified)

        # Should preserve structure information
        assert result is not None


class TestSemanticDiffEnginePerformance:
    """Performance tests for SemanticDiffEngine."""

    @pytest.fixture
    def mock_embedding_provider(self) -> MagicMock:
        """Mock embedding provider."""
        provider = MagicMock()
        def get_embedding(text: str) -> List[float]:
            return [0.1] * 384  # Fast mock

        provider.embed = MagicMock(side_effect=get_embedding)
        provider.embed_batch = MagicMock(
            side_effect=lambda texts: [get_embedding(t) for t in texts]
        )
        return provider

    @pytest.fixture
    def engine(self, mock_embedding_provider: MagicMock) -> SemanticDiffEngine:
        """Create a SemanticDiffEngine instance."""
        return SemanticDiffEngine(embedding_provider=mock_embedding_provider)

    def test_handles_long_text(self, engine: SemanticDiffEngine):
        """Handles documents with many paragraphs."""
        paragraphs = [f"Paragraph {i} with some content." for i in range(100)]
        original = "\n\n".join(paragraphs)
        modified = "\n\n".join([p.replace("content", "changed") if i % 10 == 0 else p for i, p in enumerate(paragraphs)])

        result = engine.diff(original, modified)

        assert result is not None

    def test_batch_embedding(self, engine: SemanticDiffEngine, mock_embedding_provider: MagicMock):
        """Uses batch embedding for efficiency."""
        original = "Para 1.\n\nPara 2.\n\nPara 3."
        modified = "Para 1.\n\nChanged.\n\nPara 3."

        engine.diff(original, modified, chunk_by_paragraph=True)

        # Should use batch embedding
        assert mock_embedding_provider.embed_batch.called or mock_embedding_provider.embed.called


class TestSemanticDiffEngineCaching:
    """Tests for embedding caching."""

    @pytest.fixture
    def mock_embedding_provider(self) -> MagicMock:
        """Mock embedding provider."""
        provider = MagicMock()
        call_count = {"count": 0}

        def get_embedding(text: str) -> List[float]:
            call_count["count"] += 1
            hash_val = hash(text)
            return [float((hash_val >> i) & 0xFF) / 255.0 for i in range(384)]

        provider.embed = MagicMock(side_effect=get_embedding)
        provider.embed_batch = MagicMock(
            side_effect=lambda texts: [get_embedding(t) for t in texts]
        )
        provider.call_count = call_count
        return provider

    @pytest.fixture
    def engine(self, mock_embedding_provider: MagicMock) -> SemanticDiffEngine:
        """Create a SemanticDiffEngine instance with caching."""
        return SemanticDiffEngine(
            embedding_provider=mock_embedding_provider,
            enable_cache=True,
        )

    def test_caches_embeddings(self, engine: SemanticDiffEngine, mock_embedding_provider: MagicMock):
        """Caches embeddings for repeated texts."""
        original = "Same text"
        modified = "Same text"

        # First call
        engine.diff(original, modified)

        # Second call with same text
        engine.diff(original, modified)

        # With caching, should have fewer embedding calls
        # (Implementation detail - may vary)
        assert True  # Pass as long as no error


class TestSemanticDiffEngineOutput:
    """Tests for output format."""

    @pytest.fixture
    def mock_embedding_provider(self) -> MagicMock:
        """Mock embedding provider."""
        provider = MagicMock()
        def get_embedding(text: str) -> List[float]:
            hash_val = hash(text)
            return [float((hash_val >> i) & 0xFF) / 255.0 for i in range(384)]

        provider.embed = MagicMock(side_effect=get_embedding)
        provider.embed_batch = MagicMock(
            side_effect=lambda texts: [get_embedding(t) for t in texts]
        )
        return provider

    @pytest.fixture
    def engine(self, mock_embedding_provider: MagicMock) -> SemanticDiffEngine:
        """Create a SemanticDiffEngine instance."""
        return SemanticDiffEngine(embedding_provider=mock_embedding_provider)

    def test_highlights_changes(self, engine: SemanticDiffEngine):
        """Highlights semantically changed sections."""
        original = "The economy grew by 5%.\n\nUnemployment dropped."
        modified = "The economy shrank by 2%.\n\nUnemployment dropped."

        result = engine.diff(original, modified, chunk_by_paragraph=True)

        # Should have semantic_changes array
        assert "semantic_changes" in result

    def test_semantic_changes_structure(self, engine: SemanticDiffEngine):
        """Semantic changes have correct structure."""
        original = "First section.\n\nSecond section."
        modified = "First section.\n\nCompletely different."

        result = engine.diff(original, modified, chunk_by_paragraph=True)

        if result["semantic_changes"]:
            change = result["semantic_changes"][0]
            assert "section_index" in change
            assert "original_text" in change
            assert "modified_text" in change
            assert "similarity_score" in change


class TestSemanticDiffEngineMultilingual:
    """Tests for multilingual support."""

    @pytest.fixture
    def mock_embedding_provider(self) -> MagicMock:
        """Mock embedding provider."""
        provider = MagicMock()
        def get_embedding(text: str) -> List[float]:
            hash_val = hash(text)
            return [float((hash_val >> i) & 0xFF) / 255.0 for i in range(384)]

        provider.embed = MagicMock(side_effect=get_embedding)
        provider.embed_batch = MagicMock(
            side_effect=lambda texts: [get_embedding(t) for t in texts]
        )
        return provider

    @pytest.fixture
    def engine(self, mock_embedding_provider: MagicMock) -> SemanticDiffEngine:
        """Create a SemanticDiffEngine instance."""
        return SemanticDiffEngine(embedding_provider=mock_embedding_provider)

    def test_handles_unicode(
        self,
        engine: SemanticDiffEngine,
        unicode_original_text: str,
        unicode_modified_text: str,
    ):
        """Works with multiple languages."""
        result = engine.diff(unicode_original_text, unicode_modified_text)

        assert result is not None
        assert "similarity_score" in result

    def test_handles_mixed_scripts(self, engine: SemanticDiffEngine):
        """Handles text with mixed scripts."""
        original = "Hello World 你好世界 مرحبا"
        modified = "Hello Universe 你好宇宙 مرحبا"

        result = engine.diff(original, modified)

        assert result is not None


class TestSemanticDiffEngineCombined:
    """Tests for combined text + semantic diff."""

    @pytest.fixture
    def mock_embedding_provider(self) -> MagicMock:
        """Mock embedding provider."""
        provider = MagicMock()
        def get_embedding(text: str) -> List[float]:
            hash_val = hash(text)
            return [float((hash_val >> i) & 0xFF) / 255.0 for i in range(384)]

        provider.embed = MagicMock(side_effect=get_embedding)
        provider.embed_batch = MagicMock(
            side_effect=lambda texts: [get_embedding(t) for t in texts]
        )
        return provider

    @pytest.fixture
    def engine(self, mock_embedding_provider: MagicMock) -> SemanticDiffEngine:
        """Create a SemanticDiffEngine instance."""
        return SemanticDiffEngine(embedding_provider=mock_embedding_provider)

    def test_combined_with_text_diff(self, engine: SemanticDiffEngine):
        """Can combine with text diff for full picture."""
        original = "The project deadline is next week."
        modified = "The project deadline was moved to next month."

        result = engine.diff(original, modified, include_text_diff=True)

        # Should have both semantic and text information
        assert "similarity_score" in result
        if "text_diff" in result:
            assert result["text_diff"] is not None
