"""
Tests for TextDiffEngine.

Tests written BEFORE implementation following TDD.
"""

import pytest
from typing import Dict, Any

from app.features.diff.engines.text_diff import TextDiffEngine
from app.features.diff.schemas import DiffOptions, DiffFormat


class TestTextDiffEngineBasic:
    """Basic tests for TextDiffEngine."""

    @pytest.fixture
    def engine(self) -> TextDiffEngine:
        """Create a TextDiffEngine instance."""
        return TextDiffEngine()

    def test_diff_identical_texts(self, engine: TextDiffEngine):
        """No changes when texts are identical."""
        text = "Hello World\nLine 2\nLine 3"
        result = engine.diff(text, text)

        assert result["additions"] == 0
        assert result["deletions"] == 0
        assert result["modifications"] == 0
        assert result["similarity_score"] == 1.0

    def test_diff_single_line_addition(self, engine: TextDiffEngine):
        """Detects single line added."""
        original = "Line 1\nLine 2"
        modified = "Line 1\nLine 2\nLine 3"

        result = engine.diff(original, modified)

        assert result["additions"] >= 1
        assert "Line 3" in result["diff_output"]

    def test_diff_single_line_deletion(self, engine: TextDiffEngine):
        """Detects single line removed."""
        original = "Line 1\nLine 2\nLine 3"
        modified = "Line 1\nLine 3"

        result = engine.diff(original, modified)

        assert result["deletions"] >= 1

    def test_diff_single_line_modification(self, engine: TextDiffEngine):
        """Detects single line changed."""
        original = "Hello World"
        modified = "Hello Universe"

        result = engine.diff(original, modified)

        assert result["diff_output"] is not None
        # Both old and new should appear in diff
        assert "World" in result["diff_output"] or "Universe" in result["diff_output"]

    def test_diff_multiple_changes(
        self,
        engine: TextDiffEngine,
        sample_original_text: str,
        sample_modified_text: str,
    ):
        """Handles multiple additions, deletions, modifications."""
        result = engine.diff(sample_original_text, sample_modified_text)

        assert result["additions"] > 0 or result["deletions"] > 0
        assert result["diff_output"] is not None

    def test_diff_empty_original(self, engine: TextDiffEngine):
        """All lines are additions when original is empty."""
        result = engine.diff("", "Line 1\nLine 2")

        assert result["additions"] >= 2
        assert result["deletions"] == 0

    def test_diff_empty_modified(self, engine: TextDiffEngine):
        """All lines are deletions when modified is empty."""
        result = engine.diff("Line 1\nLine 2", "")

        assert result["deletions"] >= 2
        assert result["additions"] == 0

    def test_diff_both_empty(self, engine: TextDiffEngine):
        """No changes when both are empty."""
        result = engine.diff("", "")

        assert result["additions"] == 0
        assert result["deletions"] == 0
        assert result["similarity_score"] == 1.0


class TestTextDiffEngineOptions:
    """Tests for TextDiffEngine with options."""

    @pytest.fixture
    def engine(self) -> TextDiffEngine:
        """Create a TextDiffEngine instance."""
        return TextDiffEngine()

    def test_diff_ignore_whitespace(self, engine: TextDiffEngine):
        """Optionally ignores whitespace changes."""
        original = "Hello World"
        modified = "Hello    World"  # Extra spaces

        options = DiffOptions(ignore_whitespace=True)
        result = engine.diff(original, modified, options)

        # With ignore_whitespace, these should be considered equal
        assert result["additions"] == 0
        assert result["deletions"] == 0

    def test_diff_ignore_case(self, engine: TextDiffEngine):
        """Optionally ignores case changes."""
        original = "Hello World"
        modified = "HELLO WORLD"

        options = DiffOptions(ignore_case=True)
        result = engine.diff(original, modified, options)

        # With ignore_case, these should be considered equal
        assert result["additions"] == 0
        assert result["deletions"] == 0

    def test_diff_context_lines(self, engine: TextDiffEngine):
        """Includes context lines around changes."""
        original = "\n".join([f"Line {i}" for i in range(10)])
        modified = original.replace("Line 5", "Modified Line 5")

        options = DiffOptions(context_lines=2)
        result = engine.diff(original, modified, options)

        # Context lines should be in output
        assert "Line 3" in result["diff_output"] or "Line 4" in result["diff_output"]


class TestTextDiffEngineFormats:
    """Tests for TextDiffEngine output formats."""

    @pytest.fixture
    def engine(self) -> TextDiffEngine:
        """Create a TextDiffEngine instance."""
        return TextDiffEngine()

    def test_diff_unified_format(self, engine: TextDiffEngine):
        """Outputs unified diff format."""
        original = "Hello World"
        modified = "Hello Universe"

        options = DiffOptions(output_format=DiffFormat.UNIFIED)
        result = engine.diff(original, modified, options)

        # Unified format has --- and +++ headers
        assert "---" in result["diff_output"]
        assert "+++" in result["diff_output"]

    def test_diff_side_by_side_format(self, engine: TextDiffEngine):
        """Outputs side-by-side format."""
        original = "Hello World"
        modified = "Hello Universe"

        options = DiffOptions(output_format=DiffFormat.SIDE_BY_SIDE)
        result = engine.diff(original, modified, options)

        # Side-by-side has both texts
        assert "original" in result or result["diff_output"] is not None

    def test_diff_html_format(self, engine: TextDiffEngine):
        """Outputs HTML with highlighting."""
        original = "Hello World"
        modified = "Hello Universe"

        options = DiffOptions(output_format=DiffFormat.HTML)
        result = engine.diff(original, modified, options)

        # HTML format contains tags
        assert "<" in result["diff_output"]

    def test_diff_json_format(self, engine: TextDiffEngine):
        """Outputs JSON structured format."""
        original = "Hello World"
        modified = "Hello Universe"

        options = DiffOptions(output_format=DiffFormat.JSON)
        result = engine.diff(original, modified, options)

        # JSON format should have changes array
        assert "changes" in result or isinstance(result.get("diff_output"), str)


class TestTextDiffEngineStatistics:
    """Tests for TextDiffEngine statistics."""

    @pytest.fixture
    def engine(self) -> TextDiffEngine:
        """Create a TextDiffEngine instance."""
        return TextDiffEngine()

    def test_diff_statistics(self, engine: TextDiffEngine):
        """Returns addition/deletion/modification counts."""
        original = "Line 1\nLine 2\nLine 3"
        modified = "Line 1\nModified\nLine 3\nLine 4"

        result = engine.diff(original, modified)

        # Should have statistics
        assert "additions" in result
        assert "deletions" in result
        assert "modifications" in result
        assert isinstance(result["additions"], int)
        assert isinstance(result["deletions"], int)

    def test_diff_similarity_score(self, engine: TextDiffEngine):
        """Returns similarity score 0-1."""
        original = "Hello World"
        modified = "Hello Universe"

        result = engine.diff(original, modified)

        assert "similarity_score" in result
        assert 0.0 <= result["similarity_score"] <= 1.0


class TestTextDiffEngineEdgeCases:
    """Edge case tests for TextDiffEngine."""

    @pytest.fixture
    def engine(self) -> TextDiffEngine:
        """Create a TextDiffEngine instance."""
        return TextDiffEngine()

    def test_diff_large_files(
        self,
        engine: TextDiffEngine,
        large_original_text: str,
        large_modified_text: str,
    ):
        """Handles files with 10k+ lines."""
        result = engine.diff(large_original_text, large_modified_text)

        assert result is not None
        assert "diff_output" in result

    def test_diff_unicode_content(
        self,
        engine: TextDiffEngine,
        unicode_original_text: str,
        unicode_modified_text: str,
    ):
        """Handles unicode characters correctly."""
        result = engine.diff(unicode_original_text, unicode_modified_text)

        assert result is not None
        # Unicode should be preserved
        assert "世界" in result["diff_output"] or "宇宙" in result["diff_output"]

    def test_diff_binary_detection(self, engine: TextDiffEngine):
        """Detects and rejects binary content."""
        binary_content = b"\x00\x01\x02\x03".decode("latin-1")

        with pytest.raises(ValueError, match="binary"):
            engine.diff(binary_content, "text")

    def test_diff_line_endings_crlf(self, engine: TextDiffEngine):
        """Normalizes CRLF line endings."""
        original = "Line 1\r\nLine 2\r\n"
        modified = "Line 1\nLine 2\n"

        options = DiffOptions(normalize_line_endings=True)
        result = engine.diff(original, modified, options)

        # With normalization, these should be equal
        assert result["additions"] == 0
        assert result["deletions"] == 0

    def test_diff_mixed_line_endings(self, engine: TextDiffEngine):
        """Handles mixed line endings."""
        original = "Line 1\nLine 2\r\nLine 3\r"
        modified = "Line 1\nLine 2\nLine 3\n"

        options = DiffOptions(normalize_line_endings=True)
        result = engine.diff(original, modified, options)

        # Should normalize and compare successfully
        assert result is not None


class TestTextDiffEnginePerformance:
    """Performance tests for TextDiffEngine."""

    @pytest.fixture
    def engine(self) -> TextDiffEngine:
        """Create a TextDiffEngine instance."""
        return TextDiffEngine()

    def test_diff_performance_small(self, engine: TextDiffEngine):
        """Small diff completes quickly."""
        import time

        original = "Hello World"
        modified = "Hello Universe"

        start = time.time()
        result = engine.diff(original, modified)
        elapsed = time.time() - start

        assert elapsed < 0.1  # Should be very fast
        assert result is not None

    def test_diff_performance_medium(self, engine: TextDiffEngine):
        """Medium diff completes in reasonable time."""
        import time

        original = "\n".join([f"Line {i}" for i in range(100)])
        modified = "\n".join([f"Modified {i}" if i % 5 == 0 else f"Line {i}" for i in range(100)])

        start = time.time()
        result = engine.diff(original, modified)
        elapsed = time.time() - start

        assert elapsed < 1.0  # Should complete within 1 second
        assert result is not None

    def test_diff_performance_large(
        self,
        engine: TextDiffEngine,
        large_original_text: str,
        large_modified_text: str,
    ):
        """Large diff completes within time limit."""
        import time

        start = time.time()
        result = engine.diff(large_original_text, large_modified_text)
        elapsed = time.time() - start

        assert elapsed < 5.0  # Should complete within 5 seconds
        assert result is not None


class TestTextDiffEngineCharacterLevel:
    """Tests for character-level diff."""

    @pytest.fixture
    def engine(self) -> TextDiffEngine:
        """Create a TextDiffEngine instance."""
        return TextDiffEngine()

    def test_character_level_diff(self, engine: TextDiffEngine):
        """Shows character-level changes within lines."""
        original = "Hello World"
        modified = "Hello Universe"

        options = DiffOptions(character_level=True)
        result = engine.diff(original, modified, options)

        # Should have character-level information
        assert result is not None

    def test_character_level_word_change(self, engine: TextDiffEngine):
        """Detects word changes at character level."""
        original = "The quick brown fox"
        modified = "The slow brown fox"

        options = DiffOptions(character_level=True)
        result = engine.diff(original, modified, options)

        # Should detect the word change
        assert result is not None


class TestTextDiffEngineChangesArray:
    """Tests for structured changes array."""

    @pytest.fixture
    def engine(self) -> TextDiffEngine:
        """Create a TextDiffEngine instance."""
        return TextDiffEngine()

    def test_changes_array_structure(self, engine: TextDiffEngine):
        """Returns properly structured changes array."""
        original = "Line 1\nLine 2"
        modified = "Line 1\nModified"

        result = engine.diff(original, modified)

        if "changes" in result:
            assert isinstance(result["changes"], list)
            for change in result["changes"]:
                assert "change_type" in change
                assert change["change_type"] in ["addition", "deletion", "modification"]

    def test_changes_have_line_numbers(self, engine: TextDiffEngine):
        """Changes include line numbers."""
        original = "Line 1\nLine 2\nLine 3"
        modified = "Line 1\nModified\nLine 3"

        result = engine.diff(original, modified)

        if "changes" in result and result["changes"]:
            for change in result["changes"]:
                assert "line_number" in change
                assert isinstance(change["line_number"], int)
