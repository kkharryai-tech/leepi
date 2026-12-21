"""
Tests for StructuredDiffEngine.

Tests written BEFORE implementation following TDD.
"""

import pytest
import json

from app.features.diff.engines.structured_diff import StructuredDiffEngine


class TestStructuredDiffEngineJSON:
    """Tests for JSON diff functionality."""

    @pytest.fixture
    def engine(self) -> StructuredDiffEngine:
        """Create a StructuredDiffEngine instance."""
        return StructuredDiffEngine()

    def test_json_identical(self, engine: StructuredDiffEngine):
        """No changes for identical JSON."""
        json_data = '{"name": "John", "age": 30}'
        result = engine.diff(json_data, json_data, content_type="json")

        assert result["changes"] == []
        assert result["statistics"]["total_changes"] == 0

    def test_json_value_change(self, engine: StructuredDiffEngine):
        """Detects value changes in JSON."""
        original = '{"name": "John", "age": 30}'
        modified = '{"name": "John", "age": 31}'

        result = engine.diff(original, modified, content_type="json")

        assert len(result["changes"]) >= 1
        # Find the age change
        age_change = next((c for c in result["changes"] if "age" in c["path"]), None)
        assert age_change is not None
        assert age_change["old_value"] == 30
        assert age_change["new_value"] == 31

    def test_json_key_added(self, engine: StructuredDiffEngine):
        """Detects added keys in JSON."""
        original = '{"name": "John"}'
        modified = '{"name": "John", "age": 30}'

        result = engine.diff(original, modified, content_type="json")

        # Should have an addition
        added = [c for c in result["changes"] if c["change_type"] == "added"]
        assert len(added) >= 1

    def test_json_key_removed(self, engine: StructuredDiffEngine):
        """Detects removed keys in JSON."""
        original = '{"name": "John", "age": 30}'
        modified = '{"name": "John"}'

        result = engine.diff(original, modified, content_type="json")

        # Should have a removal
        removed = [c for c in result["changes"] if c["change_type"] == "removed"]
        assert len(removed) >= 1

    def test_json_nested_change(
        self,
        engine: StructuredDiffEngine,
        json_original: str,
        json_modified: str,
    ):
        """Detects changes in nested JSON structures."""
        result = engine.diff(json_original, json_modified, content_type="json")

        # Should detect multiple changes
        assert len(result["changes"]) > 0

    def test_json_array_change(self, engine: StructuredDiffEngine):
        """Detects array element changes."""
        original = '{"items": [1, 2, 3]}'
        modified = '{"items": [1, 2, 4]}'

        result = engine.diff(original, modified, content_type="json")

        # Should detect array change
        assert len(result["changes"]) >= 1

    def test_json_array_added_element(self, engine: StructuredDiffEngine):
        """Detects added array elements."""
        original = '{"items": [1, 2]}'
        modified = '{"items": [1, 2, 3]}'

        result = engine.diff(original, modified, content_type="json")

        # Should detect addition
        assert len(result["changes"]) >= 1

    def test_json_deep_nesting(self, engine: StructuredDiffEngine):
        """Handles deeply nested JSON."""
        original = '{"a": {"b": {"c": {"d": 1}}}}'
        modified = '{"a": {"b": {"c": {"d": 2}}}}'

        result = engine.diff(original, modified, content_type="json")

        # Should detect the deep change
        assert len(result["changes"]) >= 1
        # Path should reflect nesting
        change = result["changes"][0]
        assert "a" in change["path"] or "d" in change["path"]


class TestStructuredDiffEngineXML:
    """Tests for XML diff functionality."""

    @pytest.fixture
    def engine(self) -> StructuredDiffEngine:
        """Create a StructuredDiffEngine instance."""
        return StructuredDiffEngine()

    def test_xml_identical(self, engine: StructuredDiffEngine):
        """No changes for identical XML."""
        xml = "<root><name>John</name></root>"
        result = engine.diff(xml, xml, content_type="xml")

        assert result["changes"] == []

    def test_xml_text_change(self, engine: StructuredDiffEngine):
        """Detects text content changes in XML."""
        original = "<root><name>John</name></root>"
        modified = "<root><name>Jane</name></root>"

        result = engine.diff(original, modified, content_type="xml")

        assert len(result["changes"]) >= 1

    def test_xml_attribute_change(self, engine: StructuredDiffEngine):
        """Detects attribute changes in XML."""
        original = '<root id="1"><name>John</name></root>'
        modified = '<root id="2"><name>John</name></root>'

        result = engine.diff(original, modified, content_type="xml")

        assert len(result["changes"]) >= 1

    def test_xml_element_added(self, engine: StructuredDiffEngine):
        """Detects added elements in XML."""
        original = "<root><name>John</name></root>"
        modified = "<root><name>John</name><age>30</age></root>"

        result = engine.diff(original, modified, content_type="xml")

        added = [c for c in result["changes"] if c["change_type"] == "added"]
        assert len(added) >= 1


class TestStructuredDiffEngineErrors:
    """Tests for error handling."""

    @pytest.fixture
    def engine(self) -> StructuredDiffEngine:
        """Create a StructuredDiffEngine instance."""
        return StructuredDiffEngine()

    def test_invalid_json(self, engine: StructuredDiffEngine):
        """Raises error for invalid JSON."""
        with pytest.raises(ValueError, match="Invalid JSON"):
            engine.diff("not json", '{"valid": true}', content_type="json")

    def test_invalid_xml(self, engine: StructuredDiffEngine):
        """Raises error for invalid XML."""
        with pytest.raises(ValueError, match="Invalid XML"):
            engine.diff("not xml", "<valid/>", content_type="xml")

    def test_unsupported_content_type(self, engine: StructuredDiffEngine):
        """Raises error for unsupported content type."""
        with pytest.raises(ValueError, match="Unsupported content type"):
            engine.diff("data", "data", content_type="yaml")


class TestStructuredDiffEngineStatistics:
    """Tests for diff statistics."""

    @pytest.fixture
    def engine(self) -> StructuredDiffEngine:
        """Create a StructuredDiffEngine instance."""
        return StructuredDiffEngine()

    def test_statistics_accuracy(self, engine: StructuredDiffEngine):
        """Statistics accurately reflect changes."""
        original = '{"a": 1, "b": 2, "c": 3}'
        modified = '{"a": 1, "b": 5, "d": 4}'  # b changed, c removed, d added

        result = engine.diff(original, modified, content_type="json")

        stats = result["statistics"]
        # Should have at least 3 changes
        assert stats["total_changes"] >= 3

    def test_statistics_zero_for_identical(self, engine: StructuredDiffEngine):
        """Statistics are zero for identical content."""
        json_data = '{"name": "John"}'
        result = engine.diff(json_data, json_data, content_type="json")

        assert result["statistics"]["additions"] == 0
        assert result["statistics"]["deletions"] == 0
        assert result["statistics"]["modifications"] == 0
