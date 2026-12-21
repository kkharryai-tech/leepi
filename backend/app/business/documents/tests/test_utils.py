"""
Tests for document utility functions.
"""

import pytest
from app.business.documents.utils import flatten_metadata_json


class TestFlattenMetadataJson:
    """Tests for the flatten_metadata_json utility."""

    def test_none_returns_empty(self):
        assert flatten_metadata_json(None) == {}

    def test_empty_dict_returns_empty(self):
        assert flatten_metadata_json({}) == {}

    def test_simple_string_value(self):
        result = flatten_metadata_json({"language": "en"})
        assert result == {"meta_language": "en"}

    def test_simple_int_value(self):
        result = flatten_metadata_json({"pages": 5})
        assert result == {"meta_pages": 5}

    def test_simple_float_value(self):
        result = flatten_metadata_json({"score": 0.95})
        assert result == {"meta_score": 0.95}

    def test_simple_bool_value(self):
        result = flatten_metadata_json({"verified": True})
        assert result == {"meta_verified": True}

    def test_multiple_flat_keys(self):
        result = flatten_metadata_json({"language": "en", "author": "Jane"})
        assert result == {"meta_language": "en", "meta_author": "Jane"}

    def test_nested_dict_flattened(self):
        result = flatten_metadata_json({"stats": {"pages": 5}})
        assert result == {"meta_stats_pages": 5}

    def test_deeply_nested_dict(self):
        result = flatten_metadata_json(
            {"level1": {"level2": {"level3": "deep"}}}
        )
        # max_depth=2 by default: level1 (depth 0) -> level2 (depth 1) -> level3 (depth 2)
        assert "meta_level1_level2_level3" in result
        assert result["meta_level1_level2_level3"] == "deep"

    def test_beyond_max_depth_skipped(self):
        result = flatten_metadata_json(
            {"a": {"b": {"c": {"d": "too deep"}}}},
            max_depth=1,
        )
        # depth 0: a -> b (depth 1), but c is depth 2 which exceeds max_depth=1
        assert "meta_a_b_c_d" not in result
        assert "meta_a_b_c" not in result

    def test_list_of_strings_kept(self):
        result = flatten_metadata_json({"tags": ["finance", "Q4"]})
        assert result == {"meta_tags": ["finance", "Q4"]}

    def test_list_of_ints_kept(self):
        result = flatten_metadata_json({"page_numbers": [1, 2, 3]})
        assert result == {"meta_page_numbers": [1, 2, 3]}

    def test_list_of_mixed_primitives_kept(self):
        result = flatten_metadata_json({"values": [1, "two", 3.0, True]})
        assert result == {"meta_values": [1, "two", 3.0, True]}

    def test_list_with_non_primitives_skipped(self):
        result = flatten_metadata_json({"complex": [{"nested": True}]})
        assert "meta_complex" not in result

    def test_none_values_skipped(self):
        result = flatten_metadata_json({"key": None})
        assert result == {}

    def test_custom_prefix(self):
        result = flatten_metadata_json({"key": "val"}, prefix="custom_")
        assert result == {"custom_key": "val"}

    def test_empty_prefix(self):
        result = flatten_metadata_json({"key": "val"}, prefix="")
        assert result == {"key": "val"}

    def test_custom_max_depth(self):
        result = flatten_metadata_json(
            {"a": {"b": "val"}},
            max_depth=0,
        )
        # max_depth=0 means don't recurse into nested dicts
        assert result == {}

    def test_mixed_types_at_top_level(self):
        data = {
            "name": "doc.pdf",
            "pages": 10,
            "score": 0.85,
            "verified": False,
            "tags": ["a", "b"],
            "nested": {"key": "val"},
            "nothing": None,
        }
        result = flatten_metadata_json(data)
        assert result["meta_name"] == "doc.pdf"
        assert result["meta_pages"] == 10
        assert result["meta_score"] == 0.85
        assert result["meta_verified"] is False
        assert result["meta_tags"] == ["a", "b"]
        assert result["meta_nested_key"] == "val"
        assert "meta_nothing" not in result

    def test_empty_string_value_included(self):
        result = flatten_metadata_json({"key": ""})
        assert result == {"meta_key": ""}

    def test_zero_value_included(self):
        result = flatten_metadata_json({"count": 0})
        assert result == {"meta_count": 0}

    def test_false_value_included(self):
        result = flatten_metadata_json({"flag": False})
        assert result == {"meta_flag": False}

    def test_empty_list_kept(self):
        """Empty list has all elements as primitives (vacuously true)."""
        result = flatten_metadata_json({"items": []})
        assert result == {"meta_items": []}
