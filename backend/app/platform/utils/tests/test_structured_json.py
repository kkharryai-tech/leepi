"""Tests for platform/utils/structured_json.py — pure JSON extraction utilities."""

import json
import pytest

from app.platform.utils.structured_json import (
    extract_json_from_llm_response,
    parse_sections_from_json,
    wrap_as_text_section,
)


class TestExtractJsonFromLlmResponse:
    """Tests for extract_json_from_llm_response()."""

    def test_clean_json_object(self):
        raw = '{"sections": [{"type": "table"}]}'
        result = extract_json_from_llm_response(raw)
        assert result == raw

    def test_clean_json_array(self):
        raw = '[{"type": "table"}, {"type": "metric"}]'
        result = extract_json_from_llm_response(raw)
        assert result == raw

    def test_markdown_fenced_json(self):
        raw = 'Here is the output:\n```json\n{"key": "value"}\n```\nDone.'
        result = extract_json_from_llm_response(raw)
        assert result is not None
        parsed = json.loads(result)
        assert parsed["key"] == "value"

    def test_markdown_fenced_no_lang(self):
        raw = '```\n[{"type": "list"}]\n```'
        result = extract_json_from_llm_response(raw)
        assert result is not None
        parsed = json.loads(result)
        assert parsed[0]["type"] == "list"

    def test_preamble_text_with_json_object(self):
        raw = 'I generated the following:\n\n{"key": "value", "count": 3}'
        result = extract_json_from_llm_response(raw)
        assert result is not None
        parsed = json.loads(result)
        assert parsed["key"] == "value"

    def test_preamble_text_with_json_array(self):
        raw = 'Sure! Here are the sections:\n[{"type": "table"}]'
        result = extract_json_from_llm_response(raw)
        assert result is not None
        parsed = json.loads(result)
        assert parsed[0]["type"] == "table"

    def test_invalid_json_returns_none(self):
        assert extract_json_from_llm_response("This is not JSON at all") is None

    def test_empty_string_returns_none(self):
        assert extract_json_from_llm_response("") is None

    def test_none_returns_none(self):
        assert extract_json_from_llm_response(None) is None

    def test_whitespace_only_returns_none(self):
        assert extract_json_from_llm_response("   \n\t  ") is None

    def test_malformed_json_returns_none(self):
        assert extract_json_from_llm_response('{"key": "value"') is None


class TestParseSectionsFromJson:
    """Tests for parse_sections_from_json()."""

    def test_array_of_sections(self):
        raw = json.dumps([{"type": "table", "id": "s1"}, {"type": "metric", "id": "s2"}])
        result = parse_sections_from_json(raw)
        assert result is not None
        assert len(result) == 2
        assert result[0]["type"] == "table"

    def test_object_with_sections_key(self):
        raw = json.dumps({"title": "Report", "sections": [{"type": "list"}]})
        result = parse_sections_from_json(raw)
        assert result is not None
        assert len(result) == 1
        assert result[0]["type"] == "list"

    def test_invalid_json_returns_none(self):
        assert parse_sections_from_json("not json") is None

    def test_unexpected_format_returns_none(self):
        assert parse_sections_from_json(json.dumps({"no_sections": True})) is None

    def test_empty_sections_array(self):
        raw = json.dumps({"sections": []})
        result = parse_sections_from_json(raw)
        assert result == []


class TestWrapAsTextSection:
    """Tests for wrap_as_text_section()."""

    def test_wraps_markdown_content(self):
        result = wrap_as_text_section("# Hello\nSome **bold** text")
        assert len(result) == 1
        section = result[0]
        assert section["type"] == "text"
        assert section["id"] == "section_1"
        assert section["title"] == "Summary"
        assert section["order"] == 1
        assert section["data"]["content"] == "# Hello\nSome **bold** text"

    def test_wraps_empty_string(self):
        result = wrap_as_text_section("")
        assert len(result) == 1
        assert result[0]["data"]["content"] == ""
