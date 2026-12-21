"""Tests for structured output schema, validation, and helpers.

Covers OutputSection, StructuredOutput, extract_json_from_llm_response(),
validate_structured_output(), and wrap_as_text_section().
"""

import json

import pytest

from app.features.agents.core.structured_output import (
    REQUIRED_DATA_KEYS,
    SECTION_TYPES,
    OutputSection,
    StructuredOutput,
    extract_json_from_llm_response,
    validate_structured_output,
    wrap_as_text_section,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def valid_header_section() -> dict:
    return {
        "id": "section_1",
        "type": "header",
        "title": "Patient Overview",
        "order": 1,
        "data": {"content": "Jane Doe is a 38-year-old female.", "severity": "low"},
    }


@pytest.fixture
def valid_table_section() -> dict:
    return {
        "id": "section_2",
        "type": "table",
        "title": "Medication Summary",
        "order": 2,
        "data": {
            "headers": ["Drug", "Dosage", "Frequency"],
            "rows": [["Amoxicillin", "500mg", "TID"]],
            "footer": "1 medication",
        },
    }


@pytest.fixture
def valid_structured_output(valid_header_section, valid_table_section) -> dict:
    return {
        "title": "Patient Summary",
        "subtitle": "Jane Doe - MRN 12345",
        "vertical": "healthcare",
        "template_name": "patient_summary",
        "generated_at": "2026-02-11T10:30:00Z",
        "sections": [valid_header_section, valid_table_section],
        "metadata": {"llm_model": "llama-3.3-70b"},
    }


# ---------------------------------------------------------------------------
# TestOutputSection
# ---------------------------------------------------------------------------


class TestOutputSection:
    """Tests for the OutputSection Pydantic model."""

    def test_valid_header_section_parses(self, valid_header_section: dict) -> None:
        section = OutputSection.model_validate(valid_header_section)
        assert section.type == "header"
        assert section.order == 1
        assert section.data["content"] == "Jane Doe is a 38-year-old female."

    def test_valid_table_section_parses(self, valid_table_section: dict) -> None:
        section = OutputSection.model_validate(valid_table_section)
        assert section.type == "table"
        assert section.data["headers"] == ["Drug", "Dosage", "Frequency"]

    @pytest.mark.parametrize("section_type", list(SECTION_TYPES))
    def test_all_known_types_accepted(self, section_type: str) -> None:
        """Every known section type should parse without warnings."""
        section = OutputSection.model_validate({
            "id": "s1",
            "type": section_type,
            "title": "Test",
            "order": 1,
            "data": {"content": "test"},
        })
        assert section.type == section_type

    def test_unknown_type_accepted_with_warning(self) -> None:
        """Unknown types should still parse (frontend falls back to text)."""
        section = OutputSection.model_validate({
            "id": "s1",
            "type": "custom_widget",
            "title": "Test",
            "order": 1,
            "data": {},
        })
        assert section.type == "custom_widget"

    def test_missing_required_data_keys_warns_but_accepts(self) -> None:
        """Missing required data keys for a known type should warn but not reject."""
        # table requires headers + rows, but we only provide headers
        section = OutputSection.model_validate({
            "id": "s1",
            "type": "table",
            "title": "Test",
            "order": 1,
            "data": {"headers": ["A"]},
        })
        assert section.data == {"headers": ["A"]}

    def test_extra_data_keys_accepted(self) -> None:
        """Extra keys in data should be accepted without error."""
        section = OutputSection.model_validate({
            "id": "s1",
            "type": "header",
            "title": "Test",
            "order": 1,
            "data": {"content": "text", "extra_field": True},
        })
        assert section.data["extra_field"] is True


# ---------------------------------------------------------------------------
# TestStructuredOutput
# ---------------------------------------------------------------------------


class TestStructuredOutput:
    """Tests for the StructuredOutput top-level model."""

    def test_valid_output_parses(self, valid_structured_output: dict) -> None:
        output = StructuredOutput.model_validate(valid_structured_output)
        assert output.title == "Patient Summary"
        assert len(output.sections) == 2
        assert output.sections[0].type == "header"
        assert output.sections[1].type == "table"

    def test_missing_title_raises(self, valid_structured_output: dict) -> None:
        del valid_structured_output["title"]
        with pytest.raises(Exception):
            StructuredOutput.model_validate(valid_structured_output)

    def test_empty_sections_raises(self, valid_structured_output: dict) -> None:
        valid_structured_output["sections"] = []
        with pytest.raises(Exception):
            StructuredOutput.model_validate(valid_structured_output)

    def test_subtitle_optional(self, valid_structured_output: dict) -> None:
        valid_structured_output["subtitle"] = None
        output = StructuredOutput.model_validate(valid_structured_output)
        assert output.subtitle is None

    def test_metadata_optional(self, valid_structured_output: dict) -> None:
        del valid_structured_output["metadata"]
        output = StructuredOutput.model_validate(valid_structured_output)
        assert output.metadata == {}

    def test_generated_at_default(self, valid_structured_output: dict) -> None:
        del valid_structured_output["generated_at"]
        output = StructuredOutput.model_validate(valid_structured_output)
        assert output.generated_at  # should have a default timestamp


# ---------------------------------------------------------------------------
# TestExtractJsonFromLlmResponse
# ---------------------------------------------------------------------------


class TestExtractJsonFromLlmResponse:
    """Tests for extract_json_from_llm_response()."""

    def test_clean_json_extracted(self) -> None:
        raw = '{"title": "Test", "sections": []}'
        result = extract_json_from_llm_response(raw)
        assert result is not None
        assert json.loads(result)["title"] == "Test"

    def test_fenced_json_extracted(self) -> None:
        raw = '```json\n{"title": "Test"}\n```'
        result = extract_json_from_llm_response(raw)
        assert result is not None
        assert json.loads(result)["title"] == "Test"

    def test_fenced_no_language_extracted(self) -> None:
        raw = '```\n{"title": "Test"}\n```'
        result = extract_json_from_llm_response(raw)
        assert result is not None
        assert json.loads(result)["title"] == "Test"

    def test_preamble_text_extracted(self) -> None:
        raw = 'Here is the structured output:\n\n{"title": "Test", "value": "hello"}'
        result = extract_json_from_llm_response(raw)
        assert result is not None
        parsed = json.loads(result)
        assert parsed["title"] == "Test"

    def test_preamble_with_array_extracts_array(self) -> None:
        """Arrays are prioritized over objects (structured section outputs)."""
        raw = 'Here is the structured output:\n\n{"title": "Test", "sections": [{"id": "s1"}]}'
        result = extract_json_from_llm_response(raw)
        assert result is not None
        parsed = json.loads(result)
        # Array extraction takes priority — extracts [{"id": "s1"}]
        assert isinstance(parsed, list)
        assert parsed[0]["id"] == "s1"

    def test_empty_string_returns_none(self) -> None:
        assert extract_json_from_llm_response("") is None

    def test_whitespace_only_returns_none(self) -> None:
        assert extract_json_from_llm_response("   \n  ") is None

    def test_no_json_returns_none(self) -> None:
        assert extract_json_from_llm_response("Just plain text with no JSON") is None

    def test_invalid_json_returns_none(self) -> None:
        assert extract_json_from_llm_response("{broken json: !!!}") is None


# ---------------------------------------------------------------------------
# TestValidateStructuredOutput
# ---------------------------------------------------------------------------


class TestValidateStructuredOutput:
    """Tests for validate_structured_output()."""

    def test_valid_json_returns_structured_output(
        self, valid_structured_output: dict
    ) -> None:
        raw_json = json.dumps(valid_structured_output)
        result = validate_structured_output(raw_json)
        assert result is not None
        assert result.title == "Patient Summary"
        assert len(result.sections) == 2

    def test_invalid_json_returns_none(self) -> None:
        assert validate_structured_output("{broken}") is None

    def test_missing_required_field_returns_none(self) -> None:
        raw = json.dumps({"subtitle": "no title or sections"})
        assert validate_structured_output(raw) is None

    def test_extra_fields_accepted(self, valid_structured_output: dict) -> None:
        valid_structured_output["extra_field"] = "should not break"
        raw_json = json.dumps(valid_structured_output)
        result = validate_structured_output(raw_json)
        assert result is not None


# ---------------------------------------------------------------------------
# TestWrapAsTextSection
# ---------------------------------------------------------------------------


class TestWrapAsTextSection:
    """Tests for wrap_as_text_section() graceful degradation."""

    def test_wraps_content_in_text_section(self) -> None:
        result = wrap_as_text_section("# Hello\n\nSome markdown", "test", "general")
        assert result["title"] == "Test"
        assert result["vertical"] == "general"
        assert len(result["sections"]) == 1
        assert result["sections"][0]["type"] == "text"
        assert result["sections"][0]["data"]["content"] == "# Hello\n\nSome markdown"

    def test_fallback_metadata_present(self) -> None:
        result = wrap_as_text_section("content", "template_name", "vertical")
        assert result["metadata"]["fallback"] is True

    def test_empty_template_name_uses_default_title(self) -> None:
        result = wrap_as_text_section("content", "", "")
        assert result["title"] == "Generated Output"

    def test_underscore_template_name_converted_to_title(self) -> None:
        result = wrap_as_text_section("content", "patient_summary", "healthcare")
        assert result["title"] == "Patient Summary"


# ---------------------------------------------------------------------------
# TestChartSectionTypes
# ---------------------------------------------------------------------------


class TestChartSectionTypes:
    """Tests for chart_bar, chart_pie, chart_line section types."""

    def test_chart_bar_in_section_types(self) -> None:
        assert "chart_bar" in SECTION_TYPES

    def test_chart_pie_in_section_types(self) -> None:
        assert "chart_pie" in SECTION_TYPES

    def test_chart_line_in_section_types(self) -> None:
        assert "chart_line" in SECTION_TYPES

    def test_chart_bar_required_keys(self) -> None:
        assert REQUIRED_DATA_KEYS["chart_bar"] == ["series"]

    def test_chart_pie_required_keys(self) -> None:
        assert REQUIRED_DATA_KEYS["chart_pie"] == ["slices"]

    def test_chart_line_required_keys(self) -> None:
        assert REQUIRED_DATA_KEYS["chart_line"] == ["series"]

    def test_chart_bar_valid_section_parses(self) -> None:
        section = OutputSection.model_validate({
            "id": "s1",
            "type": "chart_bar",
            "title": "Revenue by Quarter",
            "order": 1,
            "data": {
                "series": [{"name": "Q1", "value": 120}, {"name": "Q2", "value": 180}],
                "x_label": "Quarter",
                "y_label": "Revenue ($)",
            },
        })
        assert section.type == "chart_bar"
        assert len(section.data["series"]) == 2

    def test_chart_pie_valid_section_parses(self) -> None:
        section = OutputSection.model_validate({
            "id": "s1",
            "type": "chart_pie",
            "title": "Market Share",
            "order": 1,
            "data": {
                "slices": [{"name": "A", "value": 60}, {"name": "B", "value": 40}],
                "show_legend": True,
                "donut": False,
            },
        })
        assert section.type == "chart_pie"
        assert len(section.data["slices"]) == 2

    def test_chart_line_valid_section_parses(self) -> None:
        section = OutputSection.model_validate({
            "id": "s1",
            "type": "chart_line",
            "title": "Monthly Revenue",
            "order": 1,
            "data": {
                "series": [{"x": "Jan", "y": 100}, {"x": "Feb", "y": 150}],
                "lines": [{"dataKey": "y", "name": "Revenue", "color": "#10B981"}],
                "x_label": "Month",
                "y_label": "Amount",
            },
        })
        assert section.type == "chart_line"
        assert len(section.data["series"]) == 2
        assert section.data["lines"][0]["dataKey"] == "y"

    def test_chart_bar_missing_series_warns_but_accepts(self) -> None:
        """Missing required key should warn but not reject."""
        section = OutputSection.model_validate({
            "id": "s1",
            "type": "chart_bar",
            "title": "Test",
            "order": 1,
            "data": {"x_label": "X"},
        })
        assert "series" not in section.data

    def test_chart_types_in_full_structured_output(self) -> None:
        output = StructuredOutput.model_validate({
            "title": "Dashboard",
            "sections": [
                {
                    "id": "s1", "type": "chart_bar", "title": "Bar", "order": 1,
                    "data": {"series": [{"name": "A", "value": 10}]},
                },
                {
                    "id": "s2", "type": "chart_pie", "title": "Pie", "order": 2,
                    "data": {"slices": [{"name": "A", "value": 50}]},
                },
                {
                    "id": "s3", "type": "chart_line", "title": "Line", "order": 3,
                    "data": {"series": [{"x": "Jan", "y": 10}]},
                },
            ],
        })
        assert len(output.sections) == 3
        assert [s.type for s in output.sections] == ["chart_bar", "chart_pie", "chart_line"]
