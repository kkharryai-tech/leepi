"""Tests for OutputGeneratorAgent deterministic section assembly from blueprint.

Covers _assemble_from_blueprint(), _resolve_state_path(), _build_section_from_data(),
and _generate_llm_sections() — the core of the deterministic section assembly system.

TDD: RED phase — these tests define expected behavior before implementation.
"""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.features.agents.core.generator import OutputGeneratorAgent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_llm() -> AsyncMock:
    """Mock LLM provider with generate() method."""
    llm = AsyncMock()
    llm.generate = AsyncMock()
    return llm


@pytest.fixture
def mock_template_renderer() -> MagicMock:
    """Mock Jinja2 template renderer."""
    renderer = MagicMock()
    renderer.render = MagicMock(return_value="Rendered prompt text")
    return renderer


@pytest.fixture
def mock_circuit_breaker() -> MagicMock:
    """Mock circuit breaker (closed state)."""
    cb = MagicMock()
    cb.is_open = False
    cb.record_success = MagicMock()
    cb.record_failure = MagicMock()
    return cb


@pytest.fixture
def generator(mock_llm, mock_template_renderer, mock_circuit_breaker) -> OutputGeneratorAgent:
    """OutputGeneratorAgent instance with mocked dependencies."""
    return OutputGeneratorAgent(
        llm_provider=mock_llm,
        template_renderer=mock_template_renderer,
        circuit_breaker=mock_circuit_breaker,
    )


# ---------------------------------------------------------------------------
# Test _resolve_state_path
# ---------------------------------------------------------------------------


class TestResolveStatePath:
    """Tests for resolving dot-path references into workflow state."""

    def test_single_level_key(self, generator):
        """Resolve a top-level state key."""
        state = {"extract_invoice": {"structured_data": {"total_due": 825.0}}}
        result = generator._resolve_state_path(state, "extract_invoice.total_due")
        assert result == 825.0

    def test_nested_object(self, generator):
        """Resolve a nested object from extractor output."""
        state = {
            "extract_invoice": {
                "structured_data": {
                    "vendor": {"name": "Acme", "address": "123 Main St"},
                },
            },
        }
        result = generator._resolve_state_path(state, "extract_invoice.vendor")
        assert result == {"name": "Acme", "address": "123 Main St"}

    def test_array_field(self, generator):
        """Resolve an array field from extractor output."""
        state = {
            "extract_lab": {
                "structured_data": {
                    "lab_results": [
                        {"test_name": "WBC", "value": "11.2"},
                        {"test_name": "RBC", "value": "4.5"},
                    ],
                },
            },
        }
        result = generator._resolve_state_path(state, "extract_lab.lab_results")
        assert len(result) == 2
        assert result[0]["test_name"] == "WBC"

    def test_missing_step(self, generator):
        """Return None when the step key doesn't exist in state."""
        state = {"some_other_step": {"data": "value"}}
        result = generator._resolve_state_path(state, "extract_invoice.total")
        assert result is None

    def test_missing_field(self, generator):
        """Return None when the field path doesn't exist."""
        state = {"extract_invoice": {"structured_data": {"vendor": "Acme"}}}
        result = generator._resolve_state_path(state, "extract_invoice.nonexistent")
        assert result is None

    def test_step_level_with_fields_filter(self, generator):
        """Resolve step-level with fields filter (returns filtered dict)."""
        state = {
            "extract_invoice": {
                "structured_data": {
                    "invoice_number": "INV-001",
                    "date": "2025-01-15",
                    "total_due": 825.0,
                    "vendor": {"name": "Acme"},
                },
            },
        }
        # When source is just the step name (no dot), return the full structured_data
        result = generator._resolve_state_path(state, "extract_invoice")
        assert "invoice_number" in result
        assert "total_due" in result

    def test_promoted_structured_data(self, generator):
        """structured_data fields are promoted to step level (matching _build_variables)."""
        state = {
            "extract_invoice": {
                "entities": [],
                "structured_data": {"total_due": 825.0, "vendor": "Acme"},
            },
        }
        # _resolve_state_path should look in structured_data when field not at top level
        result = generator._resolve_state_path(state, "extract_invoice.total_due")
        assert result == 825.0


# ---------------------------------------------------------------------------
# Test _build_section_from_data
# ---------------------------------------------------------------------------


class TestBuildSectionFromData:
    """Tests for converting raw data to typed section format."""

    def test_dict_to_key_value(self, generator):
        """Convert a dict to key_value section."""
        data = {"name": "John Doe", "dob": "1990-01-15", "mrn": "12345"}
        section = generator._build_section_from_data(
            "section_1", "key_value", "Patient Info", 1, data, {}
        )
        assert section["type"] == "key_value"
        assert section["id"] == "section_1"
        assert section["order"] == 1
        assert "items" in section["data"]
        items = section["data"]["items"]
        assert len(items) == 3
        labels = [item["label"] for item in items]
        assert "name" in labels or "Name" in labels

    def test_list_of_dicts_to_table(self, generator):
        """Convert a list of dicts to table section."""
        data = [
            {"description": "Widget A", "quantity": 10, "total": 250},
            {"description": "Widget B", "quantity": 5, "total": 125},
        ]
        section = generator._build_section_from_data(
            "section_2", "table", "Line Items", 2, data, {}
        )
        assert section["type"] == "table"
        assert "headers" in section["data"]
        assert "rows" in section["data"]
        assert len(section["data"]["rows"]) == 2

    def test_scalar_to_metric(self, generator):
        """Convert a scalar value to metric section."""
        section = generator._build_section_from_data(
            "section_3", "metric", "Total Due", 3, 825.0, {"label": "Amount Due"}
        )
        assert section["type"] == "metric"
        assert section["data"]["value"] == "825.0"
        assert section["data"]["label"] == "Amount Due"

    def test_list_of_strings_to_list(self, generator):
        """Convert a list of strings to list section."""
        data = ["Penicillin", "Sulfa drugs", "Latex"]
        section = generator._build_section_from_data(
            "section_4", "list", "Allergies", 4, data, {}
        )
        assert section["type"] == "list"
        assert section["data"]["style"] == "unordered"
        assert len(section["data"]["items"]) == 3

    def test_string_to_text(self, generator):
        """Convert a string to text section."""
        data = "Patient presents with chronic fatigue and joint pain."
        section = generator._build_section_from_data(
            "section_5", "text", "Assessment", 5, data, {}
        )
        assert section["type"] == "text"
        assert section["data"]["content"] == data

    def test_none_returns_none(self, generator):
        """Return None when data is None."""
        result = generator._build_section_from_data(
            "section_6", "table", "Missing", 6, None, {}
        )
        assert result is None

    def test_empty_list_returns_none(self, generator):
        """Return None when data is an empty list."""
        result = generator._build_section_from_data(
            "section_7", "table", "Empty", 7, [], {}
        )
        assert result is None

    def test_dict_with_fields_filter(self, generator):
        """Filter dict fields when 'fields' is specified in blueprint entry."""
        data = {
            "name": "John",
            "dob": "1990-01-15",
            "mrn": "12345",
            "insurance": "Blue Cross",
            "extra_field": "should_be_excluded",
        }
        entry = {"fields": ["name", "dob", "mrn"]}
        section = generator._build_section_from_data(
            "section_8", "key_value", "Info", 8, data, entry
        )
        items = section["data"]["items"]
        labels = [item["label"] for item in items]
        assert len(items) == 3
        assert "extra_field" not in labels

    def test_list_of_strings_to_checklist(self, generator):
        """Convert a list of strings to checklist section (all pending)."""
        data = ["Valid ID", "Proof of income", "Credit check"]
        section = generator._build_section_from_data(
            "section_9", "checklist", "Requirements", 9, data, {}
        )
        assert section["type"] == "checklist"
        assert "items" in section["data"]
        assert len(section["data"]["items"]) == 3

    def test_list_of_dicts_to_chart_pie(self, generator):
        """Convert list of dicts to chart_pie section."""
        data = [
            {"name": "Housing", "total_amount": 2000},
            {"name": "Food", "total_amount": 800},
        ]
        section = generator._build_section_from_data(
            "section_10", "chart_pie", "Spending", 10, data, {}
        )
        assert section["type"] == "chart_pie"
        assert "slices" in section["data"]

    def test_list_of_dicts_to_chart_bar(self, generator):
        """Convert list of dicts to chart_bar section."""
        data = [
            {"name": "Q1", "value": 120},
            {"name": "Q2", "value": 180},
        ]
        section = generator._build_section_from_data(
            "section_11", "chart_bar", "Revenue", 11, data, {}
        )
        assert section["type"] == "chart_bar"
        assert "series" in section["data"]


# ---------------------------------------------------------------------------
# Test _assemble_from_blueprint (integration)
# ---------------------------------------------------------------------------


class TestAssembleFromBlueprint:
    """Tests for the full blueprint assembly pipeline."""

    @pytest.mark.asyncio
    async def test_deterministic_sections_only(self, generator, mock_llm):
        """Blueprint with no LLM sections produces output without LLM call."""
        blueprint = [
            {"type": "key_value", "source": "extract_invoice.vendor", "title": "Vendor"},
            {"type": "metric", "source": "extract_invoice.total_due", "title": "Total", "label": "Due"},
        ]
        state = {
            "extract_invoice": {
                "structured_data": {
                    "vendor": {"name": "Acme", "address": "123 Main"},
                    "total_due": 825.0,
                },
            },
        }
        result = await generator._assemble_from_blueprint(
            blueprint, state, "rendered prompt", "payment_summary", "personal",
            use_rag=False,
        )
        assert result["format"] == "structured_json"
        sections = result["structured_sections"]
        types = [s["type"] for s in sections]
        assert "key_value" in types
        assert "metric" in types
        # No LLM call should have been made
        mock_llm.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_mixed_deterministic_and_llm(self, generator, mock_llm):
        """Blueprint with both deterministic and LLM sections calls LLM for narrative."""
        # Setup LLM to return sections JSON
        llm_sections_response = MagicMock()
        llm_sections_response.content = json.dumps([
            {
                "id": "section_1", "type": "header", "title": "Summary", "order": 1,
                "data": {"content": "Invoice summary report", "severity": None},
            },
        ])
        mock_llm.generate = AsyncMock(return_value=llm_sections_response)

        blueprint = [
            {"type": "header", "source": "llm", "title": "Summary"},
            {"type": "table", "source": "extract_invoice.line_items", "title": "Items"},
        ]
        state = {
            "extract_invoice": {
                "structured_data": {
                    "line_items": [
                        {"description": "Widget", "qty": 10, "total": 250},
                    ],
                },
            },
        }
        result = await generator._assemble_from_blueprint(
            blueprint, state, "rendered prompt", "payment_summary", "personal",
            use_rag=False,
        )
        sections = result["structured_sections"]
        types = [s["type"] for s in sections]
        assert "header" in types
        assert "table" in types
        # LLM should have been called for the header
        mock_llm.generate.assert_called_once()

    @pytest.mark.asyncio
    async def test_sections_ordered_correctly(self, generator, mock_llm):
        """Sections are ordered by blueprint position."""
        blueprint = [
            {"type": "metric", "source": "extract.value_a", "title": "A"},
            {"type": "metric", "source": "extract.value_b", "title": "B"},
            {"type": "metric", "source": "extract.value_c", "title": "C"},
        ]
        state = {
            "extract": {
                "structured_data": {
                    "value_a": 100, "value_b": 200, "value_c": 300,
                },
            },
        }
        result = await generator._assemble_from_blueprint(
            blueprint, state, "", "test", "", use_rag=False,
        )
        sections = result["structured_sections"]
        orders = [s["order"] for s in sections]
        assert orders == [1, 2, 3]

    @pytest.mark.asyncio
    async def test_missing_data_skips_section(self, generator, mock_llm):
        """When extractor data is missing, that section is skipped (not error)."""
        blueprint = [
            {"type": "table", "source": "extract_invoice.line_items", "title": "Items"},
            {"type": "metric", "source": "extract_invoice.total_due", "title": "Total", "label": "Due"},
        ]
        state = {
            "extract_invoice": {
                "structured_data": {
                    "total_due": 500.0,
                    # line_items is missing
                },
            },
        }
        result = await generator._assemble_from_blueprint(
            blueprint, state, "", "test", "", use_rag=False,
        )
        sections = result["structured_sections"]
        types = [s["type"] for s in sections]
        assert "metric" in types
        assert "table" not in types  # Skipped because data was None

    @pytest.mark.asyncio
    async def test_llm_failure_still_returns_deterministic(self, generator, mock_llm):
        """When LLM fails, deterministic sections are still returned."""
        mock_llm.generate = AsyncMock(side_effect=Exception("LLM timeout"))

        blueprint = [
            {"type": "header", "source": "llm", "title": "Summary"},
            {"type": "metric", "source": "extract.total", "title": "Total", "label": "Sum"},
        ]
        state = {"extract": {"structured_data": {"total": 42}}}

        result = await generator._assemble_from_blueprint(
            blueprint, state, "", "test", "", use_rag=False,
        )
        sections = result["structured_sections"]
        types = [s["type"] for s in sections]
        # Deterministic metric should survive
        assert "metric" in types
        # LLM header may or may not be present depending on error handling


# ---------------------------------------------------------------------------
# Test _generate_structured_json routes to blueprint when present
# ---------------------------------------------------------------------------


class TestStructuredJsonBlueprintRouting:
    """Tests that _generate_structured_json uses blueprint when config has it."""

    @pytest.mark.asyncio
    async def test_uses_blueprint_when_present(self, generator, mock_llm, mock_template_renderer):
        """When config has section_blueprint, uses deterministic assembly."""
        # Setup state with extractor output
        generator._state = {
            "extract_invoice": {
                "structured_data": {
                    "total_due": 500.0,
                    "vendor": {"name": "Test Corp"},
                },
            },
        }
        generator._config = {
            "document_id": "doc-1",
            "template": "payment_summary",
            "format": "structured_json",
            "section_blueprint": [
                {"type": "key_value", "source": "extract_invoice.vendor", "title": "Vendor"},
                {"type": "metric", "source": "extract_invoice.total_due", "title": "Total", "label": "Due"},
            ],
        }

        result = await generator._execute_impl(
            config=generator._config,
            state=generator._state,
            org_id="org-1",
        )
        assert result["format"] == "structured_json"
        sections = result["structured_sections"]
        types = [s["type"] for s in sections]
        assert "key_value" in types
        assert "metric" in types

    @pytest.mark.asyncio
    async def test_falls_back_to_llm_without_blueprint(self, generator, mock_llm):
        """Without section_blueprint, falls back to full LLM generation."""
        llm_response = MagicMock()
        llm_response.content = json.dumps({
            "title": "Test",
            "sections": [
                {"id": "s1", "type": "text", "title": "Text", "order": 1,
                 "data": {"content": "Hello"}},
            ],
            "metadata": {},
        })
        mock_llm.generate = AsyncMock(return_value=llm_response)

        result = await generator._generate_structured_json(
            "rendered prompt", "test_template", "personal", use_rag=False,
        )
        assert result["format"] == "structured_json"
        # LLM should have been called (full generation path)
        mock_llm.generate.assert_called()
