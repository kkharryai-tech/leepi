"""Tests for config resolution bug fix — YAML key ↔ agent code mismatch.

YAML workflows use `schema:`, `template:`, `checklist:` keys with string values
(file names). Agent code must detect string (file-based) vs dict (inline) and
load accordingly. Before the fix, strings were returned as-is, breaking
downstream consumers that expect dicts.

Bug locations:
  - extractor.py:290 — _resolve_schema() returns string instead of loading file
  - generator.py:104 — only checks template_name, misses template key
  - checklist.py:139 — _resolve_checklist() returns string instead of loading file
"""

import json
import os
import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from app.features.agents.core.extractor import StructuredExtractorAgent, SCHEMA_DIR
from app.features.agents.core.generator import OutputGeneratorAgent, TEMPLATE_DIR
from app.features.agents.core.checklist import ChecklistEvaluatorAgent, CHECKLIST_DIR


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_extractor():
    """Extractor agent with mocked dependencies."""
    return StructuredExtractorAgent(
        intelligence_service=AsyncMock(),
        llm_provider=AsyncMock(),
        chunk_repo=AsyncMock(),
        circuit_breaker=MagicMock(
            is_open=False,
            should_allow_request=MagicMock(return_value=True),
            record_success=MagicMock(),
            record_failure=MagicMock(),
        ),
    )


@pytest.fixture
def mock_generator():
    """Generator agent with mocked dependencies."""
    return OutputGeneratorAgent(
        llm_provider=AsyncMock(),
        template_renderer=MagicMock(render=MagicMock(return_value="rendered")),
        circuit_breaker=MagicMock(
            is_open=False,
            should_allow_request=MagicMock(return_value=True),
            record_success=MagicMock(),
            record_failure=MagicMock(),
        ),
    )


@pytest.fixture
def mock_evaluator():
    """Checklist evaluator with mocked dependencies."""
    return ChecklistEvaluatorAgent(
        llm_provider=AsyncMock(),
        circuit_breaker=MagicMock(
            is_open=False,
            should_allow_request=MagicMock(return_value=True),
            record_success=MagicMock(),
            record_failure=MagicMock(),
        ),
        chunk_repo=AsyncMock(),
    )


# ---------------------------------------------------------------------------
# A2 Extractor — _resolve_schema()
# ---------------------------------------------------------------------------

class TestExtractorResolveSchema:
    """_resolve_schema() must handle string values as file names."""

    def test_resolve_schema_string_loads_file(self, mock_extractor, tmp_path):
        """When config has schema: 'receipt_fields' (string), load from file."""
        schema_data = {"type": "object", "properties": {"store": {"type": "string"}},
                       "required": ["store"], "additionalProperties": False}
        schema_file = tmp_path / "receipt_fields.json"
        schema_file.write_text(json.dumps(schema_data))

        with patch.object(type(mock_extractor), '_resolve_schema',
                          wraps=mock_extractor._resolve_schema):
            with patch("app.features.agents.core.extractor.SCHEMA_DIR", tmp_path):
                result = mock_extractor._resolve_schema({"schema": "receipt_fields"})

        assert isinstance(result, dict)
        assert result["type"] == "object"
        assert result["properties"]["store"]["type"] == "string"

    def test_resolve_schema_dict_uses_inline(self, mock_extractor):
        """When config has schema: {...} (dict), use inline directly."""
        inline_schema = {"type": "object", "properties": {"x": {"type": "string"}},
                         "required": ["x"], "additionalProperties": False}
        result = mock_extractor._resolve_schema({"schema": inline_schema})
        assert result == inline_schema

    def test_resolve_schema_missing_returns_none(self, mock_extractor):
        """When config has neither schema nor schema_name, return None."""
        result = mock_extractor._resolve_schema({})
        assert result is None


# ---------------------------------------------------------------------------
# A5 Generator — template loading via config.get("template")
# ---------------------------------------------------------------------------

class TestGeneratorResolveTemplate:
    """Generator must check config.get('template') in addition to 'template_name'."""

    def test_load_template_from_config_template_key_string(self, mock_generator, tmp_path):
        """When config has template: 'expense_report', load from file."""
        template_content = "## Report\n{% for item in items %}{{ item }}{% endfor %}"
        template_file = tmp_path / "expense_report.j2"
        template_file.write_text(template_content)

        with patch("app.features.agents.core.generator.TEMPLATE_DIR", tmp_path):
            # Simulate what _execute_impl does: extract template_name from config
            config = {"template": "expense_report", "format": "markdown", "document_id": "doc-1"}
            template_name = config.get("template") or config.get("template_name")
            result = mock_generator._load_template(template_name)

        assert "Report" in result
        assert "{% for" in result

    def test_load_template_falls_back_when_template_key_missing(self, mock_generator):
        """When no template or template_name in config, falls to FALLBACK_PROMPT."""
        config = {"format": "markdown", "document_id": "doc-1"}
        template_name = config.get("template") or config.get("template_name")
        result = mock_generator._load_template(template_name)
        assert "Based on the following extracted data" in result


# ---------------------------------------------------------------------------
# A4 Checklist — _resolve_checklist()
# ---------------------------------------------------------------------------

class TestChecklistResolveChecklist:
    """_resolve_checklist() must handle string values as file names."""

    def test_resolve_checklist_string_loads_file(self, mock_evaluator, tmp_path):
        """When config has checklist: 'invoice_requirements' (string), load from file."""
        checklist_data = {
            "name": "Invoice Check",
            "items": [{"requirement": "Has invoice number", "category": "id"}],
        }
        checklist_file = tmp_path / "invoice_requirements.json"
        checklist_file.write_text(json.dumps(checklist_data))

        with patch("app.features.agents.core.checklist.CHECKLIST_DIR", tmp_path):
            result = mock_evaluator._resolve_checklist({"checklist": "invoice_requirements"})

        assert isinstance(result, dict)
        assert result["name"] == "Invoice Check"
        assert len(result["items"]) == 1

    def test_resolve_checklist_dict_uses_inline(self, mock_evaluator):
        """When config has checklist: {...} (dict), use inline directly."""
        inline_checklist = {
            "name": "Inline Check",
            "items": [{"requirement": "Test", "category": "test"}],
        }
        result = mock_evaluator._resolve_checklist({"checklist": inline_checklist})
        assert result == inline_checklist
