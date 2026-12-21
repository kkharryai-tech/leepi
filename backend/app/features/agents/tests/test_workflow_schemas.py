"""Tests for workflow output schemas — validates all 30 JSON Schema files.

Each schema must:
  1. Exist on disk at workflows/schemas/{name}.json
  2. Parse as valid JSON
  3. Have 'required' array and 'additionalProperties: false' at top level (Groq strict mode)
  4. Have 'required' + 'additionalProperties: false' on nested objects too
"""

import json
import os
import pytest
from pathlib import Path

SCHEMA_DIR = Path(os.path.dirname(__file__)) / ".." / "workflows" / "schemas"

# All 30 unique schema names referenced by the 25 YAML workflows
ALL_SCHEMA_NAMES = [
    # Personal (8)
    "receipt_fields",
    "resume_fields",
    "invoice_fields",
    "transaction_fields",
    "expense_categories",
    "w2_fields",
    "1099_fields",
    "tax_summary",
    # Healthcare (6)
    "symptoms_findings",
    "lab_values",
    "patient_demographics",
    "clinical_findings",
    "medication_list",
    "diagnosis_list",
    # Real Estate (6)
    "contract_fields_basic",
    "contract_fields_full",
    "property_appraisal_fields",
    "lease_fields",
    "title_fields",
    "closing_fields",
    # Student (5)
    "study_guide",
    "study_topics",
    "source_summary",
    "key_facts",
    "bibliography_fields",
    # Research (5)
    "research_paper_fields",
    "data_table_fields",
    "methodology_fields",
    "grant_fields",
    "patent_fields",
]


def _check_nested_objects(schema: dict, path: str = "root") -> list[str]:
    """Recursively check that every object type has required + additionalProperties."""
    errors = []
    if schema.get("type") == "object":
        if "required" not in schema:
            errors.append(f"{path}: missing 'required' array")
        if schema.get("additionalProperties") is not False:
            errors.append(f"{path}: 'additionalProperties' must be false")
        for prop_name, prop_schema in schema.get("properties", {}).items():
            errors.extend(_check_nested_objects(prop_schema, f"{path}.{prop_name}"))
    if schema.get("type") == "array" and "items" in schema:
        errors.extend(_check_nested_objects(schema["items"], f"{path}[]"))
    return errors


@pytest.mark.parametrize("schema_name", ALL_SCHEMA_NAMES)
class TestWorkflowSchemas:
    """Validate each schema file for existence, JSON validity, and Groq compliance."""

    def test_schema_file_exists(self, schema_name: str) -> None:
        """Schema JSON file must exist on disk."""
        path = SCHEMA_DIR / f"{schema_name}.json"
        assert path.exists(), f"Missing schema file: {path}"

    def test_schema_is_valid_json(self, schema_name: str) -> None:
        """Schema file must parse as valid JSON."""
        path = SCHEMA_DIR / f"{schema_name}.json"
        if not path.exists():
            pytest.skip(f"Schema file not yet created: {schema_name}")
        content = path.read_text()
        data = json.loads(content)
        assert isinstance(data, dict), f"{schema_name}: root must be a JSON object"
        assert "type" in data, f"{schema_name}: must have a 'type' key"

    def test_schema_has_required_and_no_additional_props(self, schema_name: str) -> None:
        """Top-level schema must have 'required' array and 'additionalProperties: false'."""
        path = SCHEMA_DIR / f"{schema_name}.json"
        if not path.exists():
            pytest.skip(f"Schema file not yet created: {schema_name}")
        data = json.loads(path.read_text())
        assert "required" in data, f"{schema_name}: missing top-level 'required'"
        assert isinstance(data["required"], list), f"{schema_name}: 'required' must be array"
        assert data.get("additionalProperties") is False, \
            f"{schema_name}: 'additionalProperties' must be false"

    def test_schema_nested_objects_have_required(self, schema_name: str) -> None:
        """Every nested object must also have 'required' + 'additionalProperties: false'."""
        path = SCHEMA_DIR / f"{schema_name}.json"
        if not path.exists():
            pytest.skip(f"Schema file not yet created: {schema_name}")
        data = json.loads(path.read_text())
        errors = _check_nested_objects(data)
        assert errors == [], f"{schema_name} nested validation failures:\n" + "\n".join(errors)


# ---------------------------------------------------------------------------
# WorkflowExecutionResponse — checkpoint_state exposure
# ---------------------------------------------------------------------------

class TestWorkflowExecutionResponseExtended:
    """WorkflowExecutionResponse exposes checkpoint_state and new fields."""

    def test_execution_response_includes_checkpoint_state(self) -> None:
        """checkpoint_state is available for step-by-step proof."""
        from app.features.agents.schemas import WorkflowExecutionResponse
        resp = WorkflowExecutionResponse(
            id="exec-1", workflow_name="flashcard_generator", vertical="student",
            status="completed", steps_completed=2, steps_total=2,
            execution_time_ms=5000,
            checkpoint_state={"extract_concepts": {"entities": []}, "generate_flashcards": {"content": "..."}},
        )
        assert resp.checkpoint_state is not None
        assert "extract_concepts" in resp.checkpoint_state

    def test_execution_response_includes_error_message(self) -> None:
        """error_message + input_query + document_ids available."""
        from app.features.agents.schemas import WorkflowExecutionResponse
        resp = WorkflowExecutionResponse(
            id="exec-2", workflow_name="diagnosis_coder", vertical="healthcare",
            status="failed", steps_completed=3, steps_total=6,
            error_message="LLM timeout",
            input_query="Extract diagnoses",
            document_ids=["doc-1", "doc-2"],
        )
        assert resp.error_message == "LLM timeout"
        assert resp.input_query == "Extract diagnoses"
        assert resp.document_ids == ["doc-1", "doc-2"]

    def test_execution_response_serializes_from_model_attributes(self) -> None:
        """from_attributes=True populates fields from SQLAlchemy-like objects."""
        from app.features.agents.schemas import WorkflowExecutionResponse

        class FakeExecution:
            id = "exec-3"
            workflow_name = "lease_analyzer"
            vertical = "real_estate"
            status = "completed"
            steps_completed = 4
            steps_total = 5
            execution_time_ms = 8000
            checkpoint_state = {"check_lease_clauses": {"pass_rate": 0.73}}
            error_message = None
            input_query = "Analyze lease"
            document_ids = ["doc-re-1"]

        resp = WorkflowExecutionResponse.model_validate(FakeExecution())
        assert resp.checkpoint_state == {"check_lease_clauses": {"pass_rate": 0.73}}
        assert resp.input_query == "Analyze lease"
