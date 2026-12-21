"""Tests for Pydantic schemas — request validation, response serialization, workflow definitions.

RED phase: All tests written first, all should FAIL until implementation.
"""

import pytest
from datetime import datetime
from pydantic import ValidationError


# ---------------------------------------------------------------------------
# Request validation tests
# ---------------------------------------------------------------------------

class TestExecuteWorkflowRequest:
    """Tests for ExecuteWorkflowRequest Pydantic schema."""

    def test_execute_workflow_request_valid(self):
        from app.features.agents.schemas import ExecuteWorkflowRequest
        req = ExecuteWorkflowRequest(
            query="Code this patient record",
            workflow_name="diagnosis_coder",
            document_ids=["doc-1"],
        )
        assert req.query == "Code this patient record"
        assert req.workflow_name == "diagnosis_coder"

    def test_execute_workflow_request_rejects_empty_query(self):
        from app.features.agents.schemas import ExecuteWorkflowRequest
        with pytest.raises(ValidationError):
            ExecuteWorkflowRequest(query="", workflow_name="test")

    def test_execute_workflow_request_requires_workflow_name(self):
        from app.features.agents.schemas import ExecuteWorkflowRequest
        # workflow_name is optional — should still be valid without it
        req = ExecuteWorkflowRequest(query="test query")
        assert req.workflow_name is None

    def test_execute_workflow_request_document_ids_default_empty(self):
        from app.features.agents.schemas import ExecuteWorkflowRequest
        req = ExecuteWorkflowRequest(query="test query")
        assert req.document_ids == []

    def test_execute_workflow_request_vertical_hint_optional(self):
        from app.features.agents.schemas import ExecuteWorkflowRequest
        req = ExecuteWorkflowRequest(query="test query", vertical_hint="healthcare")
        assert req.vertical_hint == "healthcare"


# ---------------------------------------------------------------------------
# Response serialization tests
# ---------------------------------------------------------------------------

class TestWorkflowResultResponse:
    """Tests for WorkflowResultResponse schema."""

    def test_workflow_result_response_has_required_fields(self):
        from app.features.agents.schemas import WorkflowResultResponse
        resp = WorkflowResultResponse(
            workflow_name="patient_summary",
            vertical="healthcare",
            title="Patient Summary",
            content="# Summary\n\nPatient has...",
            structured_data={"medications": []},
            citations=[],
            execution_time_ms=3200,
            steps_completed=3,
            steps_total=3,
        )
        assert resp.workflow_name == "patient_summary"
        assert resp.execution_time_ms == 3200

    def test_workflow_result_response_includes_structured_data(self):
        from app.features.agents.schemas import WorkflowResultResponse
        data = {"codes": [{"code": "R05.9", "desc": "Cough"}]}
        resp = WorkflowResultResponse(
            workflow_name="coder",
            vertical="healthcare",
            title="Codes",
            content="Report",
            structured_data=data,
            citations=[],
            execution_time_ms=1000,
            steps_completed=1,
            steps_total=1,
        )
        assert resp.structured_data == data

    def test_workflow_result_response_includes_citations(self):
        from app.features.agents.schemas import WorkflowResultResponse
        citations = [{"source": "doc-1", "chunk": 3, "text": "Patient has acute bronchitis"}]
        resp = WorkflowResultResponse(
            workflow_name="coder",
            vertical="healthcare",
            title="Report",
            content="Report content",
            structured_data={},
            citations=citations,
            execution_time_ms=1000,
            steps_completed=1,
            steps_total=1,
        )
        assert len(resp.citations) == 1
        assert resp.citations[0]["source"] == "doc-1"

    def test_workflow_execution_response_from_model(self):
        from app.features.agents.schemas import WorkflowExecutionResponse
        resp = WorkflowExecutionResponse(
            id="exec-1",
            workflow_name="patient_summary",
            vertical="healthcare",
            status="completed",
            steps_completed=3,
            steps_total=3,
            execution_time_ms=3200,
        )
        assert resp.id == "exec-1"
        assert resp.status == "completed"

    def test_workflow_list_response_paginated(self):
        from app.features.agents.schemas import WorkflowListResponse, WorkflowExecutionResponse
        items = [
            WorkflowExecutionResponse(
                id=f"exec-{i}",
                workflow_name="test",
                vertical="personal",
                status="completed",
                steps_completed=1,
                steps_total=1,
            )
            for i in range(3)
        ]
        resp = WorkflowListResponse(items=items, total=10, offset=0, limit=3)
        assert len(resp.items) == 3
        assert resp.total == 10


# ---------------------------------------------------------------------------
# WorkflowDefinition schema tests
# ---------------------------------------------------------------------------

class TestWorkflowDefinition:
    """Tests for WorkflowDefinition and WorkflowStep schemas."""

    def test_workflow_definition_schema_validates_steps(self):
        from app.features.agents.schemas import WorkflowDefinition, WorkflowStep
        definition = WorkflowDefinition(
            name="test_workflow",
            vertical="healthcare",
            steps=[
                WorkflowStep(agent="classifier", config={"detect": "type"}, name="classify"),
                WorkflowStep(agent="extractor", config={"schema": "patient"}, name="extract"),
            ],
        )
        assert len(definition.steps) == 2
        assert definition.steps[0].agent == "classifier"

    def test_workflow_definition_schema_rejects_empty_steps(self):
        from app.features.agents.schemas import WorkflowDefinition
        with pytest.raises(ValidationError):
            WorkflowDefinition(name="test", vertical="personal", steps=[])


# ---------------------------------------------------------------------------
# WorkflowTransition tests
# ---------------------------------------------------------------------------

class TestWorkflowTransition:
    """Tests for WorkflowTransition schema."""

    def test_transition_with_when_condition_valid(self):
        from app.features.agents.schemas import WorkflowTransition
        t = WorkflowTransition(when="category == 'lab_report'", goto="extract_lab")
        assert t.when == "category == 'lab_report'"
        assert t.goto == "extract_lab"

    def test_transition_with_branch_function_valid(self):
        from app.features.agents.schemas import WorkflowTransition
        t = WorkflowTransition(branch="medical_document_router")
        assert t.branch == "medical_document_router"

    def test_transition_with_default_valid(self):
        from app.features.agents.schemas import WorkflowTransition
        t = WorkflowTransition(default="extract_generic")
        assert t.default == "extract_generic"

    def test_transition_requires_goto_when_using_when_condition(self):
        from app.features.agents.schemas import WorkflowTransition
        # When 'when' is specified, 'goto' must also be specified
        with pytest.raises(ValidationError):
            WorkflowTransition(when="category == 'lab_report'")

    def test_step_transitions_default_empty_list(self):
        from app.features.agents.schemas import WorkflowStep
        step = WorkflowStep(agent="classifier", config={})
        assert step.transitions == []

    def test_step_with_transitions_serializes_correctly(self):
        from app.features.agents.schemas import WorkflowStep, WorkflowTransition
        step = WorkflowStep(
            agent="classifier",
            config={"detect": "type"},
            name="classify",
            transitions=[
                WorkflowTransition(when="category == 'lab_report'", goto="extract_lab"),
                WorkflowTransition(default="extract_generic"),
            ],
        )
        data = step.model_dump()
        assert len(data["transitions"]) == 2


# ---------------------------------------------------------------------------
# Idempotency + Partial results tests
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# CustomWorkflowSlimResponse tests
# ---------------------------------------------------------------------------

class TestCustomWorkflowSlimResponse:
    """Tests for CustomWorkflowSlimResponse — lightweight list response without definition."""

    def test_slim_response_excludes_definition(self):
        from app.features.agents.schemas import CustomWorkflowSlimResponse
        slim = CustomWorkflowSlimResponse(
            id="wf-1",
            name="test_workflow",
            step_count=3,
            created_at=datetime.utcnow(),
        )
        data = slim.model_dump()
        assert "definition" not in data
        assert data["step_count"] == 3
        assert data["name"] == "test_workflow"

    def test_slim_response_defaults_step_count_to_zero(self):
        from app.features.agents.schemas import CustomWorkflowSlimResponse
        slim = CustomWorkflowSlimResponse(
            id="wf-1",
            name="test",
            created_at=datetime.utcnow(),
        )
        assert slim.step_count == 0

    def test_slim_response_includes_all_metadata_fields(self):
        from app.features.agents.schemas import CustomWorkflowSlimResponse
        now = datetime.utcnow()
        slim = CustomWorkflowSlimResponse(
            id="wf-1",
            name="patient_summary",
            description="Summarize patient records",
            vertical="healthcare",
            step_count=4,
            is_published=True,
            created_at=now,
            updated_at=now,
        )
        data = slim.model_dump()
        assert data["id"] == "wf-1"
        assert data["name"] == "patient_summary"
        assert data["description"] == "Summarize patient records"
        assert data["vertical"] == "healthcare"
        assert data["step_count"] == 4
        assert data["is_published"] is True
        assert data["created_at"] == now
        assert data["updated_at"] == now

    def test_slim_response_optional_fields_default_none(self):
        from app.features.agents.schemas import CustomWorkflowSlimResponse
        slim = CustomWorkflowSlimResponse(
            id="wf-1",
            name="test",
            created_at=datetime.utcnow(),
        )
        assert slim.description is None
        assert slim.vertical is None
        assert slim.updated_at is None
        assert slim.is_published is False


class TestIdempotencyAndPartial:
    """Tests for idempotency_key and partial_results fields."""

    def test_execute_workflow_request_idempotency_key_optional(self):
        from app.features.agents.schemas import ExecuteWorkflowRequest
        req = ExecuteWorkflowRequest(
            query="test",
            idempotency_key="idem-123",
        )
        assert req.idempotency_key == "idem-123"

    def test_workflow_result_response_includes_partial_results(self):
        from app.features.agents.schemas import WorkflowResultResponse
        partial = {"classify": {"type": "medical"}}
        resp = WorkflowResultResponse(
            workflow_name="coder",
            vertical="healthcare",
            title="Report",
            content="Partial",
            structured_data={},
            citations=[],
            execution_time_ms=500,
            steps_completed=1,
            steps_total=3,
            partial_results=partial,
        )
        assert resp.partial_results == partial
