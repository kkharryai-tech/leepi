"""Tests for WorkflowExecution and WorkflowQuotaUsage models.

RED phase: All tests written first, all should FAIL until implementation.
"""

import pytest
from uuid import uuid4

from app.platform.database.base_model import TenantBaseModel


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def org_id():
    return str(uuid4())


@pytest.fixture
def user_id():
    return str(uuid4())


@pytest.fixture
def workflow_execution(org_id, user_id):
    from app.features.agents.models import WorkflowExecution
    return WorkflowExecution(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        workflow_name="diagnosis_coder",
        vertical="healthcare",
        status="completed",
        input_query="Code this patient record",
        document_ids=["doc-1", "doc-2"],
        result_summary="Coded 5 diagnoses",
        structured_data={"codes": [{"code": "R05.9", "desc": "Cough"}]},
        steps_completed=4,
        steps_total=4,
        execution_time_ms=3200,
        error_message=None,
    )


# ---------------------------------------------------------------------------
# WorkflowExecution tests
# ---------------------------------------------------------------------------

class TestWorkflowExecution:
    """Tests for WorkflowExecution model."""

    def test_workflow_execution_creation_with_required_fields(self, org_id, user_id):
        from app.features.agents.models import WorkflowExecution
        execution = WorkflowExecution(
            org_id=org_id,
            created_by_id=user_id,
            workflow_name="patient_summary",
            vertical="healthcare",
            status="pending",
            input_query="Summarize this record",
        )
        assert execution.workflow_name == "patient_summary"
        assert execution.vertical == "healthcare"
        assert execution.status == "pending"
        assert execution.input_query == "Summarize this record"

    def test_workflow_execution_has_org_id(self, workflow_execution, org_id):
        assert workflow_execution.org_id == org_id

    def test_workflow_execution_inherits_tenant_aware_model(self):
        from app.features.agents.models import WorkflowExecution
        assert issubclass(WorkflowExecution, TenantBaseModel)

    def test_workflow_execution_status_is_string(self, workflow_execution):
        assert isinstance(workflow_execution.status, str)
        assert workflow_execution.status == "completed"

    def test_workflow_execution_document_ids_is_json_list(self, workflow_execution):
        assert isinstance(workflow_execution.document_ids, list)
        assert workflow_execution.document_ids == ["doc-1", "doc-2"]

    def test_workflow_execution_structured_data_is_jsonb(self, workflow_execution):
        assert isinstance(workflow_execution.structured_data, dict)
        assert "codes" in workflow_execution.structured_data

    def test_workflow_execution_steps_completed_default_zero(self, org_id, user_id):
        from app.features.agents.models import WorkflowExecution
        execution = WorkflowExecution(
            org_id=org_id,
            created_by_id=user_id,
            workflow_name="test",
            vertical="personal",
            status="pending",
            input_query="test",
        )
        assert execution.steps_completed == 0

    def test_workflow_execution_execution_time_ms_nullable(self, org_id, user_id):
        from app.features.agents.models import WorkflowExecution
        execution = WorkflowExecution(
            org_id=org_id,
            created_by_id=user_id,
            workflow_name="test",
            vertical="personal",
            status="pending",
            input_query="test",
        )
        assert execution.execution_time_ms is None

    def test_workflow_execution_error_message_nullable(self, org_id, user_id):
        from app.features.agents.models import WorkflowExecution
        execution = WorkflowExecution(
            org_id=org_id,
            created_by_id=user_id,
            workflow_name="test",
            vertical="personal",
            status="pending",
            input_query="test",
        )
        assert execution.error_message is None

    def test_workflow_execution_soft_delete_sets_is_deleted(self, workflow_execution, user_id):
        assert workflow_execution.is_deleted is False
        workflow_execution.soft_delete(user_id)
        assert workflow_execution.is_deleted is True
        assert workflow_execution.deleted_at is not None

    def test_workflow_execution_idempotency_key_nullable(self, org_id, user_id):
        from app.features.agents.models import WorkflowExecution
        execution = WorkflowExecution(
            org_id=org_id,
            created_by_id=user_id,
            workflow_name="test",
            vertical="personal",
            status="pending",
            input_query="test",
        )
        assert execution.idempotency_key is None

    def test_workflow_execution_partial_results_is_jsonb(self, org_id, user_id):
        from app.features.agents.models import WorkflowExecution
        partial = {"classify": {"type": "medical"}, "extract": None}
        execution = WorkflowExecution(
            org_id=org_id,
            created_by_id=user_id,
            workflow_name="test",
            vertical="personal",
            status="failed",
            input_query="test",
            partial_results=partial,
        )
        assert execution.partial_results == partial

    def test_workflow_execution_checkpoint_state_is_jsonb(self, org_id, user_id):
        from app.features.agents.models import WorkflowExecution
        checkpoint = {"step_0": {"type": "medical"}, "current_index": 1}
        execution = WorkflowExecution(
            org_id=org_id,
            created_by_id=user_id,
            workflow_name="test",
            vertical="personal",
            status="running",
            input_query="test",
            checkpoint_state=checkpoint,
        )
        assert execution.checkpoint_state == checkpoint

    def test_workflow_execution_definition_snapshot_is_jsonb(self, org_id, user_id):
        from app.features.agents.models import WorkflowExecution
        snapshot = {"name": "test", "steps": [{"agent": "classifier"}]}
        execution = WorkflowExecution(
            org_id=org_id,
            created_by_id=user_id,
            workflow_name="test",
            vertical="personal",
            status="pending",
            input_query="test",
            definition_snapshot=snapshot,
        )
        assert execution.definition_snapshot == snapshot


# ---------------------------------------------------------------------------
# WorkflowQuotaUsage tests
# ---------------------------------------------------------------------------

class TestWorkflowQuotaUsage:
    """Tests for WorkflowQuotaUsage model."""

    def test_workflow_quota_usage_creation(self, org_id, user_id):
        from app.features.agents.models import WorkflowQuotaUsage
        usage = WorkflowQuotaUsage(
            org_id=org_id,
            created_by_id=user_id,
            month_year="2026-02",
            execution_count=5,
        )
        assert usage.month_year == "2026-02"
        assert usage.execution_count == 5

    def test_workflow_quota_usage_has_org_id(self, org_id, user_id):
        from app.features.agents.models import WorkflowQuotaUsage
        usage = WorkflowQuotaUsage(
            org_id=org_id,
            created_by_id=user_id,
            month_year="2026-02",
        )
        assert usage.org_id == org_id

    def test_workflow_quota_usage_month_year_is_string(self, org_id, user_id):
        from app.features.agents.models import WorkflowQuotaUsage
        usage = WorkflowQuotaUsage(
            org_id=org_id,
            created_by_id=user_id,
            month_year="2026-02",
        )
        assert isinstance(usage.month_year, str)

    def test_workflow_quota_usage_count_default_zero(self, org_id, user_id):
        from app.features.agents.models import WorkflowQuotaUsage
        usage = WorkflowQuotaUsage(
            org_id=org_id,
            created_by_id=user_id,
            month_year="2026-02",
        )
        assert usage.execution_count == 0
