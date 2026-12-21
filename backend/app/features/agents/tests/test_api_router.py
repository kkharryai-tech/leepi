"""Tests for WorkflowService — API-level business logic for agent workflows.

Tests the service layer that backs the /api/v1/workflows/ endpoints.
Covers execution, listing, history, quota, triage, idempotency,
cancellation, and auth boundaries.
"""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from app.features.agents.service import WorkflowService
from app.features.agents.schemas import ExecuteWorkflowRequest
from app.features.agents.exceptions import (
    WorkflowNotFoundError,
    WorkflowQuotaExceededError,
    AgentExecutionError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_orchestrator():
    orch = AsyncMock()
    orch.execute = AsyncMock(return_value={
        "status": "completed",
        "result": {"content": "# Summary"},
        "steps_completed": 3,
        "execution_time_ms": 2500,
    })
    return orch


@pytest.fixture
def mock_router():
    router = AsyncMock()
    router.classify = AsyncMock(return_value={
        "vertical": "healthcare",
        "workflow": "patient_summary",
        "confidence": 0.92,
    })
    return router


@pytest.fixture
def mock_parser():
    parser = MagicMock()
    parser.list_workflows = MagicMock(return_value={
        "healthcare": [
            {"name": "patient_summary", "description": "Summarize patient records"},
        ],
        "student": [
            {"name": "study_guide", "description": "Extract key concepts"},
        ],
    })
    parser.load_by_name = MagicMock(return_value=MagicMock(
        vertical="healthcare", steps=[MagicMock(), MagicMock(), MagicMock()]
    ))
    return parser


@pytest.fixture
def mock_execution_repo():
    repo = AsyncMock()
    execution = MagicMock(
        id=str(uuid4()),
        workflow_name="patient_summary",
        vertical="healthcare",
        status="completed",
        steps_completed=3,
        steps_total=3,
        execution_time_ms=2500,
        result_summary={"content": "# Summary"},
        org_id="org-1",
    )
    repo.create = AsyncMock(return_value=execution)
    repo.create_from_params = AsyncMock(return_value=execution)
    repo.get_by_id = AsyncMock(return_value=execution)
    repo.list_by_org = AsyncMock(return_value=(
        [execution], 1
    ))
    repo.update_status = AsyncMock()
    repo.get_by_idempotency_key = AsyncMock(return_value=None)
    return repo


@pytest.fixture
def mock_quota_manager():
    manager = AsyncMock()
    manager.check_and_consume = AsyncMock(return_value=True)
    manager.get_remaining = AsyncMock(return_value={"remaining": 47, "limit": 50})
    return manager


@pytest.fixture
def mock_classifier_agent():
    agent = AsyncMock()
    agent.execute = AsyncMock(return_value={
        "type": "medical", "confidence": 0.94, "vertical": "healthcare",
    })
    return agent


@pytest.fixture
def mock_doc_repo():
    repo = AsyncMock()
    repo.get_by_id = AsyncMock(return_value=MagicMock(id="doc-1"))
    repo.count_by_ids_and_org = AsyncMock(return_value=1)
    return repo


@pytest.fixture
def org_id():
    return "org-1"


@pytest.fixture
def user_id():
    return "user-1"


@pytest.fixture
def service(
    mock_orchestrator, mock_router, mock_parser, mock_execution_repo,
    mock_quota_manager, mock_classifier_agent, mock_doc_repo,
):
    return WorkflowService(
        orchestrator=mock_orchestrator,
        router=mock_router,
        parser=mock_parser,
        execution_repo=mock_execution_repo,
        quota_manager=mock_quota_manager,
        classifier_agent=mock_classifier_agent,
        doc_repo=mock_doc_repo,
    )


# ---------------------------------------------------------------------------
# Workflow execution
# ---------------------------------------------------------------------------

class TestWorkflowExecution:
    """Non-blocking execution — creates pending record, launches background."""

    @pytest.mark.asyncio
    async def test_execute_workflow_returns_execution_id(
        self, service, org_id, user_id
    ):
        result = await service.start_execution(
            workflow_name="patient_summary",
            query="Summarize",
            document_ids=["doc-1"],
            org_id=org_id,
            user_id=user_id,
        )
        assert "execution_id" in result
        assert result["status"] == "pending"

    @pytest.mark.asyncio
    async def test_execute_workflow_creates_pending_execution_record(
        self, service, mock_execution_repo, org_id, user_id
    ):
        await service.start_execution(
            workflow_name="patient_summary",
            query="Summarize",
            document_ids=["doc-1"],
            org_id=org_id,
            user_id=user_id,
        )
        mock_execution_repo.create_from_params.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_execute_workflow_filters_by_org_id(
        self, service, mock_doc_repo, org_id, user_id
    ):
        await service.start_execution(
            workflow_name="patient_summary",
            query="Summarize",
            document_ids=["doc-1"],
            org_id=org_id,
            user_id=user_id,
        )
        mock_doc_repo.count_by_ids_and_org.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_execute_workflow_returns_snake_case_keys(
        self, service, org_id, user_id
    ):
        """Execute response must use snake_case execution_id (not camelCase)."""
        result = await service.start_execution(
            workflow_name="patient_summary",
            query="Summarize",
            document_ids=["doc-1"],
            org_id=org_id,
            user_id=user_id,
        )
        assert "execution_id" in result
        assert "executionId" not in result

    @pytest.mark.asyncio
    async def test_execute_workflow_returns_429_on_quota_exceeded(
        self, service, mock_quota_manager, org_id, user_id
    ):
        mock_quota_manager.check_and_consume.return_value = False
        with pytest.raises(WorkflowQuotaExceededError):
            await service.start_execution(
                workflow_name="patient_summary",
                query="Summarize",
                document_ids=[],
                org_id=org_id,
                user_id=user_id,
            )

    @pytest.mark.asyncio
    async def test_execute_workflow_returns_404_for_unknown_workflow(
        self, service, mock_parser, org_id, user_id
    ):
        mock_parser.load_by_name.side_effect = WorkflowNotFoundError("Not found")
        with pytest.raises(WorkflowNotFoundError):
            await service.start_execution(
                workflow_name="nonexistent",
                query="Summarize",
                document_ids=[],
                org_id=org_id,
                user_id=user_id,
            )


# ---------------------------------------------------------------------------
# Workflow listing
# ---------------------------------------------------------------------------

class TestWorkflowListing:
    """List available workflows by vertical."""

    @pytest.mark.asyncio
    async def test_list_workflows_returns_verticals(self, service):
        result = await service.list_workflows()
        assert "healthcare" in result
        assert "student" in result

    @pytest.mark.asyncio
    async def test_list_workflows_each_entry_has_name_and_description(self, service):
        """Every workflow entry must have name and description keys."""
        result = await service.list_workflows()
        for vertical, workflows in result.items():
            for w in workflows:
                assert "name" in w
                assert "description" in w

    @pytest.mark.asyncio
    async def test_list_workflows_filters_by_vertical(self, service):
        result = await service.list_workflows(vertical="healthcare")
        assert "healthcare" in result
        assert "student" not in result

    @pytest.mark.asyncio
    async def test_list_workflows_respects_tier_vertical_access(self, service):
        result = await service.list_workflows(
            allowed_verticals=["healthcare"]
        )
        assert "healthcare" in result
        assert "student" not in result


# ---------------------------------------------------------------------------
# Execution history
# ---------------------------------------------------------------------------

class TestExecutionHistory:
    """Paginated execution history."""

    @pytest.mark.asyncio
    async def test_list_executions_returns_paginated(
        self, service, org_id
    ):
        items, total = await service.list_executions(org_id)
        assert total >= 1
        assert len(items) >= 1

    @pytest.mark.asyncio
    async def test_list_executions_filters_by_org_id(
        self, service, mock_execution_repo, org_id
    ):
        await service.list_executions(org_id)
        mock_execution_repo.list_by_org.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_get_execution_returns_detail(
        self, service, org_id
    ):
        result = await service.get_execution("exec-1", org_id)
        assert result is not None
        assert result.status == "completed"

    @pytest.mark.asyncio
    async def test_get_execution_returns_none_for_missing(
        self, service, mock_execution_repo, org_id
    ):
        mock_execution_repo.get_by_id.return_value = None
        result = await service.get_execution("nonexistent", org_id)
        assert result is None


# ---------------------------------------------------------------------------
# Quota
# ---------------------------------------------------------------------------

class TestQuota:
    """Quota checking."""

    @pytest.mark.asyncio
    async def test_get_quota_returns_remaining(self, service, org_id):
        result = await service.get_quota(org_id)
        assert "remaining" in result

    @pytest.mark.asyncio
    async def test_get_quota_includes_tier_limit(self, service, org_id):
        result = await service.get_quota(org_id)
        assert "limit" in result


# ---------------------------------------------------------------------------
# Auto-triage
# ---------------------------------------------------------------------------

class TestAutoTriage:
    """Document triage via classifier agent."""

    @pytest.mark.asyncio
    async def test_triage_document_returns_classification(
        self, service, mock_doc_repo, org_id
    ):
        result = await service.triage_document("doc-1", org_id)
        assert "type" in result
        assert "confidence" in result

    @pytest.mark.asyncio
    async def test_triage_document_validates_doc_exists(
        self, service, mock_doc_repo, org_id
    ):
        await service.triage_document("doc-1", org_id)
        mock_doc_repo.get_by_id.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_triage_document_returns_404_for_missing_doc(
        self, service, mock_doc_repo, org_id
    ):
        mock_doc_repo.get_by_id.return_value = None
        with pytest.raises(ValueError, match="not found"):
            await service.triage_document("missing-doc", org_id)


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------

class TestIdempotency:
    """At-most-once execution via idempotency key."""

    @pytest.mark.asyncio
    async def test_execute_duplicate_idempotency_key_returns_cached(
        self, service, mock_execution_repo, org_id, user_id
    ):
        cached = MagicMock(
            id="cached-exec",
            status="completed",
            result_summary={"content": "cached"},
        )
        mock_execution_repo.get_by_idempotency_key.return_value = cached
        result = await service.start_execution(
            workflow_name="patient_summary",
            query="Summarize",
            document_ids=[],
            org_id=org_id,
            user_id=user_id,
            idempotency_key="key-123",
        )
        assert result["cached"] is True

    @pytest.mark.asyncio
    async def test_execute_different_idempotency_key_runs_new(
        self, service, mock_execution_repo, org_id, user_id
    ):
        mock_execution_repo.get_by_idempotency_key.return_value = None
        result = await service.start_execution(
            workflow_name="patient_summary",
            query="Summarize",
            document_ids=[],
            org_id=org_id,
            user_id=user_id,
            idempotency_key="key-new",
        )
        assert result.get("cached") is not True
        mock_execution_repo.create_from_params.assert_awaited_once()


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------

class TestCancellation:
    """Cancel running executions."""

    @pytest.mark.asyncio
    async def test_cancel_execution_returns_success(
        self, service, mock_execution_repo, org_id
    ):
        execution = MagicMock(id="exec-1", status="running", org_id="org-1")
        mock_execution_repo.get_by_id.return_value = execution
        result = await service.cancel_execution("exec-1", org_id)
        assert result is True

    @pytest.mark.asyncio
    async def test_cancel_execution_sets_status_cancelled(
        self, service, mock_execution_repo, org_id
    ):
        execution = MagicMock(id="exec-1", status="running", org_id="org-1")
        mock_execution_repo.get_by_id.return_value = execution
        await service.cancel_execution("exec-1", org_id)
        mock_execution_repo.update_status.assert_awaited()

    @pytest.mark.asyncio
    async def test_cancel_execution_returns_false_for_missing(
        self, service, mock_execution_repo, org_id
    ):
        mock_execution_repo.get_by_id.return_value = None
        result = await service.cancel_execution("nonexistent", org_id)
        assert result is False

    @pytest.mark.asyncio
    async def test_cancel_already_completed_returns_false(
        self, service, mock_execution_repo, org_id
    ):
        execution = MagicMock(id="exec-1", status="completed", org_id="org-1")
        mock_execution_repo.get_by_id.return_value = execution
        result = await service.cancel_execution("exec-1", org_id)
        assert result is False
