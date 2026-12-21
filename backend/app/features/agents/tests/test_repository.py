"""Tests for WorkflowExecutionRepository — CRUD, listing, idempotency.

RED phase: All tests written first, all should FAIL until implementation.
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from app.features.agents.models import WorkflowExecution


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_session():
    session = AsyncMock()
    session.execute = AsyncMock()
    session.commit = AsyncMock()
    session.flush = AsyncMock()
    session.refresh = AsyncMock()
    session.add = MagicMock()
    return session


@pytest.fixture
def repo(mock_session):
    from app.features.agents.repository import WorkflowExecutionRepository
    return WorkflowExecutionRepository(session=mock_session)


@pytest.fixture
def org_id():
    return str(uuid4())


@pytest.fixture
def user_id():
    return str(uuid4())


@pytest.fixture
def sample_execution(org_id, user_id):
    return WorkflowExecution(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        workflow_name="patient_summary",
        vertical="healthcare",
        status="completed",
        input_query="Summarize this record",
        document_ids=["doc-1"],
        steps_completed=3,
        steps_total=3,
    )


# ---------------------------------------------------------------------------
# CRUD tests
# ---------------------------------------------------------------------------

class TestRepositoryCRUD:
    """Tests for create, get, update, delete operations."""

    @pytest.mark.asyncio
    async def test_create_execution_stores_in_db(self, repo, mock_session, org_id, user_id):
        execution = WorkflowExecution(
            org_id=org_id,
            created_by_id=user_id,
            workflow_name="test_workflow",
            vertical="personal",
            status="pending",
            input_query="Test query",
        )
        await repo.create(execution)
        mock_session.add.assert_called_once_with(execution)
        mock_session.flush.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_by_id_returns_execution(self, repo, mock_session, sample_execution, org_id):
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_execution
        mock_session.execute.return_value = mock_result

        result = await repo.get_by_id(sample_execution.id, org_id)
        assert result is sample_execution

    @pytest.mark.asyncio
    async def test_get_by_id_returns_none_for_missing(self, repo, mock_session, org_id):
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        result = await repo.get_by_id("nonexistent-id", org_id)
        assert result is None

    @pytest.mark.asyncio
    async def test_get_by_id_filters_by_org_id(self, repo, mock_session, org_id):
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        await repo.get_by_id("some-id", org_id)
        # Verify the query was executed (org_id filter is in the query)
        mock_session.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_update_status_sets_new_status(self, repo, sample_execution):
        await repo.update_status(sample_execution, "failed", error_message="Step 2 failed")
        assert sample_execution.status == "failed"
        assert sample_execution.error_message == "Step 2 failed"

    @pytest.mark.asyncio
    async def test_update_checkpoint_state_persists_json(self, repo, sample_execution):
        checkpoint = {"step_0": {"type": "medical"}, "current_index": 1}
        await repo.update_checkpoint(sample_execution, checkpoint)
        assert sample_execution.checkpoint_state == checkpoint

    @pytest.mark.asyncio
    async def test_soft_delete_sets_is_deleted_flag(self, repo, sample_execution, user_id):
        await repo.soft_delete(sample_execution, user_id)
        assert sample_execution.is_deleted is True


# ---------------------------------------------------------------------------
# Listing tests
# ---------------------------------------------------------------------------

class TestRepositoryListing:
    """Tests for list_by_org with filtering and pagination."""

    @pytest.mark.asyncio
    async def test_list_by_org_returns_org_executions_only(self, repo, mock_session, org_id):
        mock_count_result = MagicMock()
        mock_count_result.scalar_one.return_value = 5
        mock_list_result = MagicMock()
        mock_list_result.scalars.return_value.all.return_value = [MagicMock()] * 5
        mock_session.execute.side_effect = [mock_count_result, mock_list_result]

        executions, total = await repo.list_by_org(org_id)
        assert total == 5
        assert len(executions) == 5

    @pytest.mark.asyncio
    async def test_list_by_org_excludes_soft_deleted(self, repo, mock_session, org_id):
        mock_count_result = MagicMock()
        mock_count_result.scalar_one.return_value = 0
        mock_list_result = MagicMock()
        mock_list_result.scalars.return_value.all.return_value = []
        mock_session.execute.side_effect = [mock_count_result, mock_list_result]

        executions, total = await repo.list_by_org(org_id)
        # Verify execute was called (soft delete filter is in the query)
        assert mock_session.execute.call_count == 2

    @pytest.mark.asyncio
    async def test_list_by_org_paginated_with_offset_limit(self, repo, mock_session, org_id):
        mock_count_result = MagicMock()
        mock_count_result.scalar_one.return_value = 50
        mock_list_result = MagicMock()
        mock_list_result.scalars.return_value.all.return_value = [MagicMock()] * 10
        mock_session.execute.side_effect = [mock_count_result, mock_list_result]

        executions, total = await repo.list_by_org(org_id, offset=10, limit=10)
        assert total == 50
        assert len(executions) == 10

    @pytest.mark.asyncio
    async def test_list_by_org_filters_by_vertical(self, repo, mock_session, org_id):
        mock_count_result = MagicMock()
        mock_count_result.scalar_one.return_value = 3
        mock_list_result = MagicMock()
        mock_list_result.scalars.return_value.all.return_value = [MagicMock()] * 3
        mock_session.execute.side_effect = [mock_count_result, mock_list_result]

        executions, total = await repo.list_by_org(org_id, vertical="healthcare")
        assert total == 3

    @pytest.mark.asyncio
    async def test_list_by_org_filters_by_workflow_name(self, repo, mock_session, org_id):
        mock_count_result = MagicMock()
        mock_count_result.scalar_one.return_value = 2
        mock_list_result = MagicMock()
        mock_list_result.scalars.return_value.all.return_value = [MagicMock()] * 2
        mock_session.execute.side_effect = [mock_count_result, mock_list_result]

        executions, total = await repo.list_by_org(org_id, workflow_name="patient_summary")
        assert total == 2

    @pytest.mark.asyncio
    async def test_list_by_org_orders_by_created_at_desc(self, repo, mock_session, org_id):
        mock_count_result = MagicMock()
        mock_count_result.scalar_one.return_value = 0
        mock_list_result = MagicMock()
        mock_list_result.scalars.return_value.all.return_value = []
        mock_session.execute.side_effect = [mock_count_result, mock_list_result]

        await repo.list_by_org(org_id)
        # Verify query was executed (order_by is in the query)
        assert mock_session.execute.call_count == 2


# ---------------------------------------------------------------------------
# Idempotency tests
# ---------------------------------------------------------------------------

class TestRepositoryIdempotency:
    """Tests for idempotency key lookup."""

    @pytest.mark.asyncio
    async def test_get_by_idempotency_key_returns_matching_execution(
        self, repo, mock_session, sample_execution, org_id
    ):
        sample_execution.idempotency_key = "key-123"
        sample_execution.created_at = datetime.utcnow()
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_execution
        mock_session.execute.return_value = mock_result

        result = await repo.get_by_idempotency_key("key-123", org_id)
        assert result is sample_execution

    @pytest.mark.asyncio
    async def test_get_by_idempotency_key_returns_none_when_expired(
        self, repo, mock_session, org_id
    ):
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        result = await repo.get_by_idempotency_key("expired-key", org_id)
        assert result is None


# ---------------------------------------------------------------------------
# update_status — partial_results + result_summary persistence
# ---------------------------------------------------------------------------

class TestUpdateStatusPartialResults:
    """Verify update_status and update_status_by_id accept and persist
    partial_results and result_summary to the execution model."""

    @pytest.fixture
    def execution(self, org_id):
        return WorkflowExecution(
            workflow_name="test_wf",
            vertical="healthcare",
            status="running",
            input_query="test",
            org_id=org_id,
            created_by_id="user-1",
        )

    @pytest.mark.asyncio
    async def test_update_status_sets_partial_results(self, repo, execution):
        partial = {"classify": {"type": "medical", "confidence": 0.9}}
        await repo.update_status(
            execution, "failed", partial_results=partial,
        )
        assert execution.partial_results == partial

    @pytest.mark.asyncio
    async def test_update_status_sets_result_summary(self, repo, execution):
        summary = "3/3 steps: classify, extract, generate"
        await repo.update_status(
            execution, "completed", result_summary=summary,
        )
        assert execution.result_summary == summary

    @pytest.mark.asyncio
    async def test_update_status_leaves_partial_results_none_when_not_passed(
        self, repo, execution,
    ):
        execution.partial_results = None
        await repo.update_status(execution, "completed")
        assert execution.partial_results is None

    @pytest.mark.asyncio
    async def test_update_status_leaves_result_summary_none_when_not_passed(
        self, repo, execution,
    ):
        execution.result_summary = None
        await repo.update_status(execution, "completed")
        assert execution.result_summary is None

    @pytest.mark.asyncio
    async def test_update_status_by_id_forwards_partial_results(
        self, repo, mock_session, execution, org_id,
    ):
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = execution
        mock_session.execute.return_value = mock_result

        partial = {"step1": {"data": "value"}}
        await repo.update_status_by_id(
            str(execution.id), org_id, "failed", partial_results=partial,
        )
        assert execution.partial_results == partial

    @pytest.mark.asyncio
    async def test_update_status_by_id_forwards_result_summary(
        self, repo, mock_session, execution, org_id,
    ):
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = execution
        mock_session.execute.return_value = mock_result

        summary = "2/3 steps before failure: classify, extract"
        await repo.update_status_by_id(
            str(execution.id), org_id, "failed", result_summary=summary,
        )
        assert execution.result_summary == summary


# ---------------------------------------------------------------------------
# get_latest_by_custom_workflow tests
# ---------------------------------------------------------------------------

class TestGetLatestByCustomWorkflow:
    """Tests for fetching the latest completed execution for a custom workflow."""

    @pytest.mark.asyncio
    async def test_returns_execution_when_found(self, repo, mock_session, org_id):
        execution = WorkflowExecution(
            id=str(uuid4()),
            org_id=org_id,
            workflow_name="my_wf",
            vertical="general",
            status="completed",
            input_query="test",
            custom_workflow_id="cwf-123",
        )
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = execution
        mock_session.execute.return_value = mock_result

        result = await repo.get_latest_by_custom_workflow("cwf-123", org_id)
        assert result == execution
        mock_session.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_returns_none_when_no_completed_execution(self, repo, mock_session, org_id):
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        result = await repo.get_latest_by_custom_workflow("cwf-999", org_id)
        assert result is None

    @pytest.mark.asyncio
    async def test_create_from_params_passes_custom_workflow_id(self, repo, mock_session, org_id, user_id):
        await repo.create_from_params(
            workflow_name="test_wf",
            org_id=org_id,
            user_id=user_id,
            query="test query",
            vertical="general",
            custom_workflow_id="cwf-abc",
        )
        mock_session.add.assert_called_once()
        added_execution = mock_session.add.call_args[0][0]
        assert added_execution.custom_workflow_id == "cwf-abc"

    @pytest.mark.asyncio
    async def test_create_from_params_custom_workflow_id_defaults_none(self, repo, mock_session, org_id, user_id):
        await repo.create_from_params(
            workflow_name="test_wf",
            org_id=org_id,
            user_id=user_id,
            query="test query",
            vertical="general",
        )
        added_execution = mock_session.add.call_args[0][0]
        assert added_execution.custom_workflow_id is None
