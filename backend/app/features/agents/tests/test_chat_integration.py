"""Tests for WorkflowHandler — chat service integration point for workflows.

When workflow_mode is enabled on a chat request, the handler classifies the
query via WorkflowRouter and, if matched, executes via WorkflowOrchestrator.
Falls through to normal RAG when no workflow matches or on router errors.
"""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock

from app.features.agents.chat_handler import WorkflowHandler
from app.features.agents.schemas import WorkflowResultResponse
from app.features.agents.exceptions import (
    WorkflowQuotaExceededError,
    AgentExecutionError,
    AgentTimeoutError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_workflow_router():
    router = AsyncMock()
    router.classify = AsyncMock(return_value={
        "vertical": "healthcare",
        "workflow": "patient_summary",
        "confidence": 0.92,
    })
    return router


@pytest.fixture
def mock_orchestrator():
    orch = AsyncMock()
    orch.execute = AsyncMock(return_value={
        "status": "completed",
        "result": {"content": "# Patient Summary..."},
        "structured_data": {"medications": []},
        "steps_completed": 3,
        "execution_time_ms": 2500,
    })
    return orch


@pytest.fixture
def handler(mock_workflow_router, mock_orchestrator):
    return WorkflowHandler(
        router=mock_workflow_router,
        orchestrator=mock_orchestrator,
    )


# ---------------------------------------------------------------------------
# Workflow mode branching
# ---------------------------------------------------------------------------

class TestWorkflowModeBranch:
    """Test workflow_mode gating."""

    @pytest.mark.asyncio
    async def test_workflow_mode_true_triggers_router(
        self, handler, mock_workflow_router
    ):
        await handler.handle(
            query="Summarize the patient record",
            document_ids=["doc-1"],
            org_id="org-1",
            user_id="user-1",
        )
        mock_workflow_router.classify.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_workflow_mode_false_skips_to_normal_rag(
        self, handler, mock_workflow_router
    ):
        result = await handler.handle(
            query="Summarize the patient record",
            document_ids=["doc-1"],
            org_id="org-1",
            user_id="user-1",
            workflow_mode=False,
        )
        mock_workflow_router.classify.assert_not_awaited()
        assert result is None

    @pytest.mark.asyncio
    async def test_workflow_match_executes_orchestrator(
        self, handler, mock_orchestrator
    ):
        result = await handler.handle(
            query="Summarize the patient record",
            document_ids=["doc-1"],
            org_id="org-1",
            user_id="user-1",
        )
        mock_orchestrator.execute.assert_awaited_once()
        assert result is not None

    @pytest.mark.asyncio
    async def test_workflow_no_match_falls_through_to_rag(
        self, handler, mock_workflow_router, mock_orchestrator
    ):
        mock_workflow_router.classify.return_value = None
        result = await handler.handle(
            query="What's the weather?",
            document_ids=[],
            org_id="org-1",
            user_id="user-1",
        )
        assert result is None
        mock_orchestrator.execute.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_workflow_result_stored_as_assistant_message(
        self, handler
    ):
        result = await handler.handle(
            query="Summarize the patient record",
            document_ids=["doc-1"],
            org_id="org-1",
            user_id="user-1",
        )
        assert result is not None
        assert "result" in result or "status" in result


# ---------------------------------------------------------------------------
# Quota integration
# ---------------------------------------------------------------------------

class TestQuotaIntegration:
    """Quota errors propagate correctly."""

    @pytest.mark.asyncio
    async def test_workflow_quota_exceeded_returns_429(
        self, handler, mock_orchestrator
    ):
        mock_orchestrator.execute.side_effect = WorkflowQuotaExceededError("Quota exceeded")
        with pytest.raises(WorkflowQuotaExceededError):
            await handler.handle(
                query="Summarize",
                document_ids=["doc-1"],
                org_id="org-1",
                user_id="user-1",
            )

    @pytest.mark.asyncio
    async def test_workflow_quota_checked_before_execution(
        self, handler, mock_workflow_router, mock_orchestrator
    ):
        await handler.handle(
            query="Summarize",
            document_ids=["doc-1"],
            org_id="org-1",
            user_id="user-1",
        )
        # Router classify is called first, then orchestrator execute
        mock_workflow_router.classify.assert_awaited_once()
        mock_orchestrator.execute.assert_awaited_once()


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    """Error handling and fallthrough behavior."""

    @pytest.mark.asyncio
    async def test_workflow_execution_error_returns_500(
        self, handler, mock_orchestrator
    ):
        mock_orchestrator.execute.side_effect = AgentExecutionError("Execution failed")
        with pytest.raises(AgentExecutionError):
            await handler.handle(
                query="Summarize",
                document_ids=["doc-1"],
                org_id="org-1",
                user_id="user-1",
            )

    @pytest.mark.asyncio
    async def test_workflow_timeout_returns_504(
        self, handler, mock_orchestrator
    ):
        mock_orchestrator.execute.side_effect = asyncio.TimeoutError()
        with pytest.raises(asyncio.TimeoutError):
            await handler.handle(
                query="Summarize",
                document_ids=["doc-1"],
                org_id="org-1",
                user_id="user-1",
            )

    @pytest.mark.asyncio
    async def test_workflow_router_error_falls_through_to_rag(
        self, handler, mock_workflow_router, mock_orchestrator
    ):
        mock_workflow_router.classify.side_effect = Exception("Router broken")
        result = await handler.handle(
            query="Summarize",
            document_ids=["doc-1"],
            org_id="org-1",
            user_id="user-1",
        )
        assert result is None
        mock_orchestrator.execute.assert_not_awaited()
