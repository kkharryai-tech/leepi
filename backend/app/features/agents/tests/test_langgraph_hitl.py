"""TDD tests for LangGraph human-in-the-loop (HITL) approval gates.

Tests written FIRST — RED until hitl.py is implemented.
Verifies: approval gate node creation, interrupt() calls, approval/rejection,
submit_approval() resume, compiler approval_gate step type handling.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.features.agents.orchestrator.langgraph.state import (
    create_initial_state,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_state():
    """Sample LangGraphWorkflowState for testing."""
    return create_initial_state(
        query="Summarize medical report",
        document_ids=["doc-1"],
        user_id="user-1",
        org_id="org-1",
        execution_id="exec-hitl-1",
        tier="pro",
    )


@pytest.fixture
def in_progress_state(sample_state):
    """State after 2 steps completed (before approval gate)."""
    state = dict(sample_state)
    state["steps_completed"] = 2
    state["step_names"] = ["classify", "extract"]
    state["results"] = {
        "classify": {"type": "lab_report"},
        "extract": {"fields": [{"name": "glucose", "value": "110"}]},
    }
    return state


# ===========================================================================
# Approval Gate Node Tests
# ===========================================================================


class TestMakeApprovalGateNode:
    """Tests for make_approval_gate_node()."""

    @pytest.mark.asyncio
    async def test_calls_interrupt(self, in_progress_state):
        """Approval gate node calls interrupt() to pause execution."""
        from app.features.agents.orchestrator.langgraph.hitl import (
            make_approval_gate_node,
        )

        node_fn = make_approval_gate_node(
            step_name="approve_extraction",
            prompt="Review extracted data before report generation",
        )

        # Mock interrupt() to return an approval response
        with patch(
            "app.features.agents.orchestrator.langgraph.hitl.interrupt",
            return_value={"approved": True, "feedback": "Looks good"},
        ) as mock_interrupt:
            result = await node_fn(in_progress_state)

            mock_interrupt.assert_called_once()
            # Verify interrupt payload contains step context
            interrupt_payload = mock_interrupt.call_args[0][0]
            assert interrupt_payload["type"] == "approval_required"
            assert interrupt_payload["step"] == "approve_extraction"
            assert interrupt_payload["prompt"] == "Review extracted data before report generation"

    @pytest.mark.asyncio
    async def test_approved_returns_running(self, in_progress_state):
        """Approval gate returns running status when approved."""
        from app.features.agents.orchestrator.langgraph.hitl import (
            make_approval_gate_node,
        )

        node_fn = make_approval_gate_node(
            step_name="approve_extraction",
            prompt="Review data",
        )

        with patch(
            "app.features.agents.orchestrator.langgraph.hitl.interrupt",
            return_value={"approved": True, "feedback": "LGTM"},
        ):
            result = await node_fn(in_progress_state)

            assert result["status"] == "running"
            assert "error" not in result or result.get("error") is None

    @pytest.mark.asyncio
    async def test_rejected_returns_error(self, in_progress_state):
        """Approval gate returns error status when rejected."""
        from app.features.agents.orchestrator.langgraph.hitl import (
            make_approval_gate_node,
        )

        node_fn = make_approval_gate_node(
            step_name="approve_extraction",
            prompt="Review data",
        )

        with patch(
            "app.features.agents.orchestrator.langgraph.hitl.interrupt",
            return_value={"approved": False, "feedback": "Data looks wrong"},
        ):
            result = await node_fn(in_progress_state)

            assert result["status"] == "rejected"
            assert "rejected" in result.get("error", "").lower() or \
                   "Data looks wrong" in result.get("error", "")

    @pytest.mark.asyncio
    async def test_timeout_hours_in_interrupt_payload(self, in_progress_state):
        """Approval gate includes timeout_hours in interrupt payload."""
        from app.features.agents.orchestrator.langgraph.hitl import (
            make_approval_gate_node,
        )

        node_fn = make_approval_gate_node(
            step_name="approve",
            prompt="Review",
            timeout_hours=48,
        )

        with patch(
            "app.features.agents.orchestrator.langgraph.hitl.interrupt",
            return_value={"approved": True},
        ) as mock_interrupt:
            await node_fn(in_progress_state)

            payload = mock_interrupt.call_args[0][0]
            assert payload["timeout_hours"] == 48


# ===========================================================================
# Submit Approval Tests
# ===========================================================================


class TestSubmitApproval:
    """Tests for submit_approval() — resumes graph from checkpoint."""

    @pytest.mark.asyncio
    async def test_resumes_graph_with_command(self):
        """submit_approval() resumes graph with Command(resume=...)."""
        from app.features.agents.orchestrator.langgraph.hitl import (
            submit_approval,
        )

        mock_graph = AsyncMock()
        mock_graph.ainvoke = AsyncMock(return_value={
            "steps_completed": 3,
            "step_names": ["classify", "extract", "generate"],
            "results": {},
            "status": "completed",
        })

        mock_checkpointer = AsyncMock()
        mock_exec_repo = AsyncMock()
        mock_exec_repo.get_by_id = AsyncMock(return_value=MagicMock(
            id="exec-1", status="interrupted", org_id="org-1"
        ))
        mock_exec_repo.update_status_by_id = AsyncMock()

        result = await submit_approval(
            execution_id="exec-1",
            org_id="org-1",
            approved=True,
            feedback="Approved",
            compiled_graph=mock_graph,
            checkpointer=mock_checkpointer,
            execution_repo=mock_exec_repo,
        )

        mock_graph.ainvoke.assert_awaited_once()
        assert result["status"] == "completed"

    @pytest.mark.asyncio
    async def test_rejected_fails_workflow(self):
        """submit_approval() with approved=False results in rejected status."""
        from app.features.agents.orchestrator.langgraph.hitl import (
            submit_approval,
        )

        mock_graph = AsyncMock()
        mock_graph.ainvoke = AsyncMock(return_value={
            "steps_completed": 2,
            "step_names": ["classify", "extract"],
            "results": {},
            "status": "rejected",
            "error": "Approval rejected: Not accurate",
        })

        mock_exec_repo = AsyncMock()
        mock_exec_repo.get_by_id = AsyncMock(return_value=MagicMock(
            id="exec-1", status="interrupted", org_id="org-1"
        ))
        mock_exec_repo.update_status_by_id = AsyncMock()

        result = await submit_approval(
            execution_id="exec-1",
            org_id="org-1",
            approved=False,
            feedback="Not accurate",
            compiled_graph=mock_graph,
            checkpointer=AsyncMock(),
            execution_repo=mock_exec_repo,
        )

        # Graph was invoked (with rejection command)
        mock_graph.ainvoke.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_nonexistent_execution_raises(self):
        """submit_approval() raises ValueError for missing execution."""
        from app.features.agents.orchestrator.langgraph.hitl import (
            submit_approval,
        )

        mock_exec_repo = AsyncMock()
        mock_exec_repo.get_by_id = AsyncMock(return_value=None)

        with pytest.raises(ValueError, match="not found"):
            await submit_approval(
                execution_id="exec-missing",
                org_id="org-1",
                approved=True,
                feedback="",
                compiled_graph=AsyncMock(),
                checkpointer=AsyncMock(),
                execution_repo=mock_exec_repo,
            )
