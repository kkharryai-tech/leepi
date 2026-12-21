"""TDD tests for LangGraph orchestrator executor.

Tests written FIRST — RED until executor.py is implemented.
Verifies: execute() interface parity with WorkflowOrchestrator,
idempotency, ownership validation, quota check, event emission,
timeout handling, status updates, partial results.
"""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.features.agents.schemas import (
    WorkflowDefinition,
    WorkflowStep,
    WorkflowTransition,
)


def _make_mock_agent(name: str, result: dict = None, delay: float = 0):
    """Create a mock agent with async execute()."""
    agent = AsyncMock()
    agent.name = name

    async def _execute(config, state, org_id):
        if delay > 0:
            await asyncio.sleep(delay)
        return result or {"output": f"{name}_done"}

    agent.execute = AsyncMock(side_effect=_execute)
    return agent


def _make_registry(*agent_names):
    """Create a mock AgentRegistry."""
    registry = MagicMock()
    agents = {name: _make_mock_agent(name) for name in agent_names}
    registry.get.side_effect = lambda name: agents[name]
    return registry


def _make_definition():
    """3-step sequential workflow."""
    return WorkflowDefinition(
        name="test_workflow",
        vertical="test",
        steps=[
            WorkflowStep(agent="classifier", name="classify", config={}),
            WorkflowStep(agent="extractor", name="extract", config={}),
            WorkflowStep(agent="generator", name="generate", config={}),
        ],
    )


def _make_parser(definition=None):
    """Create a mock parser."""
    parser = MagicMock()
    definition = definition or _make_definition()
    parser.load_by_name.return_value = definition
    parser.list_workflows.return_value = [
        {"name": definition.name, "vertical": definition.vertical},
    ]
    return parser


def _make_execution_repo():
    """Create a mock execution repository."""
    repo = AsyncMock()
    repo.create_from_params = AsyncMock(return_value=MagicMock(id="exec-new"))
    repo.get_by_idempotency_key = AsyncMock(return_value=None)
    repo.get_by_id = AsyncMock(return_value=MagicMock(status="running"))
    repo.update_status_by_id = AsyncMock()
    repo.update_checkpoint_by_id = AsyncMock()
    return repo


def _make_event_bus():
    """Create a mock event bus."""
    bus = AsyncMock()
    bus.publish_async = AsyncMock()
    return bus


def _make_quota_manager(allow=True):
    """Create a mock quota manager."""
    manager = AsyncMock()
    manager.check_and_consume = AsyncMock(return_value=allow)
    return manager


def _make_doc_repo(valid_count=1):
    """Create a mock document repository."""
    repo = AsyncMock()
    repo.count_by_ids_and_org = AsyncMock(return_value=valid_count)
    return repo


def _make_branch_engine():
    """Create a mock branch engine."""
    engine = MagicMock()
    engine.evaluate.return_value = None
    return engine


def _make_circuit_breaker():
    """Create a mock circuit breaker."""
    cb = MagicMock()
    cb.should_allow_request.return_value = True
    cb.record_success = MagicMock()
    cb.record_failure = MagicMock()
    return cb


class TestLangGraphOrchestratorExecute:
    """Test LangGraphOrchestrator.execute() method."""

    @pytest.mark.asyncio
    async def test_execute_returns_completed_status(self):
        """Successful execution returns status=completed."""
        from app.features.agents.orchestrator.langgraph.executor import (
            LangGraphOrchestrator,
        )

        orchestrator = LangGraphOrchestrator(
            registry=_make_registry("classifier", "extractor", "generator"),
            parser=_make_parser(),
            execution_repo=_make_execution_repo(),
            quota_manager=_make_quota_manager(),
            event_bus=_make_event_bus(),
            branch_engine=_make_branch_engine(),
            circuit_breaker=_make_circuit_breaker(),
            doc_repo=_make_doc_repo(),
        )

        result = await orchestrator.execute(
            workflow_name="test_workflow",
            query="Test query",
            document_ids=["doc-1"],
            org_id="org-1",
            user_id="user-1",
        )

        assert result["status"] == "completed"
        assert result["steps_completed"] == 3
        assert "result" in result

    @pytest.mark.asyncio
    async def test_execute_returns_step_names(self):
        """Result includes step_names list."""
        from app.features.agents.orchestrator.langgraph.executor import (
            LangGraphOrchestrator,
        )

        orchestrator = LangGraphOrchestrator(
            registry=_make_registry("classifier", "extractor", "generator"),
            parser=_make_parser(),
            execution_repo=_make_execution_repo(),
            quota_manager=_make_quota_manager(),
            event_bus=_make_event_bus(),
            branch_engine=_make_branch_engine(),
            circuit_breaker=_make_circuit_breaker(),
            doc_repo=_make_doc_repo(),
        )

        result = await orchestrator.execute(
            workflow_name="test_workflow",
            query="Test",
            document_ids=["doc-1"],
            org_id="org-1",
            user_id="user-1",
        )

        assert result["step_names"] == ["classify", "extract", "generate"]

    @pytest.mark.asyncio
    async def test_execute_includes_execution_time(self):
        """Result includes execution_time_ms."""
        from app.features.agents.orchestrator.langgraph.executor import (
            LangGraphOrchestrator,
        )

        orchestrator = LangGraphOrchestrator(
            registry=_make_registry("classifier", "extractor", "generator"),
            parser=_make_parser(),
            execution_repo=_make_execution_repo(),
            quota_manager=_make_quota_manager(),
            event_bus=_make_event_bus(),
            branch_engine=_make_branch_engine(),
            circuit_breaker=_make_circuit_breaker(),
            doc_repo=_make_doc_repo(),
        )

        result = await orchestrator.execute(
            workflow_name="test_workflow",
            query="Test",
            document_ids=["doc-1"],
            org_id="org-1",
            user_id="user-1",
        )

        assert "execution_time_ms" in result
        assert isinstance(result["execution_time_ms"], int)

    @pytest.mark.asyncio
    async def test_execute_with_pre_created_execution_id(self):
        """When execution_id provided, skips record creation and quota."""
        from app.features.agents.orchestrator.langgraph.executor import (
            LangGraphOrchestrator,
        )

        exec_repo = _make_execution_repo()
        quota = _make_quota_manager()

        orchestrator = LangGraphOrchestrator(
            registry=_make_registry("classifier", "extractor", "generator"),
            parser=_make_parser(),
            execution_repo=exec_repo,
            quota_manager=quota,
            event_bus=_make_event_bus(),
            branch_engine=_make_branch_engine(),
            circuit_breaker=_make_circuit_breaker(),
            doc_repo=_make_doc_repo(),
        )

        result = await orchestrator.execute(
            workflow_name="test_workflow",
            query="Test",
            document_ids=["doc-1"],
            org_id="org-1",
            user_id="user-1",
            execution_id="exec-pre-created",
        )

        assert result["status"] == "completed"
        # Should NOT have created a new execution record
        exec_repo.create_from_params.assert_not_called()
        # Should NOT have checked quota
        quota.check_and_consume.assert_not_called()

    @pytest.mark.asyncio
    async def test_execute_emits_started_and_completed_events(self):
        """Events workflow_started and workflow_completed are emitted."""
        from app.features.agents.orchestrator.langgraph.executor import (
            LangGraphOrchestrator,
        )

        event_bus = _make_event_bus()

        orchestrator = LangGraphOrchestrator(
            registry=_make_registry("classifier", "extractor", "generator"),
            parser=_make_parser(),
            execution_repo=_make_execution_repo(),
            quota_manager=_make_quota_manager(),
            event_bus=event_bus,
            branch_engine=_make_branch_engine(),
            circuit_breaker=_make_circuit_breaker(),
            doc_repo=_make_doc_repo(),
        )

        await orchestrator.execute(
            workflow_name="test_workflow",
            query="Test",
            document_ids=["doc-1"],
            org_id="org-1",
            user_id="user-1",
            execution_id="exec-1",
        )

        # Check events were published
        calls = event_bus.publish_async.call_args_list
        event_names = [c[0][0] for c in calls]
        assert "workflow_started" in event_names
        assert "workflow_completed" in event_names

    @pytest.mark.asyncio
    async def test_execute_updates_execution_status(self):
        """Execution record is updated with completed status."""
        from app.features.agents.orchestrator.langgraph.executor import (
            LangGraphOrchestrator,
        )

        exec_repo = _make_execution_repo()

        orchestrator = LangGraphOrchestrator(
            registry=_make_registry("classifier", "extractor", "generator"),
            parser=_make_parser(),
            execution_repo=exec_repo,
            quota_manager=_make_quota_manager(),
            event_bus=_make_event_bus(),
            branch_engine=_make_branch_engine(),
            circuit_breaker=_make_circuit_breaker(),
            doc_repo=_make_doc_repo(),
        )

        await orchestrator.execute(
            workflow_name="test_workflow",
            query="Test",
            document_ids=["doc-1"],
            org_id="org-1",
            user_id="user-1",
            execution_id="exec-1",
        )

        exec_repo.update_status_by_id.assert_called()
        # First positional arg should be execution_id
        call_args = exec_repo.update_status_by_id.call_args
        assert call_args[0][0] == "exec-1"


class TestLangGraphOrchestratorQuota:
    """Test quota and ownership validation."""

    @pytest.mark.asyncio
    async def test_quota_exceeded_raises(self):
        """When quota check fails, raises WorkflowQuotaExceededError."""
        from app.features.agents.orchestrator.langgraph.executor import (
            LangGraphOrchestrator,
        )
        from app.features.agents.exceptions import WorkflowQuotaExceededError

        orchestrator = LangGraphOrchestrator(
            registry=_make_registry("classifier"),
            parser=_make_parser(),
            execution_repo=_make_execution_repo(),
            quota_manager=_make_quota_manager(allow=False),
            event_bus=_make_event_bus(),
            branch_engine=_make_branch_engine(),
            circuit_breaker=_make_circuit_breaker(),
            doc_repo=_make_doc_repo(),
        )

        with pytest.raises(WorkflowQuotaExceededError):
            await orchestrator.execute(
                workflow_name="test_workflow",
                query="Test",
                document_ids=["doc-1"],
                org_id="org-1",
                user_id="user-1",
            )

    @pytest.mark.asyncio
    async def test_document_ownership_validation_fails(self):
        """When doc ownership check fails, raises AgentExecutionError."""
        from app.features.agents.orchestrator.langgraph.executor import (
            LangGraphOrchestrator,
        )
        from app.features.agents.exceptions import AgentExecutionError

        orchestrator = LangGraphOrchestrator(
            registry=_make_registry("classifier"),
            parser=_make_parser(),
            execution_repo=_make_execution_repo(),
            quota_manager=_make_quota_manager(),
            event_bus=_make_event_bus(),
            branch_engine=_make_branch_engine(),
            circuit_breaker=_make_circuit_breaker(),
            doc_repo=_make_doc_repo(valid_count=0),  # 0 of 1 docs belong
        )

        with pytest.raises(AgentExecutionError):
            await orchestrator.execute(
                workflow_name="test_workflow",
                query="Test",
                document_ids=["doc-1"],
                org_id="org-1",
                user_id="user-1",
            )


class TestLangGraphOrchestratorIdempotency:
    """Test idempotency key handling."""

    @pytest.mark.asyncio
    async def test_idempotent_returns_cached_result(self):
        """When idempotency_key matches existing execution, returns cached."""
        from app.features.agents.orchestrator.langgraph.executor import (
            LangGraphOrchestrator,
        )

        exec_repo = _make_execution_repo()
        cached_execution = MagicMock()
        cached_execution.status = "completed"
        cached_execution.result_summary = "3/3 steps"
        cached_execution.structured_data = {}
        cached_execution.steps_completed = 3
        cached_execution.steps_total = 3
        cached_execution.execution_time_ms = 500
        exec_repo.get_by_idempotency_key = AsyncMock(return_value=cached_execution)

        orchestrator = LangGraphOrchestrator(
            registry=_make_registry("classifier"),
            parser=_make_parser(),
            execution_repo=exec_repo,
            quota_manager=_make_quota_manager(),
            event_bus=_make_event_bus(),
            branch_engine=_make_branch_engine(),
            circuit_breaker=_make_circuit_breaker(),
            doc_repo=_make_doc_repo(),
        )

        result = await orchestrator.execute(
            workflow_name="test_workflow",
            query="Test",
            document_ids=["doc-1"],
            org_id="org-1",
            user_id="user-1",
            idempotency_key="dedup-123",
        )

        assert result["cached"] is True
        assert result["status"] == "completed"
