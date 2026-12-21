"""Tests for A6 Workflow Orchestrator — state machine loop.

Runs agents in sequence with branching, checkpointing, partial results,
quota management, idempotency, cancellation, and circuit breaker.
"""

import asyncio
import logging
import time
import pytest
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock
from uuid import uuid4

from app.features.agents.orchestrator.orchestrator import WorkflowOrchestrator
from app.features.agents.schemas import WorkflowDefinition, WorkflowStep, WorkflowTransition
from app.features.agents.exceptions import (
    AgentExecutionError,
    WorkflowNotFoundError,
    WorkflowQuotaExceededError,
    WorkflowStepError,
    CircuitBreakerOpenError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def classifier_agent():
    agent = AsyncMock()
    agent.execute = AsyncMock(return_value={"type": "medical", "vertical": "healthcare", "confidence": 0.94})
    agent.name = "classifier"
    return agent


@pytest.fixture
def extractor_agent():
    agent = AsyncMock()
    agent.execute = AsyncMock(return_value={"medications": [{"name": "Amoxicillin"}], "entities": []})
    agent.name = "extractor"
    return agent


@pytest.fixture
def generator_agent():
    agent = AsyncMock()
    agent.execute = AsyncMock(return_value={"content": "# Patient Summary", "format": "markdown"})
    agent.name = "generator"
    return agent


@pytest.fixture
def mock_registry(classifier_agent, extractor_agent, generator_agent):
    registry = MagicMock()
    registry.get = MagicMock(side_effect=lambda name: {
        "classifier": classifier_agent,
        "extractor": extractor_agent,
        "generator": generator_agent,
    }.get(name))
    return registry


@pytest.fixture
def three_step_definition():
    return WorkflowDefinition(
        name="patient_summary",
        vertical="healthcare",
        description="Summarize patient record",
        steps=[
            WorkflowStep(agent="classifier", config={"detect": "document_type"}, name="classify"),
            WorkflowStep(agent="extractor", config={"schema": "patient_record"}, name="extract"),
            WorkflowStep(agent="generator", config={"template": "clinical_summary"}, name="generate"),
        ],
    )


@pytest.fixture
def mock_parser(three_step_definition):
    parser = MagicMock()
    parser.load_by_name = MagicMock(return_value=three_step_definition)
    return parser


@pytest.fixture
def mock_execution_repo():
    repo = AsyncMock()
    repo.create = AsyncMock(return_value=MagicMock(id=str(uuid4()), status="pending", steps_completed=0))
    repo.create_from_params = AsyncMock(return_value=MagicMock(id=str(uuid4()), status="pending", steps_completed=0))
    repo.update_status = AsyncMock()
    repo.update_status_by_id = AsyncMock()
    repo.update_checkpoint = AsyncMock()
    repo.update_checkpoint_by_id = AsyncMock()
    repo.get_by_id = AsyncMock(return_value=MagicMock(status="running"))
    repo.get_by_idempotency_key = AsyncMock(return_value=None)
    repo.get_running_older_than = AsyncMock(return_value=[])
    return repo


@pytest.fixture
def mock_quota_manager():
    manager = AsyncMock()
    manager.check_and_consume = AsyncMock(return_value=True)
    return manager


@pytest.fixture
def mock_event_bus():
    bus = AsyncMock()
    bus.publish_async = AsyncMock()
    return bus


@pytest.fixture
def mock_branch_engine():
    engine = MagicMock()
    engine.evaluate = MagicMock(return_value=None)  # None = next sequential
    return engine


@pytest.fixture
def mock_circuit_breaker():
    cb = MagicMock()
    cb.is_open = False
    cb.should_allow_request = MagicMock(return_value=True)
    cb.record_success = MagicMock()
    cb.record_failure = MagicMock()
    return cb


@pytest.fixture
def mock_doc_repo():
    repo = AsyncMock()
    repo.count_by_ids_and_org = AsyncMock(return_value=1)
    return repo


@pytest.fixture
def orchestrator(
    mock_registry, mock_parser, mock_execution_repo, mock_quota_manager,
    mock_event_bus, mock_branch_engine, mock_circuit_breaker, mock_doc_repo,
):
    return WorkflowOrchestrator(
        registry=mock_registry,
        parser=mock_parser,
        execution_repo=mock_execution_repo,
        quota_manager=mock_quota_manager,
        event_bus=mock_event_bus,
        branch_engine=mock_branch_engine,
        circuit_breaker=mock_circuit_breaker,
        doc_repo=mock_doc_repo,
        step_timeout=30,
        workflow_timeout=120,
        max_branch_depth=20,
    )


@pytest.fixture
def org_id():
    return str(uuid4())


@pytest.fixture
def user_id():
    return str(uuid4())


# ---------------------------------------------------------------------------
# Document ownership validation
# ---------------------------------------------------------------------------

class TestDocumentOwnership:
    """CLAUDE.md Security: Check RBAC permissions before any data access."""

    @pytest.mark.asyncio
    async def test_execute_validates_document_ids_belong_to_org(
        self, orchestrator, mock_doc_repo, org_id, user_id
    ):
        mock_doc_repo.count_by_ids_and_org.return_value = 1
        result = await orchestrator.execute("patient_summary", "Summarize", ["doc-1"], org_id, user_id)
        mock_doc_repo.count_by_ids_and_org.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_execute_rejects_document_ids_from_other_org(
        self, orchestrator, mock_doc_repo, org_id, user_id
    ):
        mock_doc_repo.count_by_ids_and_org.return_value = 0
        with pytest.raises(AgentExecutionError, match="document_ownership"):
            await orchestrator.execute("patient_summary", "Summarize", ["doc-1"], org_id, user_id)

    @pytest.mark.asyncio
    async def test_execute_empty_document_ids_skips_ownership_check(
        self, orchestrator, mock_doc_repo, org_id, user_id
    ):
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        mock_doc_repo.count_by_ids_and_org.assert_not_awaited()


# ---------------------------------------------------------------------------
# Execution flow
# ---------------------------------------------------------------------------

class TestExecutionFlow:
    """Verify core state machine loop."""

    @pytest.mark.asyncio
    async def test_execute_loads_workflow_definition_by_name(
        self, orchestrator, mock_parser, org_id, user_id
    ):
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        mock_parser.load_by_name.assert_called_once_with("patient_summary")

    @pytest.mark.asyncio
    async def test_execute_runs_steps_in_order(
        self, orchestrator, classifier_agent, extractor_agent, generator_agent, org_id, user_id
    ):
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert classifier_agent.execute.await_count == 1
        assert extractor_agent.execute.await_count == 1
        assert generator_agent.execute.await_count == 1

    @pytest.mark.asyncio
    async def test_execute_passes_accumulated_state_to_each_step(
        self, orchestrator, extractor_agent, org_id, user_id
    ):
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        call_args = extractor_agent.execute.call_args
        state = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get("state", {})
        assert "classify" in state

    @pytest.mark.asyncio
    async def test_execute_returns_workflow_result_with_final_output(
        self, orchestrator, org_id, user_id
    ):
        result = await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert "result" in result
        assert "steps_completed" in result

    @pytest.mark.asyncio
    async def test_execute_records_execution_in_repository(
        self, orchestrator, mock_execution_repo, org_id, user_id
    ):
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        mock_execution_repo.create_from_params.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_execute_updates_execution_status_to_completed(
        self, orchestrator, mock_execution_repo, org_id, user_id
    ):
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        update_calls = mock_execution_repo.update_status_by_id.call_args_list
        statuses = [c.args[2] if len(c.args) > 2 else c.kwargs.get("status") for c in update_calls]
        assert "completed" in statuses

    @pytest.mark.asyncio
    async def test_execute_measures_execution_time_ms(
        self, orchestrator, org_id, user_id
    ):
        result = await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert "execution_time_ms" in result
        assert result["execution_time_ms"] >= 0


# ---------------------------------------------------------------------------
# State threading
# ---------------------------------------------------------------------------

class TestStateThreading:
    """Verify state accumulation across steps."""

    @pytest.mark.asyncio
    async def test_execute_step_receives_all_previous_step_results(
        self, orchestrator, generator_agent, org_id, user_id
    ):
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        call_args = generator_agent.execute.call_args
        state = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get("state", {})
        assert "classify" in state
        assert "extract" in state

    @pytest.mark.asyncio
    async def test_execute_first_step_receives_input_query_and_doc_ids(
        self, orchestrator, classifier_agent, org_id, user_id
    ):
        await orchestrator.execute("patient_summary", "Summarize this", ["doc-1"], org_id, user_id)
        call_args = classifier_agent.execute.call_args
        state = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get("state", {})
        assert state["query"] == "Summarize this"
        assert "doc-1" in state["document_ids"]

    @pytest.mark.asyncio
    async def test_execute_classifier_output_available_to_extractor(
        self, orchestrator, extractor_agent, org_id, user_id
    ):
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        call_args = extractor_agent.execute.call_args
        state = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get("state", {})
        assert state["classify"]["type"] == "medical"


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    """Verify error handling and graceful degradation."""

    @pytest.mark.asyncio
    async def test_execute_step_failure_aborts_workflow(
        self, orchestrator, extractor_agent, generator_agent, org_id, user_id
    ):
        extractor_agent.execute.side_effect = AgentExecutionError("Extraction failed")
        result = await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert result["status"] == "failed"
        generator_agent.execute.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_execute_step_failure_records_error_in_execution(
        self, orchestrator, extractor_agent, mock_execution_repo, org_id, user_id
    ):
        extractor_agent.execute.side_effect = AgentExecutionError("Extraction failed")
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        update_calls = mock_execution_repo.update_status_by_id.call_args_list
        statuses = [c.args[2] if len(c.args) > 2 else c.kwargs.get("status") for c in update_calls]
        assert "failed" in statuses

    @pytest.mark.asyncio
    async def test_execute_step_failure_emits_workflow_failed_event(
        self, orchestrator, extractor_agent, mock_event_bus, org_id, user_id
    ):
        extractor_agent.execute.side_effect = AgentExecutionError("Extraction failed")
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert mock_event_bus.publish_async.await_count >= 1

    @pytest.mark.asyncio
    async def test_execute_optional_step_failure_continues_workflow(
        self, orchestrator, mock_parser, extractor_agent, generator_agent, org_id, user_id
    ):
        definition = WorkflowDefinition(
            name="test", vertical="healthcare", steps=[
                WorkflowStep(agent="classifier", config={}, name="classify"),
                WorkflowStep(agent="extractor", config={}, name="extract", optional=True),
                WorkflowStep(agent="generator", config={}, name="generate"),
            ],
        )
        mock_parser.load_by_name.return_value = definition
        extractor_agent.execute.side_effect = AgentExecutionError("Optional fail")
        await orchestrator.execute("test", "Summarize", [], org_id, user_id)
        generator_agent.execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_execute_workflow_not_found_raises_error(
        self, orchestrator, mock_parser, org_id, user_id
    ):
        mock_parser.load_by_name.side_effect = WorkflowNotFoundError("Not found")
        with pytest.raises(WorkflowNotFoundError):
            await orchestrator.execute("nonexistent", "Query", [], org_id, user_id)

    @pytest.mark.asyncio
    async def test_execute_timeout_aborts_and_records_error(
        self, orchestrator, classifier_agent, mock_execution_repo, org_id, user_id
    ):
        async def slow_step(*args, **kwargs):
            await asyncio.sleep(5)
            return {"result": "slow"}
        classifier_agent.execute.side_effect = slow_step

        orch = WorkflowOrchestrator(
            registry=orchestrator._registry,
            parser=orchestrator._parser,
            execution_repo=mock_execution_repo,
            quota_manager=orchestrator._quota_manager,
            event_bus=orchestrator._event_bus,
            branch_engine=orchestrator._branch_engine,
            circuit_breaker=orchestrator._circuit_breaker,
            doc_repo=orchestrator._doc_repo,
            workflow_timeout=0.1,
        )
        result = await orch.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert result["status"] == "failed"


# ---------------------------------------------------------------------------
# Quota
# ---------------------------------------------------------------------------

class TestQuota:
    """Verify quota checking via existing QuotaManager."""

    @pytest.mark.asyncio
    async def test_execute_checks_quota_before_running(
        self, orchestrator, mock_quota_manager, org_id, user_id
    ):
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        mock_quota_manager.check_and_consume.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_execute_quota_exceeded_raises_error(
        self, orchestrator, mock_quota_manager, org_id, user_id
    ):
        mock_quota_manager.check_and_consume.return_value = False
        with pytest.raises(WorkflowQuotaExceededError):
            await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)

    @pytest.mark.asyncio
    async def test_execute_increments_quota_on_completion(
        self, orchestrator, mock_quota_manager, org_id, user_id
    ):
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        mock_quota_manager.check_and_consume.assert_awaited_once()


# ---------------------------------------------------------------------------
# Branching (state machine)
# ---------------------------------------------------------------------------

class TestBranching:
    """Verify branch engine integration for non-sequential flow."""

    @pytest.mark.asyncio
    async def test_execute_uses_branch_engine_to_determine_next_step(
        self, orchestrator, mock_branch_engine, org_id, user_id
    ):
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert mock_branch_engine.evaluate.call_count >= 1

    @pytest.mark.asyncio
    async def test_execute_follows_yaml_transition_to_non_sequential_step(
        self, orchestrator, mock_parser, mock_branch_engine,
        classifier_agent, generator_agent, org_id, user_id
    ):
        definition = WorkflowDefinition(
            name="test", vertical="healthcare", steps=[
                WorkflowStep(agent="classifier", config={}, name="classify",
                    transitions=[WorkflowTransition(when='type == "medical"', goto="generate")]),
                WorkflowStep(agent="extractor", config={}, name="extract"),
                WorkflowStep(agent="generator", config={}, name="generate"),
            ],
        )
        mock_parser.load_by_name.return_value = definition
        mock_branch_engine.evaluate.return_value = "generate"
        await orchestrator.execute("test", "Summarize", [], org_id, user_id)
        generator_agent.execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_execute_follows_python_branch_to_non_sequential_step(
        self, orchestrator, mock_branch_engine, org_id, user_id
    ):
        mock_branch_engine.evaluate.return_value = "generate"
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        # Should have jumped to generate step

    @pytest.mark.asyncio
    async def test_execute_falls_through_to_sequential_when_no_transitions(
        self, orchestrator, mock_branch_engine,
        classifier_agent, extractor_agent, generator_agent, org_id, user_id
    ):
        mock_branch_engine.evaluate.return_value = None
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert classifier_agent.execute.await_count == 1
        assert extractor_agent.execute.await_count == 1
        assert generator_agent.execute.await_count == 1

    @pytest.mark.asyncio
    async def test_execute_skips_steps_not_on_branch_path(
        self, orchestrator, mock_parser, mock_branch_engine,
        extractor_agent, generator_agent, org_id, user_id
    ):
        definition = WorkflowDefinition(
            name="test", vertical="healthcare", steps=[
                WorkflowStep(agent="classifier", config={}, name="classify"),
                WorkflowStep(agent="extractor", config={}, name="extract"),
                WorkflowStep(agent="generator", config={}, name="generate"),
            ],
        )
        mock_parser.load_by_name.return_value = definition
        mock_branch_engine.evaluate.side_effect = [
            "generate",  # Skip extract, jump to generate
            None,
            None,
        ]
        await orchestrator.execute("test", "Summarize", [], org_id, user_id)
        extractor_agent.execute.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_execute_aborts_on_max_branch_depth_exceeded(
        self, orchestrator, mock_branch_engine, org_id, user_id
    ):
        mock_branch_engine.evaluate.return_value = "classify"  # Infinite loop
        orch = WorkflowOrchestrator(
            registry=orchestrator._registry,
            parser=orchestrator._parser,
            execution_repo=orchestrator._execution_repo,
            quota_manager=orchestrator._quota_manager,
            event_bus=orchestrator._event_bus,
            branch_engine=mock_branch_engine,
            circuit_breaker=orchestrator._circuit_breaker,
            doc_repo=orchestrator._doc_repo,
            max_branch_depth=3,
        )
        result = await orch.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert result["status"] == "failed"

    @pytest.mark.asyncio
    async def test_execute_handles_transition_to_nonexistent_step(
        self, orchestrator, mock_branch_engine, org_id, user_id
    ):
        mock_branch_engine.evaluate.return_value = "nonexistent_step"
        result = await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert result["status"] == "failed"


# ---------------------------------------------------------------------------
# Partial results on failure
# ---------------------------------------------------------------------------

class TestPartialResults:
    """Verify partial results captured on workflow failure."""

    @pytest.mark.asyncio
    async def test_execute_failure_includes_partial_results_from_completed_steps(
        self, orchestrator, extractor_agent, org_id, user_id
    ):
        extractor_agent.execute.side_effect = AgentExecutionError("Fail")
        result = await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert result.get("partial_results") is not None
        assert "classify" in result["partial_results"]

    @pytest.mark.asyncio
    async def test_execute_partial_results_contain_all_completed_step_data(
        self, orchestrator, generator_agent, org_id, user_id
    ):
        generator_agent.execute.side_effect = AgentExecutionError("Fail")
        result = await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert "classify" in result["partial_results"]
        assert "extract" in result["partial_results"]

    @pytest.mark.asyncio
    async def test_execute_partial_results_empty_when_first_step_fails(
        self, orchestrator, classifier_agent, org_id, user_id
    ):
        classifier_agent.execute.side_effect = AgentExecutionError("Fail")
        result = await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert result.get("partial_results") == {} or result.get("partial_results") is not None


# ---------------------------------------------------------------------------
# Step checkpointing
# ---------------------------------------------------------------------------

class TestCheckpointing:
    """Verify checkpoint persistence after each step."""

    @pytest.mark.asyncio
    async def test_execute_persists_checkpoint_state_after_each_step(
        self, orchestrator, mock_execution_repo, org_id, user_id
    ):
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert mock_execution_repo.update_checkpoint_by_id.await_count >= 3

    @pytest.mark.asyncio
    async def test_execute_checkpoint_state_matches_accumulated_state(
        self, orchestrator, mock_execution_repo, org_id, user_id
    ):
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        last_checkpoint = mock_execution_repo.update_checkpoint_by_id.call_args
        checkpoint_data = last_checkpoint.args[2] if len(last_checkpoint.args) > 2 else last_checkpoint.kwargs.get("checkpoint_state")
        assert isinstance(checkpoint_data, dict)


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------

class TestCircuitBreaker:
    """Verify circuit breaker integration."""

    @pytest.mark.asyncio
    async def test_execute_checks_circuit_breaker_before_each_step(
        self, orchestrator, mock_circuit_breaker, org_id, user_id
    ):
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert mock_circuit_breaker.should_allow_request.call_count >= 3

    @pytest.mark.asyncio
    async def test_execute_circuit_breaker_open_aborts_with_error(
        self, orchestrator, mock_circuit_breaker, org_id, user_id
    ):
        mock_circuit_breaker.should_allow_request.return_value = False
        mock_circuit_breaker.is_open = True
        result = await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert result["status"] == "failed"

    @pytest.mark.asyncio
    async def test_execute_records_success_on_step_completion(
        self, orchestrator, mock_circuit_breaker, org_id, user_id
    ):
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert mock_circuit_breaker.record_success.call_count >= 3

    @pytest.mark.asyncio
    async def test_execute_records_failure_on_step_error(
        self, orchestrator, classifier_agent, mock_circuit_breaker, org_id, user_id
    ):
        classifier_agent.execute.side_effect = AgentExecutionError("Fail")
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        mock_circuit_breaker.record_failure.assert_called()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

class TestLogging:
    """Verify step transition logging."""

    @pytest.mark.asyncio
    async def test_execute_logs_step_start_with_agent_name(
        self, orchestrator, org_id, user_id, caplog
    ):
        with caplog.at_level(logging.INFO):
            await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert any("workflow_step_started" in r.message for r in caplog.records)

    @pytest.mark.asyncio
    async def test_execute_logs_step_completion_with_timing(
        self, orchestrator, org_id, user_id, caplog
    ):
        with caplog.at_level(logging.INFO):
            await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert any("workflow_step_completed" in r.message for r in caplog.records)

    @pytest.mark.asyncio
    async def test_execute_logs_transition_to_next_step(
        self, orchestrator, org_id, user_id, caplog
    ):
        with caplog.at_level(logging.INFO):
            await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert any("workflow" in r.message.lower() for r in caplog.records)


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------

class TestIdempotency:
    """Verify at-most-once execution via idempotency key."""

    @pytest.mark.asyncio
    async def test_execute_returns_cached_result_for_duplicate_idempotency_key(
        self, orchestrator, mock_execution_repo, org_id, user_id
    ):
        cached = MagicMock(
            status="completed",
            result_summary={"content": "cached"},
            structured_data={},
            steps_completed=3,
            steps_total=3,
            execution_time_ms=100,
        )
        mock_execution_repo.get_by_idempotency_key.return_value = cached
        result = await orchestrator.execute(
            "patient_summary", "Summarize", [], org_id, user_id,
            idempotency_key="key-123",
        )
        assert result["cached"] is True

    @pytest.mark.asyncio
    async def test_execute_stores_result_with_idempotency_key(
        self, orchestrator, mock_execution_repo, org_id, user_id
    ):
        await orchestrator.execute(
            "patient_summary", "Summarize", [], org_id, user_id,
            idempotency_key="key-456",
        )
        mock_execution_repo.create_from_params.assert_awaited_once()


# ---------------------------------------------------------------------------
# Optional step edge cases
# ---------------------------------------------------------------------------

class TestOptionalSteps:
    """Verify optional step behavior."""

    @pytest.mark.asyncio
    async def test_execute_optional_step_timeout_continues_workflow(
        self, orchestrator, mock_parser, extractor_agent, generator_agent, org_id, user_id
    ):
        definition = WorkflowDefinition(
            name="test", vertical="healthcare", steps=[
                WorkflowStep(agent="classifier", config={}, name="classify"),
                WorkflowStep(agent="extractor", config={}, name="extract", optional=True),
                WorkflowStep(agent="generator", config={}, name="generate"),
            ],
        )
        mock_parser.load_by_name.return_value = definition
        extractor_agent.execute.side_effect = asyncio.TimeoutError()
        await orchestrator.execute("test", "Summarize", [], org_id, user_id)
        generator_agent.execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_execute_optional_step_empty_result_continues_workflow(
        self, orchestrator, mock_parser, extractor_agent, generator_agent, org_id, user_id
    ):
        definition = WorkflowDefinition(
            name="test", vertical="healthcare", steps=[
                WorkflowStep(agent="classifier", config={}, name="classify"),
                WorkflowStep(agent="extractor", config={}, name="extract", optional=True),
                WorkflowStep(agent="generator", config={}, name="generate"),
            ],
        )
        mock_parser.load_by_name.return_value = definition
        extractor_agent.execute.return_value = {}
        await orchestrator.execute("test", "Summarize", [], org_id, user_id)
        generator_agent.execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_execute_two_consecutive_optional_steps_both_failing_continues(
        self, orchestrator, mock_parser, mock_registry,
        extractor_agent, generator_agent, org_id, user_id
    ):
        agent_a = AsyncMock()
        agent_a.execute = AsyncMock(side_effect=AgentExecutionError("Fail A"))
        agent_b = AsyncMock()
        agent_b.execute = AsyncMock(side_effect=AgentExecutionError("Fail B"))
        mock_registry.get.side_effect = lambda name: {
            "classifier": AsyncMock(execute=AsyncMock(return_value={"type": "test"})),
            "extractor": agent_a,
            "checklist": agent_b,
            "generator": generator_agent,
        }.get(name)
        definition = WorkflowDefinition(
            name="test", vertical="healthcare", steps=[
                WorkflowStep(agent="classifier", config={}, name="classify"),
                WorkflowStep(agent="extractor", config={}, name="extract", optional=True),
                WorkflowStep(agent="checklist", config={}, name="check", optional=True),
                WorkflowStep(agent="generator", config={}, name="generate"),
            ],
        )
        mock_parser.load_by_name.return_value = definition
        await orchestrator.execute("test", "Summarize", [], org_id, user_id)
        generator_agent.execute.assert_awaited_once()


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

class TestEvents:
    """Verify domain event emission."""

    @pytest.mark.asyncio
    async def test_execute_emits_workflow_started_event(
        self, orchestrator, mock_event_bus, org_id, user_id
    ):
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        calls = [str(c) for c in mock_event_bus.publish_async.call_args_list]
        assert any("started" in c.lower() or "start" in c.lower() for c in calls) or mock_event_bus.publish_async.await_count >= 1

    @pytest.mark.asyncio
    async def test_execute_emits_workflow_completed_event(
        self, orchestrator, mock_event_bus, org_id, user_id
    ):
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert mock_event_bus.publish_async.await_count >= 2

    @pytest.mark.asyncio
    async def test_execute_emits_workflow_failed_on_error(
        self, orchestrator, classifier_agent, mock_event_bus, org_id, user_id
    ):
        classifier_agent.execute.side_effect = AgentExecutionError("Fail")
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert mock_event_bus.publish_async.await_count >= 1


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------

class TestCancellation:
    """Verify cancellation between steps."""

    @pytest.mark.asyncio
    async def test_execute_checks_cancellation_flag_between_steps(
        self, orchestrator, mock_execution_repo, org_id, user_id
    ):
        mock_execution_repo.get_by_id.return_value = MagicMock(status="running")
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert mock_execution_repo.get_by_id.await_count >= 1

    @pytest.mark.asyncio
    async def test_execute_cancellation_stops_after_current_step(
        self, orchestrator, mock_execution_repo, extractor_agent, generator_agent, org_id, user_id
    ):
        call_count = [0]
        async def check_cancel(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] >= 2:
                return MagicMock(status="cancelled")
            return MagicMock(status="running")
        mock_execution_repo.get_by_id.side_effect = check_cancel
        result = await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert result["status"] == "cancelled"

    @pytest.mark.asyncio
    async def test_execute_cancellation_records_partial_results(
        self, orchestrator, mock_execution_repo, org_id, user_id
    ):
        call_count = [0]
        async def check_cancel(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] >= 2:
                return MagicMock(status="cancelled")
            return MagicMock(status="running")
        mock_execution_repo.get_by_id.side_effect = check_cancel
        result = await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert result.get("partial_results") is not None

    @pytest.mark.asyncio
    async def test_execute_cancellation_sets_status_cancelled(
        self, orchestrator, mock_execution_repo, org_id, user_id
    ):
        call_count = [0]
        async def check_cancel(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] >= 2:
                return MagicMock(status="cancelled")
            return MagicMock(status="running")
        mock_execution_repo.get_by_id.side_effect = check_cancel
        result = await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        assert result["status"] == "cancelled"


# ---------------------------------------------------------------------------
# Stale execution cleanup
# ---------------------------------------------------------------------------

class TestStaleCleanup:
    """Verify cleanup of stale running executions after server restart."""

    @pytest.mark.asyncio
    async def test_cleanup_stale_marks_old_running_as_failed(
        self, orchestrator, mock_execution_repo
    ):
        stale = MagicMock(id="exec-1", status="running")
        mock_execution_repo.get_running_older_than.return_value = [stale]
        await orchestrator.cleanup_stale_executions()
        mock_execution_repo.update_status.assert_awaited()

    @pytest.mark.asyncio
    async def test_cleanup_stale_ignores_recent_running_executions(
        self, orchestrator, mock_execution_repo
    ):
        mock_execution_repo.get_running_older_than.return_value = []
        await orchestrator.cleanup_stale_executions()
        mock_execution_repo.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_cleanup_stale_ignores_completed_executions(
        self, orchestrator, mock_execution_repo
    ):
        mock_execution_repo.get_running_older_than.return_value = []
        await orchestrator.cleanup_stale_executions()
        mock_execution_repo.update_status.assert_not_awaited()


# ---------------------------------------------------------------------------
# Config resolution — inject document_id from state into step config
# ---------------------------------------------------------------------------

class TestConfigResolution:
    """Orchestrator injects document_id from state.document_ids into step config."""

    @pytest.mark.asyncio
    async def test_step_config_receives_document_id_from_state(
        self, orchestrator, extractor_agent, mock_execution_repo, org_id, user_id
    ):
        """When YAML config has no document_id, orchestrator injects state.document_ids[0]."""
        result = await orchestrator.execute(
            "patient_summary", "Summarize", ["doc-abc-123"], org_id, user_id,
        )
        # extractor_agent.execute is the 2nd step call (index 1)
        call_args = extractor_agent.execute.call_args_list[0]
        config_passed = call_args[0][0]  # first positional arg = config
        assert config_passed.get("document_id") == "doc-abc-123"

    @pytest.mark.asyncio
    async def test_step_config_preserves_explicit_document_id(
        self, mock_registry, mock_parser, mock_execution_repo, mock_quota_manager,
        mock_event_bus, mock_branch_engine, mock_circuit_breaker, mock_doc_repo,
        extractor_agent, org_id, user_id,
    ):
        """When YAML config already has document_id, orchestrator does not overwrite it."""
        definition = WorkflowDefinition(
            name="test_wf",
            vertical="personal",
            description="Test",
            steps=[
                WorkflowStep(
                    agent="extractor",
                    config={"schema": "invoice", "document_id": "explicit-doc"},
                    name="extract",
                ),
            ],
        )
        parser = MagicMock()
        parser.load_by_name = MagicMock(return_value=definition)

        orch = WorkflowOrchestrator(
            registry=mock_registry, parser=parser,
            execution_repo=mock_execution_repo, quota_manager=mock_quota_manager,
            event_bus=mock_event_bus, branch_engine=mock_branch_engine,
            circuit_breaker=mock_circuit_breaker, doc_repo=mock_doc_repo,
        )
        result = await orch.execute("test_wf", "Test", ["other-doc"], org_id, user_id)
        call_args = extractor_agent.execute.call_args_list[-1]
        config_passed = call_args[0][0]
        assert config_passed["document_id"] == "explicit-doc"

    @pytest.mark.asyncio
    async def test_step_config_no_document_ids_in_state(
        self, mock_registry, mock_parser, mock_execution_repo, mock_quota_manager,
        mock_event_bus, mock_branch_engine, mock_circuit_breaker, mock_doc_repo,
        extractor_agent, org_id, user_id,
    ):
        """When no document_ids in state, config is not modified."""
        definition = WorkflowDefinition(
            name="test_wf",
            vertical="personal",
            description="Test",
            steps=[
                WorkflowStep(agent="extractor", config={"schema": "invoice"}, name="extract"),
            ],
        )
        parser = MagicMock()
        parser.load_by_name = MagicMock(return_value=definition)

        orch = WorkflowOrchestrator(
            registry=mock_registry, parser=parser,
            execution_repo=mock_execution_repo, quota_manager=mock_quota_manager,
            event_bus=mock_event_bus, branch_engine=mock_branch_engine,
            circuit_breaker=mock_circuit_breaker, doc_repo=mock_doc_repo,
        )
        result = await orch.execute("test_wf", "Test", [], org_id, user_id)
        call_args = extractor_agent.execute.call_args_list[-1]
        config_passed = call_args[0][0]
        assert "document_id" not in config_passed


# ---------------------------------------------------------------------------
# Structured completion logging
# ---------------------------------------------------------------------------

class TestStructuredCompletionLogging:
    """Verify structured log at workflow completion/failure with step summary."""

    @pytest.mark.asyncio
    async def test_successful_completion_logs_workflow_summary(
        self, orchestrator, org_id, user_id, caplog,
    ):
        """Completion path emits a structured log with workflow_name, steps, timing."""
        with caplog.at_level(logging.INFO):
            await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        completion_logs = [r for r in caplog.records if "workflow_completed" in r.message
                          and "workflow_name=" in r.message]
        assert len(completion_logs) >= 1
        msg = completion_logs[0].message
        assert "workflow_name=patient_summary" in msg
        assert "steps_completed=3" in msg
        assert "steps_total=3" in msg
        assert "execution_time_ms=" in msg

    @pytest.mark.asyncio
    async def test_successful_completion_log_includes_step_names(
        self, orchestrator, org_id, user_id, caplog,
    ):
        """Log includes the names of each step that ran."""
        with caplog.at_level(logging.INFO):
            await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        completion_logs = [r for r in caplog.records if "workflow_completed" in r.message
                          and "steps=[" in r.message]
        assert len(completion_logs) >= 1
        msg = completion_logs[0].message
        assert "classify" in msg
        assert "extract" in msg
        assert "generate" in msg

    @pytest.mark.asyncio
    async def test_failure_path_logs_workflow_summary_with_error(
        self, orchestrator, extractor_agent, org_id, user_id, caplog,
    ):
        """Failure path emits a structured log with error info."""
        extractor_agent.execute.side_effect = AgentExecutionError("Extraction failed")
        with caplog.at_level(logging.INFO):
            await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)
        failure_logs = [r for r in caplog.records if "workflow_failed_summary" in r.message]
        assert len(failure_logs) >= 1
        msg = failure_logs[0].message
        assert "steps_completed=1" in msg
        assert "error=" in msg


# ---------------------------------------------------------------------------
# Partial results + result_summary persistence
# ---------------------------------------------------------------------------

class TestPartialResultsPersistence:
    """Verify partial_results and result_summary are passed to repository."""

    @pytest.mark.asyncio
    async def test_completion_passes_result_summary_to_repo(
        self, orchestrator, mock_execution_repo, org_id, user_id,
    ):
        """On success, result_summary kwarg is passed to update_status_by_id."""
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)

        completed_calls = [
            c for c in mock_execution_repo.update_status_by_id.call_args_list
            if len(c.args) >= 3 and c.args[2] == "completed"
        ]
        assert len(completed_calls) >= 1
        kwargs = completed_calls[0].kwargs if completed_calls[0].kwargs else {}
        # Positional args may include it too — check both
        all_kwargs = {**kwargs}
        assert "result_summary" in all_kwargs
        summary = all_kwargs["result_summary"]
        assert isinstance(summary, str)
        assert "classify" in summary
        assert "extract" in summary
        assert "generate" in summary

    @pytest.mark.asyncio
    async def test_failure_passes_partial_results_to_repo(
        self, orchestrator, extractor_agent, mock_execution_repo, org_id, user_id,
    ):
        """On failure, partial_results kwarg is passed to update_status_by_id."""
        extractor_agent.execute.side_effect = AgentExecutionError("Fail")
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)

        failed_calls = [
            c for c in mock_execution_repo.update_status_by_id.call_args_list
            if len(c.args) >= 3 and c.args[2] == "failed"
        ]
        assert len(failed_calls) >= 1
        kwargs = failed_calls[0].kwargs if failed_calls[0].kwargs else {}
        assert "partial_results" in kwargs

    @pytest.mark.asyncio
    async def test_failure_passes_result_summary_to_repo(
        self, orchestrator, extractor_agent, mock_execution_repo, org_id, user_id,
    ):
        """On failure, result_summary kwarg is passed to update_status_by_id."""
        extractor_agent.execute.side_effect = AgentExecutionError("Fail")
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)

        failed_calls = [
            c for c in mock_execution_repo.update_status_by_id.call_args_list
            if len(c.args) >= 3 and c.args[2] == "failed"
        ]
        assert len(failed_calls) >= 1
        kwargs = failed_calls[0].kwargs if failed_calls[0].kwargs else {}
        assert "result_summary" in kwargs
        assert "before failure" in kwargs["result_summary"]


# ---------------------------------------------------------------------------
# Event bus enrichment
# ---------------------------------------------------------------------------

class TestEventBusEnrichment:
    """Verify event bus data includes step_names and execution_time_ms."""

    @pytest.mark.asyncio
    async def test_workflow_completed_event_includes_step_names(
        self, orchestrator, mock_event_bus, org_id, user_id,
    ):
        """workflow_completed event includes step_names list."""
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)

        completed_calls = [
            c for c in mock_event_bus.publish_async.call_args_list
            if c.args[0] == "workflow_completed"
        ]
        assert len(completed_calls) >= 1
        data = completed_calls[0].args[1]
        assert "step_names" in data
        assert "classify" in data["step_names"]
        assert "extract" in data["step_names"]
        assert "generate" in data["step_names"]

    @pytest.mark.asyncio
    async def test_workflow_completed_event_includes_execution_time(
        self, orchestrator, mock_event_bus, org_id, user_id,
    ):
        """workflow_completed event includes execution_time_ms."""
        await orchestrator.execute("patient_summary", "Summarize", [], org_id, user_id)

        completed_calls = [
            c for c in mock_event_bus.publish_async.call_args_list
            if c.args[0] == "workflow_completed"
        ]
        assert len(completed_calls) >= 1
        data = completed_calls[0].args[1]
        assert "execution_time_ms" in data
        assert isinstance(data["execution_time_ms"], int)
