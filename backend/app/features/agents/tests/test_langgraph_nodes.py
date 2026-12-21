"""TDD tests for LangGraph node wrapper functions.

Tests written FIRST — RED until nodes.py is implemented.
Verifies: agent wrapping, config resolution, RAG context propagation,
circuit breaker recording, timeout handling, optional step behavior.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.features.agents.orchestrator.langgraph.state import (
    LangGraphWorkflowState,
    create_initial_state,
)


def _make_state(**overrides) -> LangGraphWorkflowState:
    """Create a test state with sensible defaults."""
    defaults = create_initial_state(
        query="Test query",
        document_ids=["doc-1"],
        user_id="user-1",
        org_id="org-1",
        execution_id="exec-1",
        tier="pro",
    )
    defaults.update(overrides)
    return defaults


def _make_mock_agent(name: str = "extractor", result: dict = None):
    """Create a mock agent with async execute()."""
    agent = AsyncMock()
    agent.name = name
    agent.execute = AsyncMock(return_value=result or {"output": "extracted"})
    return agent


def _make_mock_circuit_breaker(allow: bool = True):
    """Create a mock circuit breaker."""
    cb = MagicMock()
    cb.should_allow_request.return_value = allow
    cb.record_success = MagicMock()
    cb.record_failure = MagicMock()
    return cb


class TestMakeAgentNode:
    """Test make_agent_node wrapper function."""

    @pytest.mark.asyncio
    async def test_calls_agent_execute_with_correct_args(self):
        """Node calls agent.execute(config, state_dict, org_id)."""
        from app.features.agents.orchestrator.langgraph.nodes import make_agent_node

        agent = _make_mock_agent(result={"category": "lab_report"})
        cb = _make_mock_circuit_breaker()
        state = _make_state()

        node_fn = make_agent_node(
            agent=agent,
            step_config={"prompt_template": "classify"},
            step_name="classify",
            circuit_breaker=cb,
            step_timeout=30,
        )

        update = await node_fn(state)

        # Agent was called
        agent.execute.assert_called_once()
        call_args = agent.execute.call_args
        config = call_args[0][0] if call_args[0] else call_args[1].get("config", call_args.kwargs.get("config"))

        # Config should include document_id from state
        assert "document_id" in config or "prompt_template" in config

    @pytest.mark.asyncio
    async def test_returns_state_update_with_results(self):
        """Node returns dict with results key containing step result."""
        from app.features.agents.orchestrator.langgraph.nodes import make_agent_node

        agent = _make_mock_agent(result={"category": "lab_report"})
        cb = _make_mock_circuit_breaker()
        state = _make_state()

        node_fn = make_agent_node(
            agent=agent,
            step_config={},
            step_name="classify",
            circuit_breaker=cb,
            step_timeout=30,
        )

        update = await node_fn(state)

        assert "results" in update
        assert "classify" in update["results"]
        assert update["results"]["classify"]["category"] == "lab_report"

    @pytest.mark.asyncio
    async def test_increments_steps_completed(self):
        """Node increments steps_completed counter."""
        from app.features.agents.orchestrator.langgraph.nodes import make_agent_node

        agent = _make_mock_agent()
        cb = _make_mock_circuit_breaker()
        state = _make_state(steps_completed=2)

        node_fn = make_agent_node(
            agent=agent, step_config={}, step_name="extract",
            circuit_breaker=cb, step_timeout=30,
        )

        update = await node_fn(state)
        assert update["steps_completed"] == 3

    @pytest.mark.asyncio
    async def test_appends_step_name(self):
        """Node appends step name to step_names list."""
        from app.features.agents.orchestrator.langgraph.nodes import make_agent_node

        agent = _make_mock_agent()
        cb = _make_mock_circuit_breaker()
        state = _make_state(step_names=["classify"])

        node_fn = make_agent_node(
            agent=agent, step_config={}, step_name="extract",
            circuit_breaker=cb, step_timeout=30,
        )

        update = await node_fn(state)
        assert update["step_names"] == ["classify", "extract"]

    @pytest.mark.asyncio
    async def test_injects_document_id_from_state(self):
        """When config lacks document_id, inject from state.document_ids[0]."""
        from app.features.agents.orchestrator.langgraph.nodes import make_agent_node

        agent = _make_mock_agent()
        cb = _make_mock_circuit_breaker()
        state = _make_state(document_ids=["doc-abc"])

        node_fn = make_agent_node(
            agent=agent, step_config={"prompt": "test"},
            step_name="extract", circuit_breaker=cb, step_timeout=30,
        )

        await node_fn(state)

        call_config = agent.execute.call_args[0][0]
        assert call_config["document_id"] == "doc-abc"

    @pytest.mark.asyncio
    async def test_does_not_overwrite_existing_document_id(self):
        """When config has document_id, don't overwrite it."""
        from app.features.agents.orchestrator.langgraph.nodes import make_agent_node

        agent = _make_mock_agent()
        cb = _make_mock_circuit_breaker()
        state = _make_state(document_ids=["doc-abc"])

        node_fn = make_agent_node(
            agent=agent,
            step_config={"document_id": "doc-specific"},
            step_name="extract", circuit_breaker=cb, step_timeout=30,
        )

        await node_fn(state)

        call_config = agent.execute.call_args[0][0]
        assert call_config["document_id"] == "doc-specific"

    @pytest.mark.asyncio
    async def test_propagates_rag_context(self):
        """When agent returns _rag_context, it's extracted to state."""
        from app.features.agents.orchestrator.langgraph.nodes import make_agent_node

        rag_context = {"text": "context", "token_count": 100}
        agent = _make_mock_agent(
            result={"chunks": 5, "_rag_context": rag_context}
        )
        cb = _make_mock_circuit_breaker()
        state = _make_state()

        node_fn = make_agent_node(
            agent=agent, step_config={}, step_name="retrieve",
            circuit_breaker=cb, step_timeout=30,
        )

        update = await node_fn(state)

        assert update["rag_context"] == rag_context
        # _rag_context is preserved in step result (matches old orchestrator behavior)
        assert "_rag_context" in update["results"]["retrieve"]

    @pytest.mark.asyncio
    async def test_records_circuit_breaker_success(self):
        """On success, records success on circuit breaker."""
        from app.features.agents.orchestrator.langgraph.nodes import make_agent_node

        agent = _make_mock_agent()
        cb = _make_mock_circuit_breaker()
        state = _make_state()

        node_fn = make_agent_node(
            agent=agent, step_config={}, step_name="classify",
            circuit_breaker=cb, step_timeout=30,
        )

        await node_fn(state)
        cb.record_success.assert_called_once()

    @pytest.mark.asyncio
    async def test_records_circuit_breaker_failure_on_error(self):
        """On failure, records failure on circuit breaker and re-raises."""
        from app.features.agents.orchestrator.langgraph.nodes import make_agent_node

        agent = _make_mock_agent()
        agent.execute.side_effect = RuntimeError("LLM failed")
        cb = _make_mock_circuit_breaker()
        state = _make_state()

        node_fn = make_agent_node(
            agent=agent, step_config={}, step_name="classify",
            circuit_breaker=cb, step_timeout=30, optional=False,
        )

        with pytest.raises(RuntimeError, match="LLM failed"):
            await node_fn(state)

        cb.record_failure.assert_called_once()

    @pytest.mark.asyncio
    async def test_optional_step_catches_error(self):
        """When optional=True, errors are caught and empty result returned."""
        from app.features.agents.orchestrator.langgraph.nodes import make_agent_node

        agent = _make_mock_agent()
        agent.execute.side_effect = RuntimeError("Optional step failed")
        cb = _make_mock_circuit_breaker()
        state = _make_state()

        node_fn = make_agent_node(
            agent=agent, step_config={}, step_name="cross_ref",
            circuit_breaker=cb, step_timeout=30, optional=True,
        )

        update = await node_fn(state)

        # Should NOT raise — optional step catches and returns empty result
        assert update["results"]["cross_ref"] == {"_skipped": True, "_error": "Optional step failed"}
        cb.record_failure.assert_called_once()

    @pytest.mark.asyncio
    async def test_circuit_breaker_open_returns_error(self):
        """When circuit breaker is open, node returns error status."""
        from app.features.agents.orchestrator.langgraph.nodes import make_agent_node

        agent = _make_mock_agent()
        cb = _make_mock_circuit_breaker(allow=False)
        state = _make_state()

        node_fn = make_agent_node(
            agent=agent, step_config={}, step_name="classify",
            circuit_breaker=cb, step_timeout=30,
        )

        with pytest.raises(RuntimeError, match="circuit_breaker_open"):
            await node_fn(state)

        # Agent should NOT have been called
        agent.execute.assert_not_called()
