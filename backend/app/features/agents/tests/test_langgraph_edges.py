"""TDD tests for LangGraph edge builder functions.

Tests written FIRST — RED until edges.py is implemented.
Verifies: conditional routing from YAML transitions, default fallback,
sequential fallback, edge mapping construction.
"""

from unittest.mock import MagicMock

import pytest

from app.features.agents.orchestrator.langgraph.state import create_initial_state


def _make_state(**overrides):
    """Create a test state with defaults."""
    state = create_initial_state(
        query="Test", document_ids=["doc-1"], user_id="u1",
        org_id="o1", execution_id="e1", tier="pro",
    )
    state.update(overrides)
    return state


def _make_mock_branch_engine(return_value=None):
    """Create a mock BranchEngine."""
    engine = MagicMock()
    engine.evaluate.return_value = return_value
    return engine


class TestMakeConditionalRouter:
    """Test make_conditional_router function."""

    def test_returns_next_step_from_branch_engine(self):
        """Router returns the step name from BranchEngine.evaluate()."""
        from app.features.agents.orchestrator.langgraph.edges import (
            make_conditional_router,
        )

        engine = _make_mock_branch_engine(return_value="generate")

        # Simulate a step with transitions
        step = MagicMock()
        step.name = "classify"
        step.transitions = [
            MagicMock(**{"model_dump.return_value": {"when": "category == 'lab'", "goto": "generate"}}),
        ]

        state = _make_state(results={"classify": {"category": "lab"}})

        router_fn = make_conditional_router(
            step=step,
            branch_engine=engine,
            next_sequential_step="extract",
        )

        result = router_fn(state)
        assert result == "generate"
        engine.evaluate.assert_called_once()

    def test_returns_sequential_step_when_no_match(self):
        """When BranchEngine returns None, router returns next sequential step."""
        from app.features.agents.orchestrator.langgraph.edges import (
            make_conditional_router,
        )

        engine = _make_mock_branch_engine(return_value=None)

        step = MagicMock()
        step.name = "classify"
        step.transitions = [
            MagicMock(**{"model_dump.return_value": {"when": "category == 'x'", "goto": "y"}}),
        ]

        state = _make_state(results={"classify": {"category": "lab"}})

        router_fn = make_conditional_router(
            step=step,
            branch_engine=engine,
            next_sequential_step="extract",
        )

        result = router_fn(state)
        assert result == "extract"

    def test_returns_end_when_last_step_no_match(self):
        """When last step and no match, router returns __end__."""
        from app.features.agents.orchestrator.langgraph.edges import (
            make_conditional_router,
        )

        engine = _make_mock_branch_engine(return_value=None)
        step = MagicMock()
        step.name = "generate"
        step.transitions = []

        state = _make_state(results={"generate": {"content": "report"}})

        router_fn = make_conditional_router(
            step=step,
            branch_engine=engine,
            next_sequential_step=None,  # Last step
        )

        result = router_fn(state)
        assert result == "__end__"

    def test_passes_correct_args_to_branch_engine(self):
        """Router passes transitions, step_result, and state_dict to engine."""
        from app.features.agents.orchestrator.langgraph.edges import (
            make_conditional_router,
        )

        engine = _make_mock_branch_engine(return_value="extract")
        step = MagicMock()
        step.name = "classify"
        transition = MagicMock()
        transition.model_dump.return_value = {"when": "x == 1", "goto": "extract"}
        step.transitions = [transition]

        state = _make_state(results={"classify": {"x": 1}})

        router_fn = make_conditional_router(
            step=step,
            branch_engine=engine,
            next_sequential_step="extract",
        )

        router_fn(state)

        # Verify args
        call_args = engine.evaluate.call_args
        transitions_arg = call_args[0][0]
        step_result_arg = call_args[0][1]
        state_arg = call_args[0][2]

        assert transitions_arg == [{"when": "x == 1", "goto": "extract"}]
        assert step_result_arg == {"x": 1}
        assert "query" in state_arg  # state_to_legacy_dict includes query


class TestBuildEdgeMapping:
    """Test build_edge_mapping function."""

    def test_builds_mapping_from_transitions(self):
        """Creates {target_name: target_name} for each unique goto/default."""
        from app.features.agents.orchestrator.langgraph.edges import (
            build_edge_mapping,
        )

        step = MagicMock()
        step.transitions = [
            MagicMock(goto="extract", default=None, branch=None),
            MagicMock(goto="generate", default=None, branch=None),
            MagicMock(goto=None, default="fallback", branch=None),
        ]

        valid_steps = ["classify", "extract", "generate", "fallback"]
        mapping = build_edge_mapping(step, valid_steps, next_sequential="extract")

        # Should include all reachable targets + sequential + __end__
        assert "extract" in mapping
        assert "generate" in mapping
        assert "fallback" in mapping
        assert "__end__" in mapping

    def test_includes_end_in_mapping(self):
        """Always includes __end__ as a possible target."""
        from app.features.agents.orchestrator.langgraph.edges import (
            build_edge_mapping,
        )

        step = MagicMock()
        step.transitions = []

        mapping = build_edge_mapping(step, ["a", "b"], next_sequential="b")
        assert "__end__" in mapping

    def test_includes_sequential_step(self):
        """Includes the next sequential step in mapping."""
        from app.features.agents.orchestrator.langgraph.edges import (
            build_edge_mapping,
        )

        step = MagicMock()
        step.transitions = [
            MagicMock(goto="branch_target", default=None, branch=None),
        ]

        mapping = build_edge_mapping(
            step, ["a", "branch_target", "next_step"], next_sequential="next_step"
        )
        assert "next_step" in mapping
