"""TDD tests for LangGraph graph compiler.

Tests written FIRST — RED until compiler.py is implemented.
Verifies: YAML-to-StateGraph compilation, sequential workflows,
conditional edges, optional steps, compile_all caching.
"""

from unittest.mock import MagicMock, AsyncMock

import pytest

from app.features.agents.schemas import (
    WorkflowDefinition,
    WorkflowStep,
    WorkflowTransition,
    RAGConfig,
)


def _make_agent(name: str):
    """Create a mock agent."""
    agent = AsyncMock()
    agent.name = name
    agent.execute = AsyncMock(return_value={"output": f"{name}_result"})
    return agent


def _make_registry(*agent_names):
    """Create a mock AgentRegistry with the given agent names."""
    registry = MagicMock()
    agents = {name: _make_agent(name) for name in agent_names}
    registry.get.side_effect = lambda name: agents.get(name)
    return registry


def _make_branch_engine():
    """Create a mock BranchEngine."""
    engine = MagicMock()
    engine.evaluate.return_value = None  # Default: no branch
    return engine


def _make_circuit_breaker():
    """Create a mock circuit breaker."""
    cb = MagicMock()
    cb.should_allow_request.return_value = True
    cb.record_success = MagicMock()
    cb.record_failure = MagicMock()
    return cb


def _make_sequential_workflow():
    """Create a 3-step sequential workflow definition."""
    return WorkflowDefinition(
        name="test_sequential",
        vertical="test",
        description="Test sequential workflow",
        steps=[
            WorkflowStep(agent="classifier", name="classify", config={}),
            WorkflowStep(agent="extractor", name="extract", config={}),
            WorkflowStep(agent="generator", name="generate", config={}),
        ],
    )


def _make_branching_workflow():
    """Create a workflow with conditional transitions."""
    return WorkflowDefinition(
        name="test_branching",
        vertical="test",
        description="Test branching workflow",
        steps=[
            WorkflowStep(
                agent="classifier",
                name="classify",
                config={},
                transitions=[
                    WorkflowTransition(when="category == 'lab'", goto="extract"),
                    WorkflowTransition(default="generate"),
                ],
            ),
            WorkflowStep(agent="extractor", name="extract", config={}),
            WorkflowStep(agent="generator", name="generate", config={}),
        ],
    )


def _make_optional_workflow():
    """Create a workflow with an optional step."""
    return WorkflowDefinition(
        name="test_optional",
        vertical="test",
        steps=[
            WorkflowStep(agent="classifier", name="classify", config={}),
            WorkflowStep(
                agent="cross_referencer", name="cross_ref",
                config={}, optional=True,
            ),
            WorkflowStep(agent="generator", name="generate", config={}),
        ],
    )


class TestGraphCompilerCompile:
    """Test GraphCompiler.compile() method."""

    def test_compiles_sequential_workflow(self):
        """3-step sequential workflow compiles to a valid graph."""
        from app.features.agents.orchestrator.langgraph.compiler import (
            GraphCompiler,
        )

        definition = _make_sequential_workflow()
        registry = _make_registry("classifier", "extractor", "generator")
        branch_engine = _make_branch_engine()
        cb = _make_circuit_breaker()

        compiler = GraphCompiler()
        graph = compiler.compile(
            definition=definition,
            registry=registry,
            branch_engine=branch_engine,
            circuit_breaker=cb,
            step_timeout=30,
        )

        # Graph should be compiled (has invoke/ainvoke method)
        assert hasattr(graph, "ainvoke") or hasattr(graph, "invoke")

    def test_compiles_branching_workflow(self):
        """Workflow with transitions compiles without error."""
        from app.features.agents.orchestrator.langgraph.compiler import (
            GraphCompiler,
        )

        definition = _make_branching_workflow()
        registry = _make_registry("classifier", "extractor", "generator")
        branch_engine = _make_branch_engine()
        cb = _make_circuit_breaker()

        compiler = GraphCompiler()
        graph = compiler.compile(
            definition=definition,
            registry=registry,
            branch_engine=branch_engine,
            circuit_breaker=cb,
            step_timeout=30,
        )

        assert hasattr(graph, "ainvoke") or hasattr(graph, "invoke")

    def test_compiles_optional_step_workflow(self):
        """Workflow with optional step compiles without error."""
        from app.features.agents.orchestrator.langgraph.compiler import (
            GraphCompiler,
        )

        definition = _make_optional_workflow()
        registry = _make_registry("classifier", "cross_referencer", "generator")
        branch_engine = _make_branch_engine()
        cb = _make_circuit_breaker()

        compiler = GraphCompiler()
        graph = compiler.compile(
            definition=definition,
            registry=registry,
            branch_engine=branch_engine,
            circuit_breaker=cb,
            step_timeout=30,
        )

        assert hasattr(graph, "ainvoke") or hasattr(graph, "invoke")

    @pytest.mark.asyncio
    async def test_sequential_graph_executes_all_steps(self):
        """Invoking sequential graph runs all 3 agents in order."""
        from app.features.agents.orchestrator.langgraph.compiler import (
            GraphCompiler,
        )
        from app.features.agents.orchestrator.langgraph.state import (
            create_initial_state,
        )

        definition = _make_sequential_workflow()
        registry = _make_registry("classifier", "extractor", "generator")
        branch_engine = _make_branch_engine()
        cb = _make_circuit_breaker()

        compiler = GraphCompiler()
        graph = compiler.compile(
            definition=definition,
            registry=registry,
            branch_engine=branch_engine,
            circuit_breaker=cb,
            step_timeout=30,
        )

        initial_state = create_initial_state(
            query="Test", document_ids=["doc-1"],
            user_id="u1", org_id="o1", execution_id="e1", tier="pro",
        )

        result = await graph.ainvoke(initial_state)

        # All 3 steps should have completed
        assert result["steps_completed"] == 3
        assert "classify" in result["results"]
        assert "extract" in result["results"]
        assert "generate" in result["results"]
        assert result["step_names"] == ["classify", "extract", "generate"]


class TestGraphCompilerCompileAll:
    """Test compile_all batch compilation."""

    def test_compile_all_returns_dict_of_graphs(self):
        """compile_all returns {workflow_name: CompiledGraph}."""
        from app.features.agents.orchestrator.langgraph.compiler import (
            GraphCompiler,
        )

        # Mock parser that returns 2 workflow definitions
        parser = MagicMock()
        parser.list_workflows.return_value = [
            {"name": "test_a", "vertical": "test"},
            {"name": "test_b", "vertical": "test"},
        ]
        parser.load_by_name.side_effect = lambda name: WorkflowDefinition(
            name=name,
            vertical="test",
            steps=[
                WorkflowStep(agent="classifier", name="classify", config={}),
                WorkflowStep(agent="generator", name="generate", config={}),
            ],
        )

        registry = _make_registry("classifier", "generator")
        branch_engine = _make_branch_engine()
        cb = _make_circuit_breaker()

        compiler = GraphCompiler()
        cache = compiler.compile_all(
            parser=parser,
            registry=registry,
            branch_engine=branch_engine,
            circuit_breaker=cb,
            step_timeout=30,
        )

        assert "test_a" in cache
        assert "test_b" in cache
        assert len(cache) == 2

    def test_compile_all_skips_invalid_workflows(self):
        """If a workflow fails to compile, it's skipped (not fatal)."""
        from app.features.agents.orchestrator.langgraph.compiler import (
            GraphCompiler,
        )

        parser = MagicMock()
        parser.list_workflows.return_value = [
            {"name": "good", "vertical": "test"},
            {"name": "bad", "vertical": "test"},
        ]

        def load_side_effect(name):
            if name == "bad":
                raise ValueError("Invalid workflow")
            return WorkflowDefinition(
                name=name, vertical="test",
                steps=[WorkflowStep(agent="classifier", name="classify", config={})],
            )

        parser.load_by_name.side_effect = load_side_effect

        registry = _make_registry("classifier")
        branch_engine = _make_branch_engine()
        cb = _make_circuit_breaker()

        compiler = GraphCompiler()
        cache = compiler.compile_all(
            parser=parser, registry=registry,
            branch_engine=branch_engine, circuit_breaker=cb,
            step_timeout=30,
        )

        assert "good" in cache
        assert "bad" not in cache
