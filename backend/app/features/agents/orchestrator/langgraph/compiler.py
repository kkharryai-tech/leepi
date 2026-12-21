"""GraphCompiler — converts YAML WorkflowDefinitions to LangGraph StateGraphs.

Reads parsed WorkflowDefinition objects and compiles them into LangGraph
StateGraph instances. Each workflow step becomes a LangGraph node (via
make_agent_node), and transitions become conditional edges (via
make_conditional_router).

Typical usage:
    compiler = GraphCompiler()
    graph = compiler.compile(definition, registry, branch_engine, cb)
    result = await graph.ainvoke(initial_state)
"""

import logging
from typing import Any, Optional

from langgraph.graph import StateGraph, START, END

from app.features.agents.orchestrator.langgraph.state import (
    LangGraphWorkflowState,
)
from app.features.agents.orchestrator.langgraph.nodes import make_agent_node
from app.features.agents.orchestrator.langgraph.hitl import make_approval_gate_node
from app.features.agents.orchestrator.langgraph.edges import (
    make_conditional_router,
    build_edge_mapping,
    END_SENTINEL,
)

logger = logging.getLogger(__name__)


class GraphCompiler:
    """Compiles YAML workflow definitions into LangGraph StateGraph instances.

    The compiler:
    1. Creates a StateGraph with LangGraphWorkflowState schema
    2. Adds a node for each workflow step (wrapping the agent)
    3. Wires sequential edges between steps
    4. Adds conditional edges where steps have transitions
    5. Compiles and returns the executable graph

    Attributes:
        None — stateless compiler, all context passed via method args.
    """

    def compile(
        self,
        definition: Any,
        registry: Any,
        branch_engine: Any,
        circuit_breaker: Any,
        step_timeout: int = 30,
        checkpointer: Any = None,
    ) -> Any:
        """Compile a WorkflowDefinition into a LangGraph CompiledStateGraph.

        Args:
            definition: Parsed WorkflowDefinition with steps and transitions.
            registry: AgentRegistry for looking up agents by name.
            branch_engine: BranchEngine for evaluating transitions.
            circuit_breaker: LLMCircuitBreaker for fail-fast protection.
            step_timeout: Per-step timeout in seconds.
            checkpointer: Optional LangGraph checkpointer for persistence.

        Returns:
            Compiled LangGraph graph ready for ainvoke()/astream().

        Raises:
            ValueError: If an agent name is not found in the registry.
        """
        steps = definition.steps
        step_names = [(s.name or s.agent) for s in steps]

        # Build the StateGraph
        graph = StateGraph(LangGraphWorkflowState)

        # Add a node for each step
        for i, step in enumerate(steps):
            step_name = step.name or step.agent
            step_config = dict(step.config) if step.config else {}

            # Approval gate steps use interrupt() instead of an agent.
            # The step type is set in the YAML definition:
            #   - name: review_extraction
            #     type: approval_gate
            #     config:
            #       prompt: "Review extracted data before report generation"
            #       timeout_hours: 48
            if getattr(step, "type", None) == "approval_gate":
                node_fn = make_approval_gate_node(
                    step_name=step_name,
                    prompt=step_config.get("prompt", "Review required"),
                    timeout_hours=step_config.get("timeout_hours", 24),
                )
            else:
                agent = registry.get(step.agent)
                node_fn = make_agent_node(
                    agent=agent,
                    step_config=step_config,
                    step_name=step_name,
                    circuit_breaker=circuit_breaker,
                    step_timeout=step_timeout,
                    optional=step.optional,
                )

            graph.add_node(step_name, node_fn)

        # Wire edges between steps
        # START -> first step
        graph.add_edge(START, step_names[0])

        for i, step in enumerate(steps):
            step_name = step.name or step.agent
            is_last = (i == len(steps) - 1)
            next_step = step_names[i + 1] if not is_last else None

            if step.transitions:
                # Step has transitions — add conditional edges
                router_fn = make_conditional_router(
                    step=step,
                    branch_engine=branch_engine,
                    next_sequential_step=next_step,
                )

                edge_mapping = build_edge_mapping(
                    step=step,
                    valid_steps=step_names,
                    next_sequential=next_step,
                )

                # Map __end__ sentinel to LangGraph END
                path_map = {}
                for key, value in edge_mapping.items():
                    if key == END_SENTINEL:
                        path_map[END_SENTINEL] = END
                    else:
                        path_map[key] = value

                graph.add_conditional_edges(step_name, router_fn, path_map)
            else:
                # No transitions — wire sequentially
                if is_last:
                    graph.add_edge(step_name, END)
                else:
                    graph.add_edge(step_name, next_step)

        # Compile the graph
        compile_kwargs = {}
        if checkpointer is not None:
            compile_kwargs["checkpointer"] = checkpointer

        compiled = graph.compile(**compile_kwargs)

        logger.info(
            f"graph_compiled workflow={definition.name} "
            f"nodes={len(step_names)} steps={step_names}"
        )

        return compiled

    def compile_all(
        self,
        parser: Any,
        registry: Any,
        branch_engine: Any,
        circuit_breaker: Any,
        step_timeout: int = 30,
        checkpointer: Any = None,
    ) -> dict[str, Any]:
        """Batch compile all workflow definitions into a cache dict.

        Iterates all workflows from the parser and compiles each one.
        Invalid workflows are logged and skipped (not fatal).

        Args:
            parser: WorkflowDefinitionParser with list_workflows() and load_by_name().
            registry: AgentRegistry for looking up agents.
            branch_engine: BranchEngine for evaluating transitions.
            circuit_breaker: LLMCircuitBreaker for fail-fast.
            step_timeout: Per-step timeout in seconds.
            checkpointer: Optional LangGraph checkpointer.

        Returns:
            Dict mapping {workflow_name: CompiledGraph}.
        """
        cache: dict[str, Any] = {}

        workflows = parser.list_workflows()
        for wf_info in workflows:
            name = wf_info.get("name", "")
            try:
                definition = parser.load_by_name(name)
                compiled = self.compile(
                    definition=definition,
                    registry=registry,
                    branch_engine=branch_engine,
                    circuit_breaker=circuit_breaker,
                    step_timeout=step_timeout,
                    checkpointer=checkpointer,
                )
                cache[name] = compiled
                logger.info(f"graph_cached workflow={name}")
            except Exception as e:
                logger.warning(
                    f"graph_compile_failed workflow={name} error={e}"
                )

        logger.info(
            f"graph_compile_all_complete total={len(cache)} "
            f"workflows={list(cache.keys())}"
        )
        return cache
