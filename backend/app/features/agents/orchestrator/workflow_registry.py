"""Unified Workflow Registry — merges Python and JSON workflows.

# ARCHITECTURE DECISION (Feb 2026):
# This registry provides a single lookup interface for all workflows
# regardless of their definition format:
#   - Python workflows (primary): Direct LangGraph StateGraph via build_graph()
#   - JSON workflows (legacy): Parsed WorkflowDefinition → GraphCompiler
#
# Python-first lookup priority: if a workflow name exists in both Python
# and JSON, the Python version wins. This allows incremental migration
# of legacy JSON workflows to Python without breaking existing references.
#
# All new workflows MUST be Python. JSON exists only for the 25 legacy
# workflows that power the dropdown UI and future visual builder.

Provides get_compiled_graph(), get_definition(), list_all(), and
source detection via has_python()/has_json().
"""

import logging
from typing import Any, Optional

from app.features.agents.exceptions import WorkflowNotFoundError
from app.features.agents.orchestrator.langgraph.compiler import GraphCompiler
from app.features.agents.orchestrator.parser import WorkflowDefinitionParser
from app.features.agents.orchestrator.python_loader import PythonWorkflowLoader

logger = logging.getLogger(__name__)


class WorkflowRegistry:
    """Unified lookup for Python and JSON workflow definitions.

    Merges Python workflows (via PythonWorkflowLoader) and JSON/YAML
    workflows (via WorkflowDefinitionParser) into a single interface.
    Python workflows take priority when both exist for the same name.

    Attributes:
        _parser: JSON/YAML workflow parser for legacy definitions.
        _python_loader: Python workflow module loader.
        _compiler: GraphCompiler for compiling JSON definitions.
        _graph_cache: Cache of compiled graphs from both sources.
        _registry: Agent registry (needed for JSON graph compilation).
        _branch_engine: Branch engine (needed for JSON graph compilation).
        _circuit_breaker: Circuit breaker (needed for JSON graph compilation).
        _step_timeout: Step timeout (needed for JSON graph compilation).
        _checkpointer: Optional checkpointer (needed for graph compilation).
    """

    def __init__(
        self,
        parser: WorkflowDefinitionParser,
        python_loader: PythonWorkflowLoader,
        registry: Any = None,
        branch_engine: Any = None,
        circuit_breaker: Any = None,
        step_timeout: int = 30,
        checkpointer: Any = None,
    ) -> None:
        """Initialize WorkflowRegistry.

        Args:
            parser: JSON/YAML workflow parser.
            python_loader: Python workflow module loader.
            registry: Agent registry for JSON graph compilation.
            branch_engine: Branch engine for JSON graph compilation.
            circuit_breaker: Circuit breaker for JSON graph compilation.
            step_timeout: Per-step timeout in seconds.
            checkpointer: Optional LangGraph checkpointer.
        """
        self._parser = parser
        self._python_loader = python_loader
        self._compiler = GraphCompiler()
        self._graph_cache: dict[str, Any] = {}
        self._registry = registry
        self._branch_engine = branch_engine
        self._circuit_breaker = circuit_breaker
        self._step_timeout = step_timeout
        self._checkpointer = checkpointer

    def set_graph_deps(
        self,
        registry: Any,
        branch_engine: Any,
        circuit_breaker: Any,
        step_timeout: int = 30,
        checkpointer: Any = None,
    ) -> None:
        """Set dependencies needed for graph compilation.

        Called after construction when deps aren't available at init time
        (e.g., because registry needs WorkflowRegistry to exist first).

        Args:
            registry: Agent registry for looking up agents.
            branch_engine: Branch engine for transition evaluation.
            circuit_breaker: LLM circuit breaker.
            step_timeout: Per-step timeout in seconds.
            checkpointer: Optional LangGraph checkpointer.
        """
        self._registry = registry
        self._branch_engine = branch_engine
        self._circuit_breaker = circuit_breaker
        self._step_timeout = step_timeout
        self._checkpointer = checkpointer

    def get_compiled_graph(self, name: str) -> Any:
        """Get a compiled LangGraph graph by workflow name.

        Python-first lookup: checks Python workflows first, then falls
        back to JSON definitions compiled via GraphCompiler.

        Args:
            name: Workflow name.

        Returns:
            Compiled LangGraph graph.

        Raises:
            WorkflowNotFoundError: If no workflow matches the name.
        """
        # Check cache first
        if name in self._graph_cache:
            return self._graph_cache[name]

        # Python workflows: call build_graph() directly
        if self._python_loader.has(name):
            entry = self._python_loader.load(name)
            compiled = entry.build_graph(
                registry=self._registry,
                branch_engine=self._branch_engine,
                circuit_breaker=self._circuit_breaker,
                step_timeout=self._step_timeout,
                checkpointer=self._checkpointer,
            )
            self._graph_cache[name] = compiled
            logger.info(f"python_graph_compiled workflow={name}")
            return compiled

        # JSON/YAML workflows: parse definition → compile via GraphCompiler
        try:
            definition = self._parser.load_by_name(name)
        except WorkflowNotFoundError:
            raise WorkflowNotFoundError(f"Workflow not found: {name}")

        compiled = self._compiler.compile(
            definition=definition,
            registry=self._registry,
            branch_engine=self._branch_engine,
            circuit_breaker=self._circuit_breaker,
            step_timeout=self._step_timeout,
            checkpointer=self._checkpointer,
        )
        self._graph_cache[name] = compiled
        logger.info(f"json_graph_compiled workflow={name}")
        return compiled

    def compile_from_definition_dict(self, name: str, definition_dict: dict) -> Any:
        """Compile and cache a graph from a raw definition dict.

        Used for custom (DB-stored) workflows that aren't in the JSON parser
        or Python loader. Parses the dict into WorkflowDefinition, compiles
        via GraphCompiler, and caches under the given name.

        Args:
            name: Cache key for this compiled graph.
            definition_dict: Raw definition dict matching WorkflowDefinition schema.

        Returns:
            Compiled LangGraph graph.
        """
        from app.features.agents.schemas import WorkflowDefinition

        definition = WorkflowDefinition(**definition_dict)
        compiled = self._compiler.compile(
            definition=definition,
            registry=self._registry,
            branch_engine=self._branch_engine,
            circuit_breaker=self._circuit_breaker,
            step_timeout=self._step_timeout,
            checkpointer=self._checkpointer,
        )
        self._graph_cache[name] = compiled
        logger.info(f"custom_graph_compiled workflow={name}")
        return compiled

    def get_definition(self, name: str) -> Any:
        """Get a WorkflowDefinition for JSON/YAML workflows.

        Only works for JSON/YAML workflows. Python workflows don't have
        a WorkflowDefinition — use get_workflow_source() to check.

        Args:
            name: Workflow name.

        Returns:
            WorkflowDefinition from the parser.

        Raises:
            WorkflowNotFoundError: If no JSON/YAML workflow matches.
        """
        return self._parser.load_by_name(name)

    def get_workflow_source(self, name: str) -> Optional[str]:
        """Determine the source type of a workflow.

        Args:
            name: Workflow name.

        Returns:
            "python" if Python workflow, "json" if JSON/YAML, None if not found.
        """
        if self._python_loader.has(name):
            return "python"
        try:
            self._parser.load_by_name(name)
            return "json"
        except WorkflowNotFoundError:
            return None

    def get_step_count(self, name: str) -> int:
        """Get the number of steps in a workflow.

        For JSON workflows, returns len(definition.steps).
        For Python workflows, returns the step_count from WORKFLOW_META
        or 0 if not specified.

        Args:
            name: Workflow name.

        Returns:
            Number of steps, or 0 if unknown.
        """
        if self._python_loader.has(name):
            entry = self._python_loader.load(name)
            return entry.meta.get("step_count", 0)
        try:
            definition = self._parser.load_by_name(name)
            return len(definition.steps)
        except WorkflowNotFoundError:
            # Custom/generated workflows: check compiled graph cache
            compiled = self._graph_cache.get(name)
            if compiled is not None:
                # LangGraph nodes minus __start__ and __end__
                try:
                    nodes = [n for n in compiled.get_graph().nodes if n not in ("__start__", "__end__")]
                    return len(nodes)
                except Exception:
                    pass
            return 0

    def has_python(self, name: str) -> bool:
        """Check if a Python workflow exists with this name."""
        return self._python_loader.has(name)

    def has_json(self, name: str) -> bool:
        """Check if a JSON/YAML workflow exists with this name."""
        try:
            self._parser.load_by_name(name)
            return True
        except WorkflowNotFoundError:
            return False

    def list_all(self) -> dict[str, list[dict]]:
        """List all workflows from both sources, grouped by vertical.

        # ARCHITECTURE DECISION: Python workflows and JSON workflows are
        # merged into a single listing. Each entry includes a "source"
        # field ("python" or "json") so the UI can differentiate.

        Returns:
            Dict mapping vertical name to list of workflow info dicts.
        """
        result: dict[str, list[dict]] = {}

        # Add Python workflows first (primary source)
        python_workflows = self._python_loader.list_workflows()
        python_names: set[str] = set()
        for vertical, workflows in python_workflows.items():
            if vertical not in result:
                result[vertical] = []
            for wf in workflows:
                result[vertical].append(wf)
                python_names.add(wf["name"])

        # Add JSON workflows (skip any that have a Python override)
        json_workflows = self._parser.list_workflows()
        for vertical, workflows in json_workflows.items():
            if vertical not in result:
                result[vertical] = []
            for wf in workflows:
                if wf["name"] not in python_names:
                    wf["source"] = "json"
                    result[vertical].append(wf)

        return result
