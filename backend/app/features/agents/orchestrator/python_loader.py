"""Python Workflow Loader — discovers and loads pure Python workflow modules.

# ARCHITECTURE DECISION (Feb 2026):
# Python workflows are the PRIMARY path for all new workflows. Each workflow
# is a Python module with a WORKFLOW_META dict and a build_graph() factory
# function that returns a compiled LangGraph StateGraph. This gives full
# programmatic control over graph structure, agents, and transitions —
# no YAML/JSON config layer in between.
#
# Convention:
#   workflows_python/<vertical>/<workflow_name>.py
#   - WORKFLOW_META = {"name": str, "vertical": str, "description": str}
#   - build_graph(registry, branch_engine, circuit_breaker, step_timeout, checkpointer=None) -> CompiledGraph

Discovers Python workflow modules at startup via importlib, validates
the required WORKFLOW_META dict and build_graph() callable, and caches
entries in memory for fast lookup.
"""

import importlib
import importlib.util
import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from app.features.agents.exceptions import AgentConfigError, WorkflowNotFoundError

logger = logging.getLogger(__name__)


@dataclass
class PythonWorkflowEntry:
    """A discovered Python workflow module.

    Attributes:
        meta: The WORKFLOW_META dict from the module.
        build_graph: Reference to the module's build_graph() factory function.
        module_path: Dotted Python import path for debugging.
    """

    meta: dict[str, str]
    build_graph: Callable[..., Any]
    module_path: str


class PythonWorkflowLoader:
    """Discovers and loads Python workflow modules from a directory.

    Scans a directory tree for Python modules that follow the convention
    of exporting WORKFLOW_META and build_graph(). Caches discovered entries
    for fast name-based lookup.

    Attributes:
        _workflows_path: Filesystem path to the workflows_python/ directory.
        _entries: Cache of discovered workflow entries keyed by name.
        _base_import_path: Python import prefix for the workflows directory.
    """

    def __init__(self, workflows_python_path: str) -> None:
        """Initialize PythonWorkflowLoader.

        Args:
            workflows_python_path: Filesystem path to the workflows_python/
                directory (relative to the working directory or absolute).
        """
        self._workflows_path = workflows_python_path
        self._entries: dict[str, PythonWorkflowEntry] = {}
        # Convert filesystem path to Python import path
        # e.g., "app/features/agents/workflows_python" -> "app.features.agents.workflows_python"
        self._base_import_path = workflows_python_path.replace(os.sep, ".").replace("/", ".")

    def discover(self) -> dict[str, PythonWorkflowEntry]:
        """Scan the workflows_python/ directory and load all valid modules.

        Walks the directory tree, imports each .py file (excluding __init__.py),
        validates WORKFLOW_META and build_graph presence, and caches the entry.

        Returns:
            Dict of workflow name -> PythonWorkflowEntry.

        Raises:
            AgentConfigError: If a module has WORKFLOW_META but is malformed.
        """
        self._entries.clear()

        if not os.path.exists(self._workflows_path):
            logger.info(f"python_workflows_dir_not_found path={self._workflows_path}")
            return self._entries

        errors = []
        for root, _dirs, files in os.walk(self._workflows_path):
            for filename in files:
                if not filename.endswith(".py") or filename.startswith("__"):
                    continue

                module_name = filename[:-3]
                relative_dir = os.path.relpath(root, self._workflows_path)

                # Build import path: base.vertical.module_name
                if relative_dir == ".":
                    import_path = f"{self._base_import_path}.{module_name}"
                else:
                    sub_package = relative_dir.replace(os.sep, ".").replace("/", ".")
                    import_path = f"{self._base_import_path}.{sub_package}.{module_name}"

                file_path = os.path.join(root, filename)
                try:
                    entry = self._load_module(import_path, file_path)
                    if entry is not None:
                        self._entries[entry.meta["name"]] = entry
                except Exception as e:
                    errors.append(f"{import_path}: {e}")

        if errors:
            for err in errors:
                logger.warning(f"python_workflow_load_failed {err}")

        logger.info(
            f"python_workflows_discovered count={len(self._entries)} "
            f"names=[{','.join(sorted(self._entries.keys()))}]"
        )
        return self._entries

    def _load_module(self, import_path: str, file_path: str) -> Optional[PythonWorkflowEntry]:
        """Import a module and validate it as a workflow.

        Uses spec_from_file_location for filesystem-based loading, which works
        both in production (app package) and tests (temp directories).

        Args:
            import_path: Dotted Python import path (used as module name).
            file_path: Absolute filesystem path to the .py file.

        Returns:
            PythonWorkflowEntry if the module is a valid workflow, None otherwise.

        Raises:
            AgentConfigError: If module has WORKFLOW_META but is malformed.
        """
        spec = importlib.util.spec_from_file_location(import_path, file_path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        sys.modules[import_path] = module
        spec.loader.exec_module(module)

        # Only treat modules with WORKFLOW_META as workflows
        if not hasattr(module, "WORKFLOW_META"):
            return None

        meta = module.WORKFLOW_META
        if not isinstance(meta, dict):
            raise AgentConfigError(
                f"WORKFLOW_META in {import_path} must be a dict, got {type(meta).__name__}"
            )

        for required_key in ("name", "vertical", "description"):
            if required_key not in meta:
                raise AgentConfigError(
                    f"WORKFLOW_META in {import_path} missing required key: {required_key}"
                )

        if not hasattr(module, "build_graph") or not callable(module.build_graph):
            raise AgentConfigError(
                f"Module {import_path} has WORKFLOW_META but no callable build_graph()"
            )

        return PythonWorkflowEntry(
            meta=meta,
            build_graph=module.build_graph,
            module_path=import_path,
        )

    def load(self, name: str) -> PythonWorkflowEntry:
        """Load a Python workflow by name.

        Args:
            name: Workflow name (matches WORKFLOW_META["name"]).

        Returns:
            The cached PythonWorkflowEntry.

        Raises:
            WorkflowNotFoundError: If no Python workflow matches the name.
        """
        if name not in self._entries:
            raise WorkflowNotFoundError(f"Python workflow not found: {name}")
        return self._entries[name]

    def has(self, name: str) -> bool:
        """Check if a Python workflow with this name exists."""
        return name in self._entries

    def list_workflows(self) -> dict[str, list[dict]]:
        """List all Python workflows grouped by vertical.

        Returns:
            Dict mapping vertical name to list of workflow info dicts.
            Same format as WorkflowDefinitionParser.list_workflows().
        """
        result: dict[str, list[dict]] = {}
        for name, entry in self._entries.items():
            vertical = entry.meta["vertical"]
            if vertical not in result:
                result[vertical] = []
            result[vertical].append({
                "name": entry.meta["name"],
                "description": entry.meta.get("description", ""),
                "source": "python",
            })
        return result
