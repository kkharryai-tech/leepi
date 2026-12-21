"""Workflow Definition Parser with in-memory caching.

# ARCHITECTURE DECISION (Feb 2026):
# JSON-only for legacy workflows. New workflows use pure Python (LangGraph
# StateGraph). This parser handles the 25 legacy JSON workflow definitions
# that power the dropdown UI and future visual builder. See python_loader.py
# for the Python workflow path.

Reads JSON (or YAML for backward compat) workflow definitions from disk,
validates against the WorkflowDefinition schema, and caches parsed
definitions in memory. Cache is process-level and populated at startup
via validate_all().
"""

import json
import logging
import os
from typing import Optional

import yaml

from app.features.agents.exceptions import AgentConfigError, WorkflowNotFoundError
from app.features.agents.schemas import (
    RAGConfig,
    WorkflowDefinition,
    WorkflowStep,
    WorkflowTransition,
)

logger = logging.getLogger(__name__)

# Valid agent names that can appear in workflow step definitions
VALID_AGENT_NAMES = {
    "classifier", "extractor", "cross_referencer", "checklist", "generator",
    "retriever",
}


class WorkflowDefinitionParser:
    """Parses JSON/YAML workflow definitions into WorkflowDefinition objects.

    Provides parsing, validation, file loading, and in-memory caching.
    Cache is populated at startup via validate_all() and checked before
    any disk reads in load_by_name().

    Attributes:
        _definitions_path: Directory containing workflow definition files.
        _max_steps: Maximum steps allowed per workflow.
        _cache: In-memory cache of parsed definitions.
    """

    def __init__(
        self,
        definitions_path: str,
        max_steps: int = 10,
    ) -> None:
        self._definitions_path = definitions_path
        self._max_steps = max_steps
        self._cache: dict[str, WorkflowDefinition] = {}

    def _validate_and_build(self, data: dict) -> WorkflowDefinition:
        """Validate a parsed dict and build a WorkflowDefinition.

        Shared validation logic used by both parse() and parse_json().
        Validates required fields, agent names, transitions, and rag_config.

        Args:
            data: Parsed dict from YAML or JSON content.

        Returns:
            Validated WorkflowDefinition.

        Raises:
            AgentConfigError: If data fails validation.
        """
        if not isinstance(data, dict):
            raise AgentConfigError("Workflow definition must be a mapping")

        # Validate required top-level fields
        if "name" not in data:
            raise AgentConfigError("Missing required field: name")
        if "vertical" not in data:
            raise AgentConfigError("Missing required field: vertical")
        if "steps" not in data or not data["steps"]:
            raise AgentConfigError("Missing or empty required field: steps")

        steps_data = data.get("steps", [])

        # Validate step count
        if len(steps_data) > self._max_steps:
            raise AgentConfigError(
                f"Workflow '{data['name']}' has {len(steps_data)} steps, "
                f"which exceeds maximum of {self._max_steps}"
            )

        # Parse steps with transitions
        steps = []
        step_names = set()
        for i, step_data in enumerate(steps_data):
            agent_name = step_data.get("agent", "")
            if agent_name not in VALID_AGENT_NAMES:
                raise AgentConfigError(
                    f"Unknown agent '{agent_name}' in step {i}. "
                    f"Valid agents: {sorted(VALID_AGENT_NAMES)}"
                )

            step_name = step_data.get("name", f"step_{i}")
            step_names.add(step_name)

            # Parse transitions
            transitions = []
            for t_data in step_data.get("transitions", []):
                try:
                    transition = WorkflowTransition(**t_data)
                    transitions.append(transition)
                except Exception as e:
                    raise AgentConfigError(
                        f"Invalid transition in step '{step_name}': {e}. "
                        f"'goto' is required when 'when' condition is specified"
                    )

            step = WorkflowStep(
                agent=agent_name,
                config=step_data.get("config", {}),
                name=step_name,
                optional=step_data.get("optional", False),
                transitions=transitions,
            )
            steps.append(step)

        # Validate goto targets reference existing step names
        for step in steps:
            for transition in step.transitions:
                goto_target = transition.goto or transition.default
                if goto_target and goto_target not in step_names:
                    raise AgentConfigError(
                        f"Transition in step '{step.name}' references "
                        f"nonexistent step '{goto_target}'. "
                        f"Available steps: {sorted(step_names)}"
                    )

        # Parse rag_config if present
        rag_config = RAGConfig()
        if "rag_config" in data and isinstance(data["rag_config"], dict):
            try:
                rag_config = RAGConfig(**data["rag_config"])
            except Exception as e:
                raise AgentConfigError(f"Invalid rag_config: {e}")

        return WorkflowDefinition(
            name=data["name"],
            vertical=data["vertical"],
            description=data.get("description", ""),
            steps=steps,
            reference_packs=data.get("reference_packs", []),
            output_schema=data.get("output_schema"),
            rag_config=rag_config,
        )

    def parse(self, yaml_content: str) -> WorkflowDefinition:
        """Parse YAML content into a WorkflowDefinition.

        Args:
            yaml_content: Raw YAML string.

        Returns:
            Parsed WorkflowDefinition.

        Raises:
            AgentConfigError: If YAML is invalid or fails validation.
        """
        try:
            data = yaml.safe_load(yaml_content)
        except yaml.YAMLError as e:
            raise AgentConfigError(f"Invalid YAML: {e}")

        return self._validate_and_build(data)

    def parse_json(self, json_content: str) -> WorkflowDefinition:
        """Parse JSON content into a WorkflowDefinition.

        Args:
            json_content: Raw JSON string.

        Returns:
            Parsed WorkflowDefinition.

        Raises:
            AgentConfigError: If JSON is invalid or fails validation.
        """
        try:
            data = json.loads(json_content)
        except json.JSONDecodeError as e:
            raise AgentConfigError(f"Invalid JSON: {e}")

        return self._validate_and_build(data)

    def load_by_name(self, name: str) -> WorkflowDefinition:
        """Load a workflow definition by name, using cache if available.

        Searches for JSON or YAML files in the definitions directory and
        its subdirectories. Caches the parsed result for subsequent calls.

        Args:
            name: Workflow name (matches the filename without extension).

        Returns:
            Parsed WorkflowDefinition.

        Raises:
            WorkflowNotFoundError: If no definition file matches the name.
        """
        # Check cache first
        if name in self._cache:
            return self._cache[name]

        # Search for the file
        file_path = self._find_workflow_file(name)
        if not file_path:
            raise WorkflowNotFoundError(f"Workflow not found: {name}")

        with open(file_path, "r") as f:
            content = f.read()

        # Choose parser based on file extension
        if file_path.endswith(".json"):
            definition = self.parse_json(content)
        else:
            definition = self.parse(content)

        self._cache[name] = definition
        return definition

    def validate_all(self) -> None:
        """Validate all workflow definitions and populate the cache.

        Scans the definitions directory for all JSON and YAML files, parses
        each, and stores valid definitions in the cache. Logs errors for
        invalid definitions but does not stop on the first error.

        Raises:
            AgentConfigError: If any workflow definition is invalid.
        """
        errors = []
        for file_path in self._list_all_workflow_files():
            try:
                with open(file_path, "r") as f:
                    content = f.read()

                if file_path.endswith(".json"):
                    definition = self.parse_json(content)
                else:
                    definition = self.parse(content)

                self._cache[definition.name] = definition
            except Exception as e:
                errors.append(f"{file_path}: {e}")

        if errors:
            raise AgentConfigError(
                f"workflow_validation_failed {len(errors)} workflow(s) invalid:\n"
                + "\n".join(errors)
            )

    def list_workflows(self) -> dict[str, list[dict]]:
        """List all available workflows grouped by vertical.

        Returns:
            Dict mapping vertical name to list of workflow info dicts.
        """
        result: dict[str, list[dict]] = {}
        for name, definition in self._cache.items():
            vertical = definition.vertical
            if vertical not in result:
                result[vertical] = []
            result[vertical].append({
                "name": definition.name,
                "description": definition.description,
                "step_names": [
                    s.name or s.agent for s in definition.steps
                ],
            })
        return result

    def _find_workflow_file(self, name: str) -> Optional[str]:
        """Find a workflow definition file by name in the definitions directory.

        Prefers JSON over YAML when both exist for the same name.

        Args:
            name: Workflow name (filename without extension).

        Returns:
            Full path to the definition file, or None if not found.
        """
        if not os.path.exists(self._definitions_path):
            return None

        # Prefer JSON, fall back to YAML
        json_match = None
        yaml_match = None
        for root, _dirs, files in os.walk(self._definitions_path):
            if not self._is_workflow_dir(root):
                continue
            for filename in files:
                if filename == f"{name}.json":
                    json_match = os.path.join(root, filename)
                elif filename in (f"{name}.yaml", f"{name}.yml"):
                    yaml_match = os.path.join(root, filename)

        return json_match or yaml_match

    # Directories within workflows/ that contain support files, not workflow defs
    _NON_WORKFLOW_DIRS = {"schemas", "checklists", "prompts", "reference"}

    def _is_workflow_dir(self, dirpath: str) -> bool:
        """Check if a directory contains workflow definitions (not support files)."""
        relative = os.path.relpath(dirpath, self._definitions_path)
        top_level = relative.split(os.sep)[0]
        return top_level not in self._NON_WORKFLOW_DIRS

    def _list_all_workflow_files(self) -> list[str]:
        """List all workflow definition files in the definitions directory.

        Includes both JSON and YAML files from vertical subdirectories.
        Skips schemas/, checklists/, prompts/, and reference/ directories
        which contain support files, not workflow definitions.

        If both JSON and YAML exist for the same workflow name, only the
        JSON version is included.

        Returns:
            List of full paths to definition files.
        """
        result = []
        seen_names: set[str] = set()

        if not os.path.exists(self._definitions_path):
            return result

        # First pass: collect JSON workflow files (preferred)
        for root, _dirs, files in os.walk(self._definitions_path):
            if not self._is_workflow_dir(root):
                continue
            for filename in files:
                if filename.endswith(".json"):
                    name_without_ext = filename[:-5]
                    seen_names.add(name_without_ext)
                    result.append(os.path.join(root, filename))

        # Second pass: collect YAML files not already covered by JSON
        for root, _dirs, files in os.walk(self._definitions_path):
            if not self._is_workflow_dir(root):
                continue
            for filename in files:
                if filename.endswith((".yaml", ".yml")):
                    name_without_ext = filename.rsplit(".", 1)[0]
                    if name_without_ext not in seen_names:
                        seen_names.add(name_without_ext)
                        result.append(os.path.join(root, filename))

        return sorted(result)
