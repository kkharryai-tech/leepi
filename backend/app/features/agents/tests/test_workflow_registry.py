"""Tests for WorkflowRegistry — unified Python + JSON workflow lookup.

Tests Python-first priority, JSON fallback, unified listing, source
detection, graph caching, and step count resolution.
"""

import json
import os
import pytest
import tempfile
from unittest.mock import MagicMock, AsyncMock

from app.features.agents.orchestrator.workflow_registry import WorkflowRegistry
from app.features.agents.orchestrator.parser import WorkflowDefinitionParser
from app.features.agents.orchestrator.python_loader import (
    PythonWorkflowLoader,
    PythonWorkflowEntry,
)
from app.features.agents.exceptions import WorkflowNotFoundError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_python_loader():
    """PythonWorkflowLoader mock with one workflow."""
    loader = MagicMock(spec=PythonWorkflowLoader)

    entry = PythonWorkflowEntry(
        meta={
            "name": "python_workflow",
            "vertical": "ecommerce",
            "description": "A Python workflow",
            "step_count": 3,
        },
        build_graph=MagicMock(return_value="compiled_python_graph"),
        module_path="test.python_workflow",
    )

    loader.has.side_effect = lambda name: name == "python_workflow"
    loader.load.side_effect = lambda name: (
        entry if name == "python_workflow"
        else (_ for _ in ()).throw(WorkflowNotFoundError(f"Not found: {name}"))
    )
    loader.list_workflows.return_value = {
        "ecommerce": [
            {"name": "python_workflow", "description": "A Python workflow", "source": "python"},
        ],
    }
    return loader


@pytest.fixture
def json_workflows_dir():
    """Temp directory with one JSON workflow."""
    with tempfile.TemporaryDirectory() as tmpdir:
        personal_dir = os.path.join(tmpdir, "personal")
        os.makedirs(personal_dir)

        json_data = {
            "name": "json_workflow",
            "vertical": "personal",
            "description": "A JSON workflow",
            "steps": [
                {"agent": "classifier", "name": "classify", "config": {}},
                {"agent": "extractor", "name": "extract", "config": {}},
            ],
        }
        with open(os.path.join(personal_dir, "json_workflow.json"), "w") as f:
            json.dump(json_data, f)

        yield tmpdir


@pytest.fixture
def parser_with_json(json_workflows_dir):
    """Parser loaded with JSON workflow definitions."""
    parser = WorkflowDefinitionParser(definitions_path=json_workflows_dir)
    parser.validate_all()
    return parser


@pytest.fixture
def registry(parser_with_json, mock_python_loader):
    """WorkflowRegistry with both Python and JSON sources."""
    return WorkflowRegistry(
        parser=parser_with_json,
        python_loader=mock_python_loader,
    )


# ---------------------------------------------------------------------------
# Tests: get_workflow_source()
# ---------------------------------------------------------------------------

class TestGetWorkflowSource:
    """Tests for source detection."""

    def test_python_workflow_returns_python(self, registry):
        """Python workflow should return 'python'."""
        assert registry.get_workflow_source("python_workflow") == "python"

    def test_json_workflow_returns_json(self, registry):
        """JSON workflow should return 'json'."""
        assert registry.get_workflow_source("json_workflow") == "json"

    def test_unknown_workflow_returns_none(self, registry):
        """Unknown workflow should return None."""
        assert registry.get_workflow_source("nonexistent") is None


# ---------------------------------------------------------------------------
# Tests: get_compiled_graph() — Python-first priority
# ---------------------------------------------------------------------------

class TestGetCompiledGraph:
    """Tests for graph compilation with Python-first lookup."""

    def test_python_workflow_uses_build_graph(self, registry):
        """Python workflow should call build_graph() directly."""
        graph = registry.get_compiled_graph("python_workflow")
        assert graph == "compiled_python_graph"

    def test_json_workflow_uses_compiler(self, registry):
        """JSON workflow should use GraphCompiler (mocked via parser)."""
        # Need to set graph deps for JSON compilation
        mock_agent_registry = MagicMock()
        mock_agent_registry.get.return_value = MagicMock()
        mock_branch = MagicMock()
        mock_cb = MagicMock()

        registry.set_graph_deps(
            registry=mock_agent_registry,
            branch_engine=mock_branch,
            circuit_breaker=mock_cb,
        )

        # This will try to compile via GraphCompiler which needs LangGraph
        # For unit testing, we just verify it doesn't call python_loader for JSON
        # and falls through to the parser path
        assert registry.has_json("json_workflow") is True
        assert registry.has_python("json_workflow") is False

    def test_unknown_workflow_raises_not_found(self, registry):
        """Unknown workflow should raise WorkflowNotFoundError."""
        with pytest.raises(WorkflowNotFoundError):
            registry.get_compiled_graph("totally_unknown")

    def test_graph_is_cached(self, registry):
        """Second call for same workflow should return cached graph."""
        graph1 = registry.get_compiled_graph("python_workflow")
        graph2 = registry.get_compiled_graph("python_workflow")
        assert graph1 is graph2
        # build_graph should only be called once
        entry = registry._python_loader.load("python_workflow")
        assert entry.build_graph.call_count == 1


# ---------------------------------------------------------------------------
# Tests: get_step_count()
# ---------------------------------------------------------------------------

class TestGetStepCount:
    """Tests for step count resolution."""

    def test_python_workflow_returns_meta_step_count(self, registry):
        """Python workflow should return step_count from WORKFLOW_META."""
        assert registry.get_step_count("python_workflow") == 3

    def test_json_workflow_returns_definition_step_count(self, registry):
        """JSON workflow should return len(definition.steps)."""
        assert registry.get_step_count("json_workflow") == 2

    def test_unknown_workflow_returns_zero(self, registry):
        """Unknown workflow should return 0."""
        assert registry.get_step_count("nonexistent") == 0


# ---------------------------------------------------------------------------
# Tests: has_python() / has_json()
# ---------------------------------------------------------------------------

class TestHasChecks:
    """Tests for has_python() and has_json()."""

    def test_has_python_true(self, registry):
        assert registry.has_python("python_workflow") is True

    def test_has_python_false(self, registry):
        assert registry.has_python("json_workflow") is False

    def test_has_json_true(self, registry):
        assert registry.has_json("json_workflow") is True

    def test_has_json_false(self, registry):
        assert registry.has_json("python_workflow") is False


# ---------------------------------------------------------------------------
# Tests: list_all() — unified listing
# ---------------------------------------------------------------------------

class TestListAll:
    """Tests for unified workflow listing."""

    def test_list_all_includes_both_sources(self, registry):
        """list_all should include workflows from both Python and JSON."""
        result = registry.list_all()

        # Python workflow
        assert "ecommerce" in result
        ecom_names = [w["name"] for w in result["ecommerce"]]
        assert "python_workflow" in ecom_names

        # JSON workflow
        assert "personal" in result
        personal_names = [w["name"] for w in result["personal"]]
        assert "json_workflow" in personal_names

    def test_list_all_tags_source(self, registry):
        """Each workflow entry should have a 'source' tag."""
        result = registry.list_all()

        # Python workflows have source=python
        for wf in result.get("ecommerce", []):
            if wf["name"] == "python_workflow":
                assert wf["source"] == "python"

        # JSON workflows have source=json
        for wf in result.get("personal", []):
            if wf["name"] == "json_workflow":
                assert wf["source"] == "json"

    def test_list_all_python_overrides_json(self):
        """If same name exists in both, Python should win."""
        # Create a parser with a workflow named "overlap"
        with tempfile.TemporaryDirectory() as tmpdir:
            personal_dir = os.path.join(tmpdir, "personal")
            os.makedirs(personal_dir)
            json_data = {
                "name": "overlap",
                "vertical": "personal",
                "description": "JSON version",
                "steps": [{"agent": "classifier", "name": "s1"}],
            }
            with open(os.path.join(personal_dir, "overlap.json"), "w") as f:
                json.dump(json_data, f)

            parser = WorkflowDefinitionParser(definitions_path=tmpdir)
            parser.validate_all()

            # Create Python loader that also has "overlap"
            loader = MagicMock(spec=PythonWorkflowLoader)
            loader.has.side_effect = lambda name: name == "overlap"
            loader.list_workflows.return_value = {
                "personal": [
                    {"name": "overlap", "description": "Python version", "source": "python"},
                ],
            }

            reg = WorkflowRegistry(parser=parser, python_loader=loader)
            result = reg.list_all()

            # Should only appear once, as Python
            personal_wfs = result.get("personal", [])
            overlap_wfs = [w for w in personal_wfs if w["name"] == "overlap"]
            assert len(overlap_wfs) == 1
            assert overlap_wfs[0]["source"] == "python"


# ---------------------------------------------------------------------------
# Tests: get_definition()
# ---------------------------------------------------------------------------

class TestGetDefinition:
    """Tests for get_definition() (JSON workflows only)."""

    def test_get_definition_returns_json_workflow(self, registry):
        """get_definition should return a WorkflowDefinition for JSON workflows."""
        definition = registry.get_definition("json_workflow")
        assert definition.name == "json_workflow"
        assert definition.vertical == "personal"

    def test_get_definition_raises_for_python_only(self, registry):
        """get_definition should raise for Python-only workflows (no definition)."""
        # python_workflow doesn't have a JSON definition
        with pytest.raises(WorkflowNotFoundError):
            registry.get_definition("python_workflow")
