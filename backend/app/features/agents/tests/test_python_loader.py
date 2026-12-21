"""Tests for PythonWorkflowLoader — discovery, validation, listing.

Tests module discovery, WORKFLOW_META validation, build_graph presence,
and list_workflows() output format.
"""

import os
import pytest
import tempfile
import textwrap

from app.features.agents.orchestrator.python_loader import (
    PythonWorkflowLoader,
    PythonWorkflowEntry,
)
from app.features.agents.exceptions import AgentConfigError, WorkflowNotFoundError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def valid_workflow_module_code():
    """Python code for a valid workflow module."""
    return textwrap.dedent('''\
        """Test workflow module."""
        from typing import Any, Optional

        WORKFLOW_META = {
            "name": "test_workflow",
            "vertical": "testing",
            "description": "A test workflow for unit testing",
            "step_count": 2,
        }

        def build_graph(
            registry: Any = None,
            branch_engine: Any = None,
            circuit_breaker: Any = None,
            step_timeout: int = 30,
            checkpointer: Optional[Any] = None,
        ) -> str:
            """Return a mock compiled graph (string for testing)."""
            return "compiled_test_graph"
    ''')


@pytest.fixture
def missing_meta_module_code():
    """Python code for a module without WORKFLOW_META."""
    return textwrap.dedent('''\
        """Module without WORKFLOW_META — should be silently skipped."""

        def some_utility():
            pass
    ''')


@pytest.fixture
def invalid_meta_module_code():
    """Python code with malformed WORKFLOW_META."""
    return textwrap.dedent('''\
        """Module with invalid WORKFLOW_META."""

        WORKFLOW_META = "not_a_dict"

        def build_graph():
            pass
    ''')


@pytest.fixture
def missing_build_graph_code():
    """Python code with WORKFLOW_META but no build_graph."""
    return textwrap.dedent('''\
        """Module with meta but no build_graph."""

        WORKFLOW_META = {
            "name": "broken_workflow",
            "vertical": "testing",
            "description": "Missing build_graph",
        }
    ''')


@pytest.fixture
def temp_python_workflows(valid_workflow_module_code, missing_meta_module_code):
    """Temporary directory with Python workflow modules."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create as a proper Python package
        init_path = os.path.join(tmpdir, "__init__.py")
        with open(init_path, "w") as f:
            f.write("")

        # Create vertical subdirectory
        testing_dir = os.path.join(tmpdir, "testing")
        os.makedirs(testing_dir)
        with open(os.path.join(testing_dir, "__init__.py"), "w") as f:
            f.write("")

        # Valid workflow module
        with open(os.path.join(testing_dir, "test_workflow.py"), "w") as f:
            f.write(valid_workflow_module_code)

        # Non-workflow module (no WORKFLOW_META — should be skipped)
        with open(os.path.join(testing_dir, "utils.py"), "w") as f:
            f.write(missing_meta_module_code)

        yield tmpdir


# ---------------------------------------------------------------------------
# Tests: PythonWorkflowEntry
# ---------------------------------------------------------------------------

class TestPythonWorkflowEntry:
    """Tests for the PythonWorkflowEntry dataclass."""

    def test_entry_stores_meta_and_callable(self):
        """Entry should store meta dict and build_graph callable."""
        def mock_build():
            return "graph"

        entry = PythonWorkflowEntry(
            meta={"name": "test", "vertical": "v", "description": "d"},
            build_graph=mock_build,
            module_path="test.module",
        )
        assert entry.meta["name"] == "test"
        assert entry.build_graph() == "graph"
        assert entry.module_path == "test.module"


# ---------------------------------------------------------------------------
# Tests: discover()
# ---------------------------------------------------------------------------

class TestDiscover:
    """Tests for PythonWorkflowLoader.discover()."""

    def test_discover_finds_valid_workflow(self, temp_python_workflows):
        """Should discover a valid workflow module."""
        loader = PythonWorkflowLoader(workflows_python_path=temp_python_workflows)
        entries = loader.discover()
        assert "test_workflow" in entries
        assert entries["test_workflow"].meta["vertical"] == "testing"

    def test_discover_skips_non_workflow_modules(self, temp_python_workflows):
        """Modules without WORKFLOW_META should be silently skipped."""
        loader = PythonWorkflowLoader(workflows_python_path=temp_python_workflows)
        entries = loader.discover()
        # utils.py has no WORKFLOW_META — should not appear
        assert all("utils" not in name for name in entries)

    def test_discover_skips_init_files(self, temp_python_workflows):
        """__init__.py files should be skipped."""
        loader = PythonWorkflowLoader(workflows_python_path=temp_python_workflows)
        entries = loader.discover()
        assert all("__init__" not in name for name in entries)

    def test_discover_nonexistent_dir_returns_empty(self):
        """Non-existent directory should return empty dict."""
        loader = PythonWorkflowLoader(workflows_python_path="/tmp/nonexistent_dir_xyz")
        entries = loader.discover()
        assert entries == {}

    def test_discover_empty_dir_returns_empty(self):
        """Empty directory should return empty dict."""
        with tempfile.TemporaryDirectory() as tmpdir:
            loader = PythonWorkflowLoader(workflows_python_path=tmpdir)
            entries = loader.discover()
            assert entries == {}


# ---------------------------------------------------------------------------
# Tests: load() and has()
# ---------------------------------------------------------------------------

class TestLoadAndHas:
    """Tests for load() and has() methods."""

    def test_load_returns_entry(self, temp_python_workflows):
        """load() should return the discovered entry."""
        loader = PythonWorkflowLoader(workflows_python_path=temp_python_workflows)
        loader.discover()
        entry = loader.load("test_workflow")
        assert entry.meta["name"] == "test_workflow"

    def test_load_nonexistent_raises_error(self, temp_python_workflows):
        """load() for unknown name should raise WorkflowNotFoundError."""
        loader = PythonWorkflowLoader(workflows_python_path=temp_python_workflows)
        loader.discover()
        with pytest.raises(WorkflowNotFoundError, match="Python workflow not found"):
            loader.load("nonexistent_workflow")

    def test_has_returns_true_for_existing(self, temp_python_workflows):
        """has() should return True for discovered workflows."""
        loader = PythonWorkflowLoader(workflows_python_path=temp_python_workflows)
        loader.discover()
        assert loader.has("test_workflow") is True

    def test_has_returns_false_for_missing(self, temp_python_workflows):
        """has() should return False for unknown names."""
        loader = PythonWorkflowLoader(workflows_python_path=temp_python_workflows)
        loader.discover()
        assert loader.has("nonexistent") is False


# ---------------------------------------------------------------------------
# Tests: list_workflows()
# ---------------------------------------------------------------------------

class TestListWorkflows:
    """Tests for list_workflows() method."""

    def test_list_groups_by_vertical(self, temp_python_workflows):
        """list_workflows should group workflows by vertical."""
        loader = PythonWorkflowLoader(workflows_python_path=temp_python_workflows)
        loader.discover()
        result = loader.list_workflows()
        assert "testing" in result
        assert len(result["testing"]) == 1
        assert result["testing"][0]["name"] == "test_workflow"
        assert result["testing"][0]["source"] == "python"

    def test_list_empty_when_no_workflows(self):
        """list_workflows should return empty dict when nothing discovered."""
        loader = PythonWorkflowLoader(workflows_python_path="/tmp/nonexistent_xyz")
        loader.discover()
        result = loader.list_workflows()
        assert result == {}


# ---------------------------------------------------------------------------
# Tests: Validation errors
# ---------------------------------------------------------------------------

class TestValidationErrors:
    """Tests for validation of malformed workflow modules."""

    def test_invalid_meta_type_warns(self, invalid_meta_module_code):
        """Module with non-dict WORKFLOW_META should cause a warning (not crash)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.makedirs(os.path.join(tmpdir, "bad"), exist_ok=True)
            with open(os.path.join(tmpdir, "bad", "__init__.py"), "w") as f:
                f.write("")
            with open(os.path.join(tmpdir, "__init__.py"), "w") as f:
                f.write("")
            with open(os.path.join(tmpdir, "bad", "bad_meta.py"), "w") as f:
                f.write(invalid_meta_module_code)

            loader = PythonWorkflowLoader(workflows_python_path=tmpdir)
            # Should not raise — logs warning instead
            entries = loader.discover()
            assert "not_a_dict" not in entries

    def test_missing_build_graph_warns(self, missing_build_graph_code):
        """Module with meta but no build_graph should cause a warning."""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.makedirs(os.path.join(tmpdir, "bad"), exist_ok=True)
            with open(os.path.join(tmpdir, "bad", "__init__.py"), "w") as f:
                f.write("")
            with open(os.path.join(tmpdir, "__init__.py"), "w") as f:
                f.write("")
            with open(os.path.join(tmpdir, "bad", "no_builder.py"), "w") as f:
                f.write(missing_build_graph_code)

            loader = PythonWorkflowLoader(workflows_python_path=tmpdir)
            entries = loader.discover()
            assert "broken_workflow" not in entries
