"""Tests for JSON parsing support in WorkflowDefinitionParser.

Validates parse_json(), _validate_and_build(), JSON file discovery,
and JSON-over-YAML preference in _find_workflow_file().
"""

import json
import os
import pytest
import tempfile

from app.features.agents.orchestrator.parser import WorkflowDefinitionParser
from app.features.agents.exceptions import AgentConfigError, WorkflowNotFoundError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_workflow_dict():
    """Valid workflow definition as a Python dict."""
    return {
        "name": "test_workflow",
        "vertical": "personal",
        "description": "Test workflow for JSON parsing",
        "steps": [
            {
                "agent": "classifier",
                "name": "classify",
                "config": {"detect": "document_type"},
            },
            {
                "agent": "extractor",
                "name": "extract",
                "config": {"schema": "generic"},
            },
        ],
        "reference_packs": [],
    }


@pytest.fixture
def sample_workflow_json(sample_workflow_dict):
    """Valid workflow definition as a JSON string."""
    return json.dumps(sample_workflow_dict)


@pytest.fixture
def workflow_with_transitions_dict():
    """Workflow with conditional transitions."""
    return {
        "name": "branching_workflow",
        "vertical": "healthcare",
        "description": "Workflow with branching",
        "steps": [
            {
                "agent": "classifier",
                "name": "classify",
                "config": {"detect": "document_type"},
                "transitions": [
                    {"when": "category == 'lab_report'", "goto": "extract"},
                    {"default": "extract"},
                ],
            },
            {
                "agent": "extractor",
                "name": "extract",
                "config": {"schema": "generic"},
            },
        ],
    }


@pytest.fixture
def temp_workflows_dir():
    """Temporary directory with JSON and YAML workflow files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create vertical subdirectory
        personal_dir = os.path.join(tmpdir, "personal")
        os.makedirs(personal_dir)

        # Create a JSON workflow
        json_workflow = {
            "name": "json_workflow",
            "vertical": "personal",
            "description": "A JSON workflow",
            "steps": [
                {"agent": "classifier", "name": "classify", "config": {}},
            ],
        }
        with open(os.path.join(personal_dir, "json_workflow.json"), "w") as f:
            json.dump(json_workflow, f)

        # Create a schemas dir that should be skipped
        schemas_dir = os.path.join(tmpdir, "schemas")
        os.makedirs(schemas_dir)
        with open(os.path.join(schemas_dir, "invoice_fields.json"), "w") as f:
            json.dump({"$schema": "http://json-schema.org/draft-07/schema#"}, f)

        yield tmpdir


# ---------------------------------------------------------------------------
# Tests: parse_json()
# ---------------------------------------------------------------------------

class TestParseJson:
    """Tests for the parse_json() method."""

    def test_parse_valid_json(self, sample_workflow_json):
        """Valid JSON string should produce a WorkflowDefinition."""
        parser = WorkflowDefinitionParser(definitions_path="/tmp/nonexistent")
        definition = parser.parse_json(sample_workflow_json)

        assert definition.name == "test_workflow"
        assert definition.vertical == "personal"
        assert len(definition.steps) == 2
        assert definition.steps[0].agent == "classifier"
        assert definition.steps[1].agent == "extractor"

    def test_parse_json_with_transitions(self, workflow_with_transitions_dict):
        """JSON with transitions should parse correctly."""
        parser = WorkflowDefinitionParser(definitions_path="/tmp/nonexistent")
        json_str = json.dumps(workflow_with_transitions_dict)
        definition = parser.parse_json(json_str)

        assert definition.name == "branching_workflow"
        assert len(definition.steps[0].transitions) == 2
        assert definition.steps[0].transitions[0].when == "category == 'lab_report'"
        assert definition.steps[0].transitions[0].goto == "extract"

    def test_parse_json_with_rag_config(self, sample_workflow_dict):
        """JSON with rag_config should parse it correctly."""
        sample_workflow_dict["rag_config"] = {
            "enabled": True,
            "top_k": 20,
            "rerank": False,
        }
        parser = WorkflowDefinitionParser(definitions_path="/tmp/nonexistent")
        definition = parser.parse_json(json.dumps(sample_workflow_dict))

        assert definition.rag_config.enabled is True
        assert definition.rag_config.top_k == 20
        assert definition.rag_config.rerank is False

    def test_parse_invalid_json_raises_error(self):
        """Malformed JSON should raise AgentConfigError."""
        parser = WorkflowDefinitionParser(definitions_path="/tmp/nonexistent")
        with pytest.raises(AgentConfigError, match="Invalid JSON"):
            parser.parse_json("{not valid json!!!")

    def test_parse_json_missing_name_raises_error(self):
        """JSON missing required 'name' field should raise AgentConfigError."""
        parser = WorkflowDefinitionParser(definitions_path="/tmp/nonexistent")
        data = {"vertical": "test", "steps": [{"agent": "classifier"}]}
        with pytest.raises(AgentConfigError, match="Missing required field: name"):
            parser.parse_json(json.dumps(data))

    def test_parse_json_missing_steps_raises_error(self):
        """JSON missing 'steps' should raise AgentConfigError."""
        parser = WorkflowDefinitionParser(definitions_path="/tmp/nonexistent")
        data = {"name": "test", "vertical": "test"}
        with pytest.raises(AgentConfigError, match="Missing or empty required field: steps"):
            parser.parse_json(json.dumps(data))

    def test_parse_json_invalid_agent_raises_error(self):
        """JSON with unknown agent name should raise AgentConfigError."""
        parser = WorkflowDefinitionParser(definitions_path="/tmp/nonexistent")
        data = {
            "name": "test",
            "vertical": "test",
            "steps": [{"agent": "nonexistent_agent"}],
        }
        with pytest.raises(AgentConfigError, match="Unknown agent 'nonexistent_agent'"):
            parser.parse_json(json.dumps(data))

    def test_parse_json_too_many_steps_raises_error(self):
        """JSON exceeding max_steps should raise AgentConfigError."""
        parser = WorkflowDefinitionParser(definitions_path="/tmp/nonexistent", max_steps=2)
        data = {
            "name": "test",
            "vertical": "test",
            "steps": [
                {"agent": "classifier"},
                {"agent": "extractor"},
                {"agent": "generator"},
            ],
        }
        with pytest.raises(AgentConfigError, match="exceeds maximum"):
            parser.parse_json(json.dumps(data))


# ---------------------------------------------------------------------------
# Tests: _validate_and_build() shared logic
# ---------------------------------------------------------------------------

class TestValidateAndBuild:
    """Tests for _validate_and_build() shared validation."""

    def test_validate_non_dict_raises_error(self):
        """Non-dict data should raise AgentConfigError."""
        parser = WorkflowDefinitionParser(definitions_path="/tmp/nonexistent")
        with pytest.raises(AgentConfigError, match="must be a mapping"):
            parser._validate_and_build("not a dict")

    def test_validate_produces_same_result_from_yaml_and_json(
        self, sample_workflow_dict
    ):
        """Parsing the same workflow as YAML and JSON should produce identical results."""
        import yaml

        parser = WorkflowDefinitionParser(definitions_path="/tmp/nonexistent")

        yaml_str = yaml.dump(sample_workflow_dict)
        json_str = json.dumps(sample_workflow_dict)

        from_yaml = parser.parse(yaml_str)
        from_json = parser.parse_json(json_str)

        assert from_yaml.name == from_json.name
        assert from_yaml.vertical == from_json.vertical
        assert from_yaml.description == from_json.description
        assert len(from_yaml.steps) == len(from_json.steps)
        for y_step, j_step in zip(from_yaml.steps, from_json.steps):
            assert y_step.agent == j_step.agent
            assert y_step.name == j_step.name


# ---------------------------------------------------------------------------
# Tests: File discovery (JSON support)
# ---------------------------------------------------------------------------

class TestFileDiscovery:
    """Tests for JSON file discovery in _find_workflow_file and _list_all_workflow_files."""

    def test_find_json_workflow_file(self, temp_workflows_dir):
        """Should find a .json workflow file by name."""
        parser = WorkflowDefinitionParser(definitions_path=temp_workflows_dir)
        path = parser._find_workflow_file("json_workflow")
        assert path is not None
        assert path.endswith(".json")

    def test_list_all_excludes_schemas_dir(self, temp_workflows_dir):
        """Schema JSON files in schemas/ should not be listed as workflows."""
        parser = WorkflowDefinitionParser(definitions_path=temp_workflows_dir)
        files = parser._list_all_workflow_files()
        filenames = [os.path.basename(f) for f in files]
        assert "invoice_fields.json" not in filenames
        assert "json_workflow.json" in filenames

    def test_load_by_name_loads_json(self, temp_workflows_dir):
        """load_by_name should parse a JSON workflow file."""
        parser = WorkflowDefinitionParser(definitions_path=temp_workflows_dir)
        definition = parser.load_by_name("json_workflow")
        assert definition.name == "json_workflow"
        assert definition.vertical == "personal"

    def test_validate_all_loads_json_workflows(self, temp_workflows_dir):
        """validate_all should discover and cache JSON workflows."""
        parser = WorkflowDefinitionParser(definitions_path=temp_workflows_dir)
        parser.validate_all()
        workflows = parser.list_workflows()
        assert "personal" in workflows
        assert any(w["name"] == "json_workflow" for w in workflows["personal"])

    def test_json_preferred_over_yaml(self):
        """When both .json and .yaml exist, JSON should be preferred."""
        with tempfile.TemporaryDirectory() as tmpdir:
            healthcare_dir = os.path.join(tmpdir, "healthcare")
            os.makedirs(healthcare_dir)

            # Create both JSON and YAML for same workflow
            json_data = {
                "name": "dual_format",
                "vertical": "healthcare",
                "description": "JSON version",
                "steps": [{"agent": "classifier", "name": "step1"}],
            }
            yaml_content = (
                "name: dual_format\n"
                "vertical: healthcare\n"
                "description: YAML version\n"
                "steps:\n"
                "  - agent: classifier\n"
                "    name: step1\n"
            )

            with open(os.path.join(healthcare_dir, "dual_format.json"), "w") as f:
                json.dump(json_data, f)
            with open(os.path.join(healthcare_dir, "dual_format.yaml"), "w") as f:
                f.write(yaml_content)

            parser = WorkflowDefinitionParser(definitions_path=tmpdir)
            path = parser._find_workflow_file("dual_format")
            assert path.endswith(".json")

            # list_all should only include it once
            files = parser._list_all_workflow_files()
            names = [os.path.basename(f).rsplit(".", 1)[0] for f in files]
            assert names.count("dual_format") == 1
