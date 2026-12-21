"""Tests for WorkflowDefinitionParser — YAML parsing, validation, caching.

RED phase: All tests written first, all should FAIL until implementation.
"""

import os
import pytest
import tempfile
from unittest.mock import patch, MagicMock

from app.features.agents.exceptions import WorkflowNotFoundError, AgentConfigError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_workflow_yaml():
    return """
name: diagnosis_coder
vertical: healthcare
description: Extract symptoms and match to ICD-10 codes
steps:
  - agent: classifier
    name: classify_document
    config:
      detect: document_type
    transitions:
      - when: "category == 'lab_report'"
        goto: extract_lab_values
      - when: "category == 'clinical_note'"
        goto: extract_findings
      - default: extract_findings
  - agent: extractor
    name: extract_lab_values
    config:
      schema: lab_values
    transitions:
      - default: match_icd10
  - agent: extractor
    name: extract_findings
    config:
      schema: symptoms_findings
    transitions:
      - default: match_icd10
  - agent: cross_referencer
    name: match_icd10
    config:
      pack: icd10
      match_field: findings
  - agent: generator
    name: generate_report
    config:
      template: coding_report
      format: pdf
reference_packs:
  - icd10
output_schema: coding_report
"""


@pytest.fixture
def simple_workflow_yaml():
    return """
name: simple_triage
vertical: personal
description: Simple document triage
steps:
  - agent: classifier
    name: classify
    config:
      detect: document_type
  - agent: extractor
    name: extract
    config:
      schema: generic
  - agent: generator
    name: generate
    config:
      template: triage_report
"""


@pytest.fixture
def branching_workflow_yaml():
    return """
name: smart_triage
vertical: personal
description: Triage document with complex branching
steps:
  - agent: classifier
    name: classify
    config:
      detect: document_type
    transitions:
      - branch: medical_document_router
  - agent: extractor
    name: extract_medical
    config:
      schema: patient_record
    transitions:
      - default: generate
  - agent: extractor
    name: extract_financial
    config:
      schema: financial_summary
    transitions:
      - default: generate
  - agent: generator
    name: generate
    config:
      template: triage_report
"""


@pytest.fixture
def temp_workflows_dir(simple_workflow_yaml):
    """Create a temp directory with a workflow YAML file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create personal/ subdirectory
        personal_dir = os.path.join(tmpdir, "personal")
        os.makedirs(personal_dir)
        # Write a workflow file
        with open(os.path.join(personal_dir, "simple_triage.yaml"), "w") as f:
            f.write(simple_workflow_yaml)
        yield tmpdir


@pytest.fixture
def parser(temp_workflows_dir):
    from app.features.agents.orchestrator.parser import WorkflowDefinitionParser
    return WorkflowDefinitionParser(
        definitions_path=temp_workflows_dir,
        max_steps=10,
    )


# ---------------------------------------------------------------------------
# Parsing tests
# ---------------------------------------------------------------------------

class TestParsing:
    """Tests for YAML parsing into WorkflowDefinition."""

    def test_parse_yaml_returns_workflow_definition(self, parser, sample_workflow_yaml):
        definition = parser.parse(sample_workflow_yaml)
        assert definition.name == "diagnosis_coder"

    def test_parse_yaml_extracts_name_and_vertical(self, parser, sample_workflow_yaml):
        definition = parser.parse(sample_workflow_yaml)
        assert definition.name == "diagnosis_coder"
        assert definition.vertical == "healthcare"

    def test_parse_yaml_extracts_steps_in_order(self, parser, sample_workflow_yaml):
        definition = parser.parse(sample_workflow_yaml)
        agents = [s.agent for s in definition.steps]
        assert agents == ["classifier", "extractor", "extractor", "cross_referencer", "generator"]

    def test_parse_yaml_extracts_reference_packs(self, parser, sample_workflow_yaml):
        definition = parser.parse(sample_workflow_yaml)
        assert definition.reference_packs == ["icd10"]

    def test_parse_yaml_extracts_output_schema(self, parser, sample_workflow_yaml):
        definition = parser.parse(sample_workflow_yaml)
        assert definition.output_schema == "coding_report"


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------

class TestValidation:
    """Tests for YAML validation."""

    def test_parse_rejects_empty_steps(self, parser):
        yaml_content = """
name: empty_workflow
vertical: personal
steps: []
"""
        with pytest.raises(AgentConfigError):
            parser.parse(yaml_content)

    def test_parse_rejects_steps_exceeding_max(self, parser):
        steps = "\n".join(
            [f"  - agent: classifier\n    name: step_{i}\n    config: {{}}" for i in range(15)]
        )
        yaml_content = f"""
name: too_many_steps
vertical: personal
steps:
{steps}
"""
        with pytest.raises(AgentConfigError, match="exceeds maximum"):
            parser.parse(yaml_content)

    def test_parse_rejects_unknown_agent_names(self, parser):
        yaml_content = """
name: bad_agent
vertical: personal
steps:
  - agent: nonexistent_agent
    name: step1
    config: {}
"""
        with pytest.raises(AgentConfigError, match="Unknown agent"):
            parser.parse(yaml_content)

    def test_parse_rejects_missing_name_field(self, parser):
        yaml_content = """
vertical: personal
steps:
  - agent: classifier
    name: step1
    config: {}
"""
        with pytest.raises(AgentConfigError, match="name"):
            parser.parse(yaml_content)

    def test_parse_rejects_missing_vertical_field(self, parser):
        yaml_content = """
name: no_vertical
steps:
  - agent: classifier
    name: step1
    config: {}
"""
        with pytest.raises(AgentConfigError, match="vertical"):
            parser.parse(yaml_content)


# ---------------------------------------------------------------------------
# Transition parsing tests
# ---------------------------------------------------------------------------

class TestTransitionParsing:
    """Tests for transition parsing within steps."""

    def test_parse_yaml_extracts_transitions_per_step(self, parser, sample_workflow_yaml):
        definition = parser.parse(sample_workflow_yaml)
        # First step (classifier) has 3 transitions
        assert len(definition.steps[0].transitions) == 3

    def test_parse_yaml_step_without_transitions_defaults_empty(self, parser, simple_workflow_yaml):
        definition = parser.parse(simple_workflow_yaml)
        # Steps without transitions get empty list
        for step in definition.steps:
            assert isinstance(step.transitions, list)

    def test_parse_yaml_transition_with_when_condition(self, parser, sample_workflow_yaml):
        definition = parser.parse(sample_workflow_yaml)
        first_transition = definition.steps[0].transitions[0]
        assert first_transition.when == "category == 'lab_report'"
        assert first_transition.goto == "extract_lab_values"

    def test_parse_yaml_transition_with_branch_function(self, parser, branching_workflow_yaml):
        definition = parser.parse(branching_workflow_yaml)
        first_transition = definition.steps[0].transitions[0]
        assert first_transition.branch == "medical_document_router"

    def test_parse_yaml_transition_with_default_fallback(self, parser, sample_workflow_yaml):
        definition = parser.parse(sample_workflow_yaml)
        last_transition = definition.steps[0].transitions[2]
        assert last_transition.default == "extract_findings"

    def test_parse_rejects_transition_with_when_but_no_goto(self, parser):
        yaml_content = """
name: bad_transition
vertical: personal
steps:
  - agent: classifier
    name: classify
    config: {}
    transitions:
      - when: "category == 'lab_report'"
"""
        with pytest.raises(AgentConfigError, match="goto"):
            parser.parse(yaml_content)

    def test_parse_validates_goto_targets_exist_as_step_names(self, parser):
        yaml_content = """
name: bad_goto
vertical: personal
steps:
  - agent: classifier
    name: classify
    config: {}
    transitions:
      - when: "category == 'lab_report'"
        goto: nonexistent_step
"""
        with pytest.raises(AgentConfigError, match="nonexistent_step"):
            parser.parse(yaml_content)


# ---------------------------------------------------------------------------
# File loading tests
# ---------------------------------------------------------------------------

class TestFileLoading:
    """Tests for loading workflows from disk."""

    def test_load_by_name_reads_correct_yaml_file(self, parser):
        definition = parser.load_by_name("simple_triage")
        assert definition.name == "simple_triage"

    def test_load_by_name_raises_workflow_not_found_for_missing(self, parser):
        with pytest.raises(WorkflowNotFoundError):
            parser.load_by_name("nonexistent_workflow")


# ---------------------------------------------------------------------------
# Cache tests
# ---------------------------------------------------------------------------

class TestCache:
    """Tests for in-memory definition caching."""

    def test_load_by_name_returns_cached_definition_on_second_call(self, parser):
        first = parser.load_by_name("simple_triage")
        second = parser.load_by_name("simple_triage")
        assert first is second  # Same object, not a new parse

    def test_load_by_name_does_not_read_disk_when_cached(self, parser):
        parser.load_by_name("simple_triage")
        # Now remove the file — second call should still work from cache
        import shutil
        shutil.rmtree(parser._definitions_path, ignore_errors=True)
        second = parser.load_by_name("simple_triage")
        assert second.name == "simple_triage"

    def test_cache_populated_by_validate_all_at_startup(self, parser):
        parser.validate_all()
        # Cache should now have the workflow
        assert "simple_triage" in parser._cache
