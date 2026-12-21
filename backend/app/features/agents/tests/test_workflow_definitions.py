"""Tests for YAML Workflow Definitions — validates all 25 workflows parse correctly.

Uses the real WorkflowDefinitionParser against the actual YAML files on disk.
Ensures every workflow: parses without error, has valid agent names, has valid
transition targets, and belongs to the expected vertical.
"""

import os
import pytest

from app.features.agents.orchestrator.parser import WorkflowDefinitionParser


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

WORKFLOWS_DIR = os.path.join(
    os.path.dirname(__file__), "..", "workflows"
)


@pytest.fixture
def parser():
    return WorkflowDefinitionParser(
        definitions_path=WORKFLOWS_DIR,
        max_steps=10,
    )


# ---------------------------------------------------------------------------
# Validate all workflows parse
# ---------------------------------------------------------------------------

class TestAllWorkflowsParse:
    """Every YAML file in workflows/ must parse without error."""

    def test_validate_all_workflows_succeeds(self, parser):
        """Parser.validate_all() loads every YAML file without errors."""
        parser.validate_all()

    def test_all_25_workflows_are_cached(self, parser):
        parser.validate_all()
        assert len(parser._cache) == 25

    def test_each_vertical_has_5_workflows(self, parser):
        parser.validate_all()
        verticals = {}
        for definition in parser._cache.values():
            v = definition.vertical
            verticals[v] = verticals.get(v, 0) + 1
        assert verticals == {
            "healthcare": 5,
            "real_estate": 5,
            "student": 5,
            "personal": 5,
            "research": 5,
        }


# ---------------------------------------------------------------------------
# Healthcare workflows
# ---------------------------------------------------------------------------

class TestHealthcareWorkflows:
    """Healthcare vertical — 5 workflows."""

    def test_diagnosis_coder_parses(self, parser):
        defn = parser.load_by_name("diagnosis_coder")
        assert defn.vertical == "healthcare"
        assert len(defn.steps) == 6

    def test_patient_summary_parses(self, parser):
        defn = parser.load_by_name("patient_summary")
        assert defn.vertical == "healthcare"
        assert len(defn.steps) == 5  # classifier + retriever + 2 extractors + generator

    def test_medication_review_parses(self, parser):
        defn = parser.load_by_name("medication_review")
        assert defn.vertical == "healthcare"
        assert "fda_drugs" in defn.reference_packs

    def test_lab_interpreter_parses(self, parser):
        defn = parser.load_by_name("lab_interpreter")
        assert defn.vertical == "healthcare"

    def test_discharge_planner_parses(self, parser):
        defn = parser.load_by_name("discharge_planner")
        assert defn.vertical == "healthcare"
        assert len(defn.steps) == 4


# ---------------------------------------------------------------------------
# Real estate workflows
# ---------------------------------------------------------------------------

class TestRealEstateWorkflows:
    """Real estate vertical — 5 workflows."""

    def test_contract_review_parses(self, parser):
        defn = parser.load_by_name("contract_review")
        assert defn.vertical == "real_estate"
        assert len(defn.steps) == 9  # retriever + classifier + 2 extractors + cross_referencer + 2 checklists + 2 generators

    def test_property_appraisal_parses(self, parser):
        defn = parser.load_by_name("property_appraisal")
        assert defn.vertical == "real_estate"

    def test_lease_analyzer_parses(self, parser):
        defn = parser.load_by_name("lease_analyzer")
        assert defn.vertical == "real_estate"

    def test_title_search_parses(self, parser):
        defn = parser.load_by_name("title_search")
        assert defn.vertical == "real_estate"
        assert "cfr_real_estate" in defn.reference_packs

    def test_closing_checklist_parses(self, parser):
        defn = parser.load_by_name("closing_checklist")
        assert defn.vertical == "real_estate"


# ---------------------------------------------------------------------------
# Student workflows
# ---------------------------------------------------------------------------

class TestStudentWorkflows:
    """Student vertical — 5 workflows."""

    def test_flashcard_generator_parses(self, parser):
        defn = parser.load_by_name("flashcard_generator")
        assert defn.vertical == "student"
        assert len(defn.steps) == 2

    def test_study_guide_parses(self, parser):
        defn = parser.load_by_name("study_guide")
        assert defn.vertical == "student"

    def test_essay_outliner_parses(self, parser):
        defn = parser.load_by_name("essay_outliner")
        assert defn.vertical == "student"

    def test_quiz_generator_parses(self, parser):
        defn = parser.load_by_name("quiz_generator")
        assert defn.vertical == "student"

    def test_citation_formatter_parses(self, parser):
        defn = parser.load_by_name("citation_formatter")
        assert defn.vertical == "student"


# ---------------------------------------------------------------------------
# Personal workflows
# ---------------------------------------------------------------------------

class TestPersonalWorkflows:
    """Personal vertical — 5 workflows."""

    def test_tax_prep_parses(self, parser):
        defn = parser.load_by_name("tax_prep")
        assert defn.vertical == "personal"
        assert len(defn.steps) == 7  # retriever + classifier + 3 extractors + cross_ref + generator
        assert "us_tax_code" in defn.reference_packs

    def test_receipt_organizer_parses(self, parser):
        defn = parser.load_by_name("receipt_organizer")
        assert defn.vertical == "personal"

    def test_invoice_processor_parses(self, parser):
        defn = parser.load_by_name("invoice_processor")
        assert defn.vertical == "personal"

    def test_resume_analyzer_parses(self, parser):
        defn = parser.load_by_name("resume_analyzer")
        assert defn.vertical == "personal"

    def test_budget_planner_parses(self, parser):
        defn = parser.load_by_name("budget_planner")
        assert defn.vertical == "personal"


# ---------------------------------------------------------------------------
# Research workflows
# ---------------------------------------------------------------------------

class TestResearchWorkflows:
    """Research vertical — 5 workflows."""

    def test_literature_review_parses(self, parser):
        defn = parser.load_by_name("literature_review")
        assert defn.vertical == "research"

    def test_data_extraction_parses(self, parser):
        defn = parser.load_by_name("data_extraction")
        assert defn.vertical == "research"

    def test_methodology_reviewer_parses(self, parser):
        defn = parser.load_by_name("methodology_reviewer")
        assert defn.vertical == "research"

    def test_grant_analyzer_parses(self, parser):
        defn = parser.load_by_name("grant_analyzer")
        assert defn.vertical == "research"

    def test_patent_analyzer_parses(self, parser):
        defn = parser.load_by_name("patent_analyzer")
        assert defn.vertical == "research"
        assert "naics" in defn.reference_packs


# ---------------------------------------------------------------------------
# List workflows
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# RAG config validation
# ---------------------------------------------------------------------------

class TestRAGConfigInWorkflows:
    """Verify RAG-enabled workflows have proper rag_config."""

    def test_patient_summary_has_rag_enabled(self, parser):
        defn = parser.load_by_name("patient_summary")
        assert defn.rag_config.enabled is True
        assert defn.rag_config.top_k == 15

    def test_medication_review_has_rag_enabled(self, parser):
        defn = parser.load_by_name("medication_review")
        assert defn.rag_config.enabled is True

    def test_contract_review_has_rag_enabled(self, parser):
        defn = parser.load_by_name("contract_review")
        assert defn.rag_config.enabled is True

    def test_literature_review_has_rag_with_high_context(self, parser):
        defn = parser.load_by_name("literature_review")
        assert defn.rag_config.enabled is True
        assert defn.rag_config.context_max_tokens == 8000

    def test_non_rag_workflow_has_rag_disabled(self, parser):
        defn = parser.load_by_name("flashcard_generator")
        assert defn.rag_config.enabled is False

    def test_rag_workflows_have_retriever_step(self, parser):
        """All RAG-enabled workflows must include a retriever step."""
        parser.validate_all()
        for name, defn in parser._cache.items():
            if defn.rag_config.enabled:
                agent_names = [s.agent for s in defn.steps]
                assert "retriever" in agent_names, (
                    f"Workflow '{name}' has rag_config.enabled=true but no retriever step"
                )

    def test_rag_workflows_have_use_rag_context_on_extractors(self, parser):
        """RAG-enabled workflows should have use_rag_context on extractor steps."""
        parser.validate_all()
        for name, defn in parser._cache.items():
            if defn.rag_config.enabled:
                for step in defn.steps:
                    if step.agent == "extractor":
                        assert step.config.get("use_rag_context") is True, (
                            f"Workflow '{name}' step '{step.name}' is extractor "
                            f"but missing use_rag_context: true"
                        )


# ---------------------------------------------------------------------------
# Cross-referencer step validation (3 workflows that were missing them)
# ---------------------------------------------------------------------------

class TestCrossReferencerSteps:
    """Workflows with reference_packs must have matching cross_referencer steps."""

    def test_contract_review_has_cross_referencer_for_cfr(self, parser):
        """contract_review has a cross_referencer step using cfr_real_estate."""
        defn = parser.load_by_name("contract_review")
        cross_ref_steps = [s for s in defn.steps if s.agent == "cross_referencer"]
        assert len(cross_ref_steps) >= 1
        pack_names = [s.config.get("pack_name") for s in cross_ref_steps]
        assert "cfr_real_estate" in pack_names

    def test_contract_review_cross_referencer_has_entity_key(self, parser):
        """contract_review cross_referencer step has entity_key config."""
        defn = parser.load_by_name("contract_review")
        cross_ref_steps = [s for s in defn.steps if s.agent == "cross_referencer"]
        for step in cross_ref_steps:
            assert "entity_key" in step.config
            assert "entity_field" in step.config

    def test_property_appraisal_has_cross_referencer(self, parser):
        """property_appraisal has a cross_referencer step using cfr_real_estate."""
        defn = parser.load_by_name("property_appraisal")
        cross_ref_steps = [s for s in defn.steps if s.agent == "cross_referencer"]
        assert len(cross_ref_steps) >= 1
        pack_names = [s.config.get("pack_name") for s in cross_ref_steps]
        assert "cfr_real_estate" in pack_names

    def test_study_guide_has_cross_referencer_for_openstax(self, parser):
        """study_guide has a cross_referencer step using openstax."""
        defn = parser.load_by_name("study_guide")
        cross_ref_steps = [s for s in defn.steps if s.agent == "cross_referencer"]
        assert len(cross_ref_steps) >= 1
        pack_names = [s.config.get("pack_name") for s in cross_ref_steps]
        assert "openstax" in pack_names

    def test_all_ref_pack_workflows_have_cross_referencer(self, parser):
        """Every workflow declaring reference_packs must have a cross_referencer step."""
        parser.validate_all()
        for name, defn in parser._cache.items():
            if defn.reference_packs:
                agent_names = [s.agent for s in defn.steps]
                assert "cross_referencer" in agent_names, (
                    f"Workflow '{name}' declares reference_packs={defn.reference_packs} "
                    f"but has no cross_referencer step"
                )

    def test_cross_referencer_pack_name_matches_declared_packs(self, parser):
        """cross_referencer step pack_name must be in workflow's reference_packs."""
        parser.validate_all()
        for name, defn in parser._cache.items():
            cross_ref_steps = [s for s in defn.steps if s.agent == "cross_referencer"]
            for step in cross_ref_steps:
                pack_name = step.config.get("pack_name")
                if pack_name:
                    assert pack_name in defn.reference_packs, (
                        f"Workflow '{name}' step '{step.name}' references "
                        f"pack '{pack_name}' not in reference_packs={defn.reference_packs}"
                    )


class TestListWorkflows:
    """List all workflows by vertical after validation."""

    def test_list_workflows_returns_all_verticals(self, parser):
        parser.validate_all()
        listing = parser.list_workflows()
        assert set(listing.keys()) == {
            "healthcare", "real_estate", "student", "personal", "research"
        }

    def test_list_workflows_returns_5_per_vertical(self, parser):
        parser.validate_all()
        listing = parser.list_workflows()
        for vertical, workflows in listing.items():
            assert len(workflows) == 5, f"{vertical} has {len(workflows)} workflows, expected 5"
