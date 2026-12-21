"""Tests for workflow prompt templates — validates all 27 Jinja2 files.

Each template must:
  1. Exist on disk at workflows/prompts/{name}.j2
  2. Parse as valid Jinja2 (no syntax errors)
  3. Render without error when given an empty state dict
"""

import os
import pytest
from pathlib import Path
from jinja2 import Environment, BaseLoader, ChainableUndefined, TemplateSyntaxError

TEMPLATE_DIR = Path(os.path.dirname(__file__)) / ".." / "workflows" / "prompts"

# All 27 unique template names referenced by the 25 YAML workflows
ALL_TEMPLATE_NAMES = [
    # Personal (5)
    "expense_report",
    "resume_profile",
    "payment_summary",
    "budget_plan",
    "tax_summary_report",
    # Healthcare (5)
    "coding_report",
    "patient_summary",
    "medication_review",
    "lab_interpretation",
    "discharge_plan",
    # Real Estate (7)
    "contract_flagged_review",
    "review_summary",
    "appraisal_summary",
    "lease_flagged_issues",
    "lease_summary",
    "title_search_report",
    "closing_summary",
    # Student (5)
    "flashcard_set",
    "study_guide",
    "essay_outline",
    "quiz_set",
    "citation_list",
    # Research (5)
    "literature_review_narrative",
    "data_extraction_report",
    "methodology_review",
    "grant_analysis",
    "patent_analysis",
]


@pytest.mark.parametrize("template_name", ALL_TEMPLATE_NAMES)
class TestWorkflowTemplates:
    """Validate each template file for existence, Jinja2 syntax, and renderability."""

    def test_template_file_exists(self, template_name: str) -> None:
        """Template .j2 file must exist on disk."""
        path = TEMPLATE_DIR / f"{template_name}.j2"
        assert path.exists(), f"Missing template file: {path}"

    def test_template_is_parseable_jinja2(self, template_name: str) -> None:
        """Template must parse as valid Jinja2 without syntax errors."""
        path = TEMPLATE_DIR / f"{template_name}.j2"
        if not path.exists():
            pytest.skip(f"Template file not yet created: {template_name}")
        content = path.read_text()
        env = Environment(loader=BaseLoader(), undefined=ChainableUndefined)
        try:
            env.parse(content)
        except TemplateSyntaxError as e:
            pytest.fail(f"{template_name}.j2 has Jinja2 syntax error: {e}")

    def test_template_renders_without_error(self, template_name: str) -> None:
        """Template renders with an empty state dict (uses Jinja2 Undefined)."""
        path = TEMPLATE_DIR / f"{template_name}.j2"
        if not path.exists():
            pytest.skip(f"Template file not yet created: {template_name}")
        content = path.read_text()
        env = Environment(loader=BaseLoader(), undefined=ChainableUndefined)
        template = env.from_string(content)
        # Render with empty state — should not raise
        result = template.render()
        assert isinstance(result, str)
        assert len(result) > 0, f"{template_name}.j2 rendered to empty string"
