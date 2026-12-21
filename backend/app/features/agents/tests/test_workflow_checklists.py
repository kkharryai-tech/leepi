"""Tests for workflow checklists — validates all 11 JSON checklist files.

Each checklist must:
  1. Exist on disk at workflows/checklists/{name}.json
  2. Have a 'name' (string) and 'items' (array) at top level
  3. Each item must have 'requirement' (string) and 'category' (string)
"""

import json
import os
import pytest
from pathlib import Path

CHECKLIST_DIR = Path(os.path.dirname(__file__)) / ".." / "workflows" / "checklists"

# All 11 unique checklist names referenced by the 25 YAML workflows
ALL_CHECKLIST_NAMES = [
    # Personal (1)
    "invoice_requirements",
    # Healthcare (3)
    "em_compliance",
    "drug_interaction_check",
    "discharge_readiness",
    # Real Estate (4)
    "contract_completeness",
    "state_disclosure",
    "appraisal_completeness",
    "lease_standard_clauses",
    "closing_requirements",
    # Research (2)
    "methodology_quality",
    "grant_criteria",
]


@pytest.mark.parametrize("checklist_name", ALL_CHECKLIST_NAMES)
class TestWorkflowChecklists:
    """Validate each checklist file for existence, structure, and item format."""

    def test_checklist_file_exists(self, checklist_name: str) -> None:
        """Checklist JSON file must exist on disk."""
        path = CHECKLIST_DIR / f"{checklist_name}.json"
        assert path.exists(), f"Missing checklist file: {path}"

    def test_checklist_has_name_and_items(self, checklist_name: str) -> None:
        """Checklist must have 'name' string and 'items' array."""
        path = CHECKLIST_DIR / f"{checklist_name}.json"
        if not path.exists():
            pytest.skip(f"Checklist file not yet created: {checklist_name}")
        data = json.loads(path.read_text())
        assert "name" in data, f"{checklist_name}: missing 'name'"
        assert isinstance(data["name"], str), f"{checklist_name}: 'name' must be string"
        assert "items" in data, f"{checklist_name}: missing 'items'"
        assert isinstance(data["items"], list), f"{checklist_name}: 'items' must be array"
        assert len(data["items"]) > 0, f"{checklist_name}: 'items' must not be empty"

    def test_checklist_items_have_requirement_and_category(self, checklist_name: str) -> None:
        """Each item must have 'requirement' and 'category' strings."""
        path = CHECKLIST_DIR / f"{checklist_name}.json"
        if not path.exists():
            pytest.skip(f"Checklist file not yet created: {checklist_name}")
        data = json.loads(path.read_text())
        for i, item in enumerate(data.get("items", [])):
            assert "requirement" in item, \
                f"{checklist_name} item[{i}]: missing 'requirement'"
            assert isinstance(item["requirement"], str), \
                f"{checklist_name} item[{i}]: 'requirement' must be string"
            assert "category" in item, \
                f"{checklist_name} item[{i}]: missing 'category'"
            assert isinstance(item["category"], str), \
                f"{checklist_name} item[{i}]: 'category' must be string"
