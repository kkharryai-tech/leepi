"""Tests for workflow config integrity — validates every YAML references real files.

Parses each of the 25 YAML workflow files and verifies that every referenced
schema, template, and checklist file actually exists on disk.
"""

import os
import pytest
import yaml
from pathlib import Path

WORKFLOWS_DIR = Path(os.path.dirname(__file__)) / ".." / "workflows"
SCHEMA_DIR = WORKFLOWS_DIR / "schemas"
TEMPLATE_DIR = WORKFLOWS_DIR / "prompts"
CHECKLIST_DIR = WORKFLOWS_DIR / "checklists"

# Agent type → config key → (directory, extension)
CONFIG_KEY_MAP = {
    "extractor": {"schema": (SCHEMA_DIR, ".json")},
    "generator": {"template": (TEMPLATE_DIR, ".j2")},
    "checklist": {"checklist": (CHECKLIST_DIR, ".json")},
}

# All 25 workflows organized by vertical
VERTICALS = ["healthcare", "real_estate", "student", "personal", "research"]


def _discover_workflows() -> list[tuple[str, str]]:
    """Discover all (vertical, workflow_name) pairs from YAML files on disk."""
    workflows = []
    for vertical in VERTICALS:
        vertical_dir = WORKFLOWS_DIR / vertical
        if not vertical_dir.exists():
            continue
        for yaml_file in sorted(vertical_dir.glob("*.yaml")):
            workflows.append((vertical, yaml_file.stem))
    return workflows


ALL_WORKFLOWS = _discover_workflows()


@pytest.mark.parametrize("vertical,workflow_name", ALL_WORKFLOWS,
                         ids=[f"{v}/{w}" for v, w in ALL_WORKFLOWS])
def test_workflow_all_config_files_exist(vertical: str, workflow_name: str) -> None:
    """Every schema/template/checklist referenced in a YAML must exist on disk."""
    yaml_path = WORKFLOWS_DIR / vertical / f"{workflow_name}.yaml"
    assert yaml_path.exists(), f"YAML not found: {yaml_path}"

    with open(yaml_path) as f:
        defn = yaml.safe_load(f)

    missing = []
    for step in defn.get("steps", []):
        agent_type = step.get("agent", "")
        config = step.get("config", {})

        if agent_type in CONFIG_KEY_MAP:
            for key, (directory, ext) in CONFIG_KEY_MAP[agent_type].items():
                value = config.get(key)
                if value and isinstance(value, str):
                    file_path = directory / f"{value}{ext}"
                    if not file_path.exists():
                        missing.append(
                            f"Step '{step.get('name', '?')}': "
                            f"{agent_type}.{key}='{value}' → {file_path}"
                        )

    assert missing == [], (
        f"Workflow {vertical}/{workflow_name} references missing files:\n"
        + "\n".join(f"  - {m}" for m in missing)
    )
