"""Section extraction helper — pulls structured sections from WorkflowExecution.

Extracts structured JSON sections from a WorkflowExecution model's result
or checkpoint_state. Used by PPTX, PDF, CSV, and shared link endpoints.

Extraction priority:
1. result.structured_data.sections
2. checkpoint_state step → structured_sections
3. checkpoint_state step → content JSON string → sections
"""

import json
import logging
from typing import Any

from app.platform.export.types import ExportSection

logger = logging.getLogger(__name__)


def extract_sections_from_execution(execution: Any) -> list[ExportSection]:
    """Extract structured sections from a WorkflowExecution.

    Args:
        execution: WorkflowExecution model instance (or any object with
            result and checkpoint_state attributes).

    Returns:
        List of ExportSection instances. Empty list if no sections found.
    """
    raw = extract_raw_sections(execution)
    return [ExportSection.from_dict(s, order=i) for i, s in enumerate(raw)]


def extract_raw_sections(execution: Any) -> list[dict]:
    """Extract raw section dicts from a WorkflowExecution.

    Same extraction logic as extract_sections_from_execution but returns
    raw dicts instead of ExportSection objects. Used when callers need
    the raw format (e.g., PPTX generator, shared link response).

    Args:
        execution: WorkflowExecution model instance.

    Returns:
        List of section dicts with 'type', 'title', 'data' keys.
    """
    sections: list[dict] = []

    # Try 1: structured_data.sections
    sd = getattr(execution, "structured_data", None)
    structured_data = sd if isinstance(sd, dict) else {}
    sections = structured_data.get("sections", [])

    # Try 2: checkpoint_state step structured_sections or content JSON
    if not sections:
        cs = execution.checkpoint_state if isinstance(execution.checkpoint_state, dict) else {}
        for key, val in cs.items():
            if key.startswith("_") or key in ("query", "document_ids", "current_step_index"):
                continue
            if not isinstance(val, dict):
                continue
            # Try structured_sections first
            candidate = val.get("structured_sections")
            if isinstance(candidate, list) and len(candidate) > 0:
                sections = candidate
                break
            # Try content JSON string
            content = val.get("content")
            if isinstance(content, str):
                try:
                    parsed = json.loads(content)
                    if isinstance(parsed, dict) and isinstance(parsed.get("sections"), list):
                        sections = parsed["sections"]
                        break
                except (ValueError, TypeError):
                    pass

    return sections
