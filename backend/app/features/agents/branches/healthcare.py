"""Healthcare branch functions — route medical documents to extraction steps.

Registered via BranchRegistry for use in YAML workflow transitions.
"""

from typing import Any


def medical_document_router(step_result: dict[str, Any], state: dict[str, Any]) -> str:
    """Route medical documents to the appropriate extraction step.

    Args:
        step_result: Classification result with category, confidence, sub_type.
        state: Full accumulated workflow state.

    Returns:
        Name of the next step to execute.
    """
    category = step_result.get("category", "")
    confidence = step_result.get("confidence", 0.0)

    if confidence < 0.5:
        return "manual_review"

    if category == "lab_report":
        return "extract_lab_values"
    elif category in ("clinical_note", "discharge_summary"):
        return "extract_findings"
    elif category == "radiology":
        return "extract_imaging"
    else:
        return "extract_generic"
