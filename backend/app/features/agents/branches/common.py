"""Common reusable branch functions — confidence gates, entity count gates.

Shared across verticals. Registered via BranchRegistry.
"""

from typing import Any

# Default confidence threshold for gating
CONFIDENCE_THRESHOLD = 0.5


def confidence_gate(step_result: dict[str, Any], state: dict[str, Any]) -> str:
    """Gate workflow continuation on classification confidence.

    Args:
        step_result: Result with 'confidence' field.
        state: Full accumulated workflow state.

    Returns:
        "continue" if confidence is sufficient, "fallback" otherwise.
    """
    confidence = step_result.get("confidence", 0.0)
    if confidence >= CONFIDENCE_THRESHOLD:
        return "continue"
    return "fallback"


def entity_count_gate(step_result: dict[str, Any], state: dict[str, Any]) -> str:
    """Gate cross-reference step on entity count.

    Args:
        step_result: Result with 'entity_count' field.
        state: Full accumulated workflow state.

    Returns:
        "cross_reference" if entities exist, "skip_cross_reference" if zero.
    """
    entity_count = step_result.get("entity_count", 0)
    if entity_count > 0:
        return "cross_reference"
    return "skip_cross_reference"
