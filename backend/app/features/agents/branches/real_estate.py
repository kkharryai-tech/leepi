"""Real estate branch functions — route contracts by type and complexity.

Registered via BranchRegistry for use in YAML workflow transitions.
"""

from typing import Any

# Contracts with more than this many pages get detailed extraction
PAGE_THRESHOLD = 20


def real_estate_contract_router(step_result: dict[str, Any], state: dict[str, Any]) -> str:
    """Route real estate contracts based on page count.

    Short contracts (<=20 pages) get basic extraction; long contracts
    get detailed extraction with regulatory cross-referencing.

    Args:
        step_result: Classification result with optional pages count.
        state: Full accumulated workflow state.

    Returns:
        YAML step name: "extract_terms_detailed" or "extract_terms_simple".
    """
    pages = step_result.get("pages", 0)

    if pages > PAGE_THRESHOLD:
        return "extract_terms_detailed"
    return "extract_terms_simple"
