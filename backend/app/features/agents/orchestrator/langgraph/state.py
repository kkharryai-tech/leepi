"""LangGraph workflow state — TypedDict state schema + reducers.

Maps the custom WorkflowState class to a LangGraph-compatible TypedDict.
Used by the GraphCompiler and LangGraphOrchestrator.
"""

from typing import Any, Annotated, Optional
from typing_extensions import TypedDict


def merge_results(existing: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Reducer: merge step results without overwriting existing keys.

    Each agent node adds its step_name->result pair. Previously completed
    steps are preserved (immutable once written, matching WorkflowState
    behavior from state.py).

    Args:
        existing: Current accumulated results dict.
        new: New step result(s) to merge.

    Returns:
        Merged dict with all keys from both dicts.
    """
    merged = {**existing}
    for k, v in new.items():
        if k not in merged:
            merged[k] = v
    return merged


class LangGraphWorkflowState(TypedDict):
    """LangGraph state schema for workflow execution.

    Maps all fields from the custom WorkflowState class to a TypedDict
    that LangGraph's StateGraph can track and checkpoint.

    Chunk cache is excluded (transient, per-execution optimization).
    """

    # Immutable inputs (set once at graph invocation)
    query: str
    document_ids: list[str]
    user_id: str
    org_id: str
    execution_id: str
    tier: str

    # Accumulated step results (each node merges its key)
    results: Annotated[dict[str, Any], merge_results]

    # RAG context from RetrieverAgent (propagated to downstream nodes)
    rag_context: Optional[dict[str, Any]]

    # Progress tracking
    steps_completed: int
    step_names: list[str]

    # Execution status
    status: str  # running, completed, failed, cancelled
    error: Optional[str]


def state_to_legacy_dict(state: LangGraphWorkflowState) -> dict[str, Any]:
    """Convert LangGraph state to the dict format agents expect.

    Agents use execute(config, state_dict, org_id) where state_dict
    contains query, document_ids, user_id, and flattened step results.
    This matches WorkflowState.to_dict() behavior.

    Args:
        state: LangGraph workflow state.

    Returns:
        Dict matching the format of WorkflowState.to_dict().
    """
    result: dict[str, Any] = {
        "query": state["query"],
        "document_ids": state["document_ids"],
        "user_id": state["user_id"],
        **state["results"],
    }
    if state.get("rag_context") is not None:
        result["_rag_context"] = state["rag_context"]
    return result


def create_initial_state(
    query: str,
    document_ids: list[str],
    user_id: str,
    org_id: str,
    execution_id: str,
    tier: str,
) -> LangGraphWorkflowState:
    """Create an initial LangGraph state for workflow invocation.

    Args:
        query: User's input query.
        document_ids: Document IDs to process.
        user_id: User ID for audit.
        org_id: Organization ID for multi-tenant isolation.
        execution_id: Workflow execution ID.
        tier: User's subscription tier.

    Returns:
        Initialized LangGraphWorkflowState with empty results.
    """
    return LangGraphWorkflowState(
        query=query,
        document_ids=document_ids,
        user_id=user_id,
        org_id=org_id,
        execution_id=execution_id,
        tier=tier,
        results={},
        rag_context=None,
        steps_completed=0,
        step_names=[],
        status="running",
        error=None,
    )
