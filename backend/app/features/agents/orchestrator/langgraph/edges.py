"""LangGraph conditional edge builders for workflow transitions.

Converts YAML transition rules into LangGraph routing functions.
Reuses the existing BranchEngine.evaluate() for condition evaluation.

Replicates branching behavior from orchestrator.py _run_steps()
lines 384-409.
"""

import logging
from typing import Any, Callable, Optional

from app.features.agents.orchestrator.langgraph.state import (
    LangGraphWorkflowState,
    state_to_legacy_dict,
)

logger = logging.getLogger(__name__)

# Sentinel for LangGraph END node
END_SENTINEL = "__end__"


def make_conditional_router(
    step: Any,
    branch_engine: Any,
    next_sequential_step: Optional[str],
) -> Callable[[LangGraphWorkflowState], str]:
    """Create a LangGraph routing function from YAML step transitions.

    Evaluates the step's transitions using BranchEngine. If a transition
    matches, returns the target step name. Otherwise returns the next
    sequential step (or __end__ if this is the last step).

    Args:
        step: WorkflowStep with .name, .transitions attributes.
        branch_engine: BranchEngine for evaluating conditions.
        next_sequential_step: Name of the next step in sequence,
            or None if this is the last step.

    Returns:
        Sync function (state) -> step_name for add_conditional_edges().
    """
    step_name = step.name or getattr(step, "agent", "unknown")

    def router_fn(state: LangGraphWorkflowState) -> str:
        """Route to next step based on transition evaluation."""
        # Get step result from accumulated results
        step_result = state["results"].get(step_name, {})

        # Convert transitions to dicts for BranchEngine
        transitions_dicts = [
            t.model_dump(exclude_none=True) for t in step.transitions
        ]

        # Convert state to legacy dict format for BranchEngine
        legacy_state = state_to_legacy_dict(state)

        # Evaluate transitions
        target = branch_engine.evaluate(
            transitions_dicts, step_result, legacy_state
        )

        if target is not None:
            logger.info(
                f"langgraph_branch_taken step={step_name} target={target}"
            )
            return target

        # No transition matched — go to next sequential step or end
        if next_sequential_step is not None:
            return next_sequential_step
        return END_SENTINEL

    return router_fn


def build_edge_mapping(
    step: Any,
    valid_steps: list[str],
    next_sequential: Optional[str] = None,
) -> dict[str, str]:
    """Build the edge mapping dict for add_conditional_edges().

    LangGraph requires a mapping from possible return values of the
    routing function to actual node names. This builds that mapping
    from the step's transitions.

    Args:
        step: WorkflowStep with .transitions attribute.
        valid_steps: List of all valid step names in the workflow.
        next_sequential: Name of the next step in sequence.

    Returns:
        Dict mapping {return_value: node_name} for conditional edges.
    """
    mapping: dict[str, str] = {}

    # Add all possible branch targets
    for transition in step.transitions:
        if hasattr(transition, "goto") and transition.goto:
            mapping[transition.goto] = transition.goto
        if hasattr(transition, "default") and transition.default:
            mapping[transition.default] = transition.default
        if hasattr(transition, "branch") and transition.branch:
            # Python branch functions can return any valid step
            for s in valid_steps:
                mapping[s] = s

    # Add next sequential step
    if next_sequential is not None:
        mapping[next_sequential] = next_sequential

    # Always include END
    mapping[END_SENTINEL] = END_SENTINEL

    return mapping
