"""LangGraph human-in-the-loop (HITL) — approval gate nodes using interrupt().

Provides two capabilities:
  1. make_approval_gate_node() — Creates a LangGraph node that pauses execution
     at a designated point and waits for human approval via interrupt().
  2. submit_approval() — Resumes an interrupted graph by sending a
     Command(resume={"approved": bool, "feedback": str}) to the checkpoint.

How it works:
  - When the graph reaches an approval gate node, it calls interrupt(payload).
  - interrupt() checkpoints the current state and raises NodeInterrupt,
    which pauses graph execution and returns control to the caller.
  - The execution status is set to "interrupted" in the workflow_executions table.
  - A human reviewer sees the approval prompt (via API or WebSocket).
  - When they approve/reject, submit_approval() resumes the graph using
    Command(resume=value), which loads the checkpoint and continues from
    the approval gate node with the resume value as interrupt()'s return.

LangGraph interrupt/resume contract:
  - interrupt(value) → pauses graph, stores value as the interrupt payload
  - Command(resume=value) → passed to ainvoke(), value becomes interrupt() return
  - Requires checkpointer (AsyncPostgresSaver) to persist state between calls
  - Requires thread_id in config to identify the checkpoint to resume from

Typical usage:
    # In compiler — add approval gate node
    node_fn = make_approval_gate_node("review_results", "Verify extracted data")
    graph.add_node("review_results", node_fn)

    # Later — human approves via API
    result = await submit_approval("exec-1", "org-1", True, "LGTM", graph, cp, repo)
"""

import logging
import time
from typing import Any, Optional

from langgraph.types import interrupt, Command

logger = logging.getLogger(__name__)


def make_approval_gate_node(
    step_name: str,
    prompt: str,
    timeout_hours: int = 24,
) -> Any:
    """Create a LangGraph node that pauses execution for human approval.

    The returned async function is compatible with StateGraph.add_node().
    When the graph reaches this node during execution:
      1. It calls interrupt() with a payload describing what needs review
      2. LangGraph checkpoints the current state
      3. NodeInterrupt is raised, pausing graph execution
      4. The caller (executor) sees the interruption and sets status="interrupted"

    When the graph is resumed via Command(resume={"approved": bool, ...}):
      1. interrupt() returns the resume value
      2. If approved=True → returns {"status": "running"} (graph continues)
      3. If approved=False → returns {"status": "rejected", "error": "..."} (graph stops)

    The interrupt payload sent to the reviewer includes:
      - type: "approval_required" (identifies this as a HITL gate)
      - step: the step name (e.g., "review_extraction")
      - prompt: human-readable description of what to review
      - timeout_hours: how long before the approval expires
      - context: summary of work completed so far (step count, names, result types)

    Args:
        step_name: Name of the approval gate step in the workflow.
            Must match the node name in the graph for edge wiring.
        prompt: Human-readable prompt shown to the reviewer.
            Should describe what they're reviewing and what to look for.
        timeout_hours: Hours before the approval request expires.
            Default 24 hours. Set higher for complex reviews (e.g., 48-72h).
            The actual timeout enforcement happens in the API layer,
            not in the graph node itself.

    Returns:
        Async function(state: dict) -> dict that can be added as a LangGraph node.
    """

    async def _approval_gate_node(state: dict) -> dict:
        """Approval gate node — calls interrupt() to pause for human review.

        This function runs inside the LangGraph graph execution. When called:
        1. Builds an interrupt payload with step context
        2. Calls interrupt(payload) which pauses the graph
        3. When resumed, checks the approval response
        4. Returns state update based on approval/rejection

        Args:
            state: Current LangGraphWorkflowState dict.

        Returns:
            State update dict:
              - Approved: {"status": "running"} — graph continues to next node
              - Rejected: {"status": "rejected", "error": "..."} — graph terminates
        """
        # Build the interrupt payload — this is what the reviewer sees
        # via the GET /executions/{id}/approval-status endpoint or WebSocket.
        interrupt_payload = {
            "type": "approval_required",
            "step": step_name,
            "prompt": prompt,
            "timeout_hours": timeout_hours,
            "context": {
                "steps_completed": state.get("steps_completed", 0),
                "step_names": state.get("step_names", []),
                # Include result type names (not full data) for reviewer context
                "results_summary": {
                    k: type(v).__name__
                    for k, v in state.get("results", {}).items()
                },
            },
        }

        logger.info(
            f"approval_gate_pausing step={step_name} "
            f"steps_completed={state.get('steps_completed', 0)} "
            f"timeout_hours={timeout_hours}"
        )

        # interrupt() pauses the graph here.
        # When resumed via Command(resume=value), interrupt() returns value.
        # The value is a dict: {"approved": bool, "feedback": str}
        response = interrupt(interrupt_payload)

        # After resume — check if the human approved or rejected
        approved = response.get("approved", False)
        feedback = response.get("feedback", "")

        if approved:
            logger.info(
                f"approval_gate_approved step={step_name} "
                f"feedback={feedback}"
            )
            return {"status": "running"}
        else:
            logger.info(
                f"approval_gate_rejected step={step_name} "
                f"feedback={feedback}"
            )
            return {
                "status": "rejected",
                "error": f"Approval rejected: {feedback}",
            }

    return _approval_gate_node


async def submit_approval(
    execution_id: str,
    org_id: str,
    approved: bool,
    feedback: str,
    compiled_graph: Any,
    checkpointer: Any,
    execution_repo: Any,
) -> dict[str, Any]:
    """Submit human approval or rejection for an interrupted workflow.

    Resumes the LangGraph graph from its checkpoint using Command(resume=...).
    The approval gate node receives the resume value as interrupt()'s return,
    then either continues execution (approved) or terminates (rejected).

    Flow:
      1. Validate the execution exists and is in "interrupted" status
      2. Build Command(resume={"approved": bool, "feedback": str})
      3. Call graph.ainvoke(Command, config={"configurable": {"thread_id": exec_id}})
      4. LangGraph loads the checkpoint for this thread_id
      5. The approval gate node receives the resume value
      6. Graph continues or terminates based on approval
      7. Update execution status in the database

    Args:
        execution_id: ID of the interrupted execution to resume.
        org_id: Organization ID for tenant isolation.
        approved: True to approve and continue, False to reject and stop.
        feedback: Human feedback text (reason for approval/rejection).
        compiled_graph: The compiled LangGraph graph. Must be the same graph
            (or structurally identical) that was used for the original execution.
        checkpointer: AsyncPostgresSaver instance for checkpoint access.
        execution_repo: WorkflowExecutionRepository for validation and status updates.

    Returns:
        Result dict with final execution state:
        {status, result, steps_completed, step_names, execution_time_ms}

    Raises:
        ValueError: If execution not found or not in "interrupted" status.
    """
    start_time = time.time()

    # Validate execution exists
    execution = await execution_repo.get_by_id(execution_id, org_id)
    if execution is None:
        raise ValueError(
            f"Execution {execution_id} not found in org {org_id}"
        )

    # Validate execution is in interrupted state (waiting for approval)
    if execution.status != "interrupted":
        raise ValueError(
            f"Execution {execution_id} is not awaiting approval: "
            f"status={execution.status}. "
            f"Only 'interrupted' executions can receive approvals."
        )

    logger.info(
        f"submit_approval_started execution_id={execution_id} "
        f"approved={approved} feedback={feedback}"
    )

    # Build the LangGraph config — thread_id must match the original execution
    # so LangGraph can find the correct checkpoint to resume from.
    config = {"configurable": {"thread_id": str(execution_id)}}

    # Build the resume value — this becomes interrupt()'s return value
    # in the approval gate node.
    resume_value = {"approved": approved, "feedback": feedback}

    try:
        # Command(resume=value) tells LangGraph to:
        # 1. Load the checkpoint for this thread_id
        # 2. Find the node that called interrupt()
        # 3. Return resume_value as interrupt()'s result
        # 4. Continue graph execution from that node
        final_state = await compiled_graph.ainvoke(
            Command(resume=resume_value),
            config=config,
        )

    except Exception as e:
        elapsed_ms = int((time.time() - start_time) * 1000)
        logger.error(
            f"submit_approval_failed execution_id={execution_id} "
            f"error={e} elapsed_ms={elapsed_ms}"
        )

        await execution_repo.update_status_by_id(
            execution_id, org_id, "failed",
            error_message=f"Approval resume failed: {e}",
            execution_time_ms=elapsed_ms,
        )

        return {
            "status": "failed",
            "error": str(e),
            "result": None,
            "steps_completed": 0,
            "step_names": [],
            "execution_time_ms": elapsed_ms,
        }

    # Extract results from final state
    elapsed_ms = int((time.time() - start_time) * 1000)
    status = final_state.get("status", "completed")
    steps_completed = final_state.get("steps_completed", 0)
    step_names = final_state.get("step_names", [])
    results = final_state.get("results", {})

    # Update execution record
    await execution_repo.update_status_by_id(
        execution_id, org_id, status,
        steps_completed=steps_completed,
        execution_time_ms=elapsed_ms,
        result_summary=f"Approval {'approved' if approved else 'rejected'}: "
                       f"{steps_completed} steps: {', '.join(step_names)}",
    )

    logger.info(
        f"submit_approval_completed execution_id={execution_id} "
        f"approved={approved} status={status} "
        f"steps_completed={steps_completed} "
        f"elapsed_ms={elapsed_ms}"
    )

    return {
        "status": status,
        "result": results,
        "steps_completed": steps_completed,
        "step_names": step_names,
        "execution_time_ms": elapsed_ms,
    }
