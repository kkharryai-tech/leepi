"""LangGraph workflow resume — resume failed/interrupted workflows + checkpoint history.

Provides two capabilities:
  1. resume_workflow() — Resumes a failed or interrupted (HITL) workflow
     from its last checkpoint by calling graph.ainvoke(None, config).
  2. get_checkpoint_history() — Lists all checkpoints for an execution
     for debugging, audit, and step-by-step proof inspection.

Resume flow:
  - Validate execution exists and is in resumable state (failed/interrupted)
  - Build config with thread_id = execution_id (matches original invocation)
  - Call graph.ainvoke(None, config) — None input signals "resume from checkpoint"
  - LangGraph loads the last checkpoint and continues from the failed node
  - Map final state to result dict (same format as executor.execute())

Typical usage:
    result = await resume_workflow("exec-123", "org-1", graph, checkpointer, repo)
    history = await get_checkpoint_history("exec-123", checkpointer)
"""

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

# Execution statuses that can be resumed.
# 'failed' — workflow errored mid-execution, can retry from last good checkpoint.
# 'interrupted' — workflow paused by HITL interrupt(), waiting for human input.
# Explicitly excludes: 'completed' (nothing to resume), 'cancelled' (user chose to stop),
# 'pending'/'running' (still in progress — cannot resume what hasn't finished).
RESUMABLE_STATUSES = {"failed", "interrupted"}


async def resume_workflow(
    execution_id: str,
    org_id: str,
    compiled_graph: Any,
    checkpointer: Any,
    execution_repo: Any,
) -> dict[str, Any]:
    """Resume a failed or interrupted workflow from its last checkpoint.

    LangGraph stores a checkpoint after each node completes. When a workflow
    fails at step 3 of 5, steps 1-2 are checkpointed. This function resumes
    from step 3 without re-running steps 1-2.

    For HITL workflows, the interrupt() call checkpoints before pausing.
    Calling resume after submit_approval() continues from the approval gate.

    Args:
        execution_id: ID of the execution to resume.
        org_id: Organization ID for tenant isolation.
        compiled_graph: The compiled LangGraph graph (must be compiled
            with the same checkpointer used during original execution).
        checkpointer: AsyncPostgresSaver instance.
        execution_repo: WorkflowExecutionRepository for status validation.

    Returns:
        Result dict matching executor.execute() format:
        {status, result, steps_completed, step_names, execution_time_ms}

    Raises:
        ValueError: If execution not found or not in a resumable state.
    """
    start_time = time.time()

    # Validate execution exists
    execution = await execution_repo.get_by_id(execution_id, org_id)
    if execution is None:
        raise ValueError(
            f"Execution {execution_id} not found in org {org_id}"
        )

    # Validate execution is in a resumable state
    if execution.status not in RESUMABLE_STATUSES:
        raise ValueError(
            f"Execution {execution_id} is not resumable: "
            f"status={execution.status}. "
            f"Only statuses {RESUMABLE_STATUSES} can be resumed."
        )

    logger.info(
        f"workflow_resume_started execution_id={execution_id} "
        f"previous_status={execution.status}"
    )

    # Build config with thread_id matching original execution.
    # LangGraph uses thread_id to look up the checkpoint in PostgreSQL.
    config = {"configurable": {"thread_id": str(execution_id)}}

    try:
        # None input signals "resume from last checkpoint" to LangGraph.
        # The graph loads the last checkpoint for this thread_id and
        # continues execution from the node that failed/interrupted.
        final_state = await compiled_graph.ainvoke(None, config=config)

    except Exception as e:
        elapsed_ms = int((time.time() - start_time) * 1000)
        logger.error(
            f"workflow_resume_failed execution_id={execution_id} "
            f"error={e} elapsed_ms={elapsed_ms}"
        )

        await execution_repo.update_status_by_id(
            execution_id, org_id, "failed",
            error_message=f"Resume failed: {e}",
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
    steps_completed = final_state.get("steps_completed", 0)
    step_names = final_state.get("step_names", [])
    results = final_state.get("results", {})

    # Update execution record to completed
    await execution_repo.update_status_by_id(
        execution_id, org_id, "completed",
        steps_completed=steps_completed,
        execution_time_ms=elapsed_ms,
        result_summary=f"Resumed: {steps_completed} steps: {', '.join(step_names)}",
    )

    logger.info(
        f"workflow_resume_completed execution_id={execution_id} "
        f"steps_completed={steps_completed} "
        f"steps=[{','.join(step_names)}] "
        f"execution_time_ms={elapsed_ms}"
    )

    return {
        "status": "completed",
        "result": results,
        "steps_completed": steps_completed,
        "step_names": step_names,
        "execution_time_ms": elapsed_ms,
    }


async def get_checkpoint_history(
    execution_id: str,
    checkpointer: Any,
) -> list[dict[str, Any]]:
    """List all checkpoints for a workflow execution.

    Each checkpoint represents a node completion during graph execution.
    Useful for debugging (which step failed), audit (step-by-step proof),
    and UI display (progress indicator during long workflows).

    Args:
        execution_id: Execution ID (used as LangGraph thread_id).
        checkpointer: AsyncPostgresSaver instance.

    Returns:
        List of checkpoint entries, ordered by creation time:
        [{checkpoint_id, step_name, timestamp, metadata}]
        Empty list if no checkpoints found.
    """
    config = {"configurable": {"thread_id": str(execution_id)}}

    history: list[dict[str, Any]] = []

    try:
        # alist() returns an async generator of CheckpointTuple objects.
        # Each has: config, checkpoint, metadata, created_at, parent_config.
        async for cp_tuple in checkpointer.alist(config):
            # Extract checkpoint ID from config
            cp_config = getattr(cp_tuple, "config", {})
            cp_id = cp_config.get("configurable", {}).get("checkpoint_id", "unknown")

            # Extract step info from metadata
            metadata = getattr(cp_tuple, "metadata", {})
            writes = metadata.get("writes", {})
            # The step name is the key in writes dict
            step_names = list(writes.keys()) if writes else []
            step_name = step_names[0] if step_names else "unknown"

            created_at = getattr(cp_tuple, "created_at", None)

            history.append({
                "checkpoint_id": cp_id,
                "step_name": step_name,
                "timestamp": str(created_at) if created_at else None,
                "step_number": metadata.get("step", 0),
                "source": metadata.get("source", "unknown"),
            })

    except Exception as e:
        logger.error(
            f"checkpoint_history_failed execution_id={execution_id} error={e}"
        )

    logger.info(
        f"checkpoint_history_retrieved execution_id={execution_id} "
        f"count={len(history)}"
    )

    return history
