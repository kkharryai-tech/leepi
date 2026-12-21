"""LangGraph node wrapper functions for agent execution.

Wraps IAgent.execute() calls into LangGraph node functions that accept
and return LangGraphWorkflowState dicts. Handles config resolution,
RAG context propagation, circuit breaker, timeout, and optional steps.

Replicates the per-step behavior from orchestrator.py _run_steps() loop
lines 346-433.
"""

import asyncio
import logging
from typing import Any, Callable, Awaitable

from app.features.agents.orchestrator.langgraph.state import (
    LangGraphWorkflowState,
    state_to_legacy_dict,
)

logger = logging.getLogger(__name__)


def make_agent_node(
    agent: Any,
    step_config: dict[str, Any],
    step_name: str,
    circuit_breaker: Any,
    step_timeout: int = 30,
    optional: bool = False,
) -> Callable[[LangGraphWorkflowState], Awaitable[dict[str, Any]]]:
    """Create a LangGraph node function from an IAgent instance.

    The returned async function takes a LangGraphWorkflowState and returns
    a state update dict. This mirrors the per-step logic in
    orchestrator.py _run_steps() (lines 346-433).

    Args:
        agent: IAgent instance (A1-A5, A7).
        step_config: Step configuration dict from YAML workflow.
        step_name: Human-readable step name (used as results key).
        circuit_breaker: LLMCircuitBreaker for fail-fast protection.
        step_timeout: Per-step timeout in seconds.
        optional: If True, errors are caught and step is skipped.

    Returns:
        Async function (state) -> state_update for LangGraph add_node().
    """

    async def node_fn(state: LangGraphWorkflowState) -> dict[str, Any]:
        """Execute agent step and return state update."""
        # Check circuit breaker before execution
        if not circuit_breaker.should_allow_request():
            logger.warning(
                f"circuit_breaker_open step={step_name} "
                f"execution_id={state.get('execution_id', 'unknown')}"
            )
            raise RuntimeError(
                f"circuit_breaker_open: LLM circuit breaker is open, "
                f"skipping step {step_name}"
            )

        # Resolve config: inject document_id from state if not in YAML config
        resolved_config = dict(step_config) if step_config else {}
        if "document_id" not in resolved_config and state["document_ids"]:
            resolved_config["document_id"] = state["document_ids"][0]

        # Convert state to legacy dict format for agent.execute()
        legacy_state = state_to_legacy_dict(state)

        logger.info(
            f"workflow_step_started step={step_name} agent={agent.name}"
        )

        try:
            step_result = await asyncio.wait_for(
                agent.execute(resolved_config, legacy_state, state["org_id"]),
                timeout=step_timeout,
            )

            logger.info(f"workflow_step_completed step={step_name}")

            # Propagate RAG context to top-level state for downstream agents
            # Note: keep _rag_context in step_result (old orchestrator does not pop it)
            rag_update: dict[str, Any] = {}
            if "_rag_context" in step_result:
                rag_update["rag_context"] = step_result["_rag_context"]

            circuit_breaker.record_success()

            return {
                "results": {step_name: step_result},
                "steps_completed": state["steps_completed"] + 1,
                "step_names": state["step_names"] + [step_name],
                **rag_update,
            }

        except asyncio.TimeoutError:
            circuit_breaker.record_failure()
            error_msg = f"Step '{step_name}' timed out after {step_timeout}s"

            if optional:
                logger.warning(
                    f"optional_step_timeout step={step_name} timeout={step_timeout}s"
                )
                return {
                    "results": {step_name: {"_skipped": True, "_error": error_msg}},
                    "steps_completed": state["steps_completed"] + 1,
                    "step_names": state["step_names"] + [step_name],
                }

            logger.error(
                f"workflow_step_timeout step={step_name} timeout={step_timeout}s"
            )
            raise RuntimeError(error_msg) from None

        except Exception as e:
            circuit_breaker.record_failure()

            if optional:
                logger.warning(
                    f"optional_step_failed step={step_name} error={e}"
                )
                return {
                    "results": {step_name: {"_skipped": True, "_error": str(e)}},
                    "steps_completed": state["steps_completed"] + 1,
                    "step_names": state["step_names"] + [step_name],
                }

            logger.error(f"workflow_step_failed step={step_name} error={e}")
            raise

    return node_fn
