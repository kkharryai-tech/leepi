"""WorkflowOrchestrator — state machine loop for YAML-driven agent workflows.

Chains agents into multi-step pipelines using YAML workflow definitions.
Handles branching, checkpointing, partial results, cancellation, quota,
circuit breaker, and idempotency.

Typical usage:
    orchestrator = WorkflowOrchestrator(registry, parser, ...)
    result = await orchestrator.execute("patient_summary", "Summarize", ["doc-1"], org_id, user_id)
"""

import asyncio
import logging
import time
from datetime import datetime, timedelta
from typing import Any, Optional

from app.features.agents.orchestrator.state import WorkflowState
from app.features.agents.exceptions import (
    AgentExecutionError,
    WorkflowQuotaExceededError,
)

logger = logging.getLogger(__name__)


class WorkflowOrchestrator:
    """State machine that executes YAML-defined agent workflows.

    Loads a workflow definition by name, validates document ownership,
    checks quota, then runs agents in sequence with branching support.
    Persists checkpoints after each step and supports cancellation,
    idempotency, and partial result capture on failure.

    Attributes:
        _registry: Agent registry for looking up agents by name.
        _parser: YAML workflow parser.
        _execution_repo: Repository for workflow execution records.
        _quota_manager: Quota checker/consumer.
        _event_bus: Event bus for domain events.
        _branch_engine: Evaluates transitions for non-sequential flow.
        _circuit_breaker: LLM circuit breaker shared across steps.
        _doc_repo: Document repository for ownership validation.
        _step_timeout: Timeout per step in seconds.
        _workflow_timeout: Total workflow timeout in seconds.
        _max_branch_depth: Maximum branch transitions before aborting.
    """

    def __init__(
        self,
        registry: Any,
        parser: Any,
        execution_repo: Any,
        quota_manager: Any,
        event_bus: Any,
        branch_engine: Any,
        circuit_breaker: Any,
        doc_repo: Any,
        step_timeout: int = 30,
        workflow_timeout: int = 120,
        max_branch_depth: int = 20,
    ) -> None:
        """Initialize WorkflowOrchestrator.

        Args:
            registry: Agent registry for looking up agents by name.
            parser: YAML workflow parser for loading definitions.
            execution_repo: Repository for persisting execution records.
            quota_manager: Checks and consumes workflow quota.
            event_bus: Publishes domain events (started, completed, failed).
            branch_engine: Evaluates step transitions for branching.
            circuit_breaker: LLM circuit breaker shared across steps.
            doc_repo: Document repository for ownership validation.
            step_timeout: Per-step timeout in seconds (default 30).
            workflow_timeout: Total workflow timeout in seconds (default 120).
            max_branch_depth: Max branch transitions before aborting (default 20).
        """
        self._registry = registry
        self._parser = parser
        self._execution_repo = execution_repo
        self._quota_manager = quota_manager
        self._event_bus = event_bus
        self._branch_engine = branch_engine
        self._circuit_breaker = circuit_breaker
        self._doc_repo = doc_repo
        self._step_timeout = step_timeout
        self._workflow_timeout = workflow_timeout
        self._max_branch_depth = max_branch_depth

    async def execute(
        self,
        workflow_name: str,
        query: str,
        document_ids: list[str],
        org_id: str,
        user_id: str,
        idempotency_key: Optional[str] = None,
        tier: str = "free",
        execution_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Execute a workflow by name.

        Args:
            workflow_name: YAML workflow definition name.
            query: User's input query.
            document_ids: Document IDs to process.
            org_id: Organization ID for multi-tenant isolation.
            user_id: User ID for audit tracking.
            idempotency_key: Optional dedup key for at-most-once execution.
            tier: Subscription tier for quota checking (default "free").
            execution_id: Pre-created execution record ID. When provided,
                skips record creation, quota, and ownership checks (already
                done by WorkflowService.start_execution).

        Returns:
            Result dict with status, result, steps_completed, execution_time_ms.

        Raises:
            WorkflowNotFoundError: If workflow definition not found.
            WorkflowQuotaExceededError: If org quota exceeded.
            AgentExecutionError: If document ownership validation fails.
        """
        start_time = time.time()

        # Load workflow definition (raises WorkflowNotFoundError if missing)
        definition = self._parser.load_by_name(workflow_name)

        if execution_id is None:
            # Standalone mode: full validation + record creation
            if idempotency_key:
                cached = await self._execution_repo.get_by_idempotency_key(
                    idempotency_key, org_id
                )
                if cached:
                    return {
                        "status": cached.status,
                        "result": cached.result_summary,
                        "structured_data": cached.structured_data,
                        "steps_completed": cached.steps_completed,
                        "steps_total": cached.steps_total,
                        "execution_time_ms": cached.execution_time_ms,
                        "cached": True,
                    }

            if document_ids:
                count = await self._doc_repo.count_by_ids_and_org(document_ids, org_id)
                if count != len(document_ids):
                    raise AgentExecutionError(
                        f"document_ownership validation failed: "
                        f"{count}/{len(document_ids)} docs belong to org"
                    )

            quota_ok = await self._quota_manager.check_and_consume(org_id, tier)
            if not quota_ok:
                raise WorkflowQuotaExceededError(
                    f"Workflow quota exceeded for org={org_id}"
                )

            execution = await self._execution_repo.create_from_params(
                workflow_name=workflow_name,
                org_id=org_id,
                user_id=user_id,
                steps_total=len(definition.steps),
                idempotency_key=idempotency_key,
                vertical=definition.vertical,
                query=query,
                document_ids=document_ids,
            )
            execution_id = execution.id

        # Emit started event
        await self._event_bus.publish_async(
            "workflow_started",
            {
                "execution_id": execution_id,
                "workflow_name": workflow_name,
                "org_id": org_id,
            },
        )

        # Run the state machine loop
        state = WorkflowState(query=query, document_ids=document_ids, user_id=user_id)

        try:
            result = await asyncio.wait_for(
                self._run_steps(definition, state, org_id, execution_id),
                timeout=self._workflow_timeout,
            )
        except asyncio.TimeoutError:
            elapsed_ms = int((time.time() - start_time) * 1000)
            await self._execution_repo.update_status_by_id(
                execution_id, org_id, "failed",
                steps_total=len(definition.steps),
                execution_time_ms=elapsed_ms,
            )
            await self._event_bus.publish_async(
                "workflow_failed",
                {"execution_id": execution_id, "error": "workflow_timeout"},
            )
            return {
                "status": "failed",
                "error": "workflow_timeout",
                "result": None,
                "steps_completed": 0,
                "execution_time_ms": elapsed_ms,
                "partial_results": state.get_partial_results(),
            }

        elapsed_ms = int((time.time() - start_time) * 1000)
        result["execution_time_ms"] = elapsed_ms

        # Update execution status and emit events
        # Bug #9 fix: use update_status_by_id throughout
        steps_completed = result.get("steps_completed", 0)
        steps_total = len(definition.steps)
        step_names = result.get("step_names", [])

        if result["status"] == "completed":
            result_summary = (
                f"{steps_completed}/{steps_total} steps: "
                f"{', '.join(step_names)}"
            )
            logger.info(
                f"workflow_completed workflow_name={workflow_name} "
                f"steps_completed={steps_completed} steps_total={steps_total} "
                f"execution_time_ms={elapsed_ms} "
                f"steps=[{','.join(step_names)}]"
            )
            await self._execution_repo.update_status_by_id(
                execution_id, org_id, "completed",
                steps_completed=steps_completed,
                steps_total=steps_total,
                execution_time_ms=elapsed_ms,
                result_summary=result_summary,
            )
            await self._event_bus.publish_async(
                "workflow_completed",
                {
                    "execution_id": execution_id,
                    "steps_completed": steps_completed,
                    "step_names": step_names,
                    "execution_time_ms": elapsed_ms,
                },
            )
        elif result["status"] == "cancelled":
            await self._execution_repo.update_status_by_id(
                execution_id, org_id, "cancelled",
                steps_completed=steps_completed,
                steps_total=steps_total,
                execution_time_ms=elapsed_ms,
            )
        else:
            logger.info(
                f"workflow_failed_summary workflow_name={workflow_name} "
                f"steps_completed={steps_completed} steps_total={steps_total} "
                f"execution_time_ms={elapsed_ms} "
                f"steps=[{','.join(step_names)}] "
                f"error={result.get('error', 'unknown')}"
            )
            await self._execution_repo.update_status_by_id(
                execution_id, org_id, "failed",
                steps_completed=steps_completed,
                steps_total=steps_total,
                execution_time_ms=elapsed_ms,
                error_message=result.get("error"),
                partial_results=result.get("partial_results"),
                result_summary=(
                    f"{steps_completed}/{steps_total} steps before failure: "
                    f"{', '.join(step_names)}"
                ),
            )
            await self._event_bus.publish_async(
                "workflow_failed",
                {
                    "execution_id": execution_id,
                    "error": result.get("error", "unknown"),
                },
            )

        return result

    async def _run_steps(
        self,
        definition: Any,
        state: WorkflowState,
        org_id: str,
        execution_id: str,
    ) -> dict[str, Any]:
        """Execute steps in sequence with branching, cancellation, and CB.

        Args:
            definition: Parsed workflow definition with steps.
            state: Accumulated workflow state.
            org_id: Organization ID.
            execution_id: Execution record ID for cancellation checks.

        Returns:
            Result dict with status, result, steps_completed, partial_results.
        """
        steps = definition.steps
        step_map = {(s.name or s.agent): i for i, s in enumerate(steps)}
        current_index = 0
        branch_depth = 0
        steps_completed = 0
        completed_step_names: list[str] = []

        while current_index < len(steps) and branch_depth < self._max_branch_depth:
            step = steps[current_index]
            step_name = step.name or step.agent

            # Bug #10 fix: pass org_id to get_by_id
            exec_record = await self._execution_repo.get_by_id(
                execution_id, org_id
            )
            if exec_record.status == "cancelled":
                logger.info(
                    f"workflow_cancelled execution_id={execution_id} step={step_name}"
                )
                return {
                    "status": "cancelled",
                    "result": None,
                    "steps_completed": steps_completed,
                    "step_names": completed_step_names,
                    "partial_results": state.get_partial_results(),
                }

            # Check circuit breaker before each step
            if not self._circuit_breaker.should_allow_request():
                logger.warning(
                    f"circuit_breaker_open execution_id={execution_id}"
                )
                return {
                    "status": "failed",
                    "error": "circuit_breaker_open",
                    "result": None,
                    "steps_completed": steps_completed,
                    "step_names": completed_step_names,
                    "partial_results": state.get_partial_results(),
                }

            logger.info(
                f"workflow_step_started step={step_name} agent={step.agent}"
            )
            step_start = time.time()

            try:
                agent = self._registry.get(step.agent)

                # Resolve config: inject document_id from state if not in YAML config
                resolved_config = dict(step.config) if step.config else {}
                if "document_id" not in resolved_config and state.document_ids:
                    resolved_config["document_id"] = state.document_ids[0]

                step_result = await asyncio.wait_for(
                    agent.execute(resolved_config, state.to_dict(), org_id),
                    timeout=self._step_timeout,
                )

                step_elapsed = int((time.time() - step_start) * 1000)
                logger.info(
                    f"workflow_step_completed step={step_name} "
                    f"latency_ms={step_elapsed}"
                )

                # Propagate RAG context to top-level state for downstream agents
                if "_rag_context" in step_result:
                    state.set_rag_context(step_result["_rag_context"])

                # Store result (ignore ValueError if step revisited via branch)
                try:
                    state.set_step_result(step_name, step_result)
                except ValueError:
                    pass

                steps_completed += 1
                completed_step_names.append(step_name)
                self._circuit_breaker.record_success()

                # Bug #11 fix: use update_checkpoint_by_id (repo expects model)
                await self._execution_repo.update_checkpoint_by_id(
                    execution_id, org_id, state.to_checkpoint()
                )

                # Evaluate transitions for branching
                transitions_dicts = [
                    t.model_dump(exclude_none=True) for t in step.transitions
                ]
                next_step = self._branch_engine.evaluate(
                    transitions_dicts, step_result, state.to_dict()
                )

                if next_step is not None:
                    if next_step == step_name:
                        # Self-reference — proceed sequentially to avoid loop
                        current_index += 1
                    elif next_step not in step_map:
                        return {
                            "status": "failed",
                            "error": f"branch_target_not_found: {next_step}",
                            "result": None,
                            "steps_completed": steps_completed,
                            "step_names": completed_step_names,
                            "partial_results": state.get_partial_results(),
                        }
                    else:
                        current_index = step_map[next_step]
                        branch_depth += 1
                else:
                    current_index += 1

            except Exception as e:
                self._circuit_breaker.record_failure()

                if step.optional:
                    step_elapsed = int((time.time() - step_start) * 1000)
                    logger.warning(
                        f"optional_step_failed step={step_name} "
                        f"error={e} latency_ms={step_elapsed}"
                    )
                    current_index += 1
                    continue

                logger.error(
                    f"workflow_step_failed step={step_name} error={e}"
                )
                return {
                    "status": "failed",
                    "error": str(e),
                    "result": None,
                    "steps_completed": steps_completed,
                    "step_names": completed_step_names,
                    "partial_results": state.get_partial_results(),
                }

        # Max branch depth exceeded
        if branch_depth >= self._max_branch_depth:
            logger.error(f"max_branch_depth_exceeded depth={branch_depth}")
            return {
                "status": "failed",
                "error": "max_branch_depth_exceeded",
                "result": None,
                "steps_completed": steps_completed,
                "step_names": completed_step_names,
                "partial_results": state.get_partial_results(),
            }

        # All steps completed successfully
        return {
            "status": "completed",
            "result": state.get_partial_results(),
            "steps_completed": steps_completed,
            "step_names": completed_step_names,
        }

    async def cleanup_stale_executions(
        self, max_age_seconds: int = 3600
    ) -> None:
        """Mark stale running executions as failed after server restart.

        Args:
            max_age_seconds: Consider executions older than this as stale.
        """
        # Bug #3 fix: compute datetime cutoff (repo expects datetime, not int)
        cutoff = datetime.utcnow() - timedelta(seconds=max_age_seconds)
        stale = await self._execution_repo.get_running_older_than(cutoff)
        for execution in stale:
            logger.warning(
                f"marking_stale_execution_failed execution_id={execution.id}"
            )
            # Use model-based update since we already have the execution object
            await self._execution_repo.update_status(execution, "failed")
