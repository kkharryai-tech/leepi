"""LangGraphOrchestrator — LangGraph-based workflow execution engine.

# ARCHITECTURE DECISION (Feb 2026):
# Supports both Python workflows (direct LangGraph StateGraph) and JSON
# workflows (parsed -> compiled via GraphCompiler). The WorkflowRegistry
# provides Python-first lookup -- if a workflow exists as Python, it uses
# the pre-compiled graph; otherwise falls back to JSON compilation.
# All new workflows should be pure Python. JSON is legacy only.

Drop-in replacement for WorkflowOrchestrator that uses LangGraph StateGraph
instead of a custom state machine loop. Same execute() interface, same
return format, same event emission, same quota/ownership checks.

Feature-flagged via settings.use_langgraph_engine (default True).
Supports PostgreSQL checkpointing via AsyncPostgresSaver for resume/HITL.
"""

import asyncio
import logging
import time
from typing import Any, Optional

from app.features.agents.orchestrator.langgraph.state import create_initial_state
from app.features.agents.orchestrator.langgraph.compiler import GraphCompiler
from app.features.agents.exceptions import (
    AgentExecutionError,
    WorkflowQuotaExceededError,
)

logger = logging.getLogger(__name__)


class LangGraphOrchestrator:
    """Executes agent workflows using LangGraph StateGraph.

    Supports both Python workflows (via WorkflowRegistry) and JSON/YAML
    workflows (via parser + GraphCompiler). Same interface as
    WorkflowOrchestrator -- can be swapped via DI.

    Attributes:
        _registry: Agent registry for looking up agents by name.
        _parser: JSON/YAML workflow parser.
        _execution_repo: Repository for workflow execution records.
        _quota_manager: Quota checker/consumer.
        _event_bus: Event bus for domain events.
        _branch_engine: BranchEngine for evaluating transitions.
        _circuit_breaker: LLM circuit breaker shared across steps.
        _doc_repo: Document repository for ownership validation.
        _step_timeout: Timeout per step in seconds.
        _workflow_timeout: Total workflow timeout in seconds.
        _graph_cache: Compiled LangGraph graphs by workflow name.
        _compiler: GraphCompiler instance.
        _checkpointer: Optional AsyncPostgresSaver for durable checkpointing.
        _workflow_registry: Optional WorkflowRegistry for unified Python+JSON lookup.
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
        graph_cache: Optional[dict[str, Any]] = None,
        checkpointer: Optional[Any] = None,
        workflow_registry: Optional[Any] = None,
    ) -> None:
        """Initialize LangGraphOrchestrator.

        Args:
            registry: Agent registry for looking up agents by name.
            parser: JSON/YAML workflow parser.
            execution_repo: Repository for persisting execution records.
            quota_manager: Checks and consumes workflow quota.
            event_bus: Publishes domain events.
            branch_engine: Evaluates step transitions for branching.
            circuit_breaker: LLM circuit breaker shared across steps.
            doc_repo: Document repository for ownership validation.
            step_timeout: Per-step timeout in seconds.
            workflow_timeout: Total workflow timeout in seconds.
            max_branch_depth: Max branch depth (unused in LangGraph).
            graph_cache: Pre-compiled graph cache (optional).
            checkpointer: Optional AsyncPostgresSaver for durable checkpointing.
            workflow_registry: Optional WorkflowRegistry for Python+JSON lookup.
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
        self._graph_cache = graph_cache or {}
        self._compiler = GraphCompiler()
        self._checkpointer = checkpointer
        self._workflow_registry = workflow_registry

    def _get_or_compile_graph(self, workflow_name: str) -> Any:
        """Get a compiled graph from cache, or compile on demand.

        If a WorkflowRegistry is available, delegates to it (supports
        both Python and JSON workflows). Otherwise falls back to the
        parser + compiler path for JSON/YAML-only workflows.

        Args:
            workflow_name: Name of the workflow to compile.

        Returns:
            Compiled LangGraph graph.
        """
        # Use WorkflowRegistry when available (Python + JSON unified lookup)
        if self._workflow_registry is not None:
            return self._workflow_registry.get_compiled_graph(workflow_name)

        # Fallback: parser + compiler (JSON/YAML only)
        if workflow_name not in self._graph_cache:
            definition = self._parser.load_by_name(workflow_name)
            compiled = self._compiler.compile(
                definition=definition,
                registry=self._registry,
                branch_engine=self._branch_engine,
                circuit_breaker=self._circuit_breaker,
                step_timeout=self._step_timeout,
                checkpointer=self._checkpointer,
            )
            self._graph_cache[workflow_name] = compiled
        return self._graph_cache[workflow_name]

    def _get_steps_total(self, workflow_name: str) -> int:
        """Get the step count for a workflow (for execution record tracking).

        For JSON workflows, returns len(definition.steps).
        For Python workflows, returns step_count from WORKFLOW_META or 0.

        Args:
            workflow_name: Name of the workflow.

        Returns:
            Number of steps, or 0 if unknown (Python workflows without step_count).
        """
        if self._workflow_registry is not None:
            return self._workflow_registry.get_step_count(workflow_name)
        try:
            definition = self._parser.load_by_name(workflow_name)
            return len(definition.steps)
        except Exception:
            return 0

    def _get_vertical(self, workflow_name: str) -> str:
        """Get the vertical for a workflow.

        Args:
            workflow_name: Name of the workflow.

        Returns:
            Vertical string, or "unknown" if not found.
        """
        if self._workflow_registry is not None:
            source = self._workflow_registry.get_workflow_source(workflow_name)
            if source == "python":
                entry = self._workflow_registry._python_loader.load(workflow_name)
                return entry.meta.get("vertical", "unknown")
        try:
            definition = self._parser.load_by_name(workflow_name)
            return definition.vertical
        except Exception:
            return "unknown"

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
        """Execute a workflow by name using LangGraph.

        Same interface and return format as WorkflowOrchestrator.execute().
        Supports both Python and JSON workflows via WorkflowRegistry.

        Args:
            workflow_name: Workflow name (Python or JSON).
            query: User's input query.
            document_ids: Document IDs to process.
            org_id: Organization ID for multi-tenant isolation.
            user_id: User ID for audit tracking.
            idempotency_key: Optional dedup key for at-most-once execution.
            tier: Subscription tier for quota checking.
            execution_id: Pre-created execution record ID.

        Returns:
            Result dict with status, result, steps_completed, execution_time_ms.
        """
        start_time = time.time()

        # Get step count and vertical for the workflow
        steps_total = self._get_steps_total(workflow_name)
        vertical = self._get_vertical(workflow_name)

        # Pre-execution logic (identical to WorkflowOrchestrator)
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
                count = await self._doc_repo.count_by_ids_and_org(
                    document_ids, org_id
                )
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
                steps_total=steps_total,
                idempotency_key=idempotency_key,
                vertical=vertical,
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

        # Get or compile the graph
        compiled_graph = self._get_or_compile_graph(workflow_name)

        # Build initial state
        initial_state = create_initial_state(
            query=query,
            document_ids=document_ids,
            user_id=user_id,
            org_id=org_id,
            execution_id=str(execution_id),
            tier=tier,
        )

        # Build LangGraph config with thread_id for checkpointing.
        # thread_id links this execution to its checkpoint history in PostgreSQL.
        # Without this, checkpointing/resume/HITL won't work.
        graph_config = {"configurable": {"thread_id": str(execution_id)}}

        # Execute the graph with timeout
        try:
            final_state = await asyncio.wait_for(
                compiled_graph.ainvoke(initial_state, config=graph_config),
                timeout=self._workflow_timeout,
            )
        except asyncio.TimeoutError:
            elapsed_ms = int((time.time() - start_time) * 1000)
            await self._execution_repo.update_status_by_id(
                execution_id, org_id, "failed",
                steps_total=steps_total,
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
                "partial_results": {},
            }
        except Exception as e:
            elapsed_ms = int((time.time() - start_time) * 1000)
            steps_completed = 0
            step_names: list[str] = []
            partial_results: dict[str, Any] = {}

            logger.error(
                f"workflow_step_failed workflow_name={workflow_name} error={e}"
            )

            await self._execution_repo.update_status_by_id(
                execution_id, org_id, "failed",
                steps_completed=steps_completed,
                steps_total=steps_total,
                execution_time_ms=elapsed_ms,
                error_message=str(e),
                partial_results=partial_results,
            )
            await self._event_bus.publish_async(
                "workflow_failed",
                {"execution_id": execution_id, "error": str(e)},
            )
            return {
                "status": "failed",
                "error": str(e),
                "result": None,
                "steps_completed": steps_completed,
                "step_names": step_names,
                "execution_time_ms": elapsed_ms,
                "partial_results": partial_results,
            }

        # Extract results from final state
        elapsed_ms = int((time.time() - start_time) * 1000)
        steps_completed = final_state.get("steps_completed", 0)
        step_names = final_state.get("step_names", [])
        results = final_state.get("results", {})
        rag_context = final_state.get("rag_context")

        result_summary = (
            f"{steps_completed}/{steps_total} steps: "
            f"{', '.join(step_names)}"
        )

        # Build checkpoint_state matching WorkflowState.to_checkpoint() format
        checkpoint_state: dict[str, Any] = {
            "query": query,
            "document_ids": document_ids,
            "current_step_index": steps_completed,
            **results,
        }
        if rag_context is not None:
            checkpoint_state["_rag_context_summary"] = {
                "token_count": rag_context.get("token_count", 0),
                "truncated": rag_context.get("truncated", False),
                "retrieval_stats": rag_context.get("retrieval_stats", {}),
            }

        logger.info(
            f"workflow_completed workflow_name={workflow_name} "
            f"steps_completed={steps_completed} steps_total={steps_total} "
            f"execution_time_ms={elapsed_ms} "
            f"steps=[{','.join(step_names)}]"
        )

        # Persist checkpoint_state for step-by-step proof verification
        await self._execution_repo.update_checkpoint_by_id(
            execution_id, org_id, checkpoint_state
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

        return {
            "status": "completed",
            "result": results,
            "steps_completed": steps_completed,
            "step_names": step_names,
            "execution_time_ms": elapsed_ms,
        }
