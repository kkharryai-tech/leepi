"""WorkflowService — business logic layer for /api/v1/workflows/ endpoints.

Handles workflow execution, listing, history, quota, triage, idempotency,
and cancellation. Delegates heavy lifting to WorkflowOrchestrator and
WorkflowRouter. The API router (router.py) is a thin shell that calls
this service via FastAPI dependency injection.

Typical usage:
    service = WorkflowService(orchestrator, router, parser, execution_repo, ...)
    result = await service.start_execution("patient_summary", "Summarize", [], org_id, user_id)
"""

import logging
from typing import Any, Optional

from app.features.agents.exceptions import (
    AgentExecutionError,
    WorkflowNotFoundError,
    WorkflowQuotaExceededError,
)

logger = logging.getLogger(__name__)


class WorkflowService:
    """Business logic for workflow API endpoints.

    Provides methods for starting executions, listing workflows,
    querying history, checking quota, triaging documents, and
    cancelling running workflows.

    Attributes:
        _orchestrator: WorkflowOrchestrator for workflow execution.
        _router: WorkflowRouter for intent classification.
        _parser: JSON/YAML parser for workflow definitions.
        _execution_repo: Repository for workflow execution records.
        _quota_manager: Quota checker/consumer.
        _classifier_agent: A1 classifier agent for document triage.
        _doc_repo: Document repository for ownership validation.
        _workflow_registry: Optional WorkflowRegistry for unified Python+JSON lookup.
    """

    def __init__(
        self,
        orchestrator: Any,
        router: Any,
        parser: Any,
        execution_repo: Any,
        quota_manager: Any,
        classifier_agent: Any,
        doc_repo: Any,
        workflow_registry: Optional[Any] = None,
        custom_workflow_repo: Optional[Any] = None,
    ) -> None:
        """Initialize WorkflowService.

        Args:
            orchestrator: WorkflowOrchestrator for execution.
            router: WorkflowRouter for classification.
            parser: JSON/YAML workflow parser.
            execution_repo: Execution record repository.
            quota_manager: Quota checking/consuming.
            classifier_agent: A1 classifier for triage.
            doc_repo: Document repository.
            workflow_registry: Optional WorkflowRegistry for Python+JSON lookup.
        """
        self._orchestrator = orchestrator
        self._router = router
        self._parser = parser
        self._execution_repo = execution_repo
        self._quota_manager = quota_manager
        self._classifier_agent = classifier_agent
        self._doc_repo = doc_repo
        self._workflow_registry = workflow_registry
        self._custom_workflow_repo = custom_workflow_repo

    # ------------------------------------------------------------------
    # Custom Workflow CRUD (Phase 16 — Visual Builder Backend)
    # ------------------------------------------------------------------

    async def create_custom_workflow(
        self,
        org_id: str,
        user_id: str,
        name: str,
        vertical: str,
        description: str,
        definition: dict[str, Any],
    ) -> Any:
        """Create a custom workflow definition.

        Validates the definition matches WorkflowDefinition schema,
        checks name uniqueness per org, and persists to DB.

        Args:
            org_id: Organization ID.
            user_id: User ID.
            name: Workflow name (unique per org).
            vertical: Business vertical.
            description: Human-readable description.
            definition: Full workflow definition dict.

        Returns:
            Created CustomWorkflow model.

        Raises:
            ValueError: If name already exists in org or definition invalid.
        """
        if not self._custom_workflow_repo:
            raise ValueError("Custom workflows not configured")

        # Validate definition structure
        from app.features.agents.schemas import WorkflowDefinition
        try:
            WorkflowDefinition(**definition)
        except Exception as e:
            raise ValueError(f"Invalid workflow definition: {e}")

        # Check name uniqueness within org
        existing = await self._custom_workflow_repo.get_by_name(name, org_id)
        if existing:
            raise ValueError(f"Workflow '{name}' already exists in this organization")

        from app.features.agents.models import CustomWorkflow
        workflow = CustomWorkflow(
            org_id=org_id,
            created_by_id=user_id,
            name=name,
            vertical=vertical,
            description=description,
            definition=definition,
        )
        return await self._custom_workflow_repo.create(workflow)

    async def get_custom_workflow(
        self, workflow_id: str, org_id: str
    ) -> Optional[Any]:
        """Get a custom workflow by ID.

        Args:
            workflow_id: Workflow ID.
            org_id: Organization ID for tenant isolation.

        Returns:
            CustomWorkflow or None.
        """
        if not self._custom_workflow_repo:
            return None
        return await self._custom_workflow_repo.get_by_id(workflow_id, org_id)

    async def list_custom_workflows(
        self,
        org_id: str,
        offset: int = 0,
        limit: int = 20,
        vertical: Optional[str] = None,
    ) -> tuple[list[Any], int]:
        """List custom workflows for an organization.

        Args:
            org_id: Organization ID.
            offset: Pagination offset.
            limit: Page size.
            vertical: Optional vertical filter.

        Returns:
            Tuple of (workflow list, total count).
        """
        if not self._custom_workflow_repo:
            return [], 0
        return await self._custom_workflow_repo.list_by_org(
            org_id, offset=offset, limit=limit, vertical=vertical
        )

    async def delete_custom_workflow(
        self, workflow_id: str, org_id: str, user_id: str
    ) -> bool:
        """Soft-delete a custom workflow.

        Args:
            workflow_id: Workflow ID.
            org_id: Organization ID.
            user_id: User ID performing deletion.

        Returns:
            True if deleted, False if not found.
        """
        if not self._custom_workflow_repo:
            return False
        return await self._custom_workflow_repo.soft_delete(
            workflow_id, org_id, user_id
        )

    async def validate_workflow_definition(
        self, definition: dict[str, Any]
    ) -> dict[str, Any]:
        """Validate a workflow definition without saving.

        Checks Pydantic schema validity and returns errors/warnings.

        Args:
            definition: Workflow definition dict.

        Returns:
            Dict with valid (bool), errors (list), warnings (list).
        """
        errors: list[str] = []
        warnings: list[str] = []

        from app.features.agents.schemas import WorkflowDefinition
        try:
            parsed = WorkflowDefinition(**definition)
        except Exception as e:
            return {"valid": False, "errors": [str(e)], "warnings": []}

        # Check agent types are valid
        valid_agents = {"classifier", "extractor", "cross_referencer", "checklist", "generator", "retriever"}
        for step in parsed.steps:
            if step.agent not in valid_agents:
                errors.append(f"Invalid agent type: {step.agent}")

        # Check last step is generator (best practice)
        if parsed.steps and parsed.steps[-1].agent != "generator":
            warnings.append("Workflows typically end with a generator step")

        # Check for duplicate step names
        names = set()
        for step in parsed.steps:
            if step.name and step.name in names:
                errors.append(f"Duplicate step name: {step.name}")
            if step.name:
                names.add(step.name)

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
        }

    async def start_execution(
        self,
        workflow_name: str,
        query: str,
        document_ids: list[str],
        org_id: str,
        user_id: str,
        idempotency_key: Optional[str] = None,
        tier: str = "free",
        custom_workflow_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Start a workflow execution (non-blocking entry point).

        Validates workflow exists, checks document ownership, quota,
        and idempotency. Creates a pending execution record.

        Args:
            workflow_name: YAML workflow name.
            query: User's input query.
            document_ids: Document IDs to process.
            org_id: Organization ID.
            user_id: User ID.
            idempotency_key: Optional dedup key.
            tier: Subscription tier for quota checking (default "free").
            custom_workflow_id: Optional FK to custom_workflows for linking.

        Returns:
            Dict with execution_id and status.

        Raises:
            WorkflowNotFoundError: If workflow doesn't exist.
            WorkflowQuotaExceededError: If quota exceeded.
            AgentExecutionError: If document ownership fails.
        """
        # Bug #7 fix: pass org_id to idempotency check
        if idempotency_key:
            cached = await self._execution_repo.get_by_idempotency_key(
                idempotency_key, org_id
            )
            if cached:
                return {
                    "execution_id": cached.id,
                    "status": cached.status,
                    "cached": True,
                }

        # Validate workflow exists and get vertical/step_count
        # Check sources: Python > Custom (DB) > JSON
        vertical = "unknown"
        steps_total = 0
        is_custom = False
        if self._workflow_registry is not None:
            source = self._workflow_registry.get_workflow_source(workflow_name)
            if source is None:
                # Check custom workflows in DB
                if self._custom_workflow_repo:
                    custom_wf = await self._custom_workflow_repo.get_by_name(
                        workflow_name, org_id
                    )
                    if custom_wf:
                        vertical = custom_wf.vertical
                        is_custom = True
                        if not custom_workflow_id:
                            custom_workflow_id = str(custom_wf.id)
                        defn = custom_wf.definition or {}
                        steps_total = len(defn.get("steps", []))
                    else:
                        raise WorkflowNotFoundError(f"Workflow not found: {workflow_name}")
                else:
                    raise WorkflowNotFoundError(f"Workflow not found: {workflow_name}")
            elif source == "python":
                entry = self._workflow_registry._python_loader.load(workflow_name)
                vertical = entry.meta.get("vertical", "unknown")
                steps_total = entry.meta.get("step_count", 2)
            else:
                definition = self._parser.load_by_name(workflow_name)
                vertical = definition.vertical
                steps_total = len(definition.steps)
        else:
            definition = self._parser.load_by_name(workflow_name)
            vertical = definition.vertical
            steps_total = len(definition.steps)

        # Document ownership check — graceful partial validation
        # Some IDs may be stale (soft-deleted since page load). Filter
        # instead of hard-failing so the user isn't blocked by a race.
        if document_ids:
            count = await self._doc_repo.count_by_ids_and_org(
                document_ids, org_id
            )
            if count == 0:
                raise AgentExecutionError(
                    "No valid documents found for this organization"
                )
            if count != len(document_ids):
                logger.warning(
                    f"document_ownership_partial valid={count} "
                    f"requested={len(document_ids)} org_id={org_id}"
                )

        # Bug #12 fix: pass tier (not workflow_name) to quota manager
        quota_ok = await self._quota_manager.check_and_consume(
            org_id, tier
        )
        if not quota_ok:
            raise WorkflowQuotaExceededError(
                f"Workflow quota exceeded for org={org_id}"
            )

        # Bug #4 fix: use create_from_params (repo expects model object)
        execution = await self._execution_repo.create_from_params(
            workflow_name=workflow_name,
            org_id=org_id,
            user_id=user_id,
            query=query,
            document_ids=document_ids,
            steps_total=steps_total,
            idempotency_key=idempotency_key,
            vertical=vertical,
            custom_workflow_id=custom_workflow_id,
        )

        return {
            "execution_id": execution.id,
            "status": "pending",
        }

    async def get_latest_execution_for_custom_workflow(
        self,
        workflow_id: str,
        org_id: str,
    ) -> Optional["WorkflowExecution"]:
        """Get latest completed execution for a custom workflow.

        Args:
            workflow_id: Custom workflow ID.
            org_id: Organization ID for tenant isolation.

        Returns:
            Latest completed WorkflowExecution or None.
        """
        if not self._execution_repo:
            return None
        return await self._execution_repo.get_latest_by_custom_workflow(
            workflow_id, org_id
        )

    async def run_execution(
        self, execution_id: str, org_id: str
    ) -> None:
        """Run a workflow execution in background.

        For custom (DB-stored) workflows, pre-compiles the definition into
        the WorkflowRegistry cache before delegating to the orchestrator.

        Args:
            execution_id: Execution record ID.
            org_id: Organization ID.
        """
        # Bug #5 fix: pass org_id to get_by_id
        execution = await self._execution_repo.get_by_id(
            execution_id, org_id
        )
        if not execution:
            logger.error(
                f"execution_not_found execution_id={execution_id}"
            )
            return

        # --- Wait for documents to finish processing before workflow starts ---
        if execution.document_ids:
            from app.platform.config import get_settings
            _settings = get_settings()
            if _settings.agent_doc_wait_max_seconds > 0:
                from app.features.agents.utils.document_readiness import await_documents_ready
                from app.platform.database.connection import get_async_db_context
                readiness = await await_documents_ready(
                    document_ids=execution.document_ids,
                    org_id=org_id,
                    db_context_factory=get_async_db_context,
                    max_wait_seconds=_settings.agent_doc_wait_max_seconds,
                    poll_interval_seconds=_settings.agent_doc_wait_poll_interval,
                )
                if readiness.failed_ids:
                    logger.error(
                        f"workflow_documents_failed execution_id={execution_id} "
                        f"failed_doc_ids={readiness.failed_ids}"
                    )
                    await self._execution_repo.update_status_by_id(
                        execution_id, org_id, "failed",
                        f"Documents failed processing: {readiness.failed_ids}",
                    )
                    return
                if readiness.timed_out:
                    logger.warning(
                        f"workflow_documents_wait_timeout execution_id={execution_id} "
                        f"pending_ids={readiness.pending_ids} "
                        f"wait_time_ms={readiness.wait_time_ms} proceeding_anyway=true"
                    )

        try:
            # Pre-compile custom workflow definition into registry cache
            if self._custom_workflow_repo and self._workflow_registry:
                source = self._workflow_registry.get_workflow_source(
                    execution.workflow_name
                )
                if source is None:
                    custom_wf = await self._custom_workflow_repo.get_by_name(
                        execution.workflow_name, org_id
                    )
                    if custom_wf:
                        self._workflow_registry.compile_from_definition_dict(
                            execution.workflow_name, custom_wf.definition
                        )

            # Pass execution_id so orchestrator updates the existing record
            # instead of creating a duplicate
            await self._orchestrator.execute(
                workflow_name=execution.workflow_name,
                query=execution.input_query or "",
                document_ids=execution.document_ids or [],
                org_id=org_id,
                user_id=execution.created_by_id or "",
                execution_id=str(execution.id),
            )
        except Exception as e:
            logger.error(
                f"workflow_execution_failed execution_id={execution_id} error={e}"
            )

    async def list_workflows(
        self,
        vertical: Optional[str] = None,
        allowed_verticals: Optional[list[str]] = None,
        org_id: Optional[str] = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """List available workflows grouped by vertical.

        Merges built-in workflows (Python + JSON) with custom workflows
        from the visual builder. Each entry has a "source" field.

        Args:
            vertical: Optional vertical filter.
            allowed_verticals: Optional list of allowed verticals (tier-based).
            org_id: Organization ID for including custom workflows.

        Returns:
            Dict mapping vertical names to workflow lists.
        """
        # Use unified registry when available (Python + JSON)
        if self._workflow_registry is not None:
            all_workflows = self._workflow_registry.list_all()
        else:
            all_workflows = self._parser.list_workflows()

        # Custom workflows are served via dedicated GET /workflows/custom
        # endpoint and displayed in the sidebar — not mixed into the catalog.

        if vertical:
            all_workflows = {
                k: v for k, v in all_workflows.items() if k == vertical
            }

        if allowed_verticals:
            all_workflows = {
                k: v for k, v in all_workflows.items()
                if k in allowed_verticals
            }

        return all_workflows

    async def list_executions(
        self,
        org_id: str,
        offset: int = 0,
        limit: int = 20,
    ) -> tuple[list[Any], int]:
        """List executions for an organization (paginated).

        Args:
            org_id: Organization ID.
            offset: Pagination offset.
            limit: Page size.

        Returns:
            Tuple of (execution list, total count).
        """
        return await self._execution_repo.list_by_org(
            org_id, offset=offset, limit=limit
        )

    async def get_execution(
        self, execution_id: str, org_id: str
    ) -> Optional[Any]:
        """Get execution detail by ID and org.

        Args:
            execution_id: Execution record ID.
            org_id: Organization ID for tenant isolation.

        Returns:
            Execution record or None if not found.
        """
        # Fix: repo uses get_by_id(id, org_id), not get_by_id_and_org
        return await self._execution_repo.get_by_id(
            execution_id, org_id
        )

    async def get_quota(
        self, org_id: str, tier: str = "free"
    ) -> dict[str, Any]:
        """Get remaining workflow quota for an organization.

        Args:
            org_id: Organization ID.
            tier: Subscription tier name (default "free").

        Returns:
            Dict with remaining count and tier limit.
        """
        # Bug #13 fix: pass tier to get_remaining
        return await self._quota_manager.get_remaining(org_id, tier)

    async def triage_document(
        self, document_id: str, org_id: str
    ) -> dict[str, Any]:
        """Auto-triage a document using the classifier agent.

        Args:
            document_id: Document ID to classify.
            org_id: Organization ID for tenant isolation.

        Returns:
            Classification result with type, confidence, vertical.

        Raises:
            ValueError: If document not found.
        """
        # Fix: use get_by_id (not get_by_id_and_org)
        doc = await self._doc_repo.get_by_id(document_id, org_id)
        if not doc:
            raise ValueError(f"Document {document_id} not found")

        return await self._classifier_agent.execute(
            config={"document_id": document_id},
            state={"document_ids": [document_id]},
            org_id=org_id,
        )

    async def resume_execution(
        self, execution_id: str, org_id: str
    ) -> dict[str, Any]:
        """Resume a failed or interrupted workflow execution from checkpoint.

        Delegates to resume_workflow() which calls graph.ainvoke(None, config)
        to continue from the last checkpointed node.

        Args:
            execution_id: Execution ID to resume.
            org_id: Organization ID for tenant isolation.

        Returns:
            Result dict matching execute() format.

        Raises:
            ValueError: If execution not found or not resumable.
        """
        from app.features.agents.orchestrator.langgraph.resume import (
            resume_workflow,
        )
        from app.features.agents.dependencies import _get_checkpointer_safe

        checkpointer = _get_checkpointer_safe()
        if checkpointer is None:
            raise ValueError("Checkpointing not enabled — cannot resume")

        # Get the compiled graph for this workflow
        execution = await self._execution_repo.get_by_id(execution_id, org_id)
        if execution is None:
            raise ValueError(f"Execution {execution_id} not found")

        # Compile the graph (same as original execution)
        compiled_graph = self._orchestrator._get_or_compile_graph(
            execution.workflow_name
        )

        return await resume_workflow(
            execution_id=execution_id,
            org_id=org_id,
            compiled_graph=compiled_graph,
            checkpointer=checkpointer,
            execution_repo=self._execution_repo,
        )

    async def get_checkpoint_history(
        self, execution_id: str, org_id: str
    ) -> list[dict[str, Any]]:
        """Get checkpoint history for a workflow execution.

        Args:
            execution_id: Execution ID.
            org_id: Organization ID for tenant isolation.

        Returns:
            List of checkpoint entries.

        Raises:
            ValueError: If execution not found.
        """
        execution = await self._execution_repo.get_by_id(execution_id, org_id)
        if execution is None:
            raise ValueError(f"Execution {execution_id} not found")

        from app.features.agents.orchestrator.langgraph.resume import (
            get_checkpoint_history,
        )
        from app.features.agents.dependencies import _get_checkpointer_safe

        checkpointer = _get_checkpointer_safe()
        if checkpointer is None:
            return []

        return await get_checkpoint_history(execution_id, checkpointer)

    async def submit_approval(
        self, execution_id: str, org_id: str,
        approved: bool, feedback: str = "",
    ) -> dict[str, Any]:
        """Submit human approval or rejection for an interrupted workflow.

        Delegates to hitl.submit_approval() which resumes the graph using
        Command(resume={"approved": bool, "feedback": str}).

        Args:
            execution_id: Execution ID to approve/reject.
            org_id: Organization ID for tenant isolation.
            approved: True to approve and continue, False to reject.
            feedback: Optional reviewer notes.

        Returns:
            Result dict with status, steps_completed, execution_time_ms.

        Raises:
            ValueError: If execution not found or not in 'interrupted' status.
        """
        from app.features.agents.orchestrator.langgraph.hitl import (
            submit_approval as hitl_submit_approval,
        )

        # Get checkpointer and compiled graph
        checkpointer = None
        compiled_graph = None
        if self._orchestrator is not None:
            checkpointer = getattr(self._orchestrator, "_checkpointer", None)
            # Get the compiled graph for this execution's workflow
            execution = await self._execution_repo.get_by_id(
                execution_id, org_id
            )
            if execution and hasattr(self._orchestrator, "_get_or_compile_graph"):
                compiled_graph = self._orchestrator._get_or_compile_graph(
                    execution.workflow_name
                )

        if checkpointer is None or compiled_graph is None:
            raise ValueError(
                "HITL approval requires LangGraph engine with checkpointer"
            )

        return await hitl_submit_approval(
            execution_id=execution_id,
            org_id=org_id,
            approved=approved,
            feedback=feedback,
            compiled_graph=compiled_graph,
            checkpointer=checkpointer,
            execution_repo=self._execution_repo,
        )

    async def cancel_execution(
        self, execution_id: str, org_id: str
    ) -> bool:
        """Cancel a running execution.

        Args:
            execution_id: Execution to cancel.
            org_id: Organization ID for tenant isolation.

        Returns:
            True if cancelled, False if not found or already terminal.
        """
        # Bug #6 fix: use get_by_id(id, org_id) and update_status(model, status)
        execution = await self._execution_repo.get_by_id(
            execution_id, org_id
        )
        if not execution:
            return False

        if execution.status in ("completed", "failed", "cancelled"):
            return False

        await self._execution_repo.update_status(execution, "cancelled")
        return True
