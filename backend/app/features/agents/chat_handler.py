"""WorkflowHandler — chat service integration point for agent workflows.

When workflow_mode is enabled, the handler classifies the query via
WorkflowRouter and, if matched, executes via WorkflowOrchestrator.
Returns None when no workflow matches (allowing chat to fall through to RAG).

Router errors are caught and treated as "no match" — the chat service
continues with normal RAG processing. Orchestrator errors (quota, timeout,
execution) propagate to the caller for proper HTTP status code handling.

Typical usage (in chat service):
    if request.workflow_mode:
        result = await self.workflow_handler.handle(query, doc_ids, org_id, user_id)
        if result:
            return result  # workflow handled it
    # ... existing RAG flow unchanged ...
"""

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


class WorkflowHandler:
    """Bridges chat service to agent workflow engine.

    Classifies the query via WorkflowRouter, then executes via
    WorkflowOrchestrator if a workflow matches. Returns None when
    no workflow applies (fallthrough to RAG).

    Attributes:
        _router: WorkflowRouter for intent classification.
        _orchestrator: WorkflowOrchestrator for workflow execution.
    """

    def __init__(self, router: Any, orchestrator: Any) -> None:
        """Initialize WorkflowHandler.

        Args:
            router: WorkflowRouter for query classification.
            orchestrator: WorkflowOrchestrator for workflow execution.
        """
        self._router = router
        self._orchestrator = orchestrator

    async def handle(
        self,
        query: str,
        document_ids: list[str],
        org_id: str,
        user_id: str,
        workflow_mode: bool = True,
        workflow_name: Optional[str] = None,
        vertical_hint: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Handle a potential workflow request from the chat service.

        Args:
            query: User's message content.
            document_ids: Document IDs from the chat request.
            org_id: Organization ID for multi-tenant isolation.
            user_id: User ID for audit tracking.
            workflow_mode: If False, skip classification entirely.
            workflow_name: Optional explicit workflow name (short-circuits router).
            vertical_hint: Optional vertical hint to narrow classification.

        Returns:
            Workflow result dict if a workflow was matched and executed,
            or None if no match (caller should fall through to RAG).

        Raises:
            WorkflowQuotaExceededError: If org quota exceeded.
            AgentExecutionError: If workflow execution fails.
            asyncio.TimeoutError: If workflow times out.
        """
        if not workflow_mode:
            return None

        # Classify query — router errors fall through to RAG
        try:
            route = await self._router.classify(
                query, document_ids, org_id,
                vertical_hint=vertical_hint,
                workflow_name=workflow_name,
            )
        except Exception as e:
            logger.warning(f"workflow_router_error error={e}")
            return None

        if route is None:
            return None

        # Execute workflow — errors propagate to caller
        result = await self._orchestrator.execute(
            workflow_name=route["workflow"],
            query=query,
            document_ids=document_ids,
            org_id=org_id,
            user_id=user_id,
        )

        return result
