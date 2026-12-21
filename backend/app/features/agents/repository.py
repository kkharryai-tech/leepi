"""Repository for WorkflowExecution and CustomWorkflow CRUD operations.

Follows existing repository patterns (e.g., DocumentRepository):
- Constructor takes AsyncSession
- get_by_id filters by org_id + is_deleted
- list_by_org uses separate count + paginated queries
- All operations use async/await with SQLAlchemy 2.0 select()
"""

from datetime import datetime, timedelta
from typing import Optional, Tuple, List

from sqlalchemy import select, update, func, desc, and_
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.agents.models import CustomWorkflow, ExecutionShare, WorkflowExecution


class WorkflowExecutionRepository:
    """Async repository for WorkflowExecution CRUD and listing.

    Attributes:
        _session: SQLAlchemy AsyncSession for database operations.
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, execution: WorkflowExecution) -> WorkflowExecution:
        """Create a new workflow execution record.

        Args:
            execution: WorkflowExecution model instance to persist.

        Returns:
            The persisted execution with generated ID.
        """
        self._session.add(execution)
        await self._session.flush()
        await self._session.refresh(execution)
        return execution

    async def get_by_id(
        self, execution_id: str, org_id: str
    ) -> Optional[WorkflowExecution]:
        """Get a workflow execution by ID within an organization.

        Args:
            execution_id: The execution's unique ID.
            org_id: Organization ID for tenant isolation.

        Returns:
            The WorkflowExecution if found, None otherwise.
        """
        stmt = select(WorkflowExecution).where(
            WorkflowExecution.id == execution_id,
            WorkflowExecution.org_id == org_id,
            WorkflowExecution.is_deleted == False,  # noqa: E712
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def update_status(
        self,
        execution: WorkflowExecution,
        status: str,
        error_message: Optional[str] = None,
        steps_completed: Optional[int] = None,
        steps_total: Optional[int] = None,
        execution_time_ms: Optional[int] = None,
        partial_results: Optional[dict] = None,
        result_summary: Optional[str] = None,
    ) -> None:
        """Update execution status and optional metadata.

        Args:
            execution: The execution to update.
            status: New status value.
            error_message: Optional error details for failed status.
            steps_completed: Number of steps completed.
            steps_total: Total number of steps in workflow.
            execution_time_ms: Total execution time in milliseconds.
            partial_results: Completed step results when workflow fails mid-execution.
            result_summary: Compact human-readable summary of the workflow result.
        """
        execution.status = status
        if error_message is not None:
            execution.error_message = error_message
        if steps_completed is not None:
            execution.steps_completed = steps_completed
        if steps_total is not None:
            execution.steps_total = steps_total
        if execution_time_ms is not None:
            execution.execution_time_ms = execution_time_ms
        if partial_results is not None:
            execution.partial_results = partial_results
        if result_summary is not None:
            execution.result_summary = result_summary

    async def update_checkpoint(
        self, execution: WorkflowExecution, checkpoint_state: dict
    ) -> None:
        """Update checkpoint state for step progress tracking.

        Args:
            execution: The execution to update.
            checkpoint_state: Serialized state from WorkflowState.to_checkpoint().
        """
        execution.checkpoint_state = checkpoint_state

    # Execution statuses that allow section edits
    _EDITABLE_STATUSES = {"completed", "failed", "cancelled"}

    async def update_section(
        self,
        execution_id: str,
        org_id: str,
        section_id: str,
        data: dict,
    ) -> Optional[WorkflowExecution | str]:
        """Update a single section's data in a workflow execution.

        Searches structured_data.sections first, then checkpoint_state.
        Uses direct SQL UPDATE + flush to bypass SQLAlchemy JSON mutation issues.

        Returns:
            WorkflowExecution on success.
            "STATUS_NOT_EDITABLE" if execution is pending/running.
            None if execution or section not found.

        Raises:
            ValueError: If data is not JSON-serializable.
        """
        execution = await self.get_by_id(execution_id, org_id)
        if not execution:
            return None

        # #1: Reject edits on running/pending executions
        if execution.status not in self._EDITABLE_STATUSES:
            return "STATUS_NOT_EDITABLE"

        import json as _json
        from sqlalchemy import update as sa_update

        # #4: Validate JSON-serializable before any DB writes
        try:
            _json.dumps(data)
        except (TypeError, ValueError) as e:
            raise ValueError(f"Section data not JSON-serializable: {e}")

        # Try structured_data.sections first
        structured = execution.structured_data or {}
        sections = structured.get("sections")
        if sections:
            for i, section in enumerate(sections):
                if section.get("id") == section_id:
                    sections[i] = {**section, "data": data}
                    new_val = _json.loads(_json.dumps(structured))
                    await self._session.execute(
                        sa_update(WorkflowExecution)
                        .where(WorkflowExecution.id == execution_id)
                        .values(structured_data=new_val)
                    )
                    await self._session.flush()
                    self._session.expire(execution, ["structured_data"])
                    return execution

        # Fall back to checkpoint_state (generate-and-run stores sections here)
        checkpoint = execution.checkpoint_state or {}
        for step_name, step_data in checkpoint.items():
            if not isinstance(step_data, dict):
                continue
            step_sections = step_data.get("structured_sections", [])
            if not step_sections:
                continue
            for i, section in enumerate(step_sections):
                if section.get("id") == section_id:
                    step_sections[i] = {**section, "data": data}
                    new_val = _json.loads(_json.dumps(checkpoint))
                    await self._session.execute(
                        sa_update(WorkflowExecution)
                        .where(WorkflowExecution.id == execution_id)
                        .values(checkpoint_state=new_val)
                    )
                    await self._session.flush()
                    self._session.expire(execution, ["checkpoint_state"])
                    return execution

        return None

    async def soft_delete(
        self, execution: WorkflowExecution, user_id: str
    ) -> None:
        """Soft delete an execution record.

        Args:
            execution: The execution to soft-delete.
            user_id: ID of the user performing the deletion.
        """
        execution.soft_delete(user_id)

    async def list_by_org(
        self,
        org_id: str,
        offset: int = 0,
        limit: int = 20,
        vertical: Optional[str] = None,
        workflow_name: Optional[str] = None,
    ) -> Tuple[List[WorkflowExecution], int]:
        """List workflow executions for an organization with pagination.

        Uses two queries: count query + paginated results query.
        Filters by org_id and excludes soft-deleted records.

        Args:
            org_id: Organization ID for tenant isolation.
            offset: Number of records to skip.
            limit: Maximum records to return.
            vertical: Optional vertical filter.
            workflow_name: Optional workflow name filter.

        Returns:
            Tuple of (list of executions, total count).
        """
        # Build base filter conditions
        conditions = [
            WorkflowExecution.org_id == org_id,
            WorkflowExecution.is_deleted == False,  # noqa: E712
        ]
        if vertical:
            conditions.append(WorkflowExecution.vertical == vertical)
        if workflow_name:
            conditions.append(WorkflowExecution.workflow_name == workflow_name)

        # Count query
        count_stmt = select(func.count(WorkflowExecution.id)).where(*conditions)
        count_result = await self._session.execute(count_stmt)
        total = count_result.scalar_one()

        # Paginated results query
        list_stmt = (
            select(WorkflowExecution)
            .where(*conditions)
            .order_by(desc(WorkflowExecution.created_at))
            .offset(offset)
            .limit(limit)
        )
        list_result = await self._session.execute(list_stmt)
        executions = list_result.scalars().all()

        return list(executions), total

    async def get_by_idempotency_key(
        self,
        idempotency_key: str,
        org_id: str,
        window_seconds: int = 300,
    ) -> Optional[WorkflowExecution]:
        """Look up an execution by idempotency key within the TTL window.

        Args:
            idempotency_key: Client-provided dedup key.
            org_id: Organization ID for tenant isolation.
            window_seconds: TTL window in seconds (default 5 minutes).

        Returns:
            The matching execution if found within window, None otherwise.
        """
        cutoff = datetime.utcnow() - timedelta(seconds=window_seconds)
        stmt = select(WorkflowExecution).where(
            WorkflowExecution.idempotency_key == idempotency_key,
            WorkflowExecution.org_id == org_id,
            WorkflowExecution.created_at >= cutoff,
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_running_older_than(
        self,
        cutoff: datetime,
        session: Optional[AsyncSession] = None,
    ) -> List[WorkflowExecution]:
        """Get running executions older than cutoff for stale cleanup.

        Args:
            cutoff: Datetime threshold — executions created before this are stale.
            session: Optional alternate session to use.

        Returns:
            List of stale running executions.
        """
        db = session or self._session
        stmt = select(WorkflowExecution).where(
            WorkflowExecution.status == "running",
            WorkflowExecution.created_at < cutoff,
        )
        result = await db.execute(stmt)
        return list(result.scalars().all())

    # ------------------------------------------------------------------
    # Convenience methods — thin wrappers to bridge callers that pass
    # kwargs/IDs with existing model-object-based methods.
    # ------------------------------------------------------------------

    async def create_from_params(
        self,
        workflow_name: str,
        org_id: str,
        user_id: str = "",
        query: str = "",
        document_ids: Optional[list] = None,
        steps_total: int = 0,
        idempotency_key: Optional[str] = None,
        vertical: str = "",
        custom_workflow_id: Optional[str] = None,
    ) -> WorkflowExecution:
        """Create an execution from individual params (no model needed).

        Maps caller-friendly names to model fields:
        - user_id -> created_by_id
        - query -> input_query

        Args:
            workflow_name: YAML workflow name.
            org_id: Organization ID.
            user_id: User ID (mapped to created_by_id).
            query: Query text (mapped to input_query).
            document_ids: Document IDs list.
            steps_total: Total steps in workflow.
            idempotency_key: Optional dedup key.
            vertical: Business vertical name.
            custom_workflow_id: FK to custom_workflows table.

        Returns:
            Persisted WorkflowExecution with generated ID.
        """
        execution = WorkflowExecution(
            workflow_name=workflow_name,
            org_id=org_id,
            created_by_id=user_id,
            input_query=query,
            document_ids=document_ids or [],
            steps_total=steps_total,
            steps_completed=0,
            status="pending",
            vertical=vertical,
            idempotency_key=idempotency_key,
            custom_workflow_id=custom_workflow_id,
        )
        return await self.create(execution)

    async def update_status_by_id(
        self,
        execution_id: str,
        org_id: str,
        status: str,
        error_message: Optional[str] = None,
        steps_completed: Optional[int] = None,
        steps_total: Optional[int] = None,
        execution_time_ms: Optional[int] = None,
        partial_results: Optional[dict] = None,
        result_summary: Optional[str] = None,
    ) -> Optional[WorkflowExecution]:
        """Fetch execution by ID, then update its status and metadata.

        Args:
            execution_id: Execution ID to update.
            org_id: Organization ID for tenant isolation.
            status: New status value.
            error_message: Optional error details.
            steps_completed: Number of steps completed.
            steps_total: Total number of steps in workflow.
            execution_time_ms: Total execution time in milliseconds.
            partial_results: Completed step results when workflow fails mid-execution.
            result_summary: Compact human-readable summary of the workflow result.

        Returns:
            Updated execution, or None if not found.
        """
        execution = await self.get_by_id(execution_id, org_id)
        if execution:
            await self.update_status(
                execution, status, error_message,
                steps_completed=steps_completed,
                steps_total=steps_total,
                execution_time_ms=execution_time_ms,
                partial_results=partial_results,
                result_summary=result_summary,
            )
        return execution

    async def get_latest_by_custom_workflow(
        self,
        custom_workflow_id: str,
        org_id: str,
    ) -> Optional[WorkflowExecution]:
        """Get most recent completed execution for a custom workflow.

        Args:
            custom_workflow_id: Custom workflow ID.
            org_id: Organization ID for tenant isolation.

        Returns:
            Latest completed execution or None.
        """
        stmt = (
            select(WorkflowExecution)
            .where(
                WorkflowExecution.custom_workflow_id == custom_workflow_id,
                WorkflowExecution.org_id == org_id,
                WorkflowExecution.status == "completed",
                WorkflowExecution.is_deleted == False,  # noqa: E712
            )
            .order_by(desc(WorkflowExecution.created_at))
            .limit(1)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def update_checkpoint_by_id(
        self,
        execution_id: str,
        org_id: str,
        checkpoint_state: dict,
    ) -> None:
        """Fetch execution by ID, then update checkpoint state.

        Args:
            execution_id: Execution ID to update.
            org_id: Organization ID for tenant isolation.
            checkpoint_state: Serialized state from WorkflowState.to_checkpoint().
        """
        execution = await self.get_by_id(execution_id, org_id)
        if execution:
            await self.update_checkpoint(execution, checkpoint_state)


# ===========================================================================
# CustomWorkflow Repository
# ===========================================================================


class CustomWorkflowRepository:
    """Async repository for CustomWorkflow CRUD and listing.

    Stores user-created workflow definitions from the visual builder.
    All queries filter by org_id for tenant isolation and exclude
    soft-deleted records.

    Attributes:
        _session: SQLAlchemy AsyncSession for database operations.
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, workflow: CustomWorkflow) -> CustomWorkflow:
        """Create a new custom workflow record.

        Args:
            workflow: CustomWorkflow model instance to persist.

        Returns:
            The persisted workflow with generated ID.
        """
        self._session.add(workflow)
        await self._session.flush()
        await self._session.refresh(workflow)
        return workflow

    async def get_by_id(
        self, workflow_id: str, org_id: str
    ) -> Optional[CustomWorkflow]:
        """Get a custom workflow by ID within an organization.

        Args:
            workflow_id: The workflow's unique ID.
            org_id: Organization ID for tenant isolation.

        Returns:
            The CustomWorkflow if found, None otherwise.
        """
        stmt = select(CustomWorkflow).where(
            CustomWorkflow.id == workflow_id,
            CustomWorkflow.org_id == org_id,
            CustomWorkflow.is_deleted == False,  # noqa: E712
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_name(
        self, name: str, org_id: str
    ) -> Optional[CustomWorkflow]:
        """Get a custom workflow by name within an organization.

        Args:
            name: Workflow name (unique per org).
            org_id: Organization ID for tenant isolation.

        Returns:
            The CustomWorkflow if found, None otherwise.
        """
        stmt = select(CustomWorkflow).where(
            CustomWorkflow.name == name,
            CustomWorkflow.org_id == org_id,
            CustomWorkflow.is_deleted == False,  # noqa: E712
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_org(
        self,
        org_id: str,
        offset: int = 0,
        limit: int = 20,
        vertical: Optional[str] = None,
    ) -> Tuple[List[CustomWorkflow], int]:
        """List custom workflows for an organization with pagination.

        Args:
            org_id: Organization ID for tenant isolation.
            offset: Number of records to skip.
            limit: Maximum records to return.
            vertical: Optional vertical filter.

        Returns:
            Tuple of (list of workflows, total count).
        """
        conditions = [
            CustomWorkflow.org_id == org_id,
            CustomWorkflow.is_deleted == False,  # noqa: E712
        ]
        if vertical:
            conditions.append(CustomWorkflow.vertical == vertical)

        count_stmt = select(func.count(CustomWorkflow.id)).where(*conditions)
        count_result = await self._session.execute(count_stmt)
        total = count_result.scalar_one()

        list_stmt = (
            select(CustomWorkflow)
            .where(*conditions)
            .order_by(desc(CustomWorkflow.created_at))
            .offset(offset)
            .limit(limit)
        )
        list_result = await self._session.execute(list_stmt)
        workflows = list_result.scalars().all()

        return list(workflows), total

    async def update(self, workflow: CustomWorkflow) -> CustomWorkflow:
        """Update a custom workflow (flush changes to DB).

        Args:
            workflow: The workflow with modified fields.

        Returns:
            The updated workflow.
        """
        await self._session.flush()
        await self._session.refresh(workflow)
        return workflow

    async def soft_delete(
        self, workflow_id: str, org_id: str, user_id: str
    ) -> bool:
        """Soft-delete a custom workflow.

        Args:
            workflow_id: ID of the workflow to delete.
            org_id: Organization ID for tenant isolation.
            user_id: ID of the user performing the deletion.

        Returns:
            True if deleted, False if not found.
        """
        result = await self._session.execute(
            update(CustomWorkflow)
            .where(
                and_(
                    CustomWorkflow.id == workflow_id,
                    CustomWorkflow.org_id == org_id,
                    CustomWorkflow.is_deleted == False,  # noqa: E712
                )
            )
            .values(
                is_deleted=True,
                deleted_at=datetime.utcnow(),
                deleted_by_id=user_id,
            )
        )
        return result.rowcount > 0


class ExecutionShareRepository:
    """Async repository for ExecutionShare CRUD operations.

    Attributes:
        _session: SQLAlchemy AsyncSession for database operations.
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, share: ExecutionShare) -> ExecutionShare:
        """Create a new execution share record.

        Args:
            share: ExecutionShare model instance.

        Returns:
            The persisted share with generated ID.
        """
        self._session.add(share)
        await self._session.flush()
        await self._session.refresh(share)
        return share

    async def get_by_token(self, token: str) -> Optional[ExecutionShare]:
        """Get a share by its token (public lookup — no org_id filter).

        Only returns active, non-deleted shares.

        Args:
            token: The share_token to look up.

        Returns:
            ExecutionShare if found and active, None otherwise.
        """
        stmt = select(ExecutionShare).where(
            ExecutionShare.share_token == token,
            ExecutionShare.is_active == True,  # noqa: E712
            ExecutionShare.is_deleted == False,  # noqa: E712
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_execution(
        self, execution_id: str, org_id: str
    ) -> Optional[ExecutionShare]:
        """Get active share for an execution within an org (idempotent create).

        Args:
            execution_id: The execution ID.
            org_id: Organization ID.

        Returns:
            ExecutionShare if exists and active, None otherwise.
        """
        stmt = select(ExecutionShare).where(
            ExecutionShare.execution_id == execution_id,
            ExecutionShare.org_id == org_id,
            ExecutionShare.is_active == True,  # noqa: E712
            ExecutionShare.is_deleted == False,  # noqa: E712
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_execution_ids(
        self, execution_ids: list[str], org_id: str
    ) -> list[ExecutionShare]:
        """Get active shares for multiple executions (batch status).

        Args:
            execution_ids: List of execution IDs.
            org_id: Organization ID.

        Returns:
            List of active ExecutionShare records.
        """
        if not execution_ids:
            return []
        stmt = select(ExecutionShare).where(
            ExecutionShare.execution_id.in_(execution_ids),
            ExecutionShare.org_id == org_id,
            ExecutionShare.is_active == True,  # noqa: E712
            ExecutionShare.is_deleted == False,  # noqa: E712
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def increment_access_count(self, share_id: str) -> None:
        """Atomically increment the access count for a share.

        Args:
            share_id: The share record ID.
        """
        await self._session.execute(
            update(ExecutionShare)
            .where(ExecutionShare.id == share_id)
            .values(access_count=ExecutionShare.access_count + 1)
        )

    async def revoke(self, execution_id: str, org_id: str) -> bool:
        """Revoke (deactivate) a share for an execution.

        Args:
            execution_id: The execution ID.
            org_id: Organization ID.

        Returns:
            True if a share was revoked, False if not found.
        """
        result = await self._session.execute(
            update(ExecutionShare)
            .where(
                and_(
                    ExecutionShare.execution_id == execution_id,
                    ExecutionShare.org_id == org_id,
                    ExecutionShare.is_active == True,  # noqa: E712
                )
            )
            .values(is_active=False)
        )
        return result.rowcount > 0

    # --- Gallery methods ---

    @staticmethod
    def _gallery_filters():
        """Shared WHERE clause for all gallery queries."""
        return [
            ExecutionShare.is_gallery_listed == True,  # noqa: E712
            ExecutionShare.is_active == True,  # noqa: E712
            ExecutionShare.is_deleted == False,  # noqa: E712
            WorkflowExecution.status == "completed",
            WorkflowExecution.is_deleted == False,  # noqa: E712
        ]

    async def list_gallery(
        self,
        offset: int = 0,
        limit: int = 24,
        vertical: Optional[str] = None,
        sort_by: str = "trending",
    ) -> List[Tuple[ExecutionShare, WorkflowExecution]]:
        """List gallery-opted shares with their executions.

        Returns only public-safe data: active, non-deleted, completed,
        gallery-listed shares. No org_id filtering (public endpoint).
        """
        stmt = (
            select(ExecutionShare, WorkflowExecution)
            .join(
                WorkflowExecution,
                ExecutionShare.execution_id == WorkflowExecution.id,
            )
            .where(*self._gallery_filters())
        )

        if vertical:
            stmt = stmt.where(WorkflowExecution.vertical == vertical)

        if sort_by == "trending":
            stmt = stmt.order_by(desc(ExecutionShare.access_count))
        else:
            stmt = stmt.order_by(desc(ExecutionShare.created_at))

        stmt = stmt.offset(offset).limit(limit)
        result = await self._session.execute(stmt)
        return list(result.tuples().all())

    async def count_gallery(self, vertical: Optional[str] = None) -> int:
        """Count total gallery items for pagination."""
        stmt = (
            select(func.count())
            .select_from(ExecutionShare)
            .join(
                WorkflowExecution,
                ExecutionShare.execution_id == WorkflowExecution.id,
            )
            .where(*self._gallery_filters())
        )
        if vertical:
            stmt = stmt.where(WorkflowExecution.vertical == vertical)
        result = await self._session.execute(stmt)
        return result.scalar() or 0

    async def get_gallery_verticals(self) -> List[str]:
        """Get distinct verticals from gallery-listed items."""
        stmt = (
            select(WorkflowExecution.vertical)
            .join(
                ExecutionShare,
                ExecutionShare.execution_id == WorkflowExecution.id,
            )
            .where(
                *self._gallery_filters(),
                WorkflowExecution.vertical.isnot(None),
            )
            .distinct()
        )
        result = await self._session.execute(stmt)
        return [r for r in result.scalars().all() if r]

    async def update_gallery_listing(
        self,
        execution_id: str,
        org_id: str,
        is_listed: bool,
        title: Optional[str] = None,
        display_name: Optional[str] = None,
    ) -> Optional[ExecutionShare]:
        """Toggle gallery listing for a share. Validates org_id ownership."""
        stmt = (
            update(ExecutionShare)
            .where(
                and_(
                    ExecutionShare.execution_id == execution_id,
                    ExecutionShare.org_id == org_id,
                    ExecutionShare.is_active == True,  # noqa: E712
                    ExecutionShare.is_deleted == False,  # noqa: E712
                )
            )
            .values(
                is_gallery_listed=is_listed,
                gallery_title=title,
                creator_display_name=display_name,
            )
            .returning(ExecutionShare)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()
