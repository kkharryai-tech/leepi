"""
TDD tests for nano-app section editing (PATCH endpoint).

RED: These tests define the expected behavior for editable sections.
Sections live in WorkflowExecution.structured_data["sections"].
"""

import pytest
from datetime import datetime
from uuid import uuid4
from unittest.mock import AsyncMock, MagicMock, patch

from app.features.agents.models import WorkflowExecution


def _make_execution(org_id: str, user_id: str, sections: list) -> WorkflowExecution:
    """Helper to create a WorkflowExecution with structured_data sections."""
    return WorkflowExecution(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        workflow_name="test_workflow",
        vertical="general",
        status="completed",
        input_query="test query",
        structured_data={"sections": sections},
        steps_completed=1,
        steps_total=1,
    )


class TestNanoAppSectionEdits:
    """TDD tests for PATCH /executions/{id}/sections/{section_id}."""

    @pytest.mark.asyncio
    async def test_patch_section_updates_data(self, org_id, user_id):
        """Updating a section's data field persists the change."""
        from app.features.agents.repository import WorkflowExecutionRepository

        sections = [
            {"id": "sec-1", "type": "checklist", "title": "Tasks", "order": 0,
             "data": {"items": [{"label": "Task A", "checked": False}]}},
        ]
        execution = _make_execution(org_id, user_id, sections)

        mock_session = AsyncMock()
        repo = WorkflowExecutionRepository(mock_session)
        repo.get_by_id = AsyncMock(return_value=execution)

        updated = await repo.update_section(
            execution_id=execution.id,
            org_id=org_id,
            section_id="sec-1",
            data={"items": [{"label": "Task A", "checked": True}]},
        )

        assert updated is not None
        updated_section = next(s for s in updated.structured_data["sections"] if s["id"] == "sec-1")
        assert updated_section["data"]["items"][0]["checked"] is True

    @pytest.mark.asyncio
    async def test_patch_nonexistent_section_returns_none(self, org_id, user_id):
        """Patching a section that doesn't exist returns None."""
        from app.features.agents.repository import WorkflowExecutionRepository

        sections = [
            {"id": "sec-1", "type": "checklist", "title": "Tasks", "order": 0, "data": {}},
        ]
        execution = _make_execution(org_id, user_id, sections)

        mock_session = AsyncMock()
        repo = WorkflowExecutionRepository(mock_session)
        repo.get_by_id = AsyncMock(return_value=execution)

        result = await repo.update_section(
            execution_id=execution.id,
            org_id=org_id,
            section_id="nonexistent",
            data={"items": []},
        )

        assert result is None

    @pytest.mark.asyncio
    async def test_patch_execution_not_found_returns_none(self, org_id):
        """Patching a section on a nonexistent execution returns None."""
        from app.features.agents.repository import WorkflowExecutionRepository

        mock_session = AsyncMock()
        repo = WorkflowExecutionRepository(mock_session)
        repo.get_by_id = AsyncMock(return_value=None)

        result = await repo.update_section(
            execution_id="nonexistent",
            org_id=org_id,
            section_id="sec-1",
            data={"items": []},
        )

        assert result is None

    @pytest.mark.asyncio
    async def test_add_row_to_table_section(self, org_id, user_id):
        """Adding a row to a table section persists correctly."""
        from app.features.agents.repository import WorkflowExecutionRepository

        sections = [
            {"id": "tbl-1", "type": "table", "title": "Bugs", "order": 0,
             "data": {"headers": ["ID", "Title", "Status"],
                      "rows": [["BUG-001", "Login fails", "Open"]]}},
        ]
        execution = _make_execution(org_id, user_id, sections)

        mock_session = AsyncMock()
        repo = WorkflowExecutionRepository(mock_session)
        repo.get_by_id = AsyncMock(return_value=execution)

        new_data = {
            "headers": ["ID", "Title", "Status"],
            "rows": [
                ["BUG-001", "Login fails", "Open"],
                ["BUG-002", "Upload timeout", "Open"],
            ],
        }

        updated = await repo.update_section(
            execution_id=execution.id,
            org_id=org_id,
            section_id="tbl-1",
            data=new_data,
        )

        tbl = next(s for s in updated.structured_data["sections"] if s["id"] == "tbl-1")
        assert len(tbl["data"]["rows"]) == 2
        assert tbl["data"]["rows"][1][1] == "Upload timeout"

    @pytest.mark.asyncio
    async def test_check_off_checklist_item(self, org_id, user_id):
        """Checking off a checklist item persists the state."""
        from app.features.agents.repository import WorkflowExecutionRepository

        sections = [
            {"id": "cl-1", "type": "checklist", "title": "To Do", "order": 0,
             "data": {"items": [
                 {"label": "Buy milk", "checked": False},
                 {"label": "Write tests", "checked": False},
             ]}},
        ]
        execution = _make_execution(org_id, user_id, sections)

        mock_session = AsyncMock()
        repo = WorkflowExecutionRepository(mock_session)
        repo.get_by_id = AsyncMock(return_value=execution)

        new_data = {"items": [
            {"label": "Buy milk", "checked": True},
            {"label": "Write tests", "checked": False},
        ]}

        updated = await repo.update_section(
            execution_id=execution.id,
            org_id=org_id,
            section_id="cl-1",
            data=new_data,
        )

        cl = next(s for s in updated.structured_data["sections"] if s["id"] == "cl-1")
        assert cl["data"]["items"][0]["checked"] is True
        assert cl["data"]["items"][1]["checked"] is False

    @pytest.mark.asyncio
    async def test_patch_preserves_other_sections(self, org_id, user_id):
        """Updating one section does not affect other sections."""
        from app.features.agents.repository import WorkflowExecutionRepository

        sections = [
            {"id": "sec-1", "type": "text", "title": "Summary", "order": 0,
             "data": {"content": "Original summary"}},
            {"id": "sec-2", "type": "checklist", "title": "Tasks", "order": 1,
             "data": {"items": [{"label": "Task A", "checked": False}]}},
        ]
        execution = _make_execution(org_id, user_id, sections)

        mock_session = AsyncMock()
        repo = WorkflowExecutionRepository(mock_session)
        repo.get_by_id = AsyncMock(return_value=execution)

        await repo.update_section(
            execution_id=execution.id,
            org_id=org_id,
            section_id="sec-2",
            data={"items": [{"label": "Task A", "checked": True}]},
        )

        # sec-1 should be unchanged
        sec1 = next(s for s in execution.structured_data["sections"] if s["id"] == "sec-1")
        assert sec1["data"]["content"] == "Original summary"

    @pytest.mark.asyncio
    async def test_patch_no_sections_field_returns_none(self, org_id, user_id):
        """Execution with no sections anywhere returns None."""
        from app.features.agents.repository import WorkflowExecutionRepository

        execution = WorkflowExecution(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            workflow_name="test",
            vertical="general",
            status="completed",
            input_query="test",
            structured_data={},  # No "sections" key
            checkpoint_state={},  # No sections in checkpoint either
            steps_completed=1,
            steps_total=1,
        )

        mock_session = AsyncMock()
        repo = WorkflowExecutionRepository(mock_session)
        repo.get_by_id = AsyncMock(return_value=execution)

        result = await repo.update_section(
            execution_id=execution.id,
            org_id=org_id,
            section_id="sec-1",
            data={"items": []},
        )

        assert result is None

    @pytest.mark.asyncio
    async def test_patch_section_in_checkpoint_state(self, org_id, user_id):
        """Sections from generate-and-run live in checkpoint_state."""
        from app.features.agents.repository import WorkflowExecutionRepository

        execution = WorkflowExecution(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            workflow_name="test",
            vertical="general",
            status="completed",
            input_query="test",
            structured_data={},
            checkpoint_state={
                "generator_step": {
                    "structured_sections": [
                        {"id": "cp-1", "type": "checklist", "title": "Tasks", "order": 0,
                         "data": {"items": [{"label": "Task A", "checked": False}]}},
                    ],
                    "content": "some content",
                },
            },
            steps_completed=1,
            steps_total=1,
        )

        mock_session = AsyncMock()
        repo = WorkflowExecutionRepository(mock_session)
        repo.get_by_id = AsyncMock(return_value=execution)

        updated = await repo.update_section(
            execution_id=execution.id,
            org_id=org_id,
            section_id="cp-1",
            data={"items": [{"label": "Task A", "checked": True}]},
        )

        assert updated is not None
        cp_sections = updated.checkpoint_state["generator_step"]["structured_sections"]
        assert cp_sections[0]["data"]["items"][0]["checked"] is True


class TestNanoAppSectionHardening:
    """Hardening tests for CRUD reliability — issues #1-#21."""

    @pytest.mark.asyncio
    async def test_patch_running_execution_rejected(self, org_id, user_id):
        """#1: Cannot edit sections while execution is still running."""
        from app.features.agents.repository import WorkflowExecutionRepository

        execution = WorkflowExecution(
            id=str(uuid4()), org_id=org_id, created_by_id=user_id,
            workflow_name="test", vertical="general", status="running",
            input_query="test",
            structured_data={"sections": [
                {"id": "s1", "type": "text", "title": "T", "order": 0, "data": {"content": "x"}}
            ]},
            steps_completed=0, steps_total=2,
        )

        mock_session = AsyncMock()
        repo = WorkflowExecutionRepository(mock_session)
        repo.get_by_id = AsyncMock(return_value=execution)

        # Should return a marker indicating execution is not editable
        result = await repo.update_section(
            execution_id=execution.id, org_id=org_id,
            section_id="s1", data={"content": "edited"},
        )
        # Running executions should be rejected
        assert result == "STATUS_NOT_EDITABLE"

    @pytest.mark.asyncio
    async def test_patch_oversized_data_rejected(self):
        """#2: Reject data > 5MB via schema validation."""
        from app.features.agents.schemas import UpdateSectionRequest
        from pydantic import ValidationError

        huge_data = {"payload": "x" * (6 * 1024 * 1024)}  # ~6MB
        with pytest.raises(ValidationError):
            UpdateSectionRequest(data=huge_data)

    @pytest.mark.asyncio
    async def test_patch_non_serializable_data_raises(self, org_id, user_id):
        """#4: Non-JSON-serializable data raises ValueError."""
        from app.features.agents.repository import WorkflowExecutionRepository
        from datetime import datetime as dt

        execution = WorkflowExecution(
            id=str(uuid4()), org_id=org_id, created_by_id=user_id,
            workflow_name="test", vertical="general", status="completed",
            input_query="test",
            structured_data={"sections": [
                {"id": "s1", "type": "text", "title": "T", "order": 0, "data": {"content": "x"}}
            ]},
            steps_completed=1, steps_total=1,
        )

        mock_session = AsyncMock()
        repo = WorkflowExecutionRepository(mock_session)
        repo.get_by_id = AsyncMock(return_value=execution)

        # datetime is not JSON-serializable
        with pytest.raises(ValueError, match="not JSON-serializable"):
            await repo.update_section(
                execution_id=execution.id, org_id=org_id,
                section_id="s1", data={"timestamp": dt.now()},
            )

    @pytest.mark.asyncio
    async def test_patch_completed_execution_allowed(self, org_id, user_id):
        """Completed executions should be editable."""
        from app.features.agents.repository import WorkflowExecutionRepository

        execution = WorkflowExecution(
            id=str(uuid4()), org_id=org_id, created_by_id=user_id,
            workflow_name="test", vertical="general", status="completed",
            input_query="test",
            structured_data={"sections": [
                {"id": "s1", "type": "text", "title": "T", "order": 0, "data": {"content": "old"}}
            ]},
            steps_completed=1, steps_total=1,
        )

        mock_session = AsyncMock()
        repo = WorkflowExecutionRepository(mock_session)
        repo.get_by_id = AsyncMock(return_value=execution)

        result = await repo.update_section(
            execution_id=execution.id, org_id=org_id,
            section_id="s1", data={"content": "new"},
        )
        assert result is not None
        assert result != "STATUS_NOT_EDITABLE"

    @pytest.mark.asyncio
    async def test_patch_failed_execution_allowed(self, org_id, user_id):
        """Failed executions should be editable (user may want to fix partial output)."""
        from app.features.agents.repository import WorkflowExecutionRepository

        execution = WorkflowExecution(
            id=str(uuid4()), org_id=org_id, created_by_id=user_id,
            workflow_name="test", vertical="general", status="failed",
            input_query="test",
            structured_data={"sections": [
                {"id": "s1", "type": "text", "title": "T", "order": 0, "data": {"content": "partial"}}
            ]},
            steps_completed=1, steps_total=2,
        )

        mock_session = AsyncMock()
        repo = WorkflowExecutionRepository(mock_session)
        repo.get_by_id = AsyncMock(return_value=execution)

        result = await repo.update_section(
            execution_id=execution.id, org_id=org_id,
            section_id="s1", data={"content": "fixed"},
        )
        assert result is not None
        assert result != "STATUS_NOT_EDITABLE"

    def test_schema_accepts_normal_data(self):
        """Schema accepts reasonable-sized data."""
        from app.features.agents.schemas import UpdateSectionRequest

        req = UpdateSectionRequest(data={"items": [{"label": "test"}]})
        assert req.data["items"][0]["label"] == "test"
