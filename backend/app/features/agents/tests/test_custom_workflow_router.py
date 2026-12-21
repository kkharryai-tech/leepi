"""Tests for custom workflow router endpoints.

Tests the 4 custom workflow endpoints with mocked service layer.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from app.features.agents.models import CustomWorkflow


@pytest.fixture
def org_id():
    return str(uuid4())


@pytest.fixture
def user_id():
    return str(uuid4())


@pytest.fixture
def sample_definition():
    return {
        "name": "test_workflow",
        "vertical": "healthcare",
        "description": "A test workflow",
        "steps": [
            {"agent": "retriever", "name": "step_1", "config": {"queries": ["test"], "top_k": 5}},
            {"agent": "generator", "name": "step_2", "config": {"template": "summary", "format": "structured_json"}},
        ],
        "rag_config": {"enabled": True, "top_k": 5, "rerank": True, "min_score": 0.3, "context_max_tokens": 4000},
    }


@pytest.fixture
def mock_current_user(org_id, user_id):
    user = MagicMock()
    user.org_id = org_id
    user.id = user_id
    user.subscription_tier = "free"
    return user


@pytest.fixture
def mock_service():
    svc = AsyncMock()
    svc.create_custom_workflow = AsyncMock()
    svc.get_custom_workflow = AsyncMock()
    svc.list_custom_workflows = AsyncMock(return_value=([], 0))
    svc.delete_custom_workflow = AsyncMock(return_value=True)
    return svc


@pytest.fixture
def sample_workflow_obj(org_id, user_id, sample_definition):
    """Create a CustomWorkflow with all fields set for response serialization."""
    wf = CustomWorkflow(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        name="test_workflow",
        vertical="healthcare",
        description="A test workflow",
        definition=sample_definition,
    )
    return wf


class TestCreateCustomWorkflowEndpoint:
    """Tests for POST /workflows/custom."""

    @pytest.mark.asyncio
    async def test_create_returns_201(
        self, mock_current_user, mock_service, sample_definition, sample_workflow_obj
    ):
        from app.features.agents.router import create_custom_workflow

        mock_service.create_custom_workflow.return_value = sample_workflow_obj

        # Simulate FastAPI dependency injection by calling directly
        from app.features.agents.schemas import CreateCustomWorkflowRequest
        request = CreateCustomWorkflowRequest(
            name="test_workflow",
            vertical="healthcare",
            description="A test workflow",
            definition=sample_definition,
        )

        result = await create_custom_workflow(
            request=request,
            current_user=mock_current_user,
            service=mock_service,
        )

        assert result["name"] == "test_workflow"
        assert result["vertical"] == "healthcare"
        mock_service.create_custom_workflow.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_create_duplicate_returns_409(
        self, mock_current_user, mock_service, sample_definition
    ):
        from app.features.agents.router import create_custom_workflow
        from fastapi import HTTPException

        mock_service.create_custom_workflow.side_effect = ValueError(
            "Workflow 'test' already exists in this organization"
        )

        from app.features.agents.schemas import CreateCustomWorkflowRequest
        request = CreateCustomWorkflowRequest(
            name="test",
            vertical="healthcare",
            description="",
            definition=sample_definition,
        )

        with pytest.raises(HTTPException) as exc_info:
            await create_custom_workflow(
                request=request,
                current_user=mock_current_user,
                service=mock_service,
            )
        assert exc_info.value.status_code == 409

    @pytest.mark.asyncio
    async def test_create_invalid_definition_returns_400(
        self, mock_current_user, mock_service, sample_definition
    ):
        from app.features.agents.router import create_custom_workflow
        from fastapi import HTTPException

        mock_service.create_custom_workflow.side_effect = ValueError(
            "Invalid workflow definition: missing steps"
        )

        from app.features.agents.schemas import CreateCustomWorkflowRequest
        request = CreateCustomWorkflowRequest(
            name="test",
            vertical="healthcare",
            description="",
            definition=sample_definition,
        )

        with pytest.raises(HTTPException) as exc_info:
            await create_custom_workflow(
                request=request,
                current_user=mock_current_user,
                service=mock_service,
            )
        assert exc_info.value.status_code == 400


class TestListCustomWorkflowsEndpoint:
    """Tests for GET /workflows/custom."""

    @pytest.mark.asyncio
    async def test_list_returns_paginated(
        self, mock_current_user, mock_service, sample_workflow_obj
    ):
        from app.features.agents.router import list_custom_workflows

        mock_service.list_custom_workflows.return_value = ([sample_workflow_obj], 1)

        result = await list_custom_workflows(
            page=1,
            page_size=20,
            vertical=None,
            slim=False,
            current_user=mock_current_user,
            service=mock_service,
        )

        assert result["total"] == 1
        assert len(result["items"]) == 1
        assert result["offset"] == 0
        assert result["limit"] == 20

    @pytest.mark.asyncio
    async def test_list_empty(self, mock_current_user, mock_service):
        from app.features.agents.router import list_custom_workflows

        mock_service.list_custom_workflows.return_value = ([], 0)

        result = await list_custom_workflows(
            page=1,
            page_size=20,
            vertical=None,
            slim=False,
            current_user=mock_current_user,
            service=mock_service,
        )

        assert result["total"] == 0
        assert result["items"] == []

    @pytest.mark.asyncio
    async def test_list_slim_returns_step_count_without_definition(
        self, mock_current_user, mock_service, sample_workflow_obj
    ):
        """GET /custom?slim=true returns step_count, no definition."""
        from app.features.agents.router import list_custom_workflows

        mock_service.list_custom_workflows.return_value = ([sample_workflow_obj], 1)

        result = await list_custom_workflows(
            page=1,
            page_size=5,
            vertical=None,
            slim=True,
            current_user=mock_current_user,
            service=mock_service,
        )

        assert len(result["items"]) == 1
        item = result["items"][0]
        assert "step_count" in item
        assert "definition" not in item
        assert item["step_count"] == 2  # sample_definition has 2 steps
        assert item["name"] == "test_workflow"

    @pytest.mark.asyncio
    async def test_list_without_slim_still_returns_definition(
        self, mock_current_user, mock_service, sample_workflow_obj
    ):
        """GET /custom (no slim) backward-compatible — includes definition."""
        from app.features.agents.router import list_custom_workflows

        mock_service.list_custom_workflows.return_value = ([sample_workflow_obj], 1)

        result = await list_custom_workflows(
            page=1,
            page_size=20,
            vertical=None,
            slim=False,
            current_user=mock_current_user,
            service=mock_service,
        )

        item = result["items"][0]
        assert "definition" in item
        assert "step_count" not in item


class TestGetCustomWorkflowEndpoint:
    """Tests for GET /workflows/custom/{id}."""

    @pytest.mark.asyncio
    async def test_get_returns_workflow(
        self, mock_current_user, mock_service, sample_workflow_obj
    ):
        from app.features.agents.router import get_custom_workflow

        mock_service.get_custom_workflow.return_value = sample_workflow_obj

        result = await get_custom_workflow(
            workflow_id=sample_workflow_obj.id,
            current_user=mock_current_user,
            service=mock_service,
        )

        assert result["name"] == "test_workflow"

    @pytest.mark.asyncio
    async def test_get_returns_404(self, mock_current_user, mock_service):
        from app.features.agents.router import get_custom_workflow
        from fastapi import HTTPException

        mock_service.get_custom_workflow.return_value = None

        with pytest.raises(HTTPException) as exc_info:
            await get_custom_workflow(
                workflow_id="nonexistent",
                current_user=mock_current_user,
                service=mock_service,
            )
        assert exc_info.value.status_code == 404


class TestDeleteCustomWorkflowEndpoint:
    """Tests for DELETE /workflows/custom/{id}."""

    @pytest.mark.asyncio
    async def test_delete_returns_204(self, mock_current_user, mock_service):
        from app.features.agents.router import delete_custom_workflow

        mock_service.delete_custom_workflow.return_value = True

        result = await delete_custom_workflow(
            workflow_id="wf-1",
            current_user=mock_current_user,
            service=mock_service,
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_delete_returns_404(self, mock_current_user, mock_service):
        from app.features.agents.router import delete_custom_workflow
        from fastapi import HTTPException

        mock_service.delete_custom_workflow.return_value = False

        with pytest.raises(HTTPException) as exc_info:
            await delete_custom_workflow(
                workflow_id="nonexistent",
                current_user=mock_current_user,
                service=mock_service,
            )
        assert exc_info.value.status_code == 404


