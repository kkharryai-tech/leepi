"""Tests for WorkflowService custom workflow methods.

Tests create, get, list, update, delete, and validate operations
with mocked repositories.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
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
def sample_workflow(org_id, user_id, sample_definition):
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


@pytest.fixture
def mock_custom_repo():
    repo = AsyncMock()
    repo.create = AsyncMock()
    repo.get_by_id = AsyncMock(return_value=None)
    repo.get_by_name = AsyncMock(return_value=None)
    repo.list_by_org = AsyncMock(return_value=([], 0))
    repo.update = AsyncMock()
    repo.soft_delete = AsyncMock(return_value=True)
    return repo


@pytest.fixture
def mock_exec_repo():
    repo = AsyncMock()
    repo.create_from_params = AsyncMock()
    repo.get_by_id = AsyncMock()
    repo.list_by_org = AsyncMock(return_value=([], 0))
    repo.get_by_idempotency_key = AsyncMock(return_value=None)
    return repo


@pytest.fixture
def service(mock_exec_repo, mock_custom_repo):
    from app.features.agents.service import WorkflowService
    return WorkflowService(
        orchestrator=AsyncMock(),
        router=AsyncMock(),
        parser=MagicMock(),
        execution_repo=mock_exec_repo,
        quota_manager=AsyncMock(),
        classifier_agent=AsyncMock(),
        doc_repo=AsyncMock(),
        workflow_registry=None,
        custom_workflow_repo=mock_custom_repo,
    )


class TestCreateCustomWorkflow:
    """Tests for create_custom_workflow service method."""

    @pytest.mark.asyncio
    async def test_creates_workflow_successfully(
        self, service, mock_custom_repo, org_id, user_id, sample_definition, sample_workflow
    ):
        mock_custom_repo.create.return_value = sample_workflow
        mock_custom_repo.get_by_name.return_value = None

        result = await service.create_custom_workflow(
            org_id=org_id,
            user_id=user_id,
            name="test_workflow",
            vertical="healthcare",
            description="A test workflow",
            definition=sample_definition,
        )

        assert result is sample_workflow
        mock_custom_repo.create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_raises_on_duplicate_name(
        self, service, mock_custom_repo, org_id, user_id, sample_definition, sample_workflow
    ):
        mock_custom_repo.get_by_name.return_value = sample_workflow

        with pytest.raises(ValueError, match="already exists"):
            await service.create_custom_workflow(
                org_id=org_id,
                user_id=user_id,
                name="test_workflow",
                vertical="healthcare",
                description="A test",
                definition=sample_definition,
            )

    @pytest.mark.asyncio
    async def test_raises_on_invalid_definition(
        self, service, mock_custom_repo, org_id, user_id
    ):
        with pytest.raises(ValueError, match="Invalid workflow definition"):
            await service.create_custom_workflow(
                org_id=org_id,
                user_id=user_id,
                name="bad_workflow",
                vertical="healthcare",
                description="Bad",
                definition={"invalid": True},
            )

    @pytest.mark.asyncio
    async def test_raises_when_repo_not_configured(self, org_id, user_id, sample_definition):
        from app.features.agents.service import WorkflowService
        svc = WorkflowService(
            orchestrator=AsyncMock(),
            router=AsyncMock(),
            parser=MagicMock(),
            execution_repo=AsyncMock(),
            quota_manager=AsyncMock(),
            classifier_agent=AsyncMock(),
            doc_repo=AsyncMock(),
            custom_workflow_repo=None,
        )
        with pytest.raises(ValueError, match="not configured"):
            await svc.create_custom_workflow(
                org_id, user_id, "test", "healthcare", "", sample_definition,
            )


class TestGetCustomWorkflow:
    """Tests for get_custom_workflow service method."""

    @pytest.mark.asyncio
    async def test_returns_workflow(self, service, mock_custom_repo, org_id, sample_workflow):
        mock_custom_repo.get_by_id.return_value = sample_workflow
        result = await service.get_custom_workflow(sample_workflow.id, org_id)
        assert result is sample_workflow

    @pytest.mark.asyncio
    async def test_returns_none_when_not_found(self, service, org_id):
        result = await service.get_custom_workflow("nonexistent", org_id)
        assert result is None


class TestListCustomWorkflows:
    """Tests for list_custom_workflows service method."""

    @pytest.mark.asyncio
    async def test_returns_list_and_count(
        self, service, mock_custom_repo, org_id, sample_workflow
    ):
        mock_custom_repo.list_by_org.return_value = ([sample_workflow], 1)
        items, total = await service.list_custom_workflows(org_id)
        assert total == 1
        assert len(items) == 1

    @pytest.mark.asyncio
    async def test_passes_pagination(self, service, mock_custom_repo, org_id):
        await service.list_custom_workflows(org_id, offset=10, limit=5)
        mock_custom_repo.list_by_org.assert_awaited_once_with(
            org_id, offset=10, limit=5, vertical=None
        )

    @pytest.mark.asyncio
    async def test_returns_empty_when_no_repo(self, org_id):
        from app.features.agents.service import WorkflowService
        svc = WorkflowService(
            orchestrator=AsyncMock(),
            router=AsyncMock(),
            parser=MagicMock(),
            execution_repo=AsyncMock(),
            quota_manager=AsyncMock(),
            classifier_agent=AsyncMock(),
            doc_repo=AsyncMock(),
            custom_workflow_repo=None,
        )
        items, total = await svc.list_custom_workflows(org_id)
        assert items == []
        assert total == 0


class TestDeleteCustomWorkflow:
    """Tests for delete_custom_workflow service method."""

    @pytest.mark.asyncio
    async def test_deletes_successfully(
        self, service, mock_custom_repo, org_id, user_id
    ):
        mock_custom_repo.soft_delete.return_value = True
        result = await service.delete_custom_workflow("wf-1", org_id, user_id)
        assert result is True
        mock_custom_repo.soft_delete.assert_awaited_once_with("wf-1", org_id, user_id)

    @pytest.mark.asyncio
    async def test_returns_false_when_not_found(
        self, service, mock_custom_repo, org_id, user_id
    ):
        mock_custom_repo.soft_delete.return_value = False
        result = await service.delete_custom_workflow("nonexistent", org_id, user_id)
        assert result is False


class TestValidateWorkflowDefinition:
    """Tests for validate_workflow_definition service method."""

    @pytest.mark.asyncio
    async def test_valid_definition(self, service, sample_definition):
        result = await service.validate_workflow_definition(sample_definition)
        assert result["valid"] is True
        assert result["errors"] == []

    @pytest.mark.asyncio
    async def test_invalid_definition_returns_errors(self, service):
        result = await service.validate_workflow_definition({"bad": True})
        assert result["valid"] is False
        assert len(result["errors"]) > 0

    @pytest.mark.asyncio
    async def test_invalid_agent_type(self, service):
        definition = {
            "name": "test",
            "vertical": "healthcare",
            "steps": [
                {"agent": "nonexistent_agent", "name": "step_1", "config": {}},
            ],
        }
        result = await service.validate_workflow_definition(definition)
        assert result["valid"] is False
        assert any("Invalid agent type" in e for e in result["errors"])

    @pytest.mark.asyncio
    async def test_warns_when_last_step_not_generator(self, service):
        definition = {
            "name": "test",
            "vertical": "healthcare",
            "steps": [
                {"agent": "retriever", "name": "step_1", "config": {}},
                {"agent": "extractor", "name": "step_2", "config": {}},
            ],
        }
        result = await service.validate_workflow_definition(definition)
        assert result["valid"] is True
        assert any("generator" in w for w in result["warnings"])

    @pytest.mark.asyncio
    async def test_duplicate_step_names(self, service):
        definition = {
            "name": "test",
            "vertical": "healthcare",
            "steps": [
                {"agent": "retriever", "name": "step_1", "config": {}},
                {"agent": "generator", "name": "step_1", "config": {}},
            ],
        }
        result = await service.validate_workflow_definition(definition)
        assert result["valid"] is False
        assert any("Duplicate step name" in e for e in result["errors"])
