"""Tests for CustomWorkflowRepository.

Tests CRUD operations with mocked AsyncSession.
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
def mock_session():
    session = AsyncMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    session.refresh = AsyncMock()
    session.execute = AsyncMock()
    return session


@pytest.fixture
def sample_definition():
    return {
        "name": "test_workflow",
        "vertical": "healthcare",
        "steps": [
            {"agent": "retriever", "name": "step_1", "config": {"queries": ["test"]}},
            {"agent": "generator", "name": "step_2", "config": {"template": "summary"}},
        ],
    }


@pytest.fixture
def sample_workflow(org_id, user_id, sample_definition):
    return CustomWorkflow(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        name="test_workflow",
        vertical="healthcare",
        description="A test workflow",
        definition=sample_definition,
    )


class TestCustomWorkflowRepository:
    """Tests for CustomWorkflowRepository CRUD."""

    def test_init_takes_session(self, mock_session):
        from app.features.agents.repository import CustomWorkflowRepository
        repo = CustomWorkflowRepository(mock_session)
        assert repo._session is mock_session

    @pytest.mark.asyncio
    async def test_create_adds_and_flushes(self, mock_session, sample_workflow):
        from app.features.agents.repository import CustomWorkflowRepository
        repo = CustomWorkflowRepository(mock_session)
        result = await repo.create(sample_workflow)
        mock_session.add.assert_called_once_with(sample_workflow)
        mock_session.flush.assert_awaited_once()
        mock_session.refresh.assert_awaited_once_with(sample_workflow)
        assert result is sample_workflow

    @pytest.mark.asyncio
    async def test_get_by_id_returns_workflow(self, mock_session, org_id, sample_workflow):
        from app.features.agents.repository import CustomWorkflowRepository
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_workflow
        mock_session.execute.return_value = mock_result

        repo = CustomWorkflowRepository(mock_session)
        result = await repo.get_by_id(sample_workflow.id, org_id)
        assert result is sample_workflow

    @pytest.mark.asyncio
    async def test_get_by_id_returns_none_when_not_found(self, mock_session, org_id):
        from app.features.agents.repository import CustomWorkflowRepository
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        repo = CustomWorkflowRepository(mock_session)
        result = await repo.get_by_id("nonexistent", org_id)
        assert result is None

    @pytest.mark.asyncio
    async def test_get_by_name_returns_workflow(self, mock_session, org_id, sample_workflow):
        from app.features.agents.repository import CustomWorkflowRepository
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_workflow
        mock_session.execute.return_value = mock_result

        repo = CustomWorkflowRepository(mock_session)
        result = await repo.get_by_name("test_workflow", org_id)
        assert result is sample_workflow

    @pytest.mark.asyncio
    async def test_list_by_org_returns_tuple(self, mock_session, org_id, sample_workflow):
        from app.features.agents.repository import CustomWorkflowRepository

        # Mock count query
        count_result = MagicMock()
        count_result.scalar_one.return_value = 1

        # Mock list query
        list_result = MagicMock()
        list_result.scalars.return_value.all.return_value = [sample_workflow]

        mock_session.execute.side_effect = [count_result, list_result]

        repo = CustomWorkflowRepository(mock_session)
        items, total = await repo.list_by_org(org_id)
        assert total == 1
        assert len(items) == 1
        assert items[0] is sample_workflow

    @pytest.mark.asyncio
    async def test_update_flushes_and_refreshes(self, mock_session, sample_workflow):
        from app.features.agents.repository import CustomWorkflowRepository
        repo = CustomWorkflowRepository(mock_session)
        result = await repo.update(sample_workflow)
        mock_session.flush.assert_awaited_once()
        mock_session.refresh.assert_awaited_once_with(sample_workflow)
        assert result is sample_workflow

    @pytest.mark.asyncio
    async def test_soft_delete_sets_flags(self, mock_session, org_id, user_id):
        from app.features.agents.repository import CustomWorkflowRepository

        mock_result = MagicMock()
        mock_result.rowcount = 1
        mock_session.execute.return_value = mock_result

        repo = CustomWorkflowRepository(mock_session)
        deleted = await repo.soft_delete(str(uuid4()), org_id, user_id)
        assert deleted is True

    @pytest.mark.asyncio
    async def test_soft_delete_returns_false_when_not_found(self, mock_session, org_id, user_id):
        from app.features.agents.repository import CustomWorkflowRepository

        mock_result = MagicMock()
        mock_result.rowcount = 0
        mock_session.execute.return_value = mock_result

        repo = CustomWorkflowRepository(mock_session)
        deleted = await repo.soft_delete("nonexistent", org_id, user_id)
        assert deleted is False
