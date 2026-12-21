"""
Tests for Diff repository.

Tests written BEFORE implementation following TDD.
"""

import pytest
from datetime import datetime
from unittest.mock import MagicMock, AsyncMock, patch
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from app.features.diff.repository import DiffResultRepository, DiffSessionRepository
from app.features.diff.models import DiffResult, DiffSession
from app.features.diff.schemas import DiffType


class TestDiffResultRepository:
    """Tests for DiffResultRepository."""

    @pytest.fixture
    def repo(self, mock_session: AsyncMock) -> DiffResultRepository:
        """Create repository with mock session."""
        return DiffResultRepository(mock_session)

    async def test_create_text_diff(
        self,
        repo: DiffResultRepository,
        org_id: str,
        user_id: str,
    ):
        """Creates a text diff result."""
        result = await repo.create(
            org_id=org_id,
            user_id=user_id,
            diff_type="text",
            source_type="raw",
            original_text="Hello",
            modified_text="World",
            diff_output="diff content",
            additions=1,
            deletions=1,
            modifications=0,
            similarity_score=0.5,
        )

        assert result is not None
        assert result.org_id == org_id
        assert result.diff_type == "text"

    async def test_create_document_diff(
        self,
        repo: DiffResultRepository,
        org_id: str,
        user_id: str,
    ):
        """Creates a diff between two documents."""
        doc_id_1 = str(uuid4())
        doc_id_2 = str(uuid4())

        result = await repo.create(
            org_id=org_id,
            user_id=user_id,
            diff_type="text",
            source_type="document",
            original_document_id=doc_id_1,
            modified_document_id=doc_id_2,
            diff_output="diff content",
            additions=5,
            deletions=3,
        )

        assert result.source_type == "document"
        assert result.original_document_id == doc_id_1

    async def test_create_version_diff(
        self,
        repo: DiffResultRepository,
        org_id: str,
        user_id: str,
    ):
        """Creates a diff between document versions."""
        doc_id = str(uuid4())

        result = await repo.create(
            org_id=org_id,
            user_id=user_id,
            diff_type="text",
            source_type="version",
            original_document_id=doc_id,
            modified_document_id=doc_id,
            original_version=1,
            modified_version=2,
            diff_output="diff content",
        )

        assert result.source_type == "version"
        assert result.original_version == 1
        assert result.modified_version == 2

    async def test_get_by_id(
        self,
        repo: DiffResultRepository,
        org_id: str,
        sample_diff_result: DiffResult,
    ):
        """Gets a diff result by ID."""
        # Setup mock to return the sample result
        mock_execute_result = MagicMock()
        mock_execute_result.scalar_one_or_none.return_value = sample_diff_result
        repo._session.execute.return_value = mock_execute_result

        result = await repo.get_by_id(sample_diff_result.id, org_id)

        assert result is not None
        assert result.id == sample_diff_result.id

    async def test_get_by_id_not_found(
        self,
        repo: DiffResultRepository,
        org_id: str,
    ):
        """Returns None for non-existent diff."""
        mock_execute_result = MagicMock()
        mock_execute_result.scalar_one_or_none.return_value = None
        repo._session.execute.return_value = mock_execute_result

        result = await repo.get_by_id("non-existent", org_id)

        assert result is None

    async def test_get_by_id_wrong_org(
        self,
        repo: DiffResultRepository,
        sample_diff_result: DiffResult,
    ):
        """Returns None when org_id doesn't match."""
        mock_execute_result = MagicMock()
        mock_execute_result.scalar_one_or_none.return_value = None
        repo._session.execute.return_value = mock_execute_result

        result = await repo.get_by_id(sample_diff_result.id, "wrong-org")

        assert result is None

    async def test_get_user_history(
        self,
        repo: DiffResultRepository,
        org_id: str,
        user_id: str,
        sample_diff_result: DiffResult,
    ):
        """Gets user's diff history."""
        # First call returns count, second call returns data
        mock_count_result = MagicMock()
        mock_count_result.scalar_one.return_value = 1
        mock_data_result = MagicMock()
        mock_data_result.scalars.return_value.all.return_value = [sample_diff_result]
        repo._session.execute.side_effect = [mock_count_result, mock_data_result]

        results, total = await repo.get_user_history(org_id, user_id, page=1, page_size=20)

        assert len(results) == 1
        assert total == 1

    async def test_get_user_history_pagination(
        self,
        repo: DiffResultRepository,
        org_id: str,
        user_id: str,
    ):
        """Paginates history correctly."""
        mock_count_result = MagicMock()
        mock_count_result.scalar_one.return_value = 50
        mock_data_result = MagicMock()
        mock_data_result.scalars.return_value.all.return_value = []
        repo._session.execute.side_effect = [mock_count_result, mock_data_result]

        results, total = await repo.get_user_history(org_id, user_id, page=3, page_size=10)

        assert total == 50

    async def test_get_user_history_filtered_by_type(
        self,
        repo: DiffResultRepository,
        org_id: str,
        user_id: str,
    ):
        """Filters history by diff type."""
        mock_count_result = MagicMock()
        mock_count_result.scalar_one.return_value = 0
        mock_data_result = MagicMock()
        mock_data_result.scalars.return_value.all.return_value = []
        repo._session.execute.side_effect = [mock_count_result, mock_data_result]

        results, total = await repo.get_user_history(
            org_id, user_id, diff_type="semantic"
        )

        assert isinstance(results, list)

    async def test_delete(
        self,
        repo: DiffResultRepository,
        org_id: str,
        sample_diff_result: DiffResult,
    ):
        """Deletes a diff result."""
        mock_execute_result = MagicMock()
        mock_execute_result.rowcount = 1
        repo._session.execute.return_value = mock_execute_result

        success = await repo.delete(sample_diff_result.id, org_id)

        assert success == True

    async def test_delete_history(
        self,
        repo: DiffResultRepository,
        org_id: str,
        user_id: str,
    ):
        """Clears user's diff history."""
        mock_execute_result = MagicMock()
        mock_execute_result.rowcount = 5
        repo._session.execute.return_value = mock_execute_result

        deleted_count = await repo.delete_history(org_id, user_id)

        assert deleted_count == 5


class TestDiffSessionRepository:
    """Tests for DiffSessionRepository."""

    @pytest.fixture
    def repo(self, mock_session: AsyncMock) -> DiffSessionRepository:
        """Create repository with mock session."""
        return DiffSessionRepository(mock_session)

    async def test_create_session(
        self,
        repo: DiffSessionRepository,
        org_id: str,
        user_id: str,
    ):
        """Creates a diff session."""
        result = await repo.create(
            org_id=org_id,
            user_id=user_id,
            name="Test Session",
            description="A test diff session",
            document_ids=[str(uuid4()), str(uuid4())],
        )

        assert result is not None
        assert result.name == "Test Session"

    async def test_get_by_id(
        self,
        repo: DiffSessionRepository,
        org_id: str,
        sample_diff_session: DiffSession,
    ):
        """Gets a session by ID."""
        mock_execute_result = MagicMock()
        mock_execute_result.scalar_one_or_none.return_value = sample_diff_session
        repo._session.execute.return_value = mock_execute_result

        result = await repo.get_by_id(sample_diff_session.id, org_id)

        assert result is not None
        assert result.id == sample_diff_session.id

    async def test_list_sessions(
        self,
        repo: DiffSessionRepository,
        org_id: str,
        sample_diff_session: DiffSession,
    ):
        """Lists sessions for an organization."""
        mock_count_result = MagicMock()
        mock_count_result.scalar_one.return_value = 1
        mock_data_result = MagicMock()
        mock_data_result.scalars.return_value.all.return_value = [sample_diff_session]
        repo._session.execute.side_effect = [mock_count_result, mock_data_result]

        results, total = await repo.list_sessions(org_id)

        assert len(results) == 1

    async def test_update_session(
        self,
        repo: DiffSessionRepository,
        org_id: str,
        sample_diff_session: DiffSession,
    ):
        """Updates a session."""
        mock_execute_result = MagicMock()
        mock_execute_result.scalar_one_or_none.return_value = sample_diff_session
        repo._session.execute.return_value = mock_execute_result

        result = await repo.update(
            sample_diff_session.id,
            org_id,
            name="Updated Session",
        )

        assert result is not None

    async def test_delete_session(
        self,
        repo: DiffSessionRepository,
        org_id: str,
        user_id: str,
        sample_diff_session: DiffSession,
    ):
        """Soft deletes a session."""
        mock_execute_result = MagicMock()
        mock_execute_result.scalar_one_or_none.return_value = sample_diff_session
        repo._session.execute.return_value = mock_execute_result

        success = await repo.delete(sample_diff_session.id, org_id, user_id)

        assert success == True

    async def test_add_document_to_session(
        self,
        repo: DiffSessionRepository,
        org_id: str,
        sample_diff_session: DiffSession,
    ):
        """Adds a document to session."""
        mock_execute_result = MagicMock()
        mock_execute_result.scalar_one_or_none.return_value = sample_diff_session
        repo._session.execute.return_value = mock_execute_result
        new_doc_id = str(uuid4())

        result = await repo.add_document(sample_diff_session.id, org_id, new_doc_id)

        assert result is not None

    async def test_remove_document_from_session(
        self,
        repo: DiffSessionRepository,
        org_id: str,
        sample_diff_session: DiffSession,
    ):
        """Removes a document from session."""
        mock_execute_result = MagicMock()
        mock_execute_result.scalar_one_or_none.return_value = sample_diff_session
        repo._session.execute.return_value = mock_execute_result
        doc_id = sample_diff_session.document_ids[0]

        result = await repo.remove_document(sample_diff_session.id, org_id, doc_id)

        assert result is not None
