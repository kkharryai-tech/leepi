"""
Unit tests for research repository layer.

Tests the merged list + count pattern (Tuple[List[T], int] return)
for sessions, messages, and reports repositories.

TDD: Written FIRST (RED), before implementing the merged methods.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime

from app.features.research.repository import (
    ResearchSessionRepository,
    ResearchMessageRepository,
    ResearchReportRepository,
)
from app.features.research.models import (
    ResearchSession,
    ResearchMessage,
    ResearchReport,
    SessionStatus,
    MessageRole,
)


pytestmark = pytest.mark.asyncio


# =============================================================================
# Pair C: ResearchSessionRepository.list_by_user → Tuple[List, int]
# =============================================================================


class TestResearchSessionRepository:
    """Tests for ResearchSessionRepository.list_by_user merged tuple return."""

    @pytest.fixture
    def mock_db(self):
        """Create a mock async DB session."""
        db = AsyncMock()
        return db

    @pytest.fixture
    def sample_session(self):
        """Create a sample research session for testing."""
        session = MagicMock(spec=ResearchSession)
        session.id = "session-1"
        session.org_id = "org-1"
        session.created_by_id = "user-1"
        session.title = "Test Research"
        session.status = SessionStatus.ACTIVE
        session.is_deleted = False
        session.updated_at = datetime.utcnow()
        return session

    async def test_list_by_user_returns_tuple(self, mock_db, sample_session):
        """list_by_user must return (sessions, total) — not just a list.

        This is the core dedup change: merging the old count_by_user()
        into list_by_user() to eliminate a separate DB round-trip.
        """
        # Mock the count query (first execute call)
        count_result = MagicMock()
        count_result.scalar.return_value = 1

        # Mock the list query (second execute call)
        list_result = MagicMock()
        list_result.scalars.return_value.all.return_value = [sample_session]

        # Two execute calls: count first, then list
        mock_db.execute = AsyncMock(side_effect=[count_result, list_result])

        repo = ResearchSessionRepository(mock_db)
        result = await repo.list_by_user(
            org_id="org-1",
            user_id="user-1",
            page=1,
            page_size=20,
        )

        # Must be a tuple of (list, int)
        assert isinstance(result, tuple), "list_by_user must return a tuple"
        assert len(result) == 2, "Tuple must have exactly 2 elements"

        sessions, total = result
        assert isinstance(sessions, list)
        assert total == 1
        assert len(sessions) == 1
        assert sessions[0].id == "session-1"

    async def test_list_by_user_with_status_filter(self, mock_db, sample_session):
        """Status filter should apply to both count and list queries."""
        count_result = MagicMock()
        count_result.scalar.return_value = 1

        list_result = MagicMock()
        list_result.scalars.return_value.all.return_value = [sample_session]

        mock_db.execute = AsyncMock(side_effect=[count_result, list_result])

        repo = ResearchSessionRepository(mock_db)
        sessions, total = await repo.list_by_user(
            org_id="org-1",
            user_id="user-1",
            status="active",
        )

        assert total == 1
        assert len(sessions) == 1
        # Verify execute was called twice (count + list)
        assert mock_db.execute.call_count == 2

    async def test_list_by_user_empty_results(self, mock_db):
        """Empty results should return ([], 0)."""
        count_result = MagicMock()
        count_result.scalar.return_value = 0

        list_result = MagicMock()
        list_result.scalars.return_value.all.return_value = []

        mock_db.execute = AsyncMock(side_effect=[count_result, list_result])

        repo = ResearchSessionRepository(mock_db)
        sessions, total = await repo.list_by_user(
            org_id="org-1",
            user_id="user-1",
        )

        assert sessions == []
        assert total == 0


# =============================================================================
# Pair D: ResearchMessageRepository.list_by_session → Tuple[List, int]
# =============================================================================


class TestResearchMessageRepository:
    """Tests for ResearchMessageRepository.list_by_session merged tuple return."""

    @pytest.fixture
    def mock_db(self):
        """Create a mock async DB session."""
        db = AsyncMock()
        return db

    @pytest.fixture
    def sample_messages(self):
        """Create sample research messages for testing."""
        msg1 = MagicMock(spec=ResearchMessage)
        msg1.id = "msg-1"
        msg1.session_id = "session-1"
        msg1.org_id = "org-1"
        msg1.role = MessageRole.USER
        msg1.created_at = datetime.utcnow()

        msg2 = MagicMock(spec=ResearchMessage)
        msg2.id = "msg-2"
        msg2.session_id = "session-1"
        msg2.org_id = "org-1"
        msg2.role = MessageRole.ASSISTANT
        msg2.created_at = datetime.utcnow()

        return [msg1, msg2]

    async def test_list_by_session_returns_tuple(self, mock_db, sample_messages):
        """list_by_session must return (messages, total) — not just a list.

        Merges the old count_by_session() into list_by_session()
        to eliminate a separate DB round-trip.
        """
        count_result = MagicMock()
        count_result.scalar.return_value = 2

        list_result = MagicMock()
        list_result.scalars.return_value.all.return_value = sample_messages

        mock_db.execute = AsyncMock(side_effect=[count_result, list_result])

        repo = ResearchMessageRepository(mock_db)
        result = await repo.list_by_session(
            session_id="session-1",
            org_id="org-1",
        )

        assert isinstance(result, tuple), "list_by_session must return a tuple"
        assert len(result) == 2

        messages, total = result
        assert isinstance(messages, list)
        assert total == 2
        assert len(messages) == 2

    async def test_list_by_session_with_desc_order(self, mock_db, sample_messages):
        """Order parameter should still work with the merged method."""
        count_result = MagicMock()
        count_result.scalar.return_value = 2

        list_result = MagicMock()
        list_result.scalars.return_value.all.return_value = sample_messages

        mock_db.execute = AsyncMock(side_effect=[count_result, list_result])

        repo = ResearchMessageRepository(mock_db)
        messages, total = await repo.list_by_session(
            session_id="session-1",
            org_id="org-1",
            order="desc",
        )

        assert total == 2
        assert len(messages) == 2
        assert mock_db.execute.call_count == 2

    async def test_list_by_session_empty_results(self, mock_db):
        """Empty session should return ([], 0)."""
        count_result = MagicMock()
        count_result.scalar.return_value = 0

        list_result = MagicMock()
        list_result.scalars.return_value.all.return_value = []

        mock_db.execute = AsyncMock(side_effect=[count_result, list_result])

        repo = ResearchMessageRepository(mock_db)
        messages, total = await repo.list_by_session(
            session_id="session-1",
            org_id="org-1",
        )

        assert messages == []
        assert total == 0


# =============================================================================
# Pair E: ResearchReportRepository.list_by_user → Tuple[List, int]
# =============================================================================


class TestResearchReportRepository:
    """Tests for ResearchReportRepository.list_by_user merged tuple return."""

    @pytest.fixture
    def mock_db(self):
        """Create a mock async DB session."""
        db = AsyncMock()
        return db

    @pytest.fixture
    def sample_report(self):
        """Create a sample research report for testing."""
        report = MagicMock(spec=ResearchReport)
        report.id = "report-1"
        report.session_id = "session-1"
        report.org_id = "org-1"
        report.created_at = datetime.utcnow()
        return report

    async def test_list_by_user_returns_tuple(self, mock_db, sample_report):
        """list_by_user must return (reports, total) — not just a list.

        Merges the old count_by_user() into list_by_user()
        to eliminate a separate DB round-trip.
        """
        count_result = MagicMock()
        count_result.scalar.return_value = 1

        list_result = MagicMock()
        list_result.scalars.return_value.all.return_value = [sample_report]

        mock_db.execute = AsyncMock(side_effect=[count_result, list_result])

        repo = ResearchReportRepository(mock_db)
        result = await repo.list_by_user(
            org_id="org-1",
            user_id="user-1",
        )

        assert isinstance(result, tuple), "list_by_user must return a tuple"
        assert len(result) == 2

        reports, total = result
        assert isinstance(reports, list)
        assert total == 1
        assert len(reports) == 1

    async def test_list_by_user_empty_results(self, mock_db):
        """Empty results should return ([], 0)."""
        count_result = MagicMock()
        count_result.scalar.return_value = 0

        list_result = MagicMock()
        list_result.scalars.return_value.all.return_value = []

        mock_db.execute = AsyncMock(side_effect=[count_result, list_result])

        repo = ResearchReportRepository(mock_db)
        reports, total = await repo.list_by_user(
            org_id="org-1",
            user_id="user-1",
        )

        assert reports == []
        assert total == 0
