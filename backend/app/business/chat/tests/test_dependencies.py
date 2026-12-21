"""
Unit tests for chat module dependencies.

Tests dependency injection functions for repositories and services.
"""

import pytest
from unittest.mock import Mock, AsyncMock, patch, MagicMock
from sqlalchemy.ext.asyncio import AsyncSession

from app.business.chat.dependencies import (
    get_session_repository,
    get_message_repository,
    get_connection_repository,
    get_chat_service,
    get_current_user,
    CurrentUser,
    ChatServiceDep,
    UserContextDep,
)
from app.business.chat.repository import (
    IChatSessionRepository,
    IChatMessageRepository,
    IActiveConnectionRepository,
)
from app.business.chat.service import IChatService, ChatService


# =============================================================================
# Repository Dependency Tests
# =============================================================================

class TestGetSessionRepository:
    """Tests for get_session_repository dependency."""

    def test_returns_repository_instance(self):
        """Should return a repository instance."""
        mock_db = Mock(spec=AsyncSession)

        repo = get_session_repository(mock_db)

        assert repo is not None
        assert isinstance(repo, IChatSessionRepository)

    def test_repository_uses_provided_db_session(self):
        """Should inject the provided database session."""
        mock_db = Mock(spec=AsyncSession)

        repo = get_session_repository(mock_db)

        assert repo.db == mock_db


class TestGetMessageRepository:
    """Tests for get_message_repository dependency."""

    def test_returns_repository_instance(self):
        """Should return a repository instance."""
        mock_db = Mock(spec=AsyncSession)

        repo = get_message_repository(mock_db)

        assert repo is not None
        assert isinstance(repo, IChatMessageRepository)

    def test_repository_uses_provided_db_session(self):
        """Should inject the provided database session."""
        mock_db = Mock(spec=AsyncSession)

        repo = get_message_repository(mock_db)

        assert repo.db == mock_db


class TestGetConnectionRepository:
    """Tests for get_connection_repository dependency."""

    def test_returns_repository_instance(self):
        """Should return a repository instance."""
        mock_db = Mock(spec=AsyncSession)

        repo = get_connection_repository(mock_db)

        assert repo is not None
        assert isinstance(repo, IActiveConnectionRepository)

    def test_repository_uses_provided_db_session(self):
        """Should inject the provided database session."""
        mock_db = Mock(spec=AsyncSession)

        repo = get_connection_repository(mock_db)

        assert repo.db == mock_db


# =============================================================================
# Service Dependency Tests
# =============================================================================

class TestGetChatService:
    """Tests for get_chat_service dependency."""

    @pytest.mark.asyncio
    async def test_returns_service_instance(self):
        """Should return a ChatService instance."""
        mock_session_repo = Mock(spec=IChatSessionRepository)
        mock_message_repo = Mock(spec=IChatMessageRepository)
        mock_connection_repo = Mock(spec=IActiveConnectionRepository)
        mock_rag_service = Mock()

        service = await get_chat_service(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            rag_service=mock_rag_service,
        )

        assert service is not None
        assert isinstance(service, ChatService)

    @pytest.mark.asyncio
    async def test_service_receives_all_repositories(self):
        """Should inject all repositories into the service."""
        mock_session_repo = Mock(spec=IChatSessionRepository)
        mock_message_repo = Mock(spec=IChatMessageRepository)
        mock_connection_repo = Mock(spec=IActiveConnectionRepository)
        mock_rag_service = Mock()

        service = await get_chat_service(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            rag_service=mock_rag_service,
        )

        assert service.session_repo == mock_session_repo
        assert service.message_repo == mock_message_repo
        assert service.connection_repo == mock_connection_repo

    @pytest.mark.asyncio
    async def test_service_receives_event_bus(self):
        """Should inject the event bus into the service."""
        mock_session_repo = Mock(spec=IChatSessionRepository)
        mock_message_repo = Mock(spec=IChatMessageRepository)
        mock_connection_repo = Mock(spec=IActiveConnectionRepository)
        mock_rag_service = Mock()

        service = await get_chat_service(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            rag_service=mock_rag_service,
        )

        assert service.event_bus is not None


# =============================================================================
# User Context Dependency Tests
# =============================================================================

class TestCurrentUser:
    """Tests for CurrentUser dataclass."""

    def test_stores_user_id_and_org_id(self):
        """Should store user_id and org_id."""
        user = CurrentUser(user_id="user-123", org_id="org-456")

        assert user.user_id == "user-123"
        assert user.org_id == "org-456"

    def test_attributes_are_accessible(self):
        """Should allow attribute access."""
        user = CurrentUser(user_id="test-user", org_id="test-org")

        assert hasattr(user, "user_id")
        assert hasattr(user, "org_id")


class TestGetCurrentUser:
    """Tests for get_current_user dependency (JWT-backed)."""

    @pytest.mark.asyncio
    async def test_returns_current_user_from_jwt(self):
        """Should return CurrentUser from JWT-authenticated User object."""
        mock_user = MagicMock()
        mock_user.id = "user-abc"
        mock_user.current_org_id = "org-xyz"
        mock_db = AsyncMock()

        user = await get_current_user(user=mock_user, db=mock_db)

        assert isinstance(user, CurrentUser)
        assert user.user_id == "user-abc"
        assert user.org_id == "org-xyz"

    @pytest.mark.asyncio
    async def test_fallback_to_membership_when_no_current_org(self):
        """Should query membership when user has no current_org_id."""
        mock_user = MagicMock()
        mock_user.id = "user-abc"
        mock_user.current_org_id = None

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = "org-from-membership"
        mock_db = AsyncMock()
        mock_db.execute = AsyncMock(return_value=mock_result)

        user = await get_current_user(user=mock_user, db=mock_db)

        assert user.org_id == "org-from-membership"
        mock_db.execute.assert_called_once()


# =============================================================================
# Type Alias Tests
# =============================================================================

class TestTypeAliases:
    """Tests for type alias annotations."""

    def test_chat_service_dep_is_annotated(self):
        """ChatServiceDep should be a proper type alias."""
        # This test verifies the type alias exists and is usable
        assert ChatServiceDep is not None

    def test_user_context_dep_is_annotated(self):
        """UserContextDep should be a proper type alias."""
        assert UserContextDep is not None


# =============================================================================
# Integration Tests
# =============================================================================

class TestDependencyChain:
    """Tests for the full dependency injection chain."""

    @pytest.mark.asyncio
    async def test_full_service_creation_chain(self):
        """Should create service with all dependencies properly wired."""
        mock_db = Mock(spec=AsyncSession)

        # Create repositories
        session_repo = get_session_repository(mock_db)
        message_repo = get_message_repository(mock_db)
        connection_repo = get_connection_repository(mock_db)

        # Create service (now async, requires rag_service)
        service = await get_chat_service(
            session_repo=session_repo,
            message_repo=message_repo,
            connection_repo=connection_repo,
            rag_service=Mock(),
        )

        # Verify chain is complete
        assert service is not None
        assert service.session_repo is not None
        assert service.message_repo is not None
        assert service.connection_repo is not None

    @pytest.mark.asyncio
    async def test_user_context_in_request_flow(self):
        """Should provide user context for request handling."""
        # Simulate what happens during a request with JWT auth
        mock_user = MagicMock()
        mock_user.id = "req-user"
        mock_user.current_org_id = "req-org"

        mock_db = AsyncMock()

        user = await get_current_user(user=mock_user, db=mock_db)

        # User context should be available for service calls
        assert user.user_id == "req-user"
        assert user.org_id == "req-org"
