"""Tests for ConnectorRepository."""

import pytest
from unittest.mock import AsyncMock, MagicMock, PropertyMock
from uuid import uuid4

from app.integrations.connectors.repository import ConnectorRepository
from app.integrations.connectors.models import ConnectedAccount


def _make_account(
    org_id: str,
    provider: str = "google_drive",
    status: str = "active",
) -> ConnectedAccount:
    """Create a ConnectedAccount for testing."""
    return ConnectedAccount(
        id=str(uuid4()),
        org_id=org_id,
        provider=provider,
        nango_connection_id=f"org-{org_id}",
        nango_integration_id=provider.replace("_", "-"),
        provider_account_name="test@example.com",
        status=status,
        metadata_json="{}",
        is_deleted=False,
    )


class TestCreate:
    """Test create() — create a new connected account."""

    @pytest.mark.asyncio
    async def test_create_returns_account(self, mock_session, org_id, user_id):
        repo = ConnectorRepository(mock_session)
        account = await repo.create(
            org_id=org_id,
            provider="google_drive",
            nango_connection_id=f"org-{org_id}",
            nango_integration_id="google-drive",
            provider_account_name="harry@gmail.com",
            created_by_id=user_id,
        )

        assert account.org_id == org_id
        assert account.provider == "google_drive"
        assert account.nango_connection_id == f"org-{org_id}"
        assert account.status == "active"
        assert account.created_by_id == user_id
        mock_session.add.assert_called_once()
        mock_session.flush.assert_called_once()
        mock_session.refresh.assert_called_once()

    @pytest.mark.asyncio
    async def test_create_generates_uuid(self, mock_session, org_id):
        repo = ConnectorRepository(mock_session)
        account = await repo.create(
            org_id=org_id,
            provider="notion",
            nango_connection_id=f"org-{org_id}",
            nango_integration_id="notion",
            provider_account_name="workspace",
        )
        assert account.id is not None
        assert len(account.id) == 36  # UUID format


class TestGetById:
    """Test get_by_id() — fetch by ID with org_id isolation."""

    @pytest.mark.asyncio
    async def test_get_by_id_found(self, mock_session, org_id):
        account = _make_account(org_id)
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = account
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = ConnectorRepository(mock_session)
        result = await repo.get_by_id(account.id, org_id)

        assert result is account

    @pytest.mark.asyncio
    async def test_get_by_id_not_found(self, mock_session, org_id):
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = ConnectorRepository(mock_session)
        result = await repo.get_by_id("nonexistent-id", org_id)

        assert result is None


class TestGetActiveByOrgAndProvider:
    """Test get_active_by_org_and_provider()."""

    @pytest.mark.asyncio
    async def test_found(self, mock_session, org_id):
        account = _make_account(org_id, "google_drive")
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = account
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = ConnectorRepository(mock_session)
        result = await repo.get_active_by_org_and_provider(org_id, "google_drive")

        assert result is account

    @pytest.mark.asyncio
    async def test_not_found(self, mock_session, org_id):
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = ConnectorRepository(mock_session)
        result = await repo.get_active_by_org_and_provider(org_id, "notion")

        assert result is None


class TestListByOrg:
    """Test list_by_org()."""

    @pytest.mark.asyncio
    async def test_list_returns_accounts(self, mock_session, org_id):
        accounts = [_make_account(org_id, "google_drive"), _make_account(org_id, "notion")]
        mock_scalars = MagicMock()
        mock_scalars.all.return_value = accounts
        mock_result = MagicMock()
        mock_result.scalars.return_value = mock_scalars
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = ConnectorRepository(mock_session)
        result = await repo.list_by_org(org_id)

        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_list_empty(self, mock_session, org_id):
        mock_scalars = MagicMock()
        mock_scalars.all.return_value = []
        mock_result = MagicMock()
        mock_result.scalars.return_value = mock_scalars
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = ConnectorRepository(mock_session)
        result = await repo.list_by_org(org_id)

        assert result == []


class TestCountActiveByOrg:
    """Test count_active_by_org()."""

    @pytest.mark.asyncio
    async def test_count_returns_number(self, mock_session, org_id):
        mock_result = MagicMock()
        mock_result.scalar_one.return_value = 2
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = ConnectorRepository(mock_session)
        count = await repo.count_active_by_org(org_id)

        assert count == 2


class TestSoftDelete:
    """Test soft_delete()."""

    @pytest.mark.asyncio
    async def test_soft_delete_found(self, mock_session, org_id, user_id):
        account = _make_account(org_id)
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = account
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = ConnectorRepository(mock_session)
        result = await repo.soft_delete(org_id, "google_drive", user_id)

        assert result is True
        assert account.is_deleted is True
        assert account.status == "disconnected"
        mock_session.flush.assert_called_once()

    @pytest.mark.asyncio
    async def test_soft_delete_not_found(self, mock_session, org_id):
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = ConnectorRepository(mock_session)
        result = await repo.soft_delete(org_id, "nonexistent")

        assert result is False


class TestUpdateLastImport:
    """Test update_last_import()."""

    @pytest.mark.asyncio
    async def test_update_last_import_calls_flush(self, mock_session, org_id):
        mock_result = MagicMock()
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = ConnectorRepository(mock_session)
        await repo.update_last_import(org_id, "google_drive")

        mock_session.execute.assert_called_once()
        mock_session.flush.assert_called_once()
