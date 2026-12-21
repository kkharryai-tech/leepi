"""Tests for ConnectorService."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from app.integrations.connectors.service import ConnectorService, ConnectorServiceError
from app.integrations.connectors.nango_client import NangoClient, NangoAPIError
from app.integrations.connectors.quota import ConnectorQuotaManager
from app.integrations.connectors.tool_registry import ConnectorToolRegistry
from app.integrations.connectors.models import ConnectedAccount
from app.integrations.connectors.schemas import BrowseResult, BrowseItem, FetchResult


@pytest.fixture
def mock_nango():
    nango = AsyncMock(spec=NangoClient)
    nango.delete_connection = AsyncMock()
    return nango


@pytest.fixture
def mock_registry():
    registry = MagicMock(spec=ConnectorToolRegistry)
    registry.has.return_value = True
    registry.list_available.return_value = [
        {"name": "google_drive", "display_name": "Google Drive", "icon": "gdrive", "description": "Import from Drive", "supports_send": False},
    ]
    return registry


@pytest.fixture
def mock_quota(mock_cache):
    return ConnectorQuotaManager(cache=mock_cache)


@pytest.fixture
def service(mock_nango, mock_registry, mock_quota):
    return ConnectorService(
        nango=mock_nango,
        registry=mock_registry,
        quota_manager=mock_quota,
    )


def _make_account(org_id: str, provider: str = "google_drive") -> ConnectedAccount:
    return ConnectedAccount(
        id=str(uuid4()),
        org_id=org_id,
        provider=provider,
        nango_connection_id=f"org-{org_id}",
        nango_integration_id=provider.replace("_", "-"),
        provider_account_name="test@example.com",
        status="active",
        metadata_json="{}",
        is_deleted=False,
    )


class TestConnectAccount:
    """Test connect_account()."""

    @pytest.mark.asyncio
    async def test_connect_success(self, service, mock_session, org_id, user_id):
        # Mock repo methods via session
        account = _make_account(org_id)
        with patch.object(service, '_repo') as mock_repo_factory:
            mock_repo = AsyncMock()
            mock_repo.count_active_by_org = AsyncMock(return_value=0)
            mock_repo.get_active_by_org_and_provider = AsyncMock(return_value=None)
            mock_repo.create = AsyncMock(return_value=account)
            mock_repo_factory.return_value = mock_repo

            result = await service.connect_account(
                session=mock_session,
                org_id=org_id,
                provider="google_drive",
                nango_connection_id=f"org-{org_id}",
                nango_integration_id="google-drive",
                provider_account_name="test@example.com",
                user_id=user_id,
                tier="pro",
            )

        assert result.provider == "google_drive"

    @pytest.mark.asyncio
    async def test_connect_unknown_provider_raises(self, service, mock_session, org_id, user_id):
        service._registry.has.return_value = False
        with pytest.raises(ConnectorServiceError, match="Unknown provider"):
            await service.connect_account(
                session=mock_session,
                org_id=org_id,
                provider="unknown",
                nango_connection_id="conn-1",
                nango_integration_id="unknown",
                provider_account_name="test",
                user_id=user_id,
                tier="pro",
            )

    @pytest.mark.asyncio
    async def test_connect_at_account_limit_raises(self, service, mock_session, org_id, user_id):
        with patch.object(service, '_repo') as mock_repo_factory:
            mock_repo = AsyncMock()
            mock_repo.count_active_by_org = AsyncMock(return_value=3)  # Pro limit
            mock_repo_factory.return_value = mock_repo

            with pytest.raises(ConnectorServiceError, match="limit reached"):
                await service.connect_account(
                    session=mock_session,
                    org_id=org_id,
                    provider="google_drive",
                    nango_connection_id="conn-1",
                    nango_integration_id="google-drive",
                    provider_account_name="test",
                    user_id=user_id,
                    tier="pro",
                )

    @pytest.mark.asyncio
    async def test_connect_already_connected_raises(self, service, mock_session, org_id, user_id):
        existing = _make_account(org_id)
        with patch.object(service, '_repo') as mock_repo_factory:
            mock_repo = AsyncMock()
            mock_repo.count_active_by_org = AsyncMock(return_value=1)
            mock_repo.get_active_by_org_and_provider = AsyncMock(return_value=existing)
            mock_repo_factory.return_value = mock_repo

            with pytest.raises(ConnectorServiceError, match="already connected"):
                await service.connect_account(
                    session=mock_session,
                    org_id=org_id,
                    provider="google_drive",
                    nango_connection_id="conn-1",
                    nango_integration_id="google-drive",
                    provider_account_name="test",
                    user_id=user_id,
                    tier="pro",
                )


class TestDisconnectAccount:
    """Test disconnect_account()."""

    @pytest.mark.asyncio
    async def test_disconnect_success(self, service, mock_session, org_id, user_id):
        account = _make_account(org_id)
        with patch.object(service, '_repo') as mock_repo_factory:
            mock_repo = AsyncMock()
            mock_repo.get_active_by_org_and_provider = AsyncMock(return_value=account)
            mock_repo.soft_delete = AsyncMock(return_value=True)
            mock_repo_factory.return_value = mock_repo

            result = await service.disconnect_account(mock_session, org_id, "google_drive", user_id)

        assert result is True
        service._nango.delete_connection.assert_called_once()

    @pytest.mark.asyncio
    async def test_disconnect_not_found(self, service, mock_session, org_id, user_id):
        with patch.object(service, '_repo') as mock_repo_factory:
            mock_repo = AsyncMock()
            mock_repo.get_active_by_org_and_provider = AsyncMock(return_value=None)
            mock_repo_factory.return_value = mock_repo

            result = await service.disconnect_account(mock_session, org_id, "notion", user_id)

        assert result is False

    @pytest.mark.asyncio
    async def test_disconnect_nango_failure_still_disconnects(self, service, mock_session, org_id, user_id):
        account = _make_account(org_id)
        service._nango.delete_connection = AsyncMock(side_effect=NangoAPIError("Nango down"))

        with patch.object(service, '_repo') as mock_repo_factory:
            mock_repo = AsyncMock()
            mock_repo.get_active_by_org_and_provider = AsyncMock(return_value=account)
            mock_repo.soft_delete = AsyncMock(return_value=True)
            mock_repo_factory.return_value = mock_repo

            result = await service.disconnect_account(mock_session, org_id, "google_drive", user_id)

        assert result is True  # Still disconnects locally


class TestBrowse:
    """Test browse()."""

    @pytest.mark.asyncio
    async def test_browse_success(self, service, mock_session, org_id):
        account = _make_account(org_id)
        mock_provider = AsyncMock()
        mock_provider.list_items = AsyncMock(return_value=BrowseResult(
            items=[BrowseItem(id="f1", name="doc.pdf")],
        ))
        service._registry.get.return_value = mock_provider

        with patch.object(service, '_repo') as mock_repo_factory:
            mock_repo = AsyncMock()
            mock_repo.get_active_by_org_and_provider = AsyncMock(return_value=account)
            mock_repo_factory.return_value = mock_repo

            result = await service.browse(mock_session, org_id, "google_drive")

        assert len(result.items) == 1
        assert result.items[0].name == "doc.pdf"

    @pytest.mark.asyncio
    async def test_browse_not_connected_raises(self, service, mock_session, org_id):
        with patch.object(service, '_repo') as mock_repo_factory:
            mock_repo = AsyncMock()
            mock_repo.get_active_by_org_and_provider = AsyncMock(return_value=None)
            mock_repo_factory.return_value = mock_repo

            with pytest.raises(ConnectorServiceError, match="No active"):
                await service.browse(mock_session, org_id, "google_drive")


class TestImportItems:
    """Test import_items()."""

    @pytest.mark.asyncio
    async def test_import_success(self, service, mock_session, org_id, mock_cache):
        account = _make_account(org_id)
        mock_provider = AsyncMock()
        mock_provider.fetch_content = AsyncMock(return_value=FetchResult(
            item_id="f1", name="doc.pdf", text="Hello world",
        ))
        service._registry.get.return_value = mock_provider
        mock_cache.increment = AsyncMock(return_value=1)

        with patch.object(service, '_repo') as mock_repo_factory:
            mock_repo = AsyncMock()
            mock_repo.get_active_by_org_and_provider = AsyncMock(return_value=account)
            mock_repo.update_last_import = AsyncMock()
            mock_repo_factory.return_value = mock_repo

            result = await service.import_items(
                mock_session, org_id, "google_drive", ["f1"], "pro"
            )

        assert result.imported_count == 1

    @pytest.mark.asyncio
    async def test_import_quota_exceeded_raises(self, service, mock_session, org_id, mock_cache):
        mock_cache.increment = AsyncMock(return_value=501)

        with pytest.raises(ConnectorServiceError, match="limit reached"):
            await service.import_items(
                mock_session, org_id, "google_drive", ["f1"], "pro"
            )

    @pytest.mark.asyncio
    async def test_import_partial_failure(self, service, mock_session, org_id, mock_cache):
        account = _make_account(org_id)
        mock_provider = AsyncMock()
        mock_provider.fetch_content = AsyncMock(
            side_effect=[
                FetchResult(item_id="f1", name="doc1.pdf", text="ok"),
                Exception("Download failed"),
            ]
        )
        service._registry.get.return_value = mock_provider
        mock_cache.increment = AsyncMock(return_value=1)

        with patch.object(service, '_repo') as mock_repo_factory:
            mock_repo = AsyncMock()
            mock_repo.get_active_by_org_and_provider = AsyncMock(return_value=account)
            mock_repo.update_last_import = AsyncMock()
            mock_repo_factory.return_value = mock_repo

            result = await service.import_items(
                mock_session, org_id, "google_drive", ["f1", "f2"], "pro"
            )

        assert result.imported_count == 1
        assert len(result.errors) == 1
