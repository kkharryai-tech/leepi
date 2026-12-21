"""Tests for connector REST API endpoints."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.integrations.connectors.router import (
    _get_service,
    _require_connectors_enabled,
)
from app.integrations.connectors.service import ConnectorService, ConnectorServiceError
from app.integrations.connectors.schemas import (
    ConnectedAccountResponse,
    ProviderInfo,
    BrowseResult,
    ImportResult,
    ConnectorQuotaInfo,
)


class TestRequireConnectorsEnabled:
    """Test the feature flag check."""

    def test_raises_404_when_disabled(self):
        with patch("app.integrations.connectors.router.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(enable_connectors=False)
            from fastapi import HTTPException
            with pytest.raises(HTTPException) as exc_info:
                _require_connectors_enabled()
            assert exc_info.value.status_code == 404

    def test_passes_when_enabled(self):
        with patch("app.integrations.connectors.router.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(enable_connectors=True)
            _require_connectors_enabled()  # Should not raise


class TestGetService:
    """Test the service singleton getter."""

    def test_raises_503_when_not_initialized(self):
        import app.integrations.connectors.router as router_mod
        original = router_mod._connector_service
        router_mod._connector_service = None

        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            _get_service()
        assert exc_info.value.status_code == 503

        router_mod._connector_service = original

    def test_returns_service_when_initialized(self):
        import app.integrations.connectors.router as router_mod
        mock_service = MagicMock(spec=ConnectorService)
        original = router_mod._connector_service
        router_mod._connector_service = mock_service

        result = _get_service()
        assert result is mock_service

        router_mod._connector_service = original


class TestInitConnectorService:
    """Test init_connector_service()."""

    def test_sets_module_level_service(self):
        import app.integrations.connectors.router as router_mod
        from app.integrations.connectors.router import init_connector_service

        original = router_mod._connector_service
        mock_service = MagicMock(spec=ConnectorService)
        init_connector_service(mock_service)

        assert router_mod._connector_service is mock_service

        router_mod._connector_service = original
