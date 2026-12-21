"""Tests for ConnectorToolRegistry."""

import pytest
from unittest.mock import MagicMock

from app.integrations.connectors.tool_registry import ConnectorToolRegistry
from app.integrations.connectors.providers.base import BaseConnectorProvider


def _make_mock_provider(name: str, display_name: str) -> BaseConnectorProvider:
    """Create a mock provider for testing."""
    provider = MagicMock(spec=BaseConnectorProvider)
    provider.name = name
    provider.display_name = display_name
    provider.icon = f"icon_{name}"
    provider.description = f"Test {display_name}"
    provider.supports_send = False
    return provider


class TestConnectorToolRegistry:
    """Test ConnectorToolRegistry."""

    def test_register_and_get(self):
        registry = ConnectorToolRegistry()
        provider = _make_mock_provider("google_drive", "Google Drive")
        registry.register(provider)

        result = registry.get("google_drive")
        assert result is provider

    def test_get_unknown_raises(self):
        registry = ConnectorToolRegistry()
        with pytest.raises(ValueError, match="Unknown connector provider: unknown"):
            registry.get("unknown")

    def test_register_multiple_providers(self):
        registry = ConnectorToolRegistry()
        gdrive = _make_mock_provider("google_drive", "Google Drive")
        notion = _make_mock_provider("notion", "Notion")
        slack = _make_mock_provider("slack", "Slack")

        registry.register(gdrive)
        registry.register(notion)
        registry.register(slack)

        assert registry.get("google_drive") is gdrive
        assert registry.get("notion") is notion
        assert registry.get("slack") is slack

    def test_list_available(self):
        registry = ConnectorToolRegistry()
        gdrive = _make_mock_provider("google_drive", "Google Drive")
        notion = _make_mock_provider("notion", "Notion")
        registry.register(gdrive)
        registry.register(notion)

        available = registry.list_available()
        assert len(available) == 2
        names = {p["name"] for p in available}
        assert names == {"google_drive", "notion"}

    def test_list_available_empty(self):
        registry = ConnectorToolRegistry()
        assert registry.list_available() == []

    def test_has_provider(self):
        registry = ConnectorToolRegistry()
        provider = _make_mock_provider("google_drive", "Google Drive")
        registry.register(provider)

        assert registry.has("google_drive") is True
        assert registry.has("notion") is False

    def test_count(self):
        registry = ConnectorToolRegistry()
        assert registry.count == 0

        registry.register(_make_mock_provider("google_drive", "Google Drive"))
        assert registry.count == 1

        registry.register(_make_mock_provider("notion", "Notion"))
        assert registry.count == 2

    def test_register_overwrites_existing(self):
        registry = ConnectorToolRegistry()
        provider_v1 = _make_mock_provider("google_drive", "Google Drive v1")
        provider_v2 = _make_mock_provider("google_drive", "Google Drive v2")

        registry.register(provider_v1)
        registry.register(provider_v2)

        assert registry.get("google_drive") is provider_v2
        assert registry.count == 1
