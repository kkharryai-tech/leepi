"""Registry of connector providers for ConnectorAgent dispatch."""

import logging

from app.integrations.connectors.providers.base import BaseConnectorProvider

logger = logging.getLogger(__name__)


class ConnectorToolRegistry:
    """Registry of connector providers.

    The ConnectorAgent uses this to look up providers by name.
    Providers are registered at startup based on feature flags.
    """

    def __init__(self) -> None:
        self._providers: dict[str, BaseConnectorProvider] = {}

    def register(self, provider: BaseConnectorProvider) -> None:
        """Register a provider.

        Args:
            provider: Provider instance to register.
        """
        self._providers[provider.name] = provider
        logger.info(f"connector_provider_registered provider={provider.name}")

    def get(self, name: str) -> BaseConnectorProvider:
        """Get a provider by name.

        Args:
            name: Provider name (e.g., "google_drive").

        Returns:
            The registered provider.

        Raises:
            ValueError: If the provider is not registered.
        """
        if name not in self._providers:
            raise ValueError(f"Unknown connector provider: {name}")
        return self._providers[name]

    def list_available(self) -> list[dict[str, str]]:
        """List all registered providers with metadata.

        Returns:
            List of dicts with name, display_name, icon, description.
        """
        return [
            {
                "name": p.name,
                "display_name": p.display_name,
                "icon": p.icon,
                "description": p.description,
                "supports_send": p.supports_send,
            }
            for p in self._providers.values()
        ]

    def has(self, name: str) -> bool:
        """Check if a provider is registered.

        Args:
            name: Provider name to check.

        Returns:
            True if registered.
        """
        return name in self._providers

    @property
    def count(self) -> int:
        """Number of registered providers."""
        return len(self._providers)
