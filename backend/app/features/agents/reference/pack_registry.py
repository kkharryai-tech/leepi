"""PackRegistry — maps reference pack names to metadata.

All reference packs share a single ref_global Qdrant collection.
The registry tracks pack metadata (description, source, estimated size)
but does NOT manage collection mapping — all packs use the same collection.

Typical usage:
    registry = PackRegistry()
    registry.register("icd10", {"description": "ICD-10-CM Codes", "source": "CMS.gov"})
    metadata = registry.get("icd10")
"""

from typing import Any

from app.features.agents.exceptions import RefPackNotFoundError


class PackRegistry:
    """Maps reference pack names to their metadata.

    Provides registration, lookup, and listing of available reference packs.
    Does not manage Qdrant collections — all packs share ref_global.

    Attributes:
        _packs: Dict mapping pack name to metadata dict.
    """

    def __init__(self) -> None:
        """Initialize empty registry."""
        self._packs: dict[str, dict[str, Any]] = {}

    def register(self, name: str, metadata: dict[str, Any]) -> None:
        """Register a reference pack with its metadata.

        Args:
            name: Pack name (e.g., "icd10", "fda_drugs").
            metadata: Metadata dict with description, source, etc.
        """
        self._packs[name] = metadata

    def get(self, name: str) -> dict[str, Any]:
        """Get metadata for a registered pack.

        Args:
            name: Pack name to look up.

        Returns:
            Metadata dict for the pack.

        Raises:
            RefPackNotFoundError: If pack name is not registered.
        """
        if name not in self._packs:
            raise RefPackNotFoundError(f"Reference pack '{name}' not found")
        return self._packs[name]

    def list_packs(self) -> list[str]:
        """List all registered pack names.

        Returns:
            List of registered pack name strings.
        """
        return list(self._packs.keys())
