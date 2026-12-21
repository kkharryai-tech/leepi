"""Tests for BaseFetcher ABC.

Verifies the abstract base class contract: fetch() returns list of dicts
with 'content' and 'metadata' keys, pack_name property works, and
concrete subclasses must implement fetch().
"""

import pytest
from unittest.mock import AsyncMock

from app.features.agents.reference.fetchers.base import BaseFetcher


class ConcreteFetcher(BaseFetcher):
    """Minimal concrete implementation for testing."""

    async def fetch(self) -> list[dict]:
        return [
            {"content": "Test content", "metadata": {"pack_name": self.pack_name, "code": "T01"}},
        ]


class TestBaseFetcherContract:
    """BaseFetcher ABC contract."""

    def test_pack_name_property_returns_constructor_value(self):
        """pack_name property returns the name passed to constructor."""
        fetcher = ConcreteFetcher("icd10")
        assert fetcher.pack_name == "icd10"

    def test_pack_name_property_different_values(self):
        """pack_name works with any string value."""
        fetcher = ConcreteFetcher("fda_drugs")
        assert fetcher.pack_name == "fda_drugs"

    @pytest.mark.asyncio
    async def test_fetch_returns_list_of_dicts(self):
        """fetch() returns a list of dicts."""
        fetcher = ConcreteFetcher("icd10")
        result = await fetcher.fetch()
        assert isinstance(result, list)
        assert all(isinstance(item, dict) for item in result)

    @pytest.mark.asyncio
    async def test_fetch_results_have_content_key(self):
        """Each result dict has a 'content' key with non-empty string."""
        fetcher = ConcreteFetcher("icd10")
        result = await fetcher.fetch()
        for item in result:
            assert "content" in item
            assert isinstance(item["content"], str)
            assert len(item["content"]) > 0

    @pytest.mark.asyncio
    async def test_fetch_results_have_metadata_key(self):
        """Each result dict has a 'metadata' key with dict value."""
        fetcher = ConcreteFetcher("icd10")
        result = await fetcher.fetch()
        for item in result:
            assert "metadata" in item
            assert isinstance(item["metadata"], dict)

    @pytest.mark.asyncio
    async def test_fetch_metadata_includes_pack_name(self):
        """Each result's metadata includes pack_name matching the fetcher."""
        fetcher = ConcreteFetcher("icd10")
        result = await fetcher.fetch()
        for item in result:
            assert item["metadata"]["pack_name"] == "icd10"

    def test_cannot_instantiate_abstract_class_directly(self):
        """Cannot instantiate BaseFetcher without implementing fetch()."""
        with pytest.raises(TypeError):
            BaseFetcher("test")
