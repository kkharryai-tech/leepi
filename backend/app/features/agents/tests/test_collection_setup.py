"""Tests for ref_global Qdrant collection setup.

Verifies ensure_ref_global_collection() creates the collection with correct
vector config (1536d, COSINE) and pack_name KEYWORD payload index,
and is idempotent on subsequent calls.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture
def mock_qdrant_client():
    """Mock Qdrant async client."""
    client = AsyncMock()
    # Default: collection does NOT exist yet
    client.get_collections = AsyncMock(
        return_value=MagicMock(collections=[])
    )
    client.create_collection = AsyncMock()
    client.create_payload_index = AsyncMock()
    return client


@pytest.fixture
def mock_qdrant_client_existing():
    """Mock Qdrant client where ref_global already exists."""
    client = AsyncMock()
    existing = MagicMock()
    existing.name = "ref_global"
    client.get_collections = AsyncMock(
        return_value=MagicMock(collections=[existing])
    )
    client.create_collection = AsyncMock()
    client.create_payload_index = AsyncMock()
    return client


class TestEnsureRefGlobalCollection:
    """ensure_ref_global_collection() creates and configures the collection."""

    @pytest.mark.asyncio
    async def test_creates_collection_when_not_exists(self, mock_qdrant_client):
        """Creates ref_global collection if it doesn't exist."""
        from app.features.agents.reference.collection_setup import (
            ensure_ref_global_collection,
        )

        await ensure_ref_global_collection(mock_qdrant_client)
        mock_qdrant_client.create_collection.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_creates_collection_with_cosine_distance_and_1536_dims(
        self, mock_qdrant_client
    ):
        """Collection uses COSINE distance and 1536 vector dimensions."""
        from app.features.agents.reference.collection_setup import (
            ensure_ref_global_collection,
        )
        from qdrant_client.models import Distance

        await ensure_ref_global_collection(mock_qdrant_client)
        call_kwargs = mock_qdrant_client.create_collection.call_args.kwargs
        vectors_config = call_kwargs["vectors_config"]
        assert vectors_config.size == 1536
        assert vectors_config.distance == Distance.COSINE

    @pytest.mark.asyncio
    async def test_creates_pack_name_keyword_index(self, mock_qdrant_client):
        """Creates pack_name KEYWORD payload index for filtering."""
        from app.features.agents.reference.collection_setup import (
            ensure_ref_global_collection,
        )
        from qdrant_client.models import PayloadSchemaType

        await ensure_ref_global_collection(mock_qdrant_client)
        mock_qdrant_client.create_payload_index.assert_awaited_once()
        call_kwargs = mock_qdrant_client.create_payload_index.call_args.kwargs
        assert call_kwargs["field_name"] == "pack_name"
        assert call_kwargs["field_schema"] == PayloadSchemaType.KEYWORD

    @pytest.mark.asyncio
    async def test_idempotent_skips_if_collection_exists(
        self, mock_qdrant_client_existing
    ):
        """Does not create collection if it already exists."""
        from app.features.agents.reference.collection_setup import (
            ensure_ref_global_collection,
        )

        await ensure_ref_global_collection(mock_qdrant_client_existing)
        mock_qdrant_client_existing.create_collection.assert_not_awaited()
        mock_qdrant_client_existing.create_payload_index.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_uses_custom_collection_name(self, mock_qdrant_client):
        """Accepts custom collection name."""
        from app.features.agents.reference.collection_setup import (
            ensure_ref_global_collection,
        )

        await ensure_ref_global_collection(
            mock_qdrant_client, collection_name="custom_ref"
        )
        call_kwargs = mock_qdrant_client.create_collection.call_args.kwargs
        assert call_kwargs["collection_name"] == "custom_ref"

    @pytest.mark.asyncio
    async def test_uses_custom_vector_size(self, mock_qdrant_client):
        """Accepts custom vector size."""
        from app.features.agents.reference.collection_setup import (
            ensure_ref_global_collection,
        )

        await ensure_ref_global_collection(
            mock_qdrant_client, vector_size=768
        )
        call_kwargs = mock_qdrant_client.create_collection.call_args.kwargs
        assert call_kwargs["vectors_config"].size == 768
