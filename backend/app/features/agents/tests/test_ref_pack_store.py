"""Tests for Reference Pack Infrastructure — RefPackStore + PackRegistry.

RefPackStore queries a single ref_global Qdrant collection with pack_name
payload filter. PackRegistry maps pack names to metadata. Reference data
is global (not tenant-scoped) — ICD-10, FDA drugs, etc. are shared across orgs.
"""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from app.features.agents.reference.pack_registry import PackRegistry
from app.features.agents.reference.pack_store import RefPackStore
from app.features.agents.exceptions import RefPackNotFoundError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_qdrant_client():
    client = AsyncMock()
    client.search = AsyncMock(return_value=[
        MagicMock(
            payload={
                "content": "R05.9 - Cough, unspecified",
                "code": "R05.9",
                "category": "Respiratory",
                "pack_name": "icd10",
            },
            score=0.92,
        ),
    ])
    return client


@pytest.fixture
def mock_embedding_provider():
    provider = AsyncMock()
    provider.get_embeddings = AsyncMock(return_value=[[0.1] * 1536])
    return provider


@pytest.fixture
def pack_registry():
    registry = PackRegistry()
    registry.register("icd10", {
        "description": "ICD-10-CM Diagnosis Codes",
        "source": "CMS.gov",
        "est_vectors": 72_000,
    })
    registry.register("fda_drugs", {
        "description": "FDA Drug Labels + Interactions",
        "source": "openFDA API",
        "est_vectors": 35_000,
    })
    return registry


@pytest.fixture
def ref_pack_store(mock_qdrant_client, mock_embedding_provider, pack_registry):
    return RefPackStore(
        qdrant_client=mock_qdrant_client,
        embedding_provider=mock_embedding_provider,
        pack_registry=pack_registry,
        collection_name="ref_global",
    )


# ---------------------------------------------------------------------------
# Pack Registry
# ---------------------------------------------------------------------------

class TestPackRegistry:
    """Registry maps pack names to metadata."""

    def test_pack_registry_register_pack(self):
        registry = PackRegistry()
        registry.register("icd10", {"description": "ICD-10 codes"})
        assert "icd10" in registry.list_packs()

    def test_pack_registry_list_available_packs(self, pack_registry):
        packs = pack_registry.list_packs()
        assert "icd10" in packs
        assert "fda_drugs" in packs

    def test_pack_registry_raises_for_unknown_pack(self, pack_registry):
        with pytest.raises(RefPackNotFoundError):
            pack_registry.get("nonexistent_pack")

    def test_pack_registry_returns_pack_metadata(self, pack_registry):
        metadata = pack_registry.get("icd10")
        assert metadata["description"] == "ICD-10-CM Diagnosis Codes"
        assert metadata["source"] == "CMS.gov"


# ---------------------------------------------------------------------------
# Search (single ref_global collection with pack_name filter)
# ---------------------------------------------------------------------------

class TestSearch:
    """RefPackStore search with pack_name metadata filter."""

    @pytest.mark.asyncio
    async def test_search_queries_ref_global_collection(
        self, ref_pack_store, mock_qdrant_client
    ):
        await ref_pack_store.search("icd10", "cough", "org-1")
        mock_qdrant_client.search.assert_awaited_once()
        call_args = mock_qdrant_client.search.call_args
        collection = call_args.kwargs.get("collection_name")
        assert collection == "ref_global"

    @pytest.mark.asyncio
    async def test_search_filters_by_pack_name_metadata(
        self, ref_pack_store, mock_qdrant_client
    ):
        await ref_pack_store.search("icd10", "cough", "org-1")
        call_kwargs = mock_qdrant_client.search.call_args.kwargs
        query_filter = call_kwargs.get("query_filter")
        assert query_filter is not None

    @pytest.mark.asyncio
    async def test_search_returns_results_with_scores(
        self, ref_pack_store
    ):
        results = await ref_pack_store.search("icd10", "cough", "org-1")
        assert len(results) >= 1
        assert "content" in results[0]
        assert "score" in results[0]

    @pytest.mark.asyncio
    async def test_search_respects_top_k_parameter(
        self, ref_pack_store, mock_qdrant_client
    ):
        await ref_pack_store.search("icd10", "cough", "org-1", top_k=5)
        call_kwargs = mock_qdrant_client.search.call_args.kwargs
        assert call_kwargs.get("limit") == 5

    @pytest.mark.asyncio
    async def test_search_filters_by_min_score(
        self, ref_pack_store, mock_qdrant_client
    ):
        low_score = MagicMock(
            payload={"content": "Low relevance", "pack_name": "icd10"},
            score=0.1,
        )
        high_score = MagicMock(
            payload={"content": "High relevance", "pack_name": "icd10"},
            score=0.9,
        )
        mock_qdrant_client.search.return_value = [high_score, low_score]
        results = await ref_pack_store.search(
            "icd10", "cough", "org-1", min_score=0.5
        )
        assert all(r["score"] >= 0.5 for r in results)


# ---------------------------------------------------------------------------
# Batch search
# ---------------------------------------------------------------------------

class TestBatchSearch:
    """Concurrent batch queries."""

    @pytest.mark.asyncio
    async def test_search_batch_queries_all_concurrently(
        self, ref_pack_store, mock_qdrant_client
    ):
        await ref_pack_store.search_batch(
            "icd10", ["cough", "fever", "headache"], "org-1"
        )
        assert mock_qdrant_client.search.await_count == 3

    @pytest.mark.asyncio
    async def test_search_batch_returns_results_per_query(
        self, ref_pack_store
    ):
        results = await ref_pack_store.search_batch(
            "icd10", ["cough", "fever"], "org-1"
        )
        assert len(results) == 2
        assert isinstance(results[0], list)

    @pytest.mark.asyncio
    async def test_search_batch_handles_empty_queries(
        self, ref_pack_store, mock_qdrant_client
    ):
        results = await ref_pack_store.search_batch("icd10", [], "org-1")
        assert results == []
        mock_qdrant_client.search.assert_not_awaited()


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    """Graceful degradation on external failures."""

    @pytest.mark.asyncio
    async def test_search_handles_qdrant_timeout(
        self, ref_pack_store, mock_qdrant_client
    ):
        mock_qdrant_client.search.side_effect = asyncio.TimeoutError()
        results = await ref_pack_store.search("icd10", "cough", "org-1")
        assert results == []

    @pytest.mark.asyncio
    async def test_search_handles_embedding_failure(
        self, ref_pack_store, mock_embedding_provider
    ):
        mock_embedding_provider.get_embeddings.side_effect = Exception("Embed fail")
        results = await ref_pack_store.search("icd10", "cough", "org-1")
        assert results == []


# ---------------------------------------------------------------------------
# Tenant isolation (ref data is global, not per-org)
# ---------------------------------------------------------------------------

class TestTenantIsolation:
    """Reference data is shared across all organizations."""

    @pytest.mark.asyncio
    async def test_search_does_not_require_org_id_filter_for_global_ref_data(
        self, ref_pack_store, mock_qdrant_client
    ):
        await ref_pack_store.search("icd10", "cough", "org-1")
        call_kwargs = mock_qdrant_client.search.call_args.kwargs
        query_filter = call_kwargs.get("query_filter")
        # Filter should be on pack_name only, NOT on org_id
        filter_str = str(query_filter)
        assert "org_id" not in filter_str.lower()

    @pytest.mark.asyncio
    async def test_search_ref_data_is_shared_across_all_orgs(
        self, ref_pack_store
    ):
        results_org1 = await ref_pack_store.search("icd10", "cough", "org-1")
        results_org2 = await ref_pack_store.search("icd10", "cough", "org-2")
        # Both orgs see the same reference data
        assert len(results_org1) == len(results_org2)
