"""End-to-end integration tests for reference pack pipeline.

Tests the full flow: fetcher → chunker → ingestor → RefPackStore search.
Uses mocked Qdrant and embedding provider to verify the pipeline wiring
without requiring live external services.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.features.agents.reference.fetchers.base import BaseFetcher
from app.features.agents.reference.chunker import RefPackChunker
from app.features.agents.reference.ingestor import RefPackIngestor
from app.features.agents.reference.pack_store import RefPackStore
from app.features.agents.reference.pack_registry import PackRegistry
from app.features.agents.core.cross_referencer import CrossReferencerAgent
from app.features.agents.reference.collection_setup import ensure_ref_global_collection


class FakeICD10Fetcher(BaseFetcher):
    """Fake ICD-10 fetcher with realistic sample data."""

    async def fetch(self) -> list[dict]:
        return [
            {
                "content": "R05.9 - Cough, unspecified",
                "metadata": {"pack_name": "icd10", "code": "R05.9", "category": "R05"},
            },
            {
                "content": "E11.9 - Type 2 diabetes mellitus without complications",
                "metadata": {"pack_name": "icd10", "code": "E11.9", "category": "E11"},
            },
            {
                "content": "J06.9 - Acute upper respiratory infection, unspecified",
                "metadata": {"pack_name": "icd10", "code": "J06.9", "category": "J06"},
            },
        ]


@pytest.fixture
def mock_qdrant_client():
    """Mock Qdrant client that tracks upserted points for search."""
    client = AsyncMock()
    upserted_points = []

    async def mock_upsert(collection_name, points):
        upserted_points.extend(points)

    async def mock_search(collection_name, query_vector, query_filter, limit):
        # Return stored points as mock search results
        results = []
        for point in upserted_points:
            result = MagicMock()
            result.payload = point.payload
            result.score = 0.85
            results.append(result)
        return results[:limit]

    client.upsert = AsyncMock(side_effect=mock_upsert)
    client.search = AsyncMock(side_effect=mock_search)
    client.delete = AsyncMock()
    client.get_collections = AsyncMock(
        return_value=MagicMock(collections=[])
    )
    client.create_collection = AsyncMock()
    client.create_payload_index = AsyncMock()
    client.count = AsyncMock(return_value=MagicMock(count=3))
    client._upserted_points = upserted_points
    return client


@pytest.fixture
def mock_embedding_provider():
    """Mock embedding provider returning deterministic 1536-dim vectors."""
    provider = AsyncMock()
    provider.get_embeddings = AsyncMock(
        side_effect=lambda texts: [[0.1] * 1536 for _ in texts]
    )
    return provider


class TestFullPipelineE2E:
    """Full pipeline: fetch → chunk → embed → upsert → search."""

    @pytest.mark.asyncio
    async def test_collection_created_before_ingestion(
        self, mock_qdrant_client
    ):
        """ensure_ref_global_collection creates the collection."""
        await ensure_ref_global_collection(mock_qdrant_client)
        mock_qdrant_client.create_collection.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_ingested_data_searchable_via_ref_pack_store(
        self, mock_qdrant_client, mock_embedding_provider
    ):
        """Data ingested by ingestor is findable via RefPackStore.search()."""
        # Ingest
        ingestor = RefPackIngestor(
            mock_qdrant_client, mock_embedding_provider, "ref_global", batch_size=10
        )
        fetcher = FakeICD10Fetcher("icd10")
        chunker = RefPackChunker()
        await ingestor.ingest_pack(fetcher, chunker)

        # Verify data was upserted
        assert len(mock_qdrant_client._upserted_points) == 3

        # Search via RefPackStore
        registry = PackRegistry()
        registry.register("icd10", {"description": "ICD-10 codes"})
        store = RefPackStore(
            mock_qdrant_client, mock_embedding_provider, registry, "ref_global"
        )
        results = await store.search("icd10", "cough", "org-1")
        assert len(results) > 0
        assert results[0]["score"] >= 0.5

    @pytest.mark.asyncio
    async def test_cross_referencer_returns_matches_after_ingestion(
        self, mock_qdrant_client, mock_embedding_provider
    ):
        """A3 CrossReferencerAgent gets real matches after pack ingestion."""
        # Ingest
        ingestor = RefPackIngestor(
            mock_qdrant_client, mock_embedding_provider, "ref_global", batch_size=10
        )
        fetcher = FakeICD10Fetcher("icd10")
        chunker = RefPackChunker()
        await ingestor.ingest_pack(fetcher, chunker)

        # Build RefPackStore
        registry = PackRegistry()
        registry.register("icd10", {"description": "ICD-10 codes"})
        store = RefPackStore(
            mock_qdrant_client, mock_embedding_provider, registry, "ref_global"
        )

        # Run cross_referencer
        agent = CrossReferencerAgent(
            ref_pack_store=store,
            llm_provider=AsyncMock(),
            circuit_breaker=MagicMock(is_open=False, should_allow_request=MagicMock(return_value=True)),
        )
        config = {
            "pack_name": "icd10",
            "entity_key": "findings",
            "entity_field": "description",
        }
        state = {
            "findings": [
                {"description": "cough"},
                {"description": "diabetes"},
            ]
        }
        result = await agent.execute(config, state, "org-1")
        assert "matches" in result
        assert len(result["matches"]) == 2

    @pytest.mark.asyncio
    async def test_batch_search_returns_per_query_results(
        self, mock_qdrant_client, mock_embedding_provider
    ):
        """RefPackStore.search_batch returns a result list per query."""
        # Ingest
        ingestor = RefPackIngestor(
            mock_qdrant_client, mock_embedding_provider, "ref_global", batch_size=10
        )
        fetcher = FakeICD10Fetcher("icd10")
        chunker = RefPackChunker()
        await ingestor.ingest_pack(fetcher, chunker)

        # Batch search
        registry = PackRegistry()
        registry.register("icd10", {"description": "ICD-10 codes"})
        store = RefPackStore(
            mock_qdrant_client, mock_embedding_provider, registry, "ref_global"
        )
        results = await store.search_batch("icd10", ["cough", "fever"], "org-1")
        assert len(results) == 2
        assert isinstance(results[0], list)
        assert isinstance(results[1], list)

    @pytest.mark.asyncio
    async def test_empty_query_returns_empty_matches(
        self, mock_qdrant_client, mock_embedding_provider
    ):
        """Cross-referencer returns empty matches for empty entity list."""
        registry = PackRegistry()
        registry.register("icd10", {"description": "ICD-10 codes"})
        store = RefPackStore(
            mock_qdrant_client, mock_embedding_provider, registry, "ref_global"
        )
        agent = CrossReferencerAgent(
            ref_pack_store=store,
            llm_provider=AsyncMock(),
            circuit_breaker=MagicMock(is_open=False, should_allow_request=MagicMock(return_value=True)),
        )
        result = await agent.execute(
            {"pack_name": "icd10", "entity_key": "findings", "entity_field": "description"},
            {"findings": []},
            "org-1",
        )
        assert result == {"matches": []}

    @pytest.mark.asyncio
    async def test_ingestor_idempotent_deletes_before_reinsert(
        self, mock_qdrant_client, mock_embedding_provider
    ):
        """Re-running ingest_pack deletes old vectors first."""
        ingestor = RefPackIngestor(
            mock_qdrant_client, mock_embedding_provider, "ref_global", batch_size=10
        )
        fetcher = FakeICD10Fetcher("icd10")
        chunker = RefPackChunker()

        # Ingest twice
        await ingestor.ingest_pack(fetcher, chunker)
        await ingestor.ingest_pack(fetcher, chunker)

        # Delete should be called twice (once per ingestion)
        assert mock_qdrant_client.delete.await_count == 2

    @pytest.mark.asyncio
    async def test_dry_run_does_not_upsert_or_embed(
        self, mock_qdrant_client, mock_embedding_provider
    ):
        """Dry run does not call embed or upsert."""
        ingestor = RefPackIngestor(
            mock_qdrant_client, mock_embedding_provider, "ref_global", batch_size=10
        )
        fetcher = FakeICD10Fetcher("icd10")
        chunker = RefPackChunker()

        result = await ingestor.ingest_pack(fetcher, chunker, dry_run=True)
        assert result["dry_run"] is True
        assert result["records_fetched"] == 3
        mock_qdrant_client.upsert.assert_not_awaited()
        mock_embedding_provider.get_embeddings.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_upserted_points_have_correct_payload_structure(
        self, mock_qdrant_client, mock_embedding_provider
    ):
        """Upserted points have content + pack_name + metadata in payload."""
        ingestor = RefPackIngestor(
            mock_qdrant_client, mock_embedding_provider, "ref_global", batch_size=10
        )
        fetcher = FakeICD10Fetcher("icd10")
        chunker = RefPackChunker()
        await ingestor.ingest_pack(fetcher, chunker)

        points = mock_qdrant_client._upserted_points
        assert len(points) == 3
        for point in points:
            assert "content" in point.payload
            assert point.payload["pack_name"] == "icd10"
            assert "code" in point.payload
            assert "category" in point.payload
