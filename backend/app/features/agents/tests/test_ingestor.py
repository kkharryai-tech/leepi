"""Tests for RefPackIngestor — orchestrates fetch-chunk-embed-upsert pipeline.

Verifies correct call order, batch sizing, idempotent re-ingestion,
dry-run mode, and graceful degradation on per-pack failures.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

from app.features.agents.reference.fetchers.base import BaseFetcher
from app.features.agents.reference.chunker import RefPackChunker
from app.features.agents.reference.ingestor import RefPackIngestor


class FakeFetcher(BaseFetcher):
    """Fake fetcher returning 5 records."""

    def __init__(self, pack_name: str = "test_pack", records: list = None):
        super().__init__(pack_name)
        self._records = records or [
            {"content": f"Record {i}", "metadata": {"pack_name": pack_name, "idx": i}}
            for i in range(5)
        ]

    async def fetch(self) -> list[dict]:
        return self._records


class FailingFetcher(BaseFetcher):
    """Fetcher that always raises an error."""

    async def fetch(self) -> list[dict]:
        raise Exception("Fetch failed")


@pytest.fixture
def mock_qdrant_client():
    client = AsyncMock()
    client.delete = AsyncMock()
    client.upsert = AsyncMock()
    client.count = AsyncMock(return_value=MagicMock(count=5))
    return client


@pytest.fixture
def mock_embedding_provider():
    provider = AsyncMock()
    # Return 1536-dim vectors for each text
    provider.get_embeddings = AsyncMock(
        side_effect=lambda texts: [[0.1] * 1536 for _ in texts]
    )
    return provider


@pytest.fixture
def chunker():
    return RefPackChunker(chunk_size=500, chunk_overlap=50)


@pytest.fixture
def ingestor(mock_qdrant_client, mock_embedding_provider):
    return RefPackIngestor(
        qdrant_client=mock_qdrant_client,
        embedding_provider=mock_embedding_provider,
        collection_name="ref_global",
        batch_size=3,
    )


class TestIngestPack:
    """RefPackIngestor.ingest_pack() fetch-chunk-embed-upsert pipeline."""

    @pytest.mark.asyncio
    async def test_ingest_pack_calls_fetcher(self, ingestor, chunker):
        """ingest_pack calls the fetcher's fetch() method."""
        fetcher = FakeFetcher()
        result = await ingestor.ingest_pack(fetcher, chunker)
        assert result["records_fetched"] == 5

    @pytest.mark.asyncio
    async def test_ingest_pack_embeds_all_chunks(
        self, ingestor, chunker, mock_embedding_provider
    ):
        """All chunks are embedded via the embedding provider."""
        fetcher = FakeFetcher()
        await ingestor.ingest_pack(fetcher, chunker)
        # 5 records, no chunking needed (short text)
        total_embedded = sum(
            len(call.args[0]) for call in mock_embedding_provider.get_embeddings.call_args_list
        )
        assert total_embedded == 5

    @pytest.mark.asyncio
    async def test_ingest_pack_upserts_to_qdrant(
        self, ingestor, chunker, mock_qdrant_client
    ):
        """All vectors are upserted to Qdrant."""
        fetcher = FakeFetcher()
        await ingestor.ingest_pack(fetcher, chunker)
        assert mock_qdrant_client.upsert.await_count > 0

    @pytest.mark.asyncio
    async def test_ingest_pack_deletes_existing_before_upsert(
        self, ingestor, chunker, mock_qdrant_client
    ):
        """Deletes existing vectors with matching pack_name before upserting."""
        fetcher = FakeFetcher()
        await ingestor.ingest_pack(fetcher, chunker)
        mock_qdrant_client.delete.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_ingest_pack_batches_upserts(
        self, ingestor, chunker, mock_qdrant_client
    ):
        """Upserts are batched (batch_size=3, 5 records = 2 batches)."""
        fetcher = FakeFetcher()
        await ingestor.ingest_pack(fetcher, chunker)
        # 5 records with batch_size=3 = 2 upsert calls
        assert mock_qdrant_client.upsert.await_count == 2

    @pytest.mark.asyncio
    async def test_ingest_pack_returns_stats(self, ingestor, chunker):
        """Returns stats dict with record counts."""
        fetcher = FakeFetcher()
        result = await ingestor.ingest_pack(fetcher, chunker)
        assert "pack_name" in result
        assert "records_fetched" in result
        assert "chunks_total" in result
        assert "vectors_upserted" in result
        assert result["pack_name"] == "test_pack"

    @pytest.mark.asyncio
    async def test_ingest_pack_dry_run_skips_upsert(
        self, ingestor, chunker, mock_qdrant_client
    ):
        """Dry run fetches and chunks but does NOT embed or upsert."""
        fetcher = FakeFetcher()
        result = await ingestor.ingest_pack(fetcher, chunker, dry_run=True)
        mock_qdrant_client.upsert.assert_not_awaited()
        mock_qdrant_client.delete.assert_not_awaited()
        assert result["dry_run"] is True
        assert result["records_fetched"] == 5


class TestIngestAll:
    """RefPackIngestor.ingest_all() runs all packs sequentially."""

    @pytest.mark.asyncio
    async def test_ingest_all_processes_multiple_packs(self, ingestor, chunker):
        """ingest_all processes each fetcher sequentially."""
        fetchers = [FakeFetcher("pack_a"), FakeFetcher("pack_b")]
        result = await ingestor.ingest_all(fetchers, chunker)
        assert len(result["packs"]) == 2
        assert result["packs"][0]["pack_name"] == "pack_a"
        assert result["packs"][1]["pack_name"] == "pack_b"

    @pytest.mark.asyncio
    async def test_ingest_all_continues_on_pack_failure(self, ingestor, chunker):
        """If one pack fails, the rest still get processed."""
        fetchers = [FailingFetcher("bad"), FakeFetcher("good")]
        result = await ingestor.ingest_all(fetchers, chunker)
        assert len(result["packs"]) == 2
        assert result["packs"][0].get("error") is not None
        assert result["packs"][1]["vectors_upserted"] == 5

    @pytest.mark.asyncio
    async def test_ingest_all_returns_total_stats(self, ingestor, chunker):
        """ingest_all returns overall totals."""
        fetchers = [FakeFetcher("pack_a"), FakeFetcher("pack_b")]
        result = await ingestor.ingest_all(fetchers, chunker)
        assert result["total_vectors"] == 10
