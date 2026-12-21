"""RefPackIngestor — orchestrates fetch-chunk-embed-upsert for reference packs.

Drives the one-time ingestion pipeline: fetches data via a BaseFetcher,
chunks with RefPackChunker, embeds via the embedding provider, and upserts
into the ref_global Qdrant collection. Supports dry-run, batch sizing,
and idempotent re-ingestion (deletes existing vectors before re-upserting).

Typical usage:
    ingestor = RefPackIngestor(qdrant_client, embedding_provider)
    stats = await ingestor.ingest_pack(ICD10Fetcher(), RefPackChunker())
    # or
    stats = await ingestor.ingest_all([ICD10Fetcher(), NAICSFetcher()], RefPackChunker())
"""

import asyncio
import logging
from typing import Any
from uuid import uuid4

from qdrant_client.models import (
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
)

from app.features.agents.reference.fetchers.base import BaseFetcher
from app.features.agents.reference.chunker import RefPackChunker

logger = logging.getLogger(__name__)


class RefPackIngestor:
    """Orchestrates reference pack ingestion into Qdrant.

    Pipeline: fetch → chunk → embed → delete existing → upsert.
    Supports dry-run mode and per-pack failure isolation.

    Attributes:
        _qdrant_client: Qdrant async client.
        _embedding_provider: Provider with get_embeddings(texts) method.
        _collection_name: Target Qdrant collection.
        _batch_size: Points per upsert batch (prevents Cloud timeouts).
    """

    def __init__(
        self,
        qdrant_client: Any,
        embedding_provider: Any,
        collection_name: str = "ref_global",
        batch_size: int = 100,
    ) -> None:
        """Initialize ingestor.

        Args:
            qdrant_client: Qdrant async client.
            embedding_provider: Provider with get_embeddings(list[str]) method.
            collection_name: Qdrant collection name.
            batch_size: Max points per upsert + embed batch.
        """
        self._qdrant_client = qdrant_client
        self._embedding_provider = embedding_provider
        self._collection_name = collection_name
        self._batch_size = batch_size

    async def ingest_pack(
        self,
        fetcher: BaseFetcher,
        chunker: RefPackChunker,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Ingest one reference pack into Qdrant.

        Fetches data, chunks, embeds, deletes existing vectors with the
        same pack_name, and upserts new vectors. Idempotent — safe to re-run.

        Args:
            fetcher: Data fetcher for this pack.
            chunker: Text chunker for long records.
            dry_run: If True, fetch and chunk but skip embed/upsert.

        Returns:
            Stats dict with records_fetched, chunks_total, vectors_upserted.
        """
        pack_name = fetcher.pack_name

        # 1. Fetch
        records = await fetcher.fetch()
        logger.info(f"ref_pack_fetched pack={pack_name} records={len(records)}")

        # 2. Chunk
        chunks = []
        for record in records:
            chunks.extend(chunker.chunk(record["content"], record["metadata"]))
        logger.info(f"ref_pack_chunked pack={pack_name} chunks={len(chunks)}")

        if dry_run:
            return {
                "pack_name": pack_name,
                "records_fetched": len(records),
                "chunks_total": len(chunks),
                "vectors_upserted": 0,
                "dry_run": True,
            }

        # 3. Delete existing vectors for this pack
        await self._delete_pack(pack_name)

        # 4. Embed + upsert in batches with retry
        total_upserted = 0
        total_batches = (len(chunks) + self._batch_size - 1) // self._batch_size
        for batch_start in range(0, len(chunks), self._batch_size):
            batch = chunks[batch_start:batch_start + self._batch_size]
            texts = [c["content"] for c in batch]
            batch_num = batch_start // self._batch_size + 1

            # Retry loop for transient Qdrant/OpenAI failures
            for attempt in range(4):
                try:
                    embeddings = await self._embedding_provider.get_embeddings(texts)

                    points = []
                    for i, chunk in enumerate(batch):
                        point_id = str(uuid4())
                        payload = {
                            "content": chunk["content"],
                            **chunk["metadata"],
                        }
                        points.append(
                            PointStruct(
                                id=point_id,
                                vector=embeddings[i],
                                payload=payload,
                            )
                        )

                    await self._qdrant_client.upsert(
                        collection_name=self._collection_name,
                        points=points,
                    )
                    total_upserted += len(points)
                    break  # success
                except Exception as e:
                    if attempt < 3:
                        wait = 2 ** attempt  # 1s, 2s, 4s
                        logger.warning(
                            f"ref_pack_batch_retry pack={pack_name} "
                            f"batch={batch_num}/{total_batches} attempt={attempt + 1} "
                            f"wait={wait}s error={type(e).__name__}"
                        )
                        await asyncio.sleep(wait)
                    else:
                        raise  # re-raise after 4 attempts

            logger.info(
                f"ref_pack_upsert_progress pack={pack_name} "
                f"batch={batch_num}/{total_batches} vectors={total_upserted}"
            )

        logger.info(
            f"ref_pack_ingestion_completed pack={pack_name} "
            f"vectors={total_upserted}"
        )

        return {
            "pack_name": pack_name,
            "records_fetched": len(records),
            "chunks_total": len(chunks),
            "vectors_upserted": total_upserted,
        }

    async def ingest_all(
        self,
        fetchers: list[BaseFetcher],
        chunker: RefPackChunker,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Ingest all packs sequentially with per-pack failure isolation.

        Args:
            fetchers: List of data fetchers (one per pack).
            chunker: Shared text chunker.
            dry_run: If True, skip embed/upsert for all packs.

        Returns:
            Dict with per-pack stats and overall totals.
        """
        pack_results = []
        total_vectors = 0

        for fetcher in fetchers:
            try:
                result = await self.ingest_pack(fetcher, chunker, dry_run=dry_run)
                pack_results.append(result)
                total_vectors += result.get("vectors_upserted", 0)
            except Exception as e:
                logger.error(
                    f"ref_pack_ingestion_failed pack={fetcher.pack_name} "
                    f"error_type={type(e).__name__} error={repr(e)}"
                )
                pack_results.append({
                    "pack_name": fetcher.pack_name,
                    "error": f"{type(e).__name__}: {repr(e)}",
                    "records_fetched": 0,
                    "chunks_total": 0,
                    "vectors_upserted": 0,
                })

        return {
            "packs": pack_results,
            "total_vectors": total_vectors,
        }

    async def _delete_pack(self, pack_name: str) -> None:
        """Delete all existing vectors for a pack_name.

        Args:
            pack_name: Pack name to filter and delete.
        """
        pack_filter = Filter(
            must=[
                FieldCondition(
                    key="pack_name",
                    match=MatchValue(value=pack_name),
                )
            ]
        )
        await self._qdrant_client.delete(
            collection_name=self._collection_name,
            points_selector=FilterSelector(filter=pack_filter),
        )
        logger.info(f"ref_pack_deleted_existing pack={pack_name}")
