"""
PostgreSQL full-text search engine (BM25 replacement).

Queries document_chunks.content directly using tsvector/tsquery.
No separate index maintenance needed — data lifecycle managed by document service.

Uses ts_rank_cd (cover density ranking) with normalization flag 32.
Not true Okapi BM25, but acceptable for RRF fusion which only cares about
rank positions, not raw scores.
"""

import time
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import text

from app.platform.database.connection import AsyncSessionLocal
from app.platform.logging import get_logger
from app.business.search.engines.base import SearchEngineResult, SearchEngineMetrics

logger = get_logger(__name__)


class PostgresBM25SearchEngine:
    """
    BM25-equivalent keyword search using PostgreSQL full-text search.

    Queries document_chunks.content directly via to_tsvector/plainto_tsquery.
    GIN index on document_chunks ensures ~5-15ms query latency.

    No add_document() / remove_document() needed — data lifecycle is managed
    by the document_chunks table (insert/delete handled by DocumentService).
    """

    @property
    def engine_type(self) -> str:
        return "postgres_bm25"

    async def search(
        self,
        query: str,
        org_id: str,
        top_k: int = 10,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
        min_score: float = 0.0,
        session=None,
    ) -> Tuple[List[SearchEngineResult], SearchEngineMetrics]:
        """
        Execute keyword search using PostgreSQL full-text search.

        Args:
            query: Search query text
            org_id: Organization ID for tenant isolation
            top_k: Maximum results to return
            document_ids: Optional document ID filter
            collection_ids: Not supported (ignored)
            filters: Not supported (ignored)
            min_score: Minimum score threshold
            session: Optional async session (avoids greenlet conflicts in background tasks)
        """
        start = time.perf_counter()

        if not query or not query.strip():
            return [], SearchEngineMetrics()

        sql = text("""
            SELECT
                dc.id AS chunk_id,
                dc.document_id,
                dc.content,
                dc.chunk_index,
                dc.metadata_json,
                d.title AS document_title,
                d.file_type,
                ts_rank_cd(
                    to_tsvector('english', dc.content),
                    plainto_tsquery('english', :query),
                    32
                ) AS score
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE dc.org_id = :org_id
              AND to_tsvector('english', dc.content) @@ plainto_tsquery('english', :query)
              AND (:has_doc_ids = false OR dc.document_id = ANY(:doc_ids))
              AND dc.is_parent = false
            ORDER BY score DESC
            LIMIT :top_k
        """)

        params = {
            "query": query,
            "org_id": org_id,
            "top_k": top_k,
            "has_doc_ids": bool(document_ids),
            "doc_ids": document_ids or [],
        }

        try:
            async def _execute(sess):
                result = await sess.execute(sql, params)
                return result.fetchall()

            if session:
                rows = await _execute(session)
            else:
                async with AsyncSessionLocal() as sess:
                    rows = await _execute(sess)

            elapsed_ms = int((time.perf_counter() - start) * 1000)

            results = []
            for row in rows:
                if row.score < min_score:
                    continue
                results.append(
                    SearchEngineResult(
                        chunk_id=str(row.chunk_id),
                        document_id=str(row.document_id),
                        document_title=row.document_title or "",
                        document_type=row.file_type or "",
                        content=row.content or "",
                        chunk_index=row.chunk_index,
                        score=float(row.score),
                        bm25_score=float(row.score),
                        metadata=row.metadata_json if row.metadata_json else {},
                    )
                )

            metrics = SearchEngineMetrics(
                total_candidates=len(rows),
                filtered_count=len(rows) - len(results),
                returned_count=len(results),
                latency_ms=elapsed_ms,
            )

            logger.info(
                "postgres_bm25_search",
                query=query[:100],
                org_id=org_id,
                results=len(results),
                latency_ms=elapsed_ms,
            )

            return results, metrics

        except Exception as e:
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            logger.error(
                "postgres_bm25_search_failed",
                query=query[:100],
                org_id=org_id,
                error=str(e),
                latency_ms=elapsed_ms,
            )
            return [], SearchEngineMetrics(latency_ms=elapsed_ms)

    async def search_by_embedding(
        self,
        embedding: List[float],
        org_id: str,
        top_k: int = 10,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
        min_score: float = 0.0,
    ) -> Tuple[List[SearchEngineResult], SearchEngineMetrics]:
        """Not supported for keyword search — returns empty."""
        return [], SearchEngineMetrics()

    async def get_similar(
        self,
        chunk_id: str,
        org_id: str,
        top_k: int = 10,
        exclude_same_document: bool = True,
        min_score: float = 0.0,
    ) -> Tuple[List[SearchEngineResult], SearchEngineMetrics]:
        """Not supported for keyword search — returns empty."""
        return [], SearchEngineMetrics()

    async def health_check(self) -> bool:
        """Check if PostgreSQL FTS is available."""
        try:
            async with AsyncSessionLocal() as session:
                result = await session.execute(
                    text("SELECT ts_rank_cd(to_tsvector('english', 'test'), plainto_tsquery('english', 'test'), 32)")
                )
                result.fetchone()
            return True
        except Exception as e:
            logger.error("postgres_bm25_health_check_failed", error=str(e))
            return False

    def add_document(
        self,
        chunk_id: str,
        content: str,
        org_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """No-op — data already in document_chunks table."""
        pass

    def remove_document(self, chunk_id: str) -> None:
        """No-op — handled by document_chunks deletion."""
        pass
