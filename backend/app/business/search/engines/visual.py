"""Visual search engine using ColPali for layout-aware document retrieval.

Wraps ModalVisualClient (query + page embedding via Modal GPU) and
QdrantVisualStore (MaxSim search). Returns SearchEngineResult objects
compatible with HybridSearchEngine RRF fusion.
"""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

from app.business.search.engines.base import SearchEngineResult, SearchEngineMetrics
from app.platform.visual.modal_client import VisualServiceError
from app.platform.visual.qdrant_visual import QdrantVisualStore

logger = logging.getLogger(__name__)


class VisualSearchEngine:
    """Search engine using ColPali visual embeddings and MaxSim scoring.

    Args:
        client: Client implementing embed_query() (ModalVisualClient).
        store: QdrantVisualStore for MaxSim search.
    """

    def __init__(self, client: Any, store: QdrantVisualStore):
        self._client = client
        self._store = store

    @property
    def engine_type(self) -> str:
        """Return the type of this search engine."""
        return "visual"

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
        """Execute a visual search using ColPali MaxSim scoring.

        Args:
            query: The search query text.
            org_id: Organization ID for tenant isolation.
            top_k: Maximum number of results to return.
            document_ids: Optional list of document IDs to scope the search.
            collection_ids: Ignored (visual search doesn't use collections).
            filters: Ignored (visual search filters by org_id and document_ids only).
            min_score: Minimum score threshold.
            session: Ignored (visual search doesn't use DB sessions).

        Returns:
            Tuple of (results list, search metrics).
        """
        start_time = time.perf_counter()

        try:
            # 1. Embed query via visual service
            query_response = await self._client.embed_query(query)
            query_vectors = query_response["vectors"]

            # 2. MaxSim search in Qdrant (sync client, run in thread)
            maxsim_results = await asyncio.to_thread(
                self._store.search_maxsim,
                query_vectors=query_vectors,
                org_id=org_id,
                top_k=top_k,
                document_ids=document_ids,
            )

            # 3. Convert to SearchEngineResult
            results = []
            for doc_result in maxsim_results:
                if doc_result["score"] < min_score:
                    continue
                results.append(
                    SearchEngineResult(
                        chunk_id=f"visual_{doc_result['document_id']}",
                        document_id=doc_result["document_id"],
                        score=doc_result["score"],
                        visual_score=doc_result["score"],
                        metadata={
                            "search_type": "visual",
                            "page_numbers": doc_result.get("page_numbers", []),
                        },
                    )
                )

            latency_ms = int((time.perf_counter() - start_time) * 1000)
            metrics = SearchEngineMetrics(
                total_candidates=len(maxsim_results),
                filtered_count=len(maxsim_results) - len(results),
                returned_count=len(results),
                latency_ms=latency_ms,
            )

            logger.info(
                f"visual_search_completed query_len={len(query)} "
                f"results={len(results)} latency_ms={latency_ms}"
            )

            return results, metrics

        except VisualServiceError as e:
            latency_ms = int((time.perf_counter() - start_time) * 1000)
            logger.warning(f"visual_search_failed error={e} latency_ms={latency_ms}")
            return [], SearchEngineMetrics(
                total_candidates=0,
                filtered_count=0,
                returned_count=0,
                latency_ms=latency_ms,
            )
        except Exception as e:
            latency_ms = int((time.perf_counter() - start_time) * 1000)
            logger.error(f"visual_search_unexpected_error error={e} latency_ms={latency_ms}")
            return [], SearchEngineMetrics(
                total_candidates=0,
                filtered_count=0,
                returned_count=0,
                latency_ms=latency_ms,
            )

    async def health_check(self) -> bool:
        """Check if the visual search engine is healthy."""
        try:
            resp = await self._client.health()
            return resp.get("status") == "ok"
        except Exception:
            return False
