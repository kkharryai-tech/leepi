"""
BM25 keyword search engine implementation.

Uses the BM25 algorithm for traditional keyword-based search
with TF-IDF weighting.
"""

import re
import time
from typing import Optional, List, Dict, Any, Tuple, Set
from collections import defaultdict

from app.platform.logging import get_logger
from app.business.search.engines.base import (
    ISearchEngine,
    SearchEngineResult,
    SearchEngineMetrics,
)
from app.business.search.exceptions import SearchIndexError

logger = get_logger(__name__)


class BM25Index:
    """
    In-memory BM25 index for keyword search.

    Implements the Okapi BM25 ranking function for efficient
    keyword-based document retrieval.
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        """
        Initialize BM25 index.

        Args:
            k1: Term frequency saturation parameter (default 1.5)
            b: Document length normalization parameter (default 0.75)
        """
        self.k1 = k1
        self.b = b

        # Index structures
        self._documents: Dict[str, Dict[str, Any]] = {}  # chunk_id -> document data
        self._term_frequencies: Dict[str, Dict[str, int]] = {}  # chunk_id -> {term: count}
        self._document_frequencies: Dict[str, int] = defaultdict(int)  # term -> doc count
        self._document_lengths: Dict[str, int] = {}  # chunk_id -> word count
        self._avg_document_length: float = 0.0
        self._total_documents: int = 0

        # Organization-scoped indices
        self._org_documents: Dict[str, Set[str]] = defaultdict(set)  # org_id -> chunk_ids

    def add_document(
        self,
        chunk_id: str,
        content: str,
        org_id: str,
        metadata: Dict[str, Any],
    ) -> None:
        """
        Add a document to the index.

        Args:
            chunk_id: Unique chunk identifier
            content: Document content to index
            org_id: Organization ID for scoping
            metadata: Document metadata
        """
        # Tokenize content
        tokens = self._tokenize(content)

        # Calculate term frequencies
        term_freq: Dict[str, int] = defaultdict(int)
        for token in tokens:
            term_freq[token] += 1

        # Update document frequencies (only for new terms)
        existing_terms = set(self._term_frequencies.get(chunk_id, {}).keys())
        new_terms = set(term_freq.keys())

        for term in new_terms - existing_terms:
            self._document_frequencies[term] += 1
        for term in existing_terms - new_terms:
            self._document_frequencies[term] -= 1

        # Store document data
        self._documents[chunk_id] = {
            "content": content,
            "org_id": org_id,
            "metadata": metadata,
        }
        self._term_frequencies[chunk_id] = dict(term_freq)
        self._document_lengths[chunk_id] = len(tokens)
        self._org_documents[org_id].add(chunk_id)

        # Update statistics
        self._total_documents = len(self._documents)
        self._avg_document_length = (
            sum(self._document_lengths.values()) / self._total_documents
            if self._total_documents > 0
            else 0.0
        )

    def remove_document(self, chunk_id: str) -> bool:
        """
        Remove a document from the index.

        Args:
            chunk_id: Chunk ID to remove

        Returns:
            True if document was found and removed
        """
        if chunk_id not in self._documents:
            return False

        doc = self._documents[chunk_id]
        org_id = doc["org_id"]

        # Update document frequencies
        for term in self._term_frequencies.get(chunk_id, {}):
            self._document_frequencies[term] -= 1
            if self._document_frequencies[term] <= 0:
                del self._document_frequencies[term]

        # Remove from all indices
        del self._documents[chunk_id]
        del self._term_frequencies[chunk_id]
        del self._document_lengths[chunk_id]
        self._org_documents[org_id].discard(chunk_id)

        # Update statistics
        self._total_documents = len(self._documents)
        self._avg_document_length = (
            sum(self._document_lengths.values()) / self._total_documents
            if self._total_documents > 0
            else 0.0
        )

        return True

    def search(
        self,
        query: str,
        org_id: str,
        top_k: int = 10,
        document_ids: Optional[List[str]] = None,
        min_score: float = 0.0,
    ) -> List[Tuple[str, float]]:
        """
        Search the index using BM25 scoring.

        Args:
            query: Search query
            org_id: Organization ID to scope search
            top_k: Maximum number of results
            document_ids: Optional document ID filter
            min_score: Minimum score threshold

        Returns:
            List of (chunk_id, score) tuples sorted by score descending
        """
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        # Get candidate documents
        candidates = self._org_documents.get(org_id, set())
        if document_ids:
            doc_id_set = set(document_ids)
            candidates = {
                cid for cid in candidates
                if self._documents[cid]["metadata"].get("document_id") in doc_id_set
            }

        if not candidates:
            return []

        # Calculate BM25 scores
        scores: Dict[str, float] = {}
        # Use total documents for IDF calculation (standard BM25)
        n = self._total_documents

        # Calculate document frequencies within candidates for proper IDF
        candidate_df: Dict[str, int] = {}
        for chunk_id in candidates:
            for token in query_tokens:
                if token in self._term_frequencies.get(chunk_id, {}):
                    candidate_df[token] = candidate_df.get(token, 0) + 1

        for chunk_id in candidates:
            score = 0.0
            doc_len = self._document_lengths[chunk_id]
            term_freqs = self._term_frequencies[chunk_id]

            for token in query_tokens:
                if token not in term_freqs:
                    continue

                tf = term_freqs[token]
                # Use global document frequency for stable IDF
                df = self._document_frequencies.get(token, 0)

                # IDF component
                idf = self._calculate_idf(df, n)

                # TF component with length normalization
                tf_component = (tf * (self.k1 + 1)) / (
                    tf + self.k1 * (1 - self.b + self.b * doc_len / self._avg_document_length)
                )

                score += idf * tf_component

            if score >= min_score:
                scores[chunk_id] = score

        # Sort by score and return top_k
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:top_k]

    def _calculate_idf(self, df: int, n: int) -> float:
        """Calculate inverse document frequency."""
        if df == 0 or n == 0:
            return 0.0
        import math
        return math.log((n - df + 0.5) / (df + 0.5) + 1)

    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text for BM25 indexing/searching.

        Performs:
        - Lowercasing
        - Punctuation removal
        - Whitespace splitting
        - Stopword removal (basic)
        """
        # Convert to lowercase
        text = text.lower()

        # Remove punctuation and split on whitespace
        tokens = re.findall(r'\b[a-z0-9]+\b', text)

        # Remove common stopwords
        stopwords = {
            'a', 'an', 'the', 'and', 'or', 'but', 'is', 'are', 'was', 'were',
            'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
            'will', 'would', 'could', 'should', 'may', 'might', 'must', 'shall',
            'can', 'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from',
            'as', 'into', 'through', 'during', 'before', 'after', 'above',
            'below', 'between', 'under', 'again', 'further', 'then', 'once',
            'here', 'there', 'when', 'where', 'why', 'how', 'all', 'each',
            'few', 'more', 'most', 'other', 'some', 'such', 'no', 'not',
            'only', 'own', 'same', 'so', 'than', 'too', 'very', 'just',
            'it', 'its', 'this', 'that', 'these', 'those', 'i', 'me', 'my',
            'we', 'our', 'you', 'your', 'he', 'him', 'his', 'she', 'her',
            'they', 'them', 'their', 'what', 'which', 'who', 'whom',
        }

        return [t for t in tokens if t not in stopwords and len(t) > 1]

    def get_document_count(self, org_id: Optional[str] = None) -> int:
        """Get number of documents in index."""
        if org_id:
            return len(self._org_documents.get(org_id, set()))
        return self._total_documents

    def get_document(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """Get document data by chunk ID."""
        return self._documents.get(chunk_id)


class BM25SearchEngine:
    """
    BM25 keyword search engine.

    Uses the BM25 algorithm for traditional keyword-based search.
    Can use an in-memory index or connect to an external search service.
    """

    def __init__(
        self,
        bm25_index: Optional[BM25Index] = None,
        external_search_service=None,
        default_top_k: int = 10,
    ):
        """
        Initialize BM25 search engine.

        Args:
            bm25_index: In-memory BM25 index (optional)
            external_search_service: External search service like Elasticsearch (optional)
            default_top_k: Default number of results
        """
        self._bm25_index = bm25_index or BM25Index()
        self._external_service = external_search_service
        self._default_top_k = default_top_k

    @property
    def engine_type(self) -> str:
        """Return the type of this search engine."""
        return "bm25"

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
        Execute a BM25 keyword search.

        Args:
            query: The search query text
            org_id: Organization ID for tenant isolation
            top_k: Maximum number of results
            document_ids: Optional document ID scope
            collection_ids: Optional collection ID scope (not supported in basic BM25)
            filters: Optional metadata filters (limited support)
            min_score: Minimum BM25 score

        Returns:
            Tuple of (results, metrics)
        """
        start_time = time.perf_counter()

        logger.info(
            "bm25_search_started",
            query_length=len(query),
            org_id=org_id,
            top_k=top_k,
            has_document_scope=bool(document_ids),
        )

        try:
            # Use in-memory index
            raw_results = self._bm25_index.search(
                query=query,
                org_id=org_id,
                top_k=top_k,
                document_ids=document_ids,
                min_score=min_score,
            )

            # Convert to SearchEngineResults
            results: List[SearchEngineResult] = []
            for chunk_id, score in raw_results:
                doc_data = self._bm25_index.get_document(chunk_id)
                if not doc_data:
                    continue

                metadata = doc_data.get("metadata", {})

                # Generate highlights
                highlights = self._generate_highlights(
                    content=doc_data.get("content", ""),
                    query=query,
                )

                result = SearchEngineResult(
                    chunk_id=chunk_id,
                    document_id=metadata.get("document_id", ""),
                    document_title=metadata.get("document_title", ""),
                    document_type=metadata.get("document_type", ""),
                    content=doc_data.get("content", ""),
                    page_number=metadata.get("page_number"),
                    chunk_index=metadata.get("chunk_index", 0),
                    score=score,
                    metadata=metadata,
                    highlights=highlights,
                )
                results.append(result)

            latency_ms = int((time.perf_counter() - start_time) * 1000)

            metrics = SearchEngineMetrics(
                total_candidates=self._bm25_index.get_document_count(org_id),
                filtered_count=0,
                returned_count=len(results),
                latency_ms=latency_ms,
            )

            logger.info(
                "bm25_search_completed",
                result_count=len(results),
                latency_ms=latency_ms,
            )

            return results, metrics

        except Exception as e:
            logger.error(
                "bm25_search_failed",
                error=str(e),
                org_id=org_id,
            )
            raise SearchIndexError(
                message="BM25 search failed",
                index_type="bm25",
                operation="search",
                original_error=e,
            )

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
        """
        BM25 does not support embedding-based search.

        This method is included for interface compatibility but will
        return empty results.
        """
        logger.warning("bm25_embedding_search_not_supported")
        return [], SearchEngineMetrics()

    async def get_similar(
        self,
        chunk_id: str,
        org_id: str,
        top_k: int = 10,
        exclude_same_document: bool = True,
        min_score: float = 0.0,
    ) -> Tuple[List[SearchEngineResult], SearchEngineMetrics]:
        """
        Find similar chunks using keyword overlap.

        Uses the content of the source chunk as the search query.
        """
        doc_data = self._bm25_index.get_document(chunk_id)
        if not doc_data:
            return [], SearchEngineMetrics()

        content = doc_data.get("content", "")
        source_doc_id = doc_data.get("metadata", {}).get("document_id")

        # Search using content as query
        results, metrics = await self.search(
            query=content[:500],  # Use first 500 chars as query
            org_id=org_id,
            top_k=top_k + 5,  # Request extra for filtering
            min_score=min_score,
        )

        # Filter out source chunk and optionally same document
        filtered_results = []
        for result in results:
            if result.chunk_id == chunk_id:
                continue
            if exclude_same_document and result.document_id == source_doc_id:
                continue
            filtered_results.append(result)
            if len(filtered_results) >= top_k:
                break

        return filtered_results, SearchEngineMetrics(
            total_candidates=metrics.total_candidates,
            filtered_count=len(results) - len(filtered_results),
            returned_count=len(filtered_results),
            latency_ms=metrics.latency_ms,
        )

    async def health_check(self) -> bool:
        """Check if the search engine is healthy."""
        try:
            if self._external_service:
                return await self._external_service.health_check()
            return True  # In-memory index is always healthy
        except Exception:
            return False

    def _generate_highlights(
        self,
        content: str,
        query: str,
        max_highlights: int = 3,
        context_chars: int = 50,
    ) -> List[str]:
        """
        Generate highlight snippets for matching terms.

        Args:
            content: Document content
            query: Search query
            max_highlights: Maximum number of highlights
            context_chars: Characters of context around match

        Returns:
            List of highlight strings
        """
        if not content or not query:
            return []

        # Get query tokens
        query_tokens = set(re.findall(r'\b[a-z0-9]+\b', query.lower()))
        if not query_tokens:
            return []

        highlights = []
        content_lower = content.lower()

        for token in query_tokens:
            if len(highlights) >= max_highlights:
                break

            # Find token positions in content
            pattern = r'\b' + re.escape(token) + r'\b'
            for match in re.finditer(pattern, content_lower):
                if len(highlights) >= max_highlights:
                    break

                start = max(0, match.start() - context_chars)
                end = min(len(content), match.end() + context_chars)

                # Get snippet with original case
                snippet = content[start:end]
                if start > 0:
                    snippet = "..." + snippet
                if end < len(content):
                    snippet = snippet + "..."

                highlights.append(snippet)

        return highlights

    def add_document(
        self,
        chunk_id: str,
        content: str,
        org_id: str,
        metadata: Dict[str, Any],
    ) -> None:
        """Add a document to the BM25 index."""
        self._bm25_index.add_document(
            chunk_id=chunk_id,
            content=content,
            org_id=org_id,
            metadata=metadata,
        )

    def remove_document(self, chunk_id: str) -> bool:
        """Remove a document from the BM25 index."""
        return self._bm25_index.remove_document(chunk_id)
