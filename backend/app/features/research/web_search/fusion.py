"""
Result fusion service for merging RAG and web search results.

This service combines document-based RAG results with web search results,
applies weighting, and generates unified source attribution.
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from app.business.rag.pipeline.base import RetrievedChunk
from app.platform.web_search.protocol import WebSearchResult

logger = logging.getLogger(__name__)


@dataclass
class FusedSource:
    """A unified source from either documents or web."""

    type: str  # "document" or "web"
    title: str
    content: str
    url: Optional[str]
    snippet: Optional[str]
    document_id: Optional[str]
    page_number: Optional[int]
    relevance_score: float
    position: int


@dataclass
class FusedResults:
    """Combined results from RAG and web search."""

    sources: List[FusedSource]
    rag_count: int
    web_count: int
    total_count: int
    context_for_llm: str


class ResultFusionService:
    """
    Fuses RAG results with web search results.

    This service:
    1. Normalizes scores from both sources
    2. Applies configurable weighting (default: RAG 70%, Web 30%)
    3. Merges and re-ranks by combined score
    4. Formats unified context for LLM
    5. Generates source attribution with clear "Web:" prefix
    """

    def __init__(
        self,
        default_rag_weight: float = 0.7,
        default_web_weight: float = 0.3,
    ):
        """
        Initialize fusion service.

        Args:
            default_rag_weight: Default weight for RAG results (0.0-1.0)
            default_web_weight: Default weight for web results (0.0-1.0)
        """
        self.default_rag_weight = default_rag_weight
        self.default_web_weight = default_web_weight

    async def fuse_results(
        self,
        query: str,
        rag_chunks: List[RetrievedChunk],
        web_results: List[WebSearchResult],
        rag_weight: Optional[float] = None,
        web_weight: Optional[float] = None,
        max_sources: int = 10,
    ) -> FusedResults:
        """
        Merge and re-rank RAG + web results.

        Args:
            query: The user's research query
            rag_chunks: Retrieved chunks from document search
            web_results: Web search results from DuckDuckGo
            rag_weight: Weight for RAG results (overrides default)
            web_weight: Weight for web results (overrides default)
            max_sources: Maximum number of sources to return

        Returns:
            FusedResults with merged sources and formatted context
        """
        rag_w = rag_weight if rag_weight is not None else self.default_rag_weight
        web_w = web_weight if web_weight is not None else self.default_web_weight

        # Normalize weights to sum to 1.0
        total_weight = rag_w + web_w
        if total_weight > 0:
            rag_w = rag_w / total_weight
            web_w = web_w / total_weight

        logger.info(
            f"Fusing results",
            extra={
                "query": query,
                "rag_count": len(rag_chunks),
                "web_count": len(web_results),
                "rag_weight": rag_w,
                "web_weight": web_w,
            },
        )

        # Convert RAG chunks to FusedSource
        rag_sources = self._rag_to_sources(rag_chunks, rag_w)

        # Convert web results to FusedSource
        web_sources = self._web_to_sources(web_results, web_w)

        # Merge and sort by relevance score
        all_sources = rag_sources + web_sources
        all_sources.sort(key=lambda s: s.relevance_score, reverse=True)

        # Limit to max_sources
        top_sources = all_sources[:max_sources]

        # Re-number positions after sorting
        for i, source in enumerate(top_sources):
            source.position = i + 1

        # Format context for LLM
        context = self._format_context_for_llm(top_sources)

        return FusedResults(
            sources=top_sources,
            rag_count=len(rag_sources),
            web_count=len(web_sources),
            total_count=len(top_sources),
            context_for_llm=context,
        )

    def _rag_to_sources(
        self,
        chunks: List[RetrievedChunk],
        weight: float,
    ) -> List[FusedSource]:
        """Convert RAG chunks to FusedSource with weighted scores."""
        sources = []
        for i, chunk in enumerate(chunks):
            # Apply weight to RAG score
            weighted_score = chunk.score * weight

            sources.append(
                FusedSource(
                    type="document",
                    title=chunk.document_title or f"Document {chunk.document_id[:8]}",
                    content=chunk.text,
                    url=None,
                    snippet=chunk.text[:300] if len(chunk.text) > 300 else chunk.text,
                    document_id=chunk.document_id,
                    page_number=chunk.page_number,
                    relevance_score=weighted_score,
                    position=i + 1,
                )
            )
        return sources

    def _web_to_sources(
        self,
        results: List[WebSearchResult],
        weight: float,
    ) -> List[FusedSource]:
        """Convert web results to FusedSource with weighted scores."""
        sources = []
        for i, result in enumerate(results):
            # Web results from DuckDuckGo don't have scores, use position-based scoring
            # Position 1 gets score 1.0, position 2 gets 0.9, etc.
            position_score = max(0.0, 1.0 - (result.position - 1) * 0.1)
            weighted_score = position_score * weight

            sources.append(
                FusedSource(
                    type="web",
                    title=result.title,
                    content=result.snippet,
                    url=result.url,
                    snippet=result.snippet[:300] if len(result.snippet) > 300 else result.snippet,
                    document_id=None,
                    page_number=None,
                    relevance_score=weighted_score,
                    position=result.position,
                )
            )
        return sources

    def _format_context_for_llm(self, sources: List[FusedSource]) -> str:
        """
        Format fused sources as context for LLM prompt.

        Args:
            sources: List of fused sources (sorted by relevance)

        Returns:
            Formatted context string
        """
        if not sources:
            return "No relevant context found."

        context_parts = ["# Retrieved Context\n"]

        for source in sources:
            context_parts.append(f"\n## [{source.position}] {source.title}")

            if source.type == "web":
                context_parts.append(f"**Source:** Web")
                if source.url:
                    context_parts.append(f"**URL:** {source.url}")
            else:
                context_parts.append(f"**Source:** Document")
                if source.document_id:
                    context_parts.append(f"**Document ID:** {source.document_id}")
                if source.page_number:
                    context_parts.append(f"**Page:** {source.page_number}")

            context_parts.append(f"**Relevance:** {source.relevance_score:.2f}")
            context_parts.append(f"\n{source.content}\n")

        return "\n".join(context_parts)

    def to_source_attribution(
        self,
        sources: List[FusedSource],
    ) -> List[Dict[str, Any]]:
        """
        Convert FusedSource to source attribution format for API response.

        Args:
            sources: List of fused sources

        Returns:
            List of source attribution dictionaries
        """
        attributions = []
        for source in sources:
            attribution = {
                "type": source.type,
                "title": source.title,
                "snippet": source.snippet,
                "relevance_score": source.relevance_score,
            }

            if source.type == "web":
                attribution["url"] = source.url
            else:
                attribution["document_id"] = source.document_id
                attribution["page_number"] = source.page_number

            attributions.append(attribution)

        return attributions
