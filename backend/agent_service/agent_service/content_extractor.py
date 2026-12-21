"""Shared content extraction from multiple source types.

Extracts and merges content from YouTube URLs (Gemini), web URLs, uploaded
files (pre-resolved by backend proxy), and raw text. Used by all agents that
accept multi-source input.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from agent_service.gemini import GeminiVideoService, is_youtube_url
from agent_service.schemas import Source, SourceType
from agent_service.url_extractor import UrlContentExtractor

logger = logging.getLogger(__name__)


@dataclass
class ExtractedContent:
    """Content extracted from a single source."""

    text: str
    title: str
    source_type: str
    visual_elements: list[str] = field(default_factory=list)


class ContentExtractor:
    """Extract and merge content from multiple source types in parallel."""

    def __init__(
        self,
        gemini: GeminiVideoService,
        url_extractor: UrlContentExtractor,
    ) -> None:
        self._gemini = gemini
        self._url_extractor = url_extractor

    async def extract_all(self, sources: list[Source]) -> tuple[str, int, int]:
        """Extract content from all sources in parallel and merge.

        Returns:
            Tuple of (merged_text, sources_processed, sources_failed)
        """
        contents = await asyncio.gather(
            *[self._extract_one(source) for source in sources],
            return_exceptions=True,
        )
        valid = [c for c in contents if isinstance(c, ExtractedContent)]
        if not valid:
            errors = [str(c) for c in contents if isinstance(c, Exception)]
            raise ValueError(f"All source extractions failed: {errors}")

        merged = self._merge(valid)
        return merged, len(valid), len(contents) - len(valid)

    async def _extract_one(self, source: Source) -> ExtractedContent:
        """Extract content from a single source."""
        if source.type == SourceType.YOUTUBE_URL or (
            source.type == SourceType.WEB_URL and is_youtube_url(source.value)
        ):
            result = await self._gemini.understand_video(source.value)
            return ExtractedContent(
                text=result.transcript,
                title=result.title or source.label,
                source_type="youtube",
                visual_elements=result.visual_elements,
            )
        elif source.type == SourceType.WEB_URL:
            result = await self._url_extractor.extract(source.value)
            return ExtractedContent(
                text=result.text,
                title=result.title or source.label,
                source_type="web",
            )
        elif source.type == SourceType.FILE:
            return ExtractedContent(
                text=source.value,
                title=source.label or "Uploaded document",
                source_type="file",
            )
        elif source.type == SourceType.TEXT:
            return ExtractedContent(
                text=source.value,
                title=source.label or "Pasted text",
                source_type="text",
            )
        else:
            raise ValueError(f"Unsupported source type: {source.type}")

    def _merge(self, contents: list[ExtractedContent]) -> str:
        """Merge multiple extracted contents with source attribution."""
        parts = []
        for content in contents:
            header = f"[Source: {content.title} ({content.source_type})]"
            parts.append(f"{header}\n{content.text}")

            if content.visual_elements:
                visuals = "\n".join(f"- {v}" for v in content.visual_elements)
                parts.append(f"[Visual elements from {content.title}]\n{visuals}")

        merged = "\n\n---\n\n".join(parts)

        if len(merged) > 100_000:
            merged = merged[:100_000] + "\n\n[Content truncated]"

        return merged
