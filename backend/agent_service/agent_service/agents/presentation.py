"""Presentation Agent — turns YouTube videos, web pages, and documents into slide decks.

Pipeline:
  1. EXTRACT  — parallel content extraction from all sources (Gemini / URL / text)
  2. DATA MAP — pre-extract all numbers, stats, quotes, named entities from source
  3. OUTLINE  — plan slide structure informed by the data map (1 LLM call)
  4. GENERATE — per-slide parallel LLM calls for high-quality, focused content
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI

from agent_service.base import BaseAgent
from agent_service.config import config
from agent_service.gemini import GeminiVideoService, is_youtube_url
from agent_service.schemas import (
    AgentRunResponse,
    InputField,
    InputFieldType,
    Source,
    SourceType,
)
from agent_service.prompts import build_all_slides_prompt, build_data_map_prompt, build_expansion_prompt, build_outline_prompt, build_slide_prompt
from agent_service.prompts.shared import get_domain_persona, parse_domain
from agent_service.url_extractor import UrlContentExtractor

logger = logging.getLogger(__name__)


@dataclass
class ExtractedContent:
    """Content extracted from a single source."""

    text: str
    title: str
    source_type: str
    visual_elements: list[str] = field(default_factory=list)


@dataclass
class SlideBrief:
    """Outline for a single slide."""

    slide_num: int
    title: str
    type: str
    brief: str
    relevant_context_hint: str = ""


VALID_SECTION_TYPES = {
    "header", "text", "key_value", "table", "metric",
    "list", "alert", "checklist", "timeline",
    "chart_bar", "chart_pie", "chart_line",
}


class PresentationAgent(BaseAgent):
    """Turn any YouTube video, web page, or document into a slide deck."""

    def __init__(
        self,
        gemini: GeminiVideoService,
        url_extractor: UrlContentExtractor,
    ) -> None:
        self._gemini = gemini
        self._url_extractor = url_extractor
        self._openai: AsyncOpenAI | None = None

    def _get_openai(self) -> AsyncOpenAI:
        if self._openai is None:
            self._openai = AsyncOpenAI(api_key=config.openai_api_key)
        return self._openai

    # ─── Agent Metadata ───

    @property
    def slug(self) -> str:
        return "presentation"

    @property
    def display_name(self) -> str:
        return "Presentation"

    @property
    def description(self) -> str:
        return "Turn any YouTube video, web page, or document into a slide deck"

    @property
    def icon(self) -> str:
        return "presentation"

    @property
    def category(self) -> str:
        return "content"

    @property
    def accepted_sources(self) -> list[SourceType]:
        return [
            SourceType.YOUTUBE_URL,
            SourceType.WEB_URL,
            SourceType.FILE,
            SourceType.TEXT,
        ]

    @property
    def input_fields(self) -> list[InputField]:
        return [
            InputField(
                key="audience",
                label="Target Audience",
                type=InputFieldType.SELECT,
                options=["General", "Executives", "Technical", "Students", "Sales"],
                default="General",
            ),
            InputField(
                key="slide_count",
                label="Number of Slides",
                type=InputFieldType.NUMBER,
                default=10,
                placeholder="10",
            ),
            InputField(
                key="style",
                label="Style",
                type=InputFieldType.SELECT,
                options=["Professional", "Casual", "Data-Heavy", "Storytelling", "Minimal"],
                default="Professional",
            ),
            InputField(
                key="focus",
                label="Focus Areas",
                type=InputFieldType.TEXT,
                placeholder="e.g. ROI analysis, market trends, key takeaways",
            ),
            InputField(
                key="expand",
                label="Expand with External Data",
                type=InputFieldType.SELECT,
                options=["No", "Yes"],
                default="No",
            ),
        ]

    # ─── Main Pipeline ───

    async def run(
        self,
        sources: list[Source],
        prompt: str,
        options: dict,
    ) -> AgentRunResponse:
        start_time = time.monotonic()
        slide_count = min(int(options.get("slide_count", 10)), config.max_slide_count)

        # Step 1: Extract content from all sources in parallel
        contents = await asyncio.gather(
            *[self._extract_source(source) for source in sources],
            return_exceptions=True,
        )
        # Filter out failures
        valid_contents = [c for c in contents if isinstance(c, ExtractedContent)]
        if not valid_contents:
            errors = [str(c) for c in contents if isinstance(c, Exception)]
            raise ValueError(f"All source extractions failed: {errors}")

        combined = self._merge_sources(valid_contents)

        # Step 2: Pre-extract data points — numbers, stats, quotes, comparisons
        # This gives the outline concrete facts to assign to slides, preventing
        # empty chart/metric slides that have no real data behind them.
        data_map = await self._extract_data_points(combined)

        # Step 3: Generate outline informed by the data map (1 LLM call)
        outline = await self._generate_outline(combined, data_map, prompt, options, slide_count)

        # Step 4: Generate slides
        if config.slide_generation_mode == "single_call":
            final_sections = await self._generate_all_slides(
                outline, combined, data_map, prompt, options,
            )
        else:
            # per_slide mode: batched parallel calls (legacy)
            BATCH_SIZE = 2
            final_sections = []
            for batch_start in range(0, len(outline), BATCH_SIZE):
                if batch_start > 0:
                    await asyncio.sleep(1)
                batch = outline[batch_start : batch_start + BATCH_SIZE]
                sections = await asyncio.gather(
                    *[
                        self._generate_slide(brief, combined, data_map, outline, prompt, options)
                        for brief in batch
                    ],
                    return_exceptions=True,
                )
                for j, section in enumerate(sections):
                    slide_idx = batch_start + j
                    if isinstance(section, Exception):
                        logger.warning(f"Slide {slide_idx + 1} generation failed error={section}")
                        final_sections.append({
                            "type": "text",
                            "title": outline[slide_idx].title if slide_idx < len(outline) else f"Slide {slide_idx + 1}",
                            "data": {"content": "Content generation failed for this slide."},
                        })
                    else:
                        final_sections.append(section)

        # Step 5: Optional expansion with external data
        expand = str(options.get("expand", "No")).lower()
        if expand == "yes" and final_sections:
            final_sections = await self._expand_slides(final_sections, data_map)

        elapsed_ms = int((time.monotonic() - start_time) * 1000)

        return AgentRunResponse(
            run_id=uuid.uuid4(),  # placeholder — real ID set by app.py
            sections=final_sections,
            metadata={
                "sources_processed": len(valid_contents),
                "sources_failed": len(contents) - len(valid_contents),
                "total_content_length": len(combined),
                "slide_count": len(final_sections),
                "generation_method": "per_slide_parallel",
                "processing_time_ms": elapsed_ms,
            },
        )

    # ─── Step 1: Extract ───

    async def _extract_source(self, source: Source) -> ExtractedContent:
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
            # File content is pre-resolved by the backend before sending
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

    def _merge_sources(self, contents: list[ExtractedContent]) -> str:
        """Merge multiple extracted contents with source attribution."""
        parts = []
        for content in contents:
            header = f"[Source: {content.title} ({content.source_type})]"
            parts.append(f"{header}\n{content.text}")

            if content.visual_elements:
                visuals = "\n".join(f"- {v}" for v in content.visual_elements)
                parts.append(f"[Visual elements from {content.title}]\n{visuals}")

        merged = "\n\n---\n\n".join(parts)

        # Truncate to ~100K chars (~25K tokens) to stay within LLM context
        if len(merged) > 100_000:
            merged = merged[:100_000] + "\n\n[Content truncated]"

        return merged

    # ─── Step 2: Data Map ───

    async def _extract_data_points(self, context: str) -> str:
        """Pre-extract all concrete data and detect the content domain."""
        system_prompt, user_prompt = build_data_map_prompt(context)

        client = self._get_openai()
        response = await client.chat.completions.create(
            model=config.openai_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=3000,
        )

        data_map = response.choices[0].message.content or "No data points extracted."
        logger.info(f"Data map extracted length={len(data_map)}")
        return data_map

    # ─── Step 3: Outline ───

    async def _generate_outline(
        self,
        context: str,
        data_map: str,
        prompt: str,
        options: dict,
        slide_count: int,
    ) -> list[SlideBrief]:
        """Generate a slide outline informed by the pre-extracted data map."""
        audience = options.get("audience", "General")
        style = options.get("style", "Professional")
        focus = options.get("focus", "")
        domain = parse_domain(data_map)
        persona = get_domain_persona(domain)

        system_prompt, user_prompt = build_outline_prompt(
            persona=persona, domain=domain, slide_count=slide_count,
            audience=audience, style=style, focus=focus, prompt=prompt,
            data_map=data_map, context=context,
        )

        client = self._get_openai()
        response = await client.chat.completions.create(
            model=config.openai_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=3000,
        )

        content = response.choices[0].message.content or "[]"
        briefs = self._parse_json_array(content)

        return [
            SlideBrief(
                slide_num=b.get("slide_num", i + 1),
                title=b.get("title", f"Slide {i + 1}"),
                type=b.get("type", "text") if b.get("type") in VALID_SECTION_TYPES else "text",
                brief=b.get("brief", ""),
                relevant_context_hint=b.get("relevant_context_hint", ""),
            )
            for i, b in enumerate(briefs[:slide_count])
        ]

    # ─── Step 4a: Single-Call Generation (all slides in one LLM call) ───

    async def _generate_all_slides(
        self,
        outline: list[SlideBrief],
        context: str,
        data_map: str,
        prompt: str,
        options: dict,
    ) -> list[dict[str, Any]]:
        """Generate all slides in a single LLM call. Falls back to per-slide on failure."""
        audience = options.get("audience", "General")
        style = options.get("style", "Professional")
        domain = parse_domain(data_map)
        persona = get_domain_persona(domain)
        total = len(outline)

        briefs_dicts = [
            {"slide_num": b.slide_num, "title": b.title, "type": b.type, "brief": b.brief}
            for b in outline
        ]

        system_prompt, user_prompt = build_all_slides_prompt(
            persona=persona, total=total, style=style, audience=audience,
            briefs=briefs_dicts, data_map=data_map, context=context, prompt=prompt,
        )

        client = self._get_openai()
        response = await client.chat.completions.create(
            model=config.openai_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.4,
            max_tokens=min(1500 * total, 16000),
        )

        content = response.choices[0].message.content or "[]"
        raw_slides = self._parse_json_array(content)

        if not raw_slides:
            logger.warning("single_call_parse_failed, falling back to per_slide")
            return await self._generate_slides_per_slide(outline, context, data_map, prompt, options)

        # Apply the same post-processing as per-slide generation
        final: list[dict[str, Any]] = []
        for i, section in enumerate(raw_slides):
            brief = outline[i] if i < len(outline) else None
            section.setdefault("type", brief.type if brief else "text")
            section.setdefault("title", brief.title if brief else f"Slide {i + 1}")
            section.setdefault("data", {})

            if section["type"] not in VALID_SECTION_TYPES:
                section["type"] = "text"

            # Normalize list items
            if section.get("type") == "list":
                raw_items = section.get("data", {}).get("items", [])
                section["data"]["items"] = [
                    item if isinstance(item, dict) else {"text": str(item)}
                    for item in raw_items
                ]
                if not section["data"]["items"]:
                    section["type"] = "text"
                    section["data"] = {"content": section.get("title", "")}

            # Ensure text has content
            if section.get("type") == "text" and not section.get("data", {}).get("content"):
                data = section.get("data", {})
                fallback = data.get("text", "") or data.get("description", "") or section.get("title", "")
                section["data"] = {"content": fallback}

            section = self._demote_empty_visuals(section)
            final.append(section)

        # Fill missing slides if LLM returned fewer than requested
        while len(final) < total:
            idx = len(final)
            brief = outline[idx] if idx < len(outline) else None
            final.append({
                "type": "text",
                "title": brief.title if brief else f"Slide {idx + 1}",
                "data": {"content": f"Content for this slide could not be generated."},
            })

        return final[:total]

    # ─── Step 5: Expansion Pass (optional) ───

    async def _expand_slides(
        self,
        sections: list[dict[str, Any]],
        data_map: str,
    ) -> list[dict[str, Any]]:
        """Enrich slides with external facts. Gracefully returns originals on failure."""
        domain = parse_domain(data_map)
        persona = get_domain_persona(domain)

        slides_json = json.dumps(sections, indent=2)
        system_prompt, user_prompt = build_expansion_prompt(
            persona=persona, slides_json=slides_json, total=len(sections),
        )

        try:
            client = self._get_openai()
            response = await client.chat.completions.create(
                model=config.openai_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
                max_tokens=min(1500 * len(sections), 16000),
            )

            content = response.choices[0].message.content or "[]"
            enriched = self._parse_json_array(content)

            if not enriched or len(enriched) != len(sections):
                logger.warning(f"expansion_parse_mismatch expected={len(sections)} got={len(enriched)}")
                return sections

            logger.info(f"expansion_complete slides={len(enriched)}")
            return enriched

        except Exception as e:
            logger.warning(f"expansion_failed error={e}, returning original slides")
            return sections

    async def _generate_slides_per_slide(
        self,
        outline: list[SlideBrief],
        context: str,
        data_map: str,
        prompt: str,
        options: dict,
    ) -> list[dict[str, Any]]:
        """Fallback: generate slides one at a time with batched parallel calls."""
        BATCH_SIZE = 2
        final: list[dict[str, Any]] = []
        for batch_start in range(0, len(outline), BATCH_SIZE):
            if batch_start > 0:
                await asyncio.sleep(1)
            batch = outline[batch_start : batch_start + BATCH_SIZE]
            sections = await asyncio.gather(
                *[
                    self._generate_slide(brief, context, data_map, outline, prompt, options)
                    for brief in batch
                ],
                return_exceptions=True,
            )
            for j, section in enumerate(sections):
                slide_idx = batch_start + j
                if isinstance(section, Exception):
                    logger.warning(f"Slide {slide_idx + 1} generation failed error={section}")
                    final.append({
                        "type": "text",
                        "title": outline[slide_idx].title if slide_idx < len(outline) else f"Slide {slide_idx + 1}",
                        "data": {"content": "Content generation failed for this slide."},
                    })
                else:
                    final.append(section)
        return final

    # ─── Step 4b: Per-Slide Generation (legacy) ───

    async def _generate_slide(
        self,
        brief: SlideBrief,
        context: str,
        data_map: str,
        outline: list[SlideBrief],
        prompt: str,
        options: dict,
    ) -> dict[str, Any]:
        """Generate a single slide's content with domain-expert persona."""
        audience = options.get("audience", "General")
        style = options.get("style", "Professional")
        total = len(outline)
        domain = parse_domain(data_map)
        persona = get_domain_persona(domain)

        outline_summary = "\n".join(
            f"  {b.slide_num}. [{b.type}] {b.title}"
            for b in outline
        )

        relevant_context = self._find_relevant_context(context, brief.relevant_context_hint)
        is_last_slide = brief.slide_num == total

        system_prompt, user_prompt = build_slide_prompt(
            persona=persona, slide_num=brief.slide_num, total=total,
            style=style, audience=audience, is_last_slide=is_last_slide,
            outline_summary=outline_summary, prompt=prompt,
            brief_title=brief.title, brief_type=brief.type,
            brief_brief=brief.brief, data_map=data_map,
            relevant_context=relevant_context,
        )

        client = self._get_openai()
        response = await client.chat.completions.create(
            model=config.openai_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.4,
            max_tokens=1500,
        )

        content = response.choices[0].message.content or "{}"
        section = self._parse_json_object(content)

        # Ensure required fields
        section.setdefault("type", brief.type)
        section.setdefault("title", brief.title)
        section.setdefault("data", {})

        # Validate type
        if section["type"] not in VALID_SECTION_TYPES:
            section["type"] = "text"

        # Normalize list items: LLM sometimes returns ["str"] instead of [{text: "str"}]
        if section.get("type") == "list":
            raw_items = section.get("data", {}).get("items", [])
            section["data"]["items"] = [
                item if isinstance(item, dict) else {"text": str(item)}
                for item in raw_items
            ]
            if not section["data"]["items"]:
                section["type"] = "text"
                section["data"] = {"content": section.get("title", "")}

        # Ensure text type always has content
        if section.get("type") == "text" and not section.get("data", {}).get("content"):
            data = section.get("data", {})
            fallback = data.get("text", "") or data.get("description", "") or section.get("title", "")
            section["data"] = {"content": fallback}

        # Post-generation demotion: catch any empty visual types the LLM still produced
        section = self._demote_empty_visuals(section)

        return section

    def _find_relevant_context(self, context: str, hint: str) -> str:
        """Find the most relevant chunk of source content for a slide.

        Searches for the hint phrase, then grabs surrounding paragraphs for
        more context. Falls back to the first 15K chars if no match found.
        """
        if not hint:
            return context[:15000]

        hint_lower = hint.lower()
        paragraphs = context.split("\n\n")

        for i, paragraph in enumerate(paragraphs):
            if hint_lower in paragraph.lower():
                # Grab the matching paragraph plus 2 before and 2 after for context
                start = max(0, i - 2)
                end = min(len(paragraphs), i + 3)
                chunk = "\n\n".join(paragraphs[start:end])
                return chunk[:10000]

        return context[:15000]

    def _demote_empty_visuals(self, section: dict) -> dict:
        """Demote chart/metric/table slides that have empty or placeholder data.

        Prevents "No chart data available" embarrassments by converting them
        to text or list slides with whatever content is available.
        """
        slide_type = section.get("type", "text")
        data = section.get("data", {})

        if slide_type == "chart_bar":
            datasets = data.get("datasets", [])
            labels = data.get("labels", [])
            # Need at least 3 labeled bars with real numbers
            has_data = (
                labels
                and datasets
                and any(d.get("data") for d in datasets)
                and len(labels) >= 3
            )
            if not has_data:
                section["type"] = "list"
                section["data"] = {
                    "style": "unordered",
                    "items": labels[:5] if labels else ["Data comparison not available from source."],
                }

        elif slide_type == "chart_pie":
            datasets = data.get("datasets", [])
            has_data = datasets and any(d.get("data") for d in datasets)
            if not has_data:
                section["type"] = "list"
                section["data"] = {
                    "style": "unordered",
                    "items": data.get("labels", ["Distribution data not available from source."]),
                }

        elif slide_type == "metric":
            value = data.get("value", "")
            # Reject placeholders like "N/A", "0", empty, or "Not specified"
            if not value or value in ("N/A", "0", "—", "-") or "not specified" in str(value).lower():
                section["type"] = "text"
                label = data.get("label", "")
                section["data"] = {"content": label or section.get("title", "")}

        elif slide_type == "table":
            rows = data.get("rows", [])
            headers = data.get("headers", [])
            if not rows or not headers:
                section["type"] = "text"
                section["data"] = {"content": section.get("title", "Data not available.")}

        return section

    # ─── JSON Parsing Helpers ───

    def _parse_json_array(self, text: str) -> list[dict]:
        """Extract a JSON array from LLM response text."""
        # Try to find JSON array in the response
        text = text.strip()
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
        # Fallback: try the whole text
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            logger.warning("Failed to parse outline JSON, returning empty")
            return []

    def _parse_json_object(self, text: str) -> dict:
        """Extract a JSON object from LLM response text."""
        text = text.strip()
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            logger.warning("Failed to parse slide JSON, returning empty")
            return {}
