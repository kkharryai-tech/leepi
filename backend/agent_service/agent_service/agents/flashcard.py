"""Flashcard Agent — generates study flashcards from any source.

Pipeline:
  1. EXTRACT — parallel content extraction from all sources
  2. PLAN — identify topics and distribute cards across them (1 LLM call)
  3. GENERATE — per-topic parallel flashcard generation (N LLM calls)
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any

from openai import AsyncOpenAI

from agent_service.base import BaseAgent
from agent_service.config import config
from agent_service.content_extractor import ContentExtractor
from agent_service.prompts.flashcard import build_card_prompt, build_topic_plan_prompt
from agent_service.schemas import (
    AgentRunResponse,
    InputField,
    InputFieldType,
    Source,
    SourceType,
)

logger = logging.getLogger(__name__)

MAX_CARD_COUNT = 50


class FlashcardAgent(BaseAgent):
    """Generate study flashcards from YouTube videos, web pages, or documents."""

    def __init__(self, extractor: ContentExtractor) -> None:
        self._extractor = extractor
        self._openai: AsyncOpenAI | None = None

    def _get_openai(self) -> AsyncOpenAI:
        if self._openai is None:
            self._openai = AsyncOpenAI(api_key=config.openai_api_key)
        return self._openai

    # ─── Agent Metadata ───

    @property
    def slug(self) -> str:
        return "flashcards"

    @property
    def display_name(self) -> str:
        return "Flashcards"

    @property
    def description(self) -> str:
        return "Generate study flashcards from any source"

    @property
    def icon(self) -> str:
        return "layers"

    @property
    def category(self) -> str:
        return "learning"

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
                key="card_count",
                label="Number of Cards",
                type=InputFieldType.NUMBER,
                default=15,
                placeholder="15",
            ),
            InputField(
                key="difficulty",
                label="Difficulty Mix",
                type=InputFieldType.SELECT,
                options=["Balanced", "Easy Focus", "Hard Focus"],
                default="Balanced",
            ),
            InputField(
                key="focus",
                label="Focus Topic",
                type=InputFieldType.TEXT,
                placeholder="e.g. Chapter 3, photosynthesis, key dates",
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
        card_count = min(int(options.get("card_count", 15)), MAX_CARD_COUNT)
        difficulty = options.get("difficulty", "Balanced")
        focus = options.get("focus", "")

        # Step 1: Extract content
        combined, sources_ok, sources_failed = await self._extractor.extract_all(sources)

        # Step 2: Plan topics (1 LLM call)
        topics = await self._plan_topics(combined, card_count, difficulty, focus, prompt)

        # Step 3: Generate flashcards per topic in parallel
        sections_raw = await asyncio.gather(
            *[self._generate_cards(topic, combined, difficulty, prompt) for topic in topics],
            return_exceptions=True,
        )

        sections: list[dict[str, Any]] = []
        total_cards = 0
        for i, result in enumerate(sections_raw):
            if isinstance(result, Exception):
                logger.warning(f"flashcard_topic_failed topic={topics[i].get('topic', i)} error={result}")
                sections.append({
                    "type": "text",
                    "title": topics[i].get("topic", f"Topic {i + 1}"),
                    "data": {"content": "Failed to generate flashcards for this topic."},
                })
            else:
                sections.append(result)
                total_cards += len(result.get("data", {}).get("cards", []))

        # Add a summary metric section at the top
        sections.insert(0, {
            "type": "metric",
            "title": "Total Flashcards",
            "data": {
                "value": str(total_cards),
                "label": "Cards Generated",
                "unit": "cards",
            },
        })

        elapsed_ms = int((time.monotonic() - start_time) * 1000)

        return AgentRunResponse(
            run_id=uuid.uuid4(),
            sections=sections,
            metadata={
                "sources_processed": sources_ok,
                "sources_failed": sources_failed,
                "total_cards": total_cards,
                "topic_count": len(topics),
                "processing_time_ms": elapsed_ms,
            },
        )

    # ─── Step 2: Plan Topics ───

    async def _plan_topics(
        self,
        context: str,
        card_count: int,
        difficulty: str,
        focus: str,
        prompt: str,
    ) -> list[dict[str, Any]]:
        system_prompt, user_prompt = build_topic_plan_prompt(
            card_count=card_count, focus=focus, prompt=prompt, context=context,
        )

        client = self._get_openai()
        response = await client.chat.completions.create(
            model=config.openai_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=2000,
        )

        content = response.choices[0].message.content or "[]"
        topics = self._parse_json_array(content)

        if not topics:
            topics = [{"topic": "Key Concepts", "card_count": card_count, "key_concepts": []}]

        return topics

    # ─── Step 3: Generate Cards ───

    async def _generate_cards(
        self,
        topic: dict[str, Any],
        context: str,
        difficulty: str,
        prompt: str,
    ) -> dict[str, Any]:
        topic_name = topic.get("topic", "General")
        card_count = topic.get("card_count", 5)
        key_concepts = topic.get("key_concepts", [])

        difficulty_instruction = {
            "Balanced": "Mix: 30% easy (definitions), 40% medium (applications), 30% hard (analysis).",
            "Easy Focus": "Focus on definitions, basic recall, and simple facts. 70% easy, 30% medium.",
            "Hard Focus": "Focus on analysis, synthesis, and complex relationships. 30% medium, 70% hard.",
        }.get(difficulty, "Mix of easy, medium, and hard.")

        system_prompt, user_prompt = build_card_prompt(
            card_count=card_count, topic_name=topic_name,
            difficulty_instruction=difficulty_instruction, key_concepts=key_concepts,
            prompt=prompt, context=context,
        )

        client = self._get_openai()
        response = await client.chat.completions.create(
            model=config.openai_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.4,
            max_tokens=3000,
        )

        content = response.choices[0].message.content or "{}"
        parsed = self._parse_json_object(content)

        cards = parsed.get("cards", [])
        # Ensure each card has required fields
        for i, card in enumerate(cards):
            card.setdefault("id", i + 1)
            card.setdefault("topic", topic_name)
            card.setdefault("difficulty", "medium")

        return {
            "type": "flashcard",
            "title": topic_name,
            "data": {"cards": cards},
        }

    # ─── JSON Parsing Helpers ───

    def _parse_json_array(self, text: str) -> list[dict]:
        text = text.strip()
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            logger.warning("Failed to parse topic plan JSON, returning empty")
            return []

    def _parse_json_object(self, text: str) -> dict:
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
            logger.warning("Failed to parse flashcard JSON, returning empty")
            return {}
