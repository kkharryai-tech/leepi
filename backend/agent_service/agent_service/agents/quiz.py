"""Quiz Agent — generates multiple-choice quizzes from any source.

Pipeline:
  1. EXTRACT — parallel content extraction from all sources
  2. PLAN — identify topics and distribute questions across them (1 LLM call)
  3. GENERATE — per-topic parallel quiz question generation (N LLM calls)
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
from agent_service.prompts.quiz import build_question_prompt, build_topic_plan_prompt
from agent_service.schemas import (
    AgentRunResponse,
    InputField,
    InputFieldType,
    Source,
    SourceType,
)

logger = logging.getLogger(__name__)

MAX_QUESTION_COUNT = 50


class QuizAgent(BaseAgent):
    """Generate multiple-choice quizzes from YouTube videos, web pages, or documents."""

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
        return "quiz"

    @property
    def display_name(self) -> str:
        return "Quiz"

    @property
    def description(self) -> str:
        return "Generate multiple-choice quizzes from any source"

    @property
    def icon(self) -> str:
        return "circle-help"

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
                key="question_count",
                label="Number of Questions",
                type=InputFieldType.NUMBER,
                default=10,
                placeholder="10",
            ),
            InputField(
                key="difficulty",
                label="Difficulty",
                type=InputFieldType.SELECT,
                options=["Easy", "Medium", "Hard", "Mixed"],
                default="Mixed",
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
        question_count = min(int(options.get("question_count", 10)), MAX_QUESTION_COUNT)
        difficulty = options.get("difficulty", "Mixed")
        focus = options.get("focus", "")

        # Step 1: Extract content
        combined, sources_ok, sources_failed = await self._extractor.extract_all(sources)

        # Step 2: Plan topics (1 LLM call)
        topics = await self._plan_topics(combined, question_count, difficulty, focus, prompt)

        # Step 3: Generate quiz questions per topic in parallel
        sections_raw = await asyncio.gather(
            *[self._generate_questions(topic, combined, difficulty, prompt) for topic in topics],
            return_exceptions=True,
        )

        sections: list[dict[str, Any]] = []
        total_questions = 0
        for i, result in enumerate(sections_raw):
            if isinstance(result, Exception):
                logger.warning(f"quiz_topic_failed topic={topics[i].get('topic', i)} error={result}")
                sections.append({
                    "type": "text",
                    "title": topics[i].get("topic", f"Topic {i + 1}"),
                    "data": {"content": "Failed to generate quiz questions for this topic."},
                })
            else:
                sections.append(result)
                total_questions += len(result.get("data", {}).get("questions", []))

        # Add a summary metric section at the top
        sections.insert(0, {
            "type": "metric",
            "title": "Quiz Overview",
            "data": {
                "value": str(total_questions),
                "label": "Questions Generated",
                "unit": "questions",
            },
        })

        elapsed_ms = int((time.monotonic() - start_time) * 1000)

        return AgentRunResponse(
            run_id=uuid.uuid4(),
            sections=sections,
            metadata={
                "sources_processed": sources_ok,
                "sources_failed": sources_failed,
                "total_questions": total_questions,
                "topic_count": len(topics),
                "processing_time_ms": elapsed_ms,
            },
        )

    # ─── Step 2: Plan Topics ───

    async def _plan_topics(
        self,
        context: str,
        question_count: int,
        difficulty: str,
        focus: str,
        prompt: str,
    ) -> list[dict[str, Any]]:
        system_prompt, user_prompt = build_topic_plan_prompt(
            question_count=question_count, focus=focus, prompt=prompt, context=context,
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
            topics = [{"topic": "General Knowledge", "question_count": question_count, "key_facts": []}]

        return topics

    # ─── Step 3: Generate Questions ───

    async def _generate_questions(
        self,
        topic: dict[str, Any],
        context: str,
        difficulty: str,
        prompt: str,
    ) -> dict[str, Any]:
        topic_name = topic.get("topic", "General")
        question_count = topic.get("question_count", 5)
        key_facts = topic.get("key_facts", [])

        difficulty_instruction = {
            "Easy": "Focus on definitions and basic recall. Distractors should be clearly wrong.",
            "Medium": "Test understanding and application. Distractors should be plausible but incorrect.",
            "Hard": "Test analysis and synthesis. Distractors should be very plausible, requiring deep understanding.",
            "Mixed": "Mix: 30% easy, 40% medium, 30% hard questions.",
        }.get(difficulty, "Mix of difficulties.")

        system_prompt, user_prompt = build_question_prompt(
            question_count=question_count, topic_name=topic_name,
            difficulty_instruction=difficulty_instruction, key_facts=key_facts,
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
            max_tokens=4000,
        )

        content = response.choices[0].message.content or "{}"
        parsed = self._parse_json_object(content)

        questions = parsed.get("questions", [])
        for i, q in enumerate(questions):
            q.setdefault("id", i + 1)
            q.setdefault("explanation", "")
            if "choices" not in q:
                q["choices"] = {"A": "", "B": "", "C": "", "D": ""}
            if "correct_answer" not in q:
                q["correct_answer"] = "A"
            # Normalize correct_answer: strip whitespace/periods, uppercase
            ca = str(q["correct_answer"]).strip().rstrip(".").upper()
            if ca not in q["choices"]:
                ca = "A"  # fallback if LLM returned garbage
            q["correct_answer"] = ca

        return {
            "type": "quiz",
            "title": topic_name,
            "data": {"questions": questions},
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
            logger.warning("Failed to parse quiz JSON, returning empty")
            return {}
