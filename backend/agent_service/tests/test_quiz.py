"""Tests for QuizAgent — metadata, pipeline, and error handling."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_service.agents.quiz import QuizAgent, MAX_QUESTION_COUNT
from agent_service.content_extractor import ContentExtractor
from agent_service.schemas import Source, SourceType


# ─── Helpers ───


def _make_agent() -> QuizAgent:
    extractor = MagicMock(spec=ContentExtractor)
    return QuizAgent(extractor=extractor)


def _llm_response(content: str) -> MagicMock:
    choice = MagicMock()
    choice.message.content = content
    response = MagicMock()
    response.choices = [choice]
    return response


# ─── Agent Metadata ───


class TestQuizMetadata:
    def test_slug(self):
        assert _make_agent().slug == "quiz"

    def test_display_name(self):
        assert _make_agent().display_name == "Quiz"

    def test_category(self):
        assert _make_agent().category == "learning"

    def test_accepted_sources_include_all_types(self):
        accepted = _make_agent().accepted_sources
        assert SourceType.YOUTUBE_URL in accepted
        assert SourceType.WEB_URL in accepted
        assert SourceType.FILE in accepted
        assert SourceType.TEXT in accepted

    def test_input_fields_have_question_count(self):
        fields = _make_agent().input_fields
        keys = [f.key for f in fields]
        assert "question_count" in keys
        assert "difficulty" in keys
        assert "focus" in keys

    def test_info_property(self):
        info = _make_agent().info
        assert info.slug == "quiz"
        assert info.category == "learning"
        assert len(info.input_fields) == 3


# ─── Pipeline ───


class TestQuizPipeline:
    @pytest.mark.asyncio
    async def test_full_pipeline_returns_sections(self):
        agent = _make_agent()
        agent._extractor.extract_all = AsyncMock(
            return_value=("History content about World War II.", 1, 0)
        )

        topic_plan = json.dumps([
            {"topic": "WWII Events", "question_count": 2, "key_facts": ["D-Day", "Pearl Harbor"]},
        ])
        questions_json = json.dumps({
            "questions": [
                {
                    "id": 1,
                    "question": "When did D-Day occur?",
                    "choices": {"A": "June 6, 1944", "B": "Dec 7, 1941", "C": "May 8, 1945", "D": "Aug 15, 1945"},
                    "correct_answer": "A",
                    "explanation": "D-Day was June 6, 1944.",
                },
                {
                    "id": 2,
                    "question": "What event started US involvement in WWII?",
                    "choices": {"A": "D-Day", "B": "Pearl Harbor", "C": "Battle of Midway", "D": "V-E Day"},
                    "correct_answer": "B",
                    "explanation": "Pearl Harbor on Dec 7, 1941.",
                },
            ]
        })

        mock_openai = AsyncMock()
        mock_openai.chat.completions.create = AsyncMock(
            side_effect=[_llm_response(topic_plan), _llm_response(questions_json)]
        )
        agent._openai = mock_openai

        result = await agent.run(
            sources=[Source(type=SourceType.TEXT, value="WWII history", label="notes")],
            prompt="Make a quiz",
            options={"question_count": 10},
        )

        assert len(result.sections) >= 2
        assert result.sections[0]["type"] == "metric"
        assert result.sections[1]["type"] == "quiz"
        assert len(result.sections[1]["data"]["questions"]) == 2
        assert result.metadata["total_questions"] == 2

    @pytest.mark.asyncio
    async def test_each_question_has_4_choices(self):
        agent = _make_agent()
        agent._extractor.extract_all = AsyncMock(return_value=("Content.", 1, 0))

        topic_plan = json.dumps([{"topic": "Test", "question_count": 1, "key_facts": []}])
        questions_json = json.dumps({
            "questions": [
                {
                    "id": 1,
                    "question": "What is 2+2?",
                    "choices": {"A": "3", "B": "4", "C": "5", "D": "6"},
                    "correct_answer": "B",
                    "explanation": "Basic math.",
                }
            ]
        })

        mock_openai = AsyncMock()
        mock_openai.chat.completions.create = AsyncMock(
            side_effect=[_llm_response(topic_plan), _llm_response(questions_json)]
        )
        agent._openai = mock_openai

        result = await agent.run(
            sources=[Source(type=SourceType.TEXT, value="Math", label="test")],
            prompt="",
            options={},
        )

        q = result.sections[1]["data"]["questions"][0]
        assert len(q["choices"]) == 4
        assert q["correct_answer"] in ("A", "B", "C", "D")

    @pytest.mark.asyncio
    async def test_fallback_on_generation_failure(self):
        agent = _make_agent()
        agent._extractor.extract_all = AsyncMock(return_value=("Content.", 1, 0))

        topic_plan = json.dumps([{"topic": "Topic A", "question_count": 3, "key_facts": []}])

        mock_openai = AsyncMock()
        mock_openai.chat.completions.create = AsyncMock(
            side_effect=[
                _llm_response(topic_plan),
                Exception("LLM timeout"),
            ]
        )
        agent._openai = mock_openai

        result = await agent.run(
            sources=[Source(type=SourceType.TEXT, value="Content", label="test")],
            prompt="",
            options={},
        )

        assert result.sections[0]["type"] == "metric"
        assert result.sections[1]["type"] == "text"
        assert "Failed" in result.sections[1]["data"]["content"]

    @pytest.mark.asyncio
    async def test_questions_get_default_fields(self):
        agent = _make_agent()
        agent._extractor.extract_all = AsyncMock(return_value=("Content.", 1, 0))

        topic_plan = json.dumps([{"topic": "Test", "question_count": 1, "key_facts": []}])
        # Question missing id, explanation, choices, correct_answer — should get defaults
        questions_json = json.dumps({
            "questions": [{"question": "What?"}]
        })

        mock_openai = AsyncMock()
        mock_openai.chat.completions.create = AsyncMock(
            side_effect=[_llm_response(topic_plan), _llm_response(questions_json)]
        )
        agent._openai = mock_openai

        result = await agent.run(
            sources=[Source(type=SourceType.TEXT, value="Content", label="test")],
            prompt="",
            options={},
        )

        q = result.sections[1]["data"]["questions"][0]
        assert q["id"] == 1
        assert q["explanation"] == ""
        assert "A" in q["choices"]
        assert q["correct_answer"] == "A"


# ─── JSON Parsing ───


class TestQuizJsonParsing:
    def test_parse_json_array_with_fences(self):
        agent = _make_agent()
        text = '```json\n[{"topic": "A"}]\n```'
        result = agent._parse_json_array(text)
        assert result == [{"topic": "A"}]

    def test_parse_json_object_with_fences(self):
        agent = _make_agent()
        text = '```json\n{"questions": []}\n```'
        result = agent._parse_json_object(text)
        assert result == {"questions": []}

    def test_parse_json_array_returns_empty_on_garbage(self):
        agent = _make_agent()
        result = agent._parse_json_array("not json")
        assert result == []

    def test_parse_json_object_returns_empty_on_garbage(self):
        agent = _make_agent()
        result = agent._parse_json_object("not json")
        assert result == {}
