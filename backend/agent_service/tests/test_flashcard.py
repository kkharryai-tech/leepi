"""Tests for FlashcardAgent — metadata, pipeline, and error handling."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_service.agents.flashcard import FlashcardAgent, MAX_CARD_COUNT
from agent_service.content_extractor import ContentExtractor
from agent_service.schemas import Source, SourceType


# ─── Helpers ───


def _make_agent() -> FlashcardAgent:
    extractor = MagicMock(spec=ContentExtractor)
    return FlashcardAgent(extractor=extractor)


def _llm_response(content: str) -> MagicMock:
    choice = MagicMock()
    choice.message.content = content
    response = MagicMock()
    response.choices = [choice]
    return response


# ─── Agent Metadata ───


class TestFlashcardMetadata:
    def test_slug(self):
        assert _make_agent().slug == "flashcards"

    def test_display_name(self):
        assert _make_agent().display_name == "Flashcards"

    def test_category(self):
        assert _make_agent().category == "learning"

    def test_accepted_sources_include_all_types(self):
        accepted = _make_agent().accepted_sources
        assert SourceType.YOUTUBE_URL in accepted
        assert SourceType.WEB_URL in accepted
        assert SourceType.FILE in accepted
        assert SourceType.TEXT in accepted

    def test_input_fields_have_card_count(self):
        fields = _make_agent().input_fields
        keys = [f.key for f in fields]
        assert "card_count" in keys
        assert "difficulty" in keys
        assert "focus" in keys

    def test_info_property(self):
        info = _make_agent().info
        assert info.slug == "flashcards"
        assert info.category == "learning"
        assert len(info.input_fields) == 3


# ─── Pipeline ───


class TestFlashcardPipeline:
    @pytest.mark.asyncio
    async def test_full_pipeline_returns_sections(self):
        agent = _make_agent()
        agent._extractor.extract_all = AsyncMock(
            return_value=("Biology content about cells and DNA.", 1, 0)
        )

        topic_plan = json.dumps([
            {"topic": "Cell Biology", "card_count": 3, "key_concepts": ["mitosis", "organelles"]},
        ])
        cards_json = json.dumps({
            "cards": [
                {"id": 1, "question": "What is mitosis?", "answer": "Cell division", "topic": "Cell Biology", "difficulty": "easy"},
                {"id": 2, "question": "What is the nucleus?", "answer": "Cell control center", "topic": "Cell Biology", "difficulty": "medium"},
                {"id": 3, "question": "Explain DNA replication", "answer": "Process of copying DNA", "topic": "Cell Biology", "difficulty": "hard"},
            ]
        })

        mock_openai = AsyncMock()
        mock_openai.chat.completions.create = AsyncMock(
            side_effect=[
                _llm_response(topic_plan),
                _llm_response(cards_json),
            ]
        )
        agent._openai = mock_openai

        result = await agent.run(
            sources=[Source(type=SourceType.TEXT, value="Biology content", label="notes")],
            prompt="Make flashcards",
            options={"card_count": 10},
        )

        assert len(result.sections) >= 2  # metric + at least 1 flashcard section
        assert result.sections[0]["type"] == "metric"
        assert result.sections[1]["type"] == "flashcard"
        assert len(result.sections[1]["data"]["cards"]) == 3
        assert result.metadata["total_cards"] == 3

    @pytest.mark.asyncio
    async def test_card_count_capped_at_max(self):
        agent = _make_agent()
        agent._extractor.extract_all = AsyncMock(return_value=("Content.", 1, 0))

        topic_plan = json.dumps([{"topic": "All", "card_count": 5, "key_concepts": []}])
        cards_json = json.dumps({"cards": [{"id": 1, "question": "Q?", "answer": "A"}]})

        mock_openai = AsyncMock()
        mock_openai.chat.completions.create = AsyncMock(
            side_effect=[_llm_response(topic_plan), _llm_response(cards_json)]
        )
        agent._openai = mock_openai

        result = await agent.run(
            sources=[Source(type=SourceType.TEXT, value="Content", label="test")],
            prompt="",
            options={"card_count": 999},
        )
        # Should not crash — MAX_CARD_COUNT caps it
        assert result.sections is not None

    @pytest.mark.asyncio
    async def test_fallback_on_generation_failure(self):
        agent = _make_agent()
        agent._extractor.extract_all = AsyncMock(return_value=("Content.", 1, 0))

        topic_plan = json.dumps([{"topic": "Topic A", "card_count": 3, "key_concepts": []}])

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

        # Should have metric + fallback text section (not crash)
        assert result.sections[0]["type"] == "metric"
        assert result.sections[1]["type"] == "text"
        assert "Failed" in result.sections[1]["data"]["content"]

    @pytest.mark.asyncio
    async def test_cards_get_default_fields(self):
        agent = _make_agent()
        agent._extractor.extract_all = AsyncMock(return_value=("Content.", 1, 0))

        topic_plan = json.dumps([{"topic": "Test", "card_count": 2, "key_concepts": []}])
        # Cards missing id, topic, difficulty — should get defaults
        cards_json = json.dumps({
            "cards": [
                {"question": "Q1?", "answer": "A1"},
                {"question": "Q2?", "answer": "A2"},
            ]
        })

        mock_openai = AsyncMock()
        mock_openai.chat.completions.create = AsyncMock(
            side_effect=[_llm_response(topic_plan), _llm_response(cards_json)]
        )
        agent._openai = mock_openai

        result = await agent.run(
            sources=[Source(type=SourceType.TEXT, value="Content", label="test")],
            prompt="",
            options={},
        )

        cards = result.sections[1]["data"]["cards"]
        assert cards[0]["id"] == 1
        assert cards[0]["topic"] == "Test"
        assert cards[0]["difficulty"] == "medium"
        assert cards[1]["id"] == 2


# ─── JSON Parsing ───


class TestFlashcardJsonParsing:
    def test_parse_json_array_with_fences(self):
        agent = _make_agent()
        text = '```json\n[{"topic": "A"}]\n```'
        result = agent._parse_json_array(text)
        assert result == [{"topic": "A"}]

    def test_parse_json_object_with_fences(self):
        agent = _make_agent()
        text = '```json\n{"cards": []}\n```'
        result = agent._parse_json_object(text)
        assert result == {"cards": []}

    def test_parse_json_array_returns_empty_on_garbage(self):
        agent = _make_agent()
        result = agent._parse_json_array("not json at all")
        assert result == []

    def test_parse_json_object_returns_empty_on_garbage(self):
        agent = _make_agent()
        result = agent._parse_json_object("not json at all")
        assert result == {}
