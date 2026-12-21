"""Tests for SmartCards generator — structured output for RAG chat."""

import json
import pytest
from unittest.mock import AsyncMock, MagicMock

from app.business.rag.pipeline.smart_cards import (
    generate_smart_cards,
    RAG_SECTION_TYPES,
    ELIGIBLE_FORMAT_HINTS,
    MAX_SECTIONS,
)


def _mock_llm_response(content: str):
    """Create a mock LLM response object."""
    mock = MagicMock()
    mock.content = content
    return mock


@pytest.fixture
def mock_llm():
    return AsyncMock()


class TestGenerateSmartCards:
    """Tests for generate_smart_cards()."""

    @pytest.mark.asyncio
    async def test_returns_sections_on_valid_json(self, mock_llm):
        sections = [
            {"id": "section_1", "type": "table", "title": "Comparison", "order": 1,
             "data": {"headers": ["A", "B"], "rows": [["1", "2"]]}},
            {"id": "section_2", "type": "metric", "title": "Score", "order": 2,
             "data": {"value": "95%", "label": "Accuracy"}},
        ]
        mock_llm.generate.return_value = _mock_llm_response(json.dumps(sections))

        result = await generate_smart_cards(
            query="Compare X and Y",
            response_text="X is better than Y in many ways.",
            format_hint="table",
            llm_provider=mock_llm,
        )

        assert result is not None
        assert len(result) == 2
        assert result[0]["type"] == "table"
        assert result[1]["type"] == "metric"

    @pytest.mark.asyncio
    async def test_returns_none_on_invalid_json(self, mock_llm):
        mock_llm.generate.return_value = _mock_llm_response("This is not JSON at all.")

        result = await generate_smart_cards(
            query="Compare X and Y",
            response_text="Some response text.",
            format_hint="table",
            llm_provider=mock_llm,
        )

        assert result is None

    @pytest.mark.asyncio
    async def test_returns_none_on_timeout(self, mock_llm):
        mock_llm.generate.side_effect = TimeoutError("LLM timed out")

        result = await generate_smart_cards(
            query="Compare X and Y",
            response_text="Some response text.",
            format_hint="table",
            llm_provider=mock_llm,
        )

        assert result is None

    @pytest.mark.asyncio
    async def test_returns_none_on_value_error(self, mock_llm):
        mock_llm.generate.side_effect = ValueError("Rate limit exceeded")

        result = await generate_smart_cards(
            query="Compare X and Y",
            response_text="Some response text.",
            format_hint="table",
            llm_provider=mock_llm,
        )

        assert result is None

    @pytest.mark.asyncio
    async def test_caps_at_max_sections(self, mock_llm):
        sections = [
            {"id": f"section_{i}", "type": "table", "title": f"Table {i}", "order": i,
             "data": {"headers": ["A"], "rows": [[str(i)]]}}
            for i in range(1, 8)  # 7 sections — exceeds MAX_SECTIONS
        ]
        mock_llm.generate.return_value = _mock_llm_response(json.dumps(sections))

        result = await generate_smart_cards(
            query="Compare multiple items",
            response_text="Many items here.",
            format_hint="table",
            llm_provider=mock_llm,
        )

        assert result is not None
        assert len(result) == MAX_SECTIONS

    @pytest.mark.asyncio
    async def test_filters_excluded_types(self, mock_llm):
        sections = [
            {"id": "section_1", "type": "table", "title": "Data", "order": 1,
             "data": {"headers": ["A"], "rows": [["1"]]}},
            {"id": "section_2", "type": "flashcard", "title": "Cards", "order": 2,
             "data": {"cards": []}},
            {"id": "section_3", "type": "quiz", "title": "Quiz", "order": 3,
             "data": {"questions": []}},
        ]
        mock_llm.generate.return_value = _mock_llm_response(json.dumps(sections))

        result = await generate_smart_cards(
            query="Compare X and Y",
            response_text="Some response.",
            format_hint="table",
            llm_provider=mock_llm,
        )

        assert result is not None
        assert len(result) == 1
        assert result[0]["type"] == "table"

    @pytest.mark.asyncio
    async def test_returns_none_on_empty_response(self, mock_llm):
        result = await generate_smart_cards(
            query="Compare X and Y",
            response_text="",
            format_hint="table",
            llm_provider=mock_llm,
        )

        assert result is None
        mock_llm.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_handles_json_in_markdown_fences(self, mock_llm):
        sections = [{"id": "section_1", "type": "metric", "title": "Count", "order": 1,
                      "data": {"value": "42", "label": "Total"}}]
        fenced = f"Here are the sections:\n```json\n{json.dumps(sections)}\n```"
        mock_llm.generate.return_value = _mock_llm_response(fenced)

        result = await generate_smart_cards(
            query="How many items?",
            response_text="There are 42 items.",
            format_hint="metric",
            llm_provider=mock_llm,
        )

        assert result is not None
        assert len(result) == 1
        assert result[0]["data"]["value"] == "42"

    @pytest.mark.asyncio
    async def test_skips_list_format_hint(self, mock_llm):
        """List queries are skipped — text already handles lists well."""
        result = await generate_smart_cards(
            query="List all items",
            response_text="Here are the items: A, B, C.",
            format_hint="list",
            llm_provider=mock_llm,
        )

        assert result is None
        mock_llm.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_eligible_format_hints(self, mock_llm):
        """Only table, timeline, metric, chart are eligible."""
        assert "table" in ELIGIBLE_FORMAT_HINTS
        assert "timeline" in ELIGIBLE_FORMAT_HINTS
        assert "metric" in ELIGIBLE_FORMAT_HINTS
        assert "chart" in ELIGIBLE_FORMAT_HINTS
        assert "list" not in ELIGIBLE_FORMAT_HINTS

    @pytest.mark.asyncio
    async def test_llm_returns_empty_array(self, mock_llm):
        """LLM returns [] when SmartCards wouldn't add value."""
        mock_llm.generate.return_value = _mock_llm_response("[]")

        result = await generate_smart_cards(
            query="Compare X and Y",
            response_text="X and Y are similar.",
            format_hint="table",
            llm_provider=mock_llm,
        )

        assert result is None

    @pytest.mark.asyncio
    async def test_timeline_format_hint_is_eligible(self, mock_llm):
        sections = [{"id": "section_1", "type": "timeline", "title": "Events", "order": 1,
                      "data": {"events": [{"date": "2024-01", "title": "Event 1"}]}}]
        mock_llm.generate.return_value = _mock_llm_response(json.dumps(sections))

        result = await generate_smart_cards(
            query="Timeline of events",
            response_text="In Jan 2024 event 1 happened.",
            format_hint="timeline",
            llm_provider=mock_llm,
        )

        assert result is not None
        assert result[0]["type"] == "timeline"
