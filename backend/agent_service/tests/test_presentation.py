"""Tests for PresentationAgent — full pipeline with mocked LLM and extractors."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_service.agents.presentation import (
    ExtractedContent,
    PresentationAgent,
    SlideBrief,
    VALID_SECTION_TYPES,
)
from agent_service.gemini import GeminiVideoService, VideoUnderstanding
from agent_service.schemas import Source, SourceType
from agent_service.url_extractor import UrlContent, UrlContentExtractor


# ─── Helpers ───

def _make_agent() -> PresentationAgent:
    gemini = MagicMock(spec=GeminiVideoService)
    url_extractor = MagicMock(spec=UrlContentExtractor)
    return PresentationAgent(gemini=gemini, url_extractor=url_extractor)


def _llm_response(content: str) -> MagicMock:
    """Build an OpenAI-shaped response object."""
    choice = MagicMock()
    choice.message.content = content
    response = MagicMock()
    response.choices = [choice]
    return response


# ─── Agent metadata ───


class TestAgentMetadata:
    def test_slug(self):
        agent = _make_agent()
        assert agent.slug == "presentation"

    def test_accepted_sources_include_all_types(self):
        agent = _make_agent()
        accepted = agent.accepted_sources
        assert SourceType.YOUTUBE_URL in accepted
        assert SourceType.WEB_URL in accepted
        assert SourceType.FILE in accepted
        assert SourceType.TEXT in accepted

    def test_max_sources_is_10(self):
        agent = _make_agent()
        assert agent.max_sources == 10

    def test_info_property_returns_agent_info(self):
        agent = _make_agent()
        info = agent.info
        assert info.slug == "presentation"
        assert info.max_sources == 10
        assert len(info.input_fields) > 0


# ─── _extract_source ───


class TestExtractSource:
    @pytest.mark.asyncio
    async def test_extracts_youtube_source_via_gemini(self):
        agent = _make_agent()
        understanding = VideoUnderstanding(
            transcript="This video talks about AI.",
            visual_elements=["Slide: AI Overview"],
            title="AI Introduction",
            source="gemini",
        )
        agent._gemini.understand_video = AsyncMock(return_value=understanding)

        source = Source(
            type=SourceType.YOUTUBE_URL,
            value="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            label="AI Talk",
        )
        result = await agent._extract_source(source)

        assert result.text == "This video talks about AI."
        assert result.title == "AI Introduction"
        assert result.source_type == "youtube"
        assert "Slide: AI Overview" in result.visual_elements

    @pytest.mark.asyncio
    async def test_extracts_web_url_source(self):
        agent = _make_agent()
        url_content = UrlContent(
            text="Article about agents.",
            title="AI Agents 2024",
            url="https://example.com",
            word_count=3,
        )
        agent._url_extractor.extract = AsyncMock(return_value=url_content)

        source = Source(
            type=SourceType.WEB_URL,
            value="https://example.com/article",
            label="Article",
        )
        result = await agent._extract_source(source)

        assert result.text == "Article about agents."
        assert result.title == "AI Agents 2024"
        assert result.source_type == "web"

    @pytest.mark.asyncio
    async def test_extracts_file_source_from_value(self):
        agent = _make_agent()
        source = Source(
            type=SourceType.FILE,
            value="Extracted PDF text content about AI.",
            label="report.pdf",
        )
        result = await agent._extract_source(source)

        assert result.text == "Extracted PDF text content about AI."
        assert result.title == "report.pdf"
        assert result.source_type == "file"

    @pytest.mark.asyncio
    async def test_extracts_text_source_directly(self):
        agent = _make_agent()
        source = Source(type=SourceType.TEXT, value="User pasted notes.", label="Notes")
        result = await agent._extract_source(source)

        assert result.text == "User pasted notes."
        assert result.source_type == "text"

    @pytest.mark.asyncio
    async def test_web_url_that_is_youtube_routed_to_gemini(self):
        agent = _make_agent()
        understanding = VideoUnderstanding(
            transcript="Video content",
            source="gemini",
        )
        agent._gemini.understand_video = AsyncMock(return_value=understanding)

        source = Source(
            type=SourceType.WEB_URL,
            value="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            label="YouTube via WEB_URL",
        )
        result = await agent._extract_source(source)

        agent._gemini.understand_video.assert_called_once()
        assert result.source_type == "youtube"


# ─── _merge_sources ───


class TestMergeSources:
    def test_merges_with_source_headers(self):
        agent = _make_agent()
        contents = [
            ExtractedContent(text="Text A", title="Source A", source_type="text"),
            ExtractedContent(text="Text B", title="Source B", source_type="web"),
        ]
        merged = agent._merge_sources(contents)
        assert "[Source: Source A (text)]" in merged
        assert "Text A" in merged
        assert "[Source: Source B (web)]" in merged
        assert "Text B" in merged

    def test_includes_visual_elements_section(self):
        agent = _make_agent()
        contents = [
            ExtractedContent(
                text="Transcript",
                title="Video",
                source_type="youtube",
                visual_elements=["Slide 1", "Slide 2"],
            )
        ]
        merged = agent._merge_sources(contents)
        assert "[Visual elements from Video]" in merged
        assert "Slide 1" in merged
        assert "Slide 2" in merged

    def test_truncates_at_100k_chars(self):
        agent = _make_agent()
        contents = [
            ExtractedContent(text="x" * 120_000, title="Big", source_type="text")
        ]
        merged = agent._merge_sources(contents)
        assert len(merged) <= 100_050  # header + truncation message add ~30 chars
        assert "[Content truncated]" in merged

    def test_no_visual_elements_skips_section(self):
        agent = _make_agent()
        contents = [ExtractedContent(text="Just text", title="Doc", source_type="file")]
        merged = agent._merge_sources(contents)
        assert "[Visual elements" not in merged


# ─── _parse_json_array and _parse_json_object ───


class TestJsonParsing:
    def setup_method(self):
        self.agent = _make_agent()

    def test_parse_json_array_clean(self):
        text = '[{"slide_num": 1, "title": "Intro", "type": "header", "brief": "Title slide"}]'
        result = self.agent._parse_json_array(text)
        assert len(result) == 1
        assert result[0]["title"] == "Intro"

    def test_parse_json_array_with_markdown_fence(self):
        text = "Here is the JSON:\n```json\n[{\"slide_num\": 1}]\n```"
        result = self.agent._parse_json_array(text)
        assert len(result) == 1

    def test_parse_json_array_invalid_returns_empty(self):
        result = self.agent._parse_json_array("not valid json at all!")
        assert result == []

    def test_parse_json_object_clean(self):
        text = '{"type": "header", "title": "Intro", "data": {"content": "Hello"}}'
        result = self.agent._parse_json_object(text)
        assert result["type"] == "header"
        assert result["data"]["content"] == "Hello"

    def test_parse_json_object_with_surrounding_text(self):
        text = 'Here is the slide: {"type": "text", "title": "Body", "data": {}}'
        result = self.agent._parse_json_object(text)
        assert result["type"] == "text"

    def test_parse_json_object_invalid_returns_empty_dict(self):
        result = self.agent._parse_json_object("totally broken {{")
        assert result == {}


# ─── _generate_outline ───


class TestGenerateOutline:
    @pytest.mark.asyncio
    async def test_returns_slide_briefs(self):
        agent = _make_agent()
        outline_json = json.dumps([
            {"slide_num": 1, "title": "Title", "type": "header", "brief": "Title slide", "relevant_context_hint": ""},
            {"slide_num": 2, "title": "Agenda", "type": "list", "brief": "5 items", "relevant_context_hint": ""},
        ])

        mock_openai = AsyncMock()
        mock_openai.chat.completions.create = AsyncMock(return_value=_llm_response(outline_json))

        with patch.object(agent, "_get_openai", return_value=mock_openai):
            briefs = await agent._generate_outline(
                context="Some context",
                data_map="DOMAIN: Technology\n\n1. NUMBERS: None found.",
                prompt="Make a presentation",
                options={"audience": "General", "style": "Professional"},
                slide_count=2,
            )

        assert len(briefs) == 2
        assert briefs[0].type == "header"
        assert briefs[1].type == "list"
        assert briefs[0].slide_num == 1

    @pytest.mark.asyncio
    async def test_invalid_slide_type_defaults_to_text(self):
        agent = _make_agent()
        outline_json = json.dumps([
            {"slide_num": 1, "title": "Slide", "type": "invalid_type", "brief": "..."},
        ])

        mock_openai = AsyncMock()
        mock_openai.chat.completions.create = AsyncMock(return_value=_llm_response(outline_json))

        with patch.object(agent, "_get_openai", return_value=mock_openai):
            briefs = await agent._generate_outline("ctx", "DOMAIN: General", "", {}, 1)

        assert briefs[0].type == "text"

    @pytest.mark.asyncio
    async def test_truncates_to_requested_slide_count(self):
        agent = _make_agent()
        # Return 5 briefs but only request 3
        outline_json = json.dumps([
            {"slide_num": i, "title": f"Slide {i}", "type": "text", "brief": ""}
            for i in range(1, 6)
        ])

        mock_openai = AsyncMock()
        mock_openai.chat.completions.create = AsyncMock(return_value=_llm_response(outline_json))

        with patch.object(agent, "_get_openai", return_value=mock_openai):
            briefs = await agent._generate_outline("ctx", "DOMAIN: General", "", {}, 3)

        assert len(briefs) == 3


# ─── _generate_slide ───


class TestGenerateSlide:
    @pytest.mark.asyncio
    async def test_returns_valid_section(self):
        agent = _make_agent()
        brief = SlideBrief(
            slide_num=1, title="Introduction", type="header", brief="Title slide about AI"
        )
        outline = [brief]
        slide_json = '{"type": "header", "title": "Introduction", "data": {"content": "AI Talk", "subtitle": "2024"}}'

        mock_openai = AsyncMock()
        mock_openai.chat.completions.create = AsyncMock(return_value=_llm_response(slide_json))

        with patch.object(agent, "_get_openai", return_value=mock_openai):
            result = await agent._generate_slide(brief, "context", "DOMAIN: General", outline, "make slides", {})

        assert result["type"] == "header"
        assert result["title"] == "Introduction"
        assert "data" in result

    @pytest.mark.asyncio
    async def test_defaults_type_and_title_when_missing(self):
        agent = _make_agent()
        brief = SlideBrief(slide_num=2, title="Agenda", type="text", brief="Agenda items")

        mock_openai = AsyncMock()
        # Response is missing type and title — defaults applied from brief
        mock_openai.chat.completions.create = AsyncMock(return_value=_llm_response('{"data": {}}'))

        with patch.object(agent, "_get_openai", return_value=mock_openai):
            result = await agent._generate_slide(brief, "ctx", "DOMAIN: General", [brief], "", {})

        assert result["type"] == "text"
        assert result["title"] == "Agenda"
        # Empty text gets fallback content from title
        assert result["data"]["content"] == "Agenda"

    @pytest.mark.asyncio
    async def test_invalid_type_normalised_to_text(self):
        agent = _make_agent()
        brief = SlideBrief(slide_num=1, title="Slide", type="text", brief="Content")

        mock_openai = AsyncMock()
        mock_openai.chat.completions.create = AsyncMock(
            return_value=_llm_response('{"type": "not_a_real_type", "title": "S", "data": {}}')
        )

        with patch.object(agent, "_get_openai", return_value=mock_openai):
            result = await agent._generate_slide(brief, "ctx", "DOMAIN: General", [brief], "", {})

        assert result["type"] == "text"


# ─── Full run() pipeline ───


class TestRun:
    @pytest.mark.asyncio
    async def test_full_pipeline_produces_sections(self):
        agent = _make_agent()

        # Source extraction
        agent._gemini.understand_video = AsyncMock(
            return_value=VideoUnderstanding(transcript="Full video transcript", source="gemini")
        )

        # Outline + all-slides (single_call mode)
        outline_json = json.dumps([
            {"slide_num": 1, "title": "Title", "type": "header", "brief": "Opening slide"},
            {"slide_num": 2, "title": "Summary", "type": "list", "brief": "Key points"},
        ])
        all_slides_json = json.dumps([
            {"type": "header", "title": "Title", "data": {"content": "AI Talk"}},
            {"type": "list", "title": "Summary", "data": {"style": "unordered", "items": ["Point 1"]}},
        ])

        data_map_response = "DOMAIN: Technology\n\n1. NUMBERS: None found."

        mock_openai = AsyncMock()
        mock_openai.chat.completions.create = AsyncMock(
            side_effect=[
                _llm_response(data_map_response),  # Phase 0: data map
                _llm_response(outline_json),         # Phase 1: outline
                _llm_response(all_slides_json),      # Phase 2: all slides (single call)
            ]
        )

        sources = [Source(type=SourceType.YOUTUBE_URL, value="https://youtu.be/dQw4w9WgXcQ")]

        with patch.object(agent, "_get_openai", return_value=mock_openai):
            response = await agent.run(
                sources=sources,
                prompt="Make a presentation",
                options={"slide_count": 2, "audience": "General", "style": "Professional"},
            )

        assert len(response.sections) == 2
        assert response.sections[0]["type"] == "header"
        assert response.metadata["sources_processed"] == 1

    @pytest.mark.asyncio
    async def test_all_sources_fail_raises_value_error(self):
        agent = _make_agent()
        agent._gemini.understand_video = AsyncMock(side_effect=RuntimeError("Gemini down"))

        sources = [Source(type=SourceType.YOUTUBE_URL, value="https://youtu.be/dQw4w9WgXcQ")]

        with pytest.raises(ValueError, match="All source extractions failed"):
            await agent.run(sources=sources, prompt="", options={"slide_count": 5})

    @pytest.mark.asyncio
    async def test_failed_slide_replaced_with_fallback(self):
        agent = _make_agent()

        # Successful extraction
        agent._url_extractor.extract = AsyncMock(
            return_value=UrlContent(text="Web content", title="Article", url="https://x.com", word_count=2)
        )

        outline_json = json.dumps([
            {"slide_num": 1, "title": "Intro", "type": "header", "brief": "Title"},
        ])

        mock_openai = AsyncMock()
        mock_openai.chat.completions.create = AsyncMock(
            side_effect=[
                _llm_response("DOMAIN: General\n\n1. NUMBERS: None found."),  # data map
                _llm_response(outline_json),                                    # outline
                _llm_response("not valid json at all"),                         # single_call returns garbage
                RuntimeError("OpenAI failed for this slide"),                   # per_slide fallback also fails
            ]
        )

        sources = [Source(type=SourceType.WEB_URL, value="https://example.com")]

        with patch.object(agent, "_get_openai", return_value=mock_openai):
            response = await agent.run(sources=sources, prompt="", options={"slide_count": 1})

        # Fallback text section injected instead of raising
        assert len(response.sections) == 1
        assert response.sections[0]["type"] == "text"
        assert "Content" in response.sections[0]["data"]["content"]
