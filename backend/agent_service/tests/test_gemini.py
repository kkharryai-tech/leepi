"""Tests for GeminiVideoService — URL parsing, response parsing, fallback behaviour."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_service.gemini import (
    GeminiVideoService,
    VideoUnderstanding,
    extract_video_id,
    is_youtube_url,
)


# ─── extract_video_id ───


class TestExtractVideoId:
    def test_standard_watch_url(self):
        assert extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_short_youtu_be(self):
        assert extract_video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_embed_url(self):
        assert extract_video_id("https://www.youtube.com/embed/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_watch_url_with_extra_params(self):
        vid = extract_video_id("https://youtube.com/watch?list=PL1&v=dQw4w9WgXcQ&t=120")
        assert vid == "dQw4w9WgXcQ"

    def test_non_youtube_url_returns_none(self):
        assert extract_video_id("https://vimeo.com/123456") is None

    def test_plain_domain_returns_none(self):
        assert extract_video_id("https://example.com") is None

    def test_empty_string_returns_none(self):
        assert extract_video_id("") is None


# ─── is_youtube_url ───


class TestIsYoutubeUrl:
    def test_youtube_watch_url(self):
        assert is_youtube_url("https://www.youtube.com/watch?v=abc123de456") is True

    def test_short_url(self):
        assert is_youtube_url("https://youtu.be/abc123de456") is True

    def test_non_youtube_returns_false(self):
        assert is_youtube_url("https://example.com") is False

    def test_empty_string_returns_false(self):
        assert is_youtube_url("") is False


# ─── GeminiVideoService._parse_gemini_response ───


class TestParseGeminiResponse:
    def setup_method(self):
        self.service = GeminiVideoService()

    def test_full_response_parsed(self):
        text = (
            "## TITLE\nAI Agents: The Future\n\n"
            "## TRANSCRIPT\nWelcome to our talk about AI.\n\n"
            "## VISUAL_ELEMENTS\n- Slide: Introduction\n- Chart: Market Growth\n\n"
            "## STRUCTURE\n1. Introduction\n2. Market Analysis"
        )
        result = self.service._parse_gemini_response(text)
        assert result.title == "AI Agents: The Future"
        assert "Welcome to our talk about AI." in result.transcript
        assert "Slide: Introduction" in result.visual_elements
        assert "Chart: Market Growth" in result.visual_elements
        assert len(result.structure) == 2
        assert result.source == "gemini"

    def test_missing_sections_fall_back_gracefully(self):
        text = "Some plain text with no section markers at all"
        result = self.service._parse_gemini_response(text)
        # Falls back to using full text as transcript
        assert result.transcript == text
        assert result.title == ""
        assert result.visual_elements == []
        assert result.structure == []

    def test_only_transcript_section(self):
        text = "## TRANSCRIPT\nHello world content here"
        result = self.service._parse_gemini_response(text)
        assert result.transcript == "Hello world content here"
        assert result.title == ""

    def test_visual_elements_stripped_of_bullet_chars(self):
        text = "## VISUAL_ELEMENTS\n- Slide one\n• Slide two\n* Slide three"
        result = self.service._parse_gemini_response(text)
        assert "Slide one" in result.visual_elements
        assert "Slide two" in result.visual_elements
        assert "Slide three" in result.visual_elements
        # Bullet chars must be stripped
        assert not any(v.startswith(("-", "•", "*")) for v in result.visual_elements)

    def test_structure_lines_parsed(self):
        text = "## STRUCTURE\n1. Opening\n2. Main Content\n3. Conclusion"
        result = self.service._parse_gemini_response(text)
        assert len(result.structure) == 3
        assert result.structure[0] == {"section": "Opening"}


# ─── GeminiVideoService.understand_video ───


class TestUnderstandVideo:
    def setup_method(self):
        self.service = GeminiVideoService()

    @pytest.mark.asyncio
    async def test_invalid_url_raises_value_error(self):
        with pytest.raises(ValueError, match="Invalid YouTube URL"):
            await self.service.understand_video("https://example.com/not-youtube")

    @pytest.mark.asyncio
    async def test_uses_gemini_when_api_key_configured(self):
        expected = VideoUnderstanding(
            transcript="Full transcript here",
            visual_elements=["Slide: AI Overview"],
            title="AI Talk",
            source="gemini",
        )
        with patch("agent_service.gemini.config") as mock_cfg, \
             patch.object(self.service, "_gemini_understand", return_value=expected) as mock_gem:
            mock_cfg.gemini_api_key = "test-api-key"
            result = await self.service.understand_video("https://youtu.be/dQw4w9WgXcQ")

        assert result.source == "gemini"
        assert result.transcript == "Full transcript here"
        mock_gem.assert_called_once()

    @pytest.mark.asyncio
    async def test_falls_back_to_transcript_api_when_gemini_fails(self):
        fallback = VideoUnderstanding(
            transcript="Fallback transcript",
            title="YouTube video dQw4w9WgXcQ",
            source="youtube_transcript_api",
        )
        with patch("agent_service.gemini.config") as mock_cfg, \
             patch.object(self.service, "_gemini_understand", side_effect=RuntimeError("Quota")), \
             patch.object(self.service, "_transcript_fallback", return_value=fallback) as mock_fb:
            mock_cfg.gemini_api_key = "test-api-key"
            result = await self.service.understand_video("https://youtu.be/dQw4w9WgXcQ")

        assert result.source == "youtube_transcript_api"
        mock_fb.assert_called_once_with("dQw4w9WgXcQ")

    @pytest.mark.asyncio
    async def test_skips_gemini_when_no_api_key(self):
        fallback = VideoUnderstanding(
            transcript="Transcript only",
            source="youtube_transcript_api",
        )
        with patch("agent_service.gemini.config") as mock_cfg, \
             patch.object(self.service, "_gemini_understand") as mock_gem, \
             patch.object(self.service, "_transcript_fallback", return_value=fallback) as mock_fb:
            mock_cfg.gemini_api_key = ""
            result = await self.service.understand_video("https://youtu.be/dQw4w9WgXcQ")

        mock_gem.assert_not_called()
        mock_fb.assert_called_once_with("dQw4w9WgXcQ")
        assert result.source == "youtube_transcript_api"


# ─── GeminiVideoService._transcript_fallback ───


class TestTranscriptFallback:
    def setup_method(self):
        self.service = GeminiVideoService()

    @pytest.mark.asyncio
    async def test_success_joins_text_entries(self):
        # youtube-transcript-api >= 1.0 returns snippet objects with .text attribute
        snippet1 = MagicMock()
        snippet1.text = "Hello"
        snippet2 = MagicMock()
        snippet2.text = "world"
        mock_snippets = [snippet1, snippet2]

        mock_api_instance = MagicMock()
        mock_api_cls = MagicMock(return_value=mock_api_instance)

        with patch("youtube_transcript_api.YouTubeTranscriptApi", mock_api_cls), \
             patch("asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
            mock_thread.return_value = mock_snippets
            result = await self.service._transcript_fallback("dQw4w9WgXcQ")

        assert result.transcript == "Hello world"
        assert result.source == "youtube_transcript_api"
        assert "dQw4w9WgXcQ" in result.title
        # Verify instance was created and .fetch was passed to to_thread
        mock_api_cls.assert_called_once_with()
        mock_thread.assert_called_once_with(mock_api_instance.fetch, "dQw4w9WgXcQ")

    @pytest.mark.asyncio
    async def test_failure_raises_value_error(self):
        mock_api_instance = MagicMock()
        mock_api_cls = MagicMock(return_value=mock_api_instance)

        with patch("youtube_transcript_api.YouTubeTranscriptApi", mock_api_cls), \
             patch("asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
            mock_thread.side_effect = Exception("Transcript disabled")
            with pytest.raises(ValueError, match="Could not get transcript"):
                await self.service._transcript_fallback("dQw4w9WgXcQ")
