"""Tests for GeminiVideoService.

Unit tests for video/audio understanding via Gemini 2.0 Flash.
Uses google-genai SDK (Client-based API).
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.platform.llm.gemini_video_service import GeminiVideoService, VideoUnderstanding

_PATCH = "app.platform.llm.gemini_video_service.genai"


def _make_mock_client(response_text: str) -> MagicMock:
    response = MagicMock()
    response.text = response_text

    mock_client = MagicMock()
    mock_client.files = MagicMock()
    uploaded = MagicMock()
    uploaded.uri = "files/test-file-id"
    uploaded.mime_type = "video/mp4"
    mock_client.files.upload = MagicMock(return_value=uploaded)

    mock_client.aio = MagicMock()
    mock_client.aio.models = MagicMock()
    mock_client.aio.models.generate_content = AsyncMock(return_value=response)
    return mock_client


def _patch_genai(mock_genai, mock_client):
    mock_genai.Client.return_value = mock_client
    mock_genai.types = MagicMock()
    mock_genai.types.Content = MagicMock(return_value=MagicMock())
    mock_genai.types.Part = MagicMock()
    mock_genai.types.Part.from_text = MagicMock(return_value=MagicMock())
    mock_genai.types.Part.from_uri = MagicMock(return_value=MagicMock())


class TestGeminiVideoServiceUnderstanding:

    @pytest.mark.asyncio
    async def test_understand_video_returns_video_understanding(self):
        response_text = (
            "## TITLE\nTest Video\n\n"
            "## TRANSCRIPT\nThis is the transcript.\n\n"
            "## VISUAL_ELEMENTS\n- A chart\n- A diagram\n\n"
            "## STRUCTURE\n1. Introduction\n2. Main content"
        )
        mock_client = _make_mock_client(response_text)

        with patch(_PATCH) as mock_genai:
            _patch_genai(mock_genai, mock_client)
            service = GeminiVideoService(api_key="test-key")
            result = await service.understand_video("/tmp/test.mp4")

        assert isinstance(result, VideoUnderstanding)
        assert result.title == "Test Video"
        assert "transcript" in result.transcript.lower()
        assert len(result.visual_elements) == 2
        assert len(result.structure) == 2

    @pytest.mark.asyncio
    async def test_transcribe_audio_returns_text(self):
        mock_client = _make_mock_client("This is the transcribed audio text.")

        with patch(_PATCH) as mock_genai:
            _patch_genai(mock_genai, mock_client)
            service = GeminiVideoService(api_key="test-key")
            result = await service.transcribe_audio("/tmp/test.mp3")

        assert isinstance(result, str)
        assert "transcribed" in result

    @pytest.mark.asyncio
    async def test_understand_video_handles_missing_sections_gracefully(self):
        mock_client = _make_mock_client("## TRANSCRIPT\nJust some text.")

        with patch(_PATCH) as mock_genai:
            _patch_genai(mock_genai, mock_client)
            service = GeminiVideoService(api_key="test-key")
            result = await service.understand_video("/tmp/test.mp4")

        assert isinstance(result, VideoUnderstanding)
        assert result.transcript != ""
        assert result.visual_elements == []
