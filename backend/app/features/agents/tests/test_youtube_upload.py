"""Tests for YouTubeTranscriptExtractor — YouTube transcript extraction.

Extracts transcript text from YouTube videos via youtube-transcript-api.
Validates YouTube URLs, handles various URL formats, and provides
graceful error handling for private videos and missing transcripts.

Transparent to agents — extracted text feeds into same chunking pipeline.
"""

import pytest
from unittest.mock import MagicMock

from app.features.agents.extractors.youtube_extractor import YouTubeTranscriptExtractor


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_transcript_api():
    api = MagicMock()
    api.get_transcript = MagicMock(return_value=[
        {"text": "Hello and welcome", "start": 0.0, "duration": 2.5},
        {"text": "to this lecture on photosynthesis", "start": 2.5, "duration": 3.0},
    ])
    return api


@pytest.fixture
def youtube_extractor(mock_transcript_api):
    return YouTubeTranscriptExtractor(transcript_api=mock_transcript_api)


# ---------------------------------------------------------------------------
# YouTube transcript extraction
# ---------------------------------------------------------------------------

class TestYouTubeTranscriptExtraction:
    """Core YouTube transcript extraction."""

    @pytest.mark.asyncio
    async def test_extract_youtube_returns_transcript_text(
        self, youtube_extractor
    ):
        result = await youtube_extractor.extract("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        assert isinstance(result, str)
        assert "Hello and welcome" in result
        assert "photosynthesis" in result

    @pytest.mark.asyncio
    async def test_extract_youtube_includes_timestamps(
        self, youtube_extractor
    ):
        result = await youtube_extractor.extract(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            include_timestamps=True,
        )
        assert "[0:00]" in result or "0.0" in result or "00:00" in result

    @pytest.mark.asyncio
    async def test_extract_youtube_validates_youtube_url(
        self, youtube_extractor
    ):
        with pytest.raises(ValueError, match="invalid_youtube_url"):
            await youtube_extractor.extract("https://example.com/not-youtube")

    @pytest.mark.asyncio
    async def test_extract_youtube_handles_no_transcript_available(
        self, mock_transcript_api
    ):
        mock_transcript_api.get_transcript.side_effect = Exception("No transcript available")
        extractor = YouTubeTranscriptExtractor(transcript_api=mock_transcript_api)
        with pytest.raises(ValueError, match="transcript_not_available"):
            await extractor.extract("https://www.youtube.com/watch?v=abc12345678")

    @pytest.mark.asyncio
    async def test_extract_youtube_handles_private_video(
        self, mock_transcript_api
    ):
        mock_transcript_api.get_transcript.side_effect = Exception("Video is private")
        extractor = YouTubeTranscriptExtractor(transcript_api=mock_transcript_api)
        with pytest.raises(ValueError, match="transcript_not_available"):
            await extractor.extract("https://www.youtube.com/watch?v=prv12345678")

    @pytest.mark.asyncio
    async def test_extract_youtube_extracts_video_id_from_various_url_formats(
        self, youtube_extractor, mock_transcript_api
    ):
        urls = [
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://youtu.be/dQw4w9WgXcQ",
            "https://youtube.com/watch?v=dQw4w9WgXcQ",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10s",
        ]
        for url in urls:
            await youtube_extractor.extract(url)
        # All calls should extract the same video ID
        assert mock_transcript_api.get_transcript.call_count == 4
        for call in mock_transcript_api.get_transcript.call_args_list:
            video_id = call.args[0] if call.args else call.kwargs.get("video_id")
            assert video_id == "dQw4w9WgXcQ"
