"""YouTubeTranscriptExtractor — extracts transcript text from YouTube videos.

Uses youtube-transcript-api to fetch auto-generated or manual transcripts.
Validates YouTube URLs, handles various URL formats (youtube.com, youtu.be),
and provides graceful error handling for private videos and missing transcripts.

Extracted text feeds into the same chunking/embedding pipeline as file
uploads — transparent to agents.

Typical usage:
    extractor = YouTubeTranscriptExtractor(transcript_api=yt_api)
    text = await extractor.extract("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
"""

import logging
import re
from typing import Any, Optional
from urllib.parse import urlparse, parse_qs

logger = logging.getLogger(__name__)

# Patterns for extracting YouTube video IDs from various URL formats
YOUTUBE_PATTERNS = [
    # Standard: youtube.com/watch?v=VIDEO_ID
    re.compile(r"(?:youtube\.com/watch\?.*v=)([\w-]{11})"),
    # Short: youtu.be/VIDEO_ID
    re.compile(r"(?:youtu\.be/)([\w-]{11})"),
    # Embed: youtube.com/embed/VIDEO_ID
    re.compile(r"(?:youtube\.com/embed/)([\w-]{11})"),
]


class YouTubeTranscriptExtractor:
    """Extracts transcript text from YouTube videos.

    Supports multiple URL formats (youtube.com, youtu.be, embed links).
    Optionally includes timestamps in the output.

    Attributes:
        _transcript_api: youtube-transcript-api instance or mock.
    """

    def __init__(self, transcript_api: Any) -> None:
        """Initialize YouTubeTranscriptExtractor.

        Args:
            transcript_api: Object with get_transcript(video_id) method.
        """
        self._transcript_api = transcript_api

    async def extract(
        self,
        url: str,
        include_timestamps: bool = False,
    ) -> str:
        """Extract transcript text from a YouTube video URL.

        Args:
            url: YouTube video URL.
            include_timestamps: If True, prefix each segment with its timestamp.

        Returns:
            Concatenated transcript text.

        Raises:
            ValueError: If URL is not a valid YouTube URL or transcript unavailable.
        """
        video_id = self._extract_video_id(url)
        if not video_id:
            raise ValueError(f"invalid_youtube_url url={url}")

        try:
            segments = self._transcript_api.get_transcript(video_id)
        except Exception as e:
            logger.warning(f"youtube_transcript_failed video_id={video_id} error={e}")
            raise ValueError(
                f"transcript_not_available video_id={video_id} error={e}"
            ) from e

        if not segments:
            raise ValueError(f"transcript_not_available video_id={video_id} reason=empty")

        # Build text from segments
        lines = []
        for segment in segments:
            text = segment.get("text", "")
            if include_timestamps:
                start = segment.get("start", 0.0)
                timestamp = self._format_timestamp(start)
                lines.append(f"[{timestamp}] {text}")
            else:
                lines.append(text)

        result = " ".join(lines)
        logger.info(f"youtube_transcript_extracted video_id={video_id} chars={len(result)}")
        return result

    def _extract_video_id(self, url: str) -> Optional[str]:
        """Extract video ID from various YouTube URL formats.

        Args:
            url: YouTube URL string.

        Returns:
            11-character video ID, or None if not a YouTube URL.
        """
        for pattern in YOUTUBE_PATTERNS:
            match = pattern.search(url)
            if match:
                return match.group(1)
        return None

    def _format_timestamp(self, seconds: float) -> str:
        """Format seconds into MM:SS timestamp.

        Args:
            seconds: Time in seconds.

        Returns:
            Formatted timestamp string (e.g., "1:30").
        """
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}:{secs:02d}"
