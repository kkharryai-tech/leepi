"""Gemini video understanding service — full visual + audio analysis."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from agent_service.config import config

logger = logging.getLogger(__name__)

YOUTUBE_PATTERNS = [
    re.compile(r"(?:youtube\.com/watch\?.*v=)([\w-]{11})"),
    re.compile(r"(?:youtu\.be/)([\w-]{11})"),
    re.compile(r"(?:youtube\.com/embed/)([\w-]{11})"),
]


@dataclass
class VideoUnderstanding:
    """Result of Gemini video understanding."""

    transcript: str
    visual_elements: list[str] = field(default_factory=list)
    title: str = ""
    structure: list[dict] = field(default_factory=list)
    source: str = "gemini"


def extract_video_id(url: str) -> str | None:
    """Extract YouTube video ID from various URL formats."""
    for pattern in YOUTUBE_PATTERNS:
        match = pattern.search(url)
        if match:
            return match.group(1)
    return None


def is_youtube_url(url: str) -> bool:
    return extract_video_id(url) is not None


class GeminiVideoService:
    """Full video understanding via Gemini 2.5 Flash.

    Uses the google-genai SDK (replaces deprecated google-generativeai).
    Analyzes both audio (transcript) and visuals (slides, diagrams, code)
    from YouTube videos. Falls back to text-only transcript on failure.
    """

    def __init__(self) -> None:
        self._client = None

    def _get_client(self):
        if self._client is None:
            if not config.gemini_api_key:
                raise ValueError("GEMINI_API_KEY not configured")
            from google import genai

            self._client = genai.Client(api_key=config.gemini_api_key)
        return self._client

    async def understand_video(self, youtube_url: str) -> VideoUnderstanding:
        """Analyze a YouTube video with full visual + audio understanding.

        Falls back to text-only transcript (youtube-transcript-api) if
        Gemini fails or is unavailable.
        """
        video_id = extract_video_id(youtube_url)
        if not video_id:
            raise ValueError(f"Invalid YouTube URL: {youtube_url}")

        # Try Gemini first
        if config.gemini_api_key:
            try:
                return await self._gemini_understand(youtube_url, video_id)
            except Exception as e:
                logger.warning(f"Gemini video understanding failed error={e}, falling back to transcript")

        # Fallback: text-only transcript
        return await self._transcript_fallback(video_id)

    async def _gemini_understand(
        self, url: str, video_id: str
    ) -> VideoUnderstanding:
        """Use Gemini to analyze video with full multimodal understanding."""
        from google.genai import types

        client = self._get_client()

        prompt = (
            "Analyze this YouTube video comprehensively. Provide:\n"
            "1. TRANSCRIPT: Full transcript of all spoken words\n"
            "2. VISUAL_ELEMENTS: Description of any slides, diagrams, charts, "
            "code, or important visual content shown on screen\n"
            "3. STRUCTURE: The video's sections/chapters with timestamps\n"
            "4. TITLE: The video's topic/title\n\n"
            "Format your response as:\n"
            "## TITLE\n<title>\n\n"
            "## TRANSCRIPT\n<full transcript>\n\n"
            "## VISUAL_ELEMENTS\n<bullet list of visual descriptions>\n\n"
            "## STRUCTURE\n<numbered list of sections>"
        )

        # Pass YouTube URL as a FileData Part so Gemini actually watches the video
        # (raw string URLs are treated as text, causing hallucinated content)
        video_part = types.Part(
            file_data=types.FileData(file_uri=url, mime_type="video/mp4"),
        )
        response = await client.aio.models.generate_content(
            model=config.gemini_model,
            contents=[prompt, video_part],
        )

        text = response.text
        return self._parse_gemini_response(text)

    def _parse_gemini_response(self, text: str) -> VideoUnderstanding:
        """Parse structured Gemini response into VideoUnderstanding."""
        title = ""
        transcript = ""
        visual_elements: list[str] = []
        structure: list[dict] = []

        sections = re.split(r"##\s+", text)
        for section in sections:
            section = section.strip()
            if not section:
                continue
            upper = section.upper()
            if upper.startswith("TITLE"):
                title = section.split("\n", 1)[-1].strip()
            elif upper.startswith("TRANSCRIPT"):
                transcript = section.split("\n", 1)[-1].strip()
            elif upper.startswith("VISUAL"):
                lines = section.split("\n")[1:]
                visual_elements = [
                    line.lstrip("- •*").strip()
                    for line in lines
                    if line.strip()
                ]
            elif upper.startswith("STRUCTURE"):
                lines = section.split("\n")[1:]
                for line in lines:
                    line = line.strip().lstrip("0123456789.-) ")
                    if line:
                        structure.append({"section": line})

        return VideoUnderstanding(
            transcript=transcript or text,
            visual_elements=visual_elements,
            title=title,
            structure=structure,
            source="gemini",
        )

    async def _transcript_fallback(self, video_id: str) -> VideoUnderstanding:
        """Fallback: use youtube-transcript-api for text-only transcript.

        Requires youtube-transcript-api>=1.0.0 — uses the instance-based
        .fetch() API introduced in v1.x (replaces removed get_transcript classmethod).
        """
        import asyncio

        from youtube_transcript_api import YouTubeTranscriptApi

        try:
            api = YouTubeTranscriptApi()
            snippets = await asyncio.to_thread(api.fetch, video_id)
            text = " ".join(snippet.text for snippet in snippets)
            return VideoUnderstanding(
                transcript=text,
                title=f"YouTube video {video_id}",
                source="youtube_transcript_api",
            )
        except Exception as e:
            raise ValueError(
                f"Could not get transcript for video {video_id}: {e}"
            ) from e
