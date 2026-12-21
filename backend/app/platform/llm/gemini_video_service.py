"""Gemini video and audio understanding service.

Provides:
1. Video understanding — full visual + audio analysis of video files
2. Audio transcription — alternative to OpenAI Whisper (feature-flagged)

Note: Text-to-video generation (Veo 2) requires Vertex AI and GCP
credentials (GOOGLE_APPLICATION_CREDENTIALS). That capability is
gated behind ENABLE_VIDEO_GENERATION feature flag and not included here.

Uses the google-genai SDK (google-genai>=1.0.0).
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from google import genai

logger = logging.getLogger(__name__)

_UNDERSTAND_PROMPT = (
    "Analyze this video comprehensively. Provide:\n"
    "1. TRANSCRIPT: Full transcript of all spoken words\n"
    "2. VISUAL_ELEMENTS: Description of slides, diagrams, charts, code, or key visuals\n"
    "3. STRUCTURE: The video's sections with timestamps\n"
    "4. TITLE: The video's topic or title\n\n"
    "Format:\n"
    "## TITLE\n<title>\n\n"
    "## TRANSCRIPT\n<full transcript>\n\n"
    "## VISUAL_ELEMENTS\n<bullet list>\n\n"
    "## STRUCTURE\n<numbered sections>"
)

_TRANSCRIBE_PROMPT = (
    "Transcribe all spoken words in this audio file exactly as heard. "
    "Return only the transcript text, no commentary."
)


@dataclass
class VideoUnderstanding:
    """Result of Gemini video/audio analysis."""
    transcript: str
    visual_elements: list[str] = field(default_factory=list)
    title: str = ""
    structure: list[dict] = field(default_factory=list)
    source: str = "gemini"


class GeminiVideoService:
    """Video and audio understanding via Gemini 2.0 Flash.

    Uploads local files via the Gemini Files API and runs multimodal
    analysis. Supports mp4, webm, mov, avi, mp3, wav, m4a, ogg, flac.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
    ) -> None:
        self._model_name = model
        self._client = genai.Client(api_key=api_key)

    async def understand_video(self, file_path: str) -> VideoUnderstanding:
        """Analyze a video file for transcript and visual content.

        Args:
            file_path: Local path to video file.

        Returns:
            VideoUnderstanding with transcript, visuals, structure, title.
        """
        uploaded = await asyncio.to_thread(
            self._client.files.upload, file=Path(file_path)
        )
        response = await self._client.aio.models.generate_content(
            model=self._model_name,
            contents=[
                genai.types.Content(role="user", parts=[
                    genai.types.Part.from_text(text=_UNDERSTAND_PROMPT),
                    genai.types.Part.from_uri(
                        file_uri=uploaded.uri,
                        mime_type=uploaded.mime_type or "video/mp4",
                    ),
                ]),
            ],
        )
        return self._parse_response(response.text or "")

    async def transcribe_audio(self, file_path: str) -> str:
        """Transcribe audio from a file.

        Alternative to OpenAI Whisper, feature-flagged via
        settings.gemini_audio_provider.

        Args:
            file_path: Local path to audio file.

        Returns:
            Transcribed text.
        """
        uploaded = await asyncio.to_thread(
            self._client.files.upload, file=Path(file_path)
        )
        response = await self._client.aio.models.generate_content(
            model=self._model_name,
            contents=[
                genai.types.Content(role="user", parts=[
                    genai.types.Part.from_text(text=_TRANSCRIBE_PROMPT),
                    genai.types.Part.from_uri(
                        file_uri=uploaded.uri,
                        mime_type=uploaded.mime_type or "audio/mp3",
                    ),
                ]),
            ],
        )
        return (response.text or "").strip()

    def _parse_response(self, text: str) -> VideoUnderstanding:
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
            body = section.split("\n", 1)[-1].strip() if "\n" in section else ""

            if upper.startswith("TITLE"):
                title = body
            elif upper.startswith("TRANSCRIPT"):
                transcript = body
            elif upper.startswith("VISUAL"):
                visual_elements = [
                    line.lstrip("- •*").strip()
                    for line in body.splitlines()
                    if line.strip()
                ]
            elif upper.startswith("STRUCTURE"):
                for line in body.splitlines():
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
