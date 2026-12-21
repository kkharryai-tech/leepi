"""
Audio transcription service using OpenAI Whisper API.

Transcribes audio files into text for RAG embedding.
"""

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
    retry_if_exception,
)

from app.platform.logging import get_logger

logger = get_logger(__name__)


def _should_retry_openai(e: BaseException) -> bool:
    """Retry on rate limits (429) and server errors (5xx)."""
    err_type = type(e).__name__
    err_msg = str(e)
    if "RateLimitError" in err_type or "429" in err_msg:
        return True
    if "APIStatusError" in err_type and ("500" in err_msg or "502" in err_msg or "503" in err_msg):
        return True
    return False


_WHISPER_RETRY = retry(
    wait=wait_random_exponential(multiplier=1, max=60),
    stop=stop_after_attempt(3),
    retry=retry_if_exception(_should_retry_openai),
    reraise=True,
)

# OpenAI Whisper API file size limit
_WHISPER_MAX_FILE_SIZE_MB = 25


@dataclass
class TranscriptionResult:
    """Result from audio transcription."""
    text: str
    language: Optional[str] = None
    duration_seconds: Optional[float] = None
    segments: List[dict] = field(default_factory=list)


class WhisperTranscriptionService:
    """Transcribe audio files using OpenAI Whisper API.

    Args:
        api_key: OpenAI API key
        model: Whisper model name (default: whisper-1)
        timeout: API call timeout in seconds
    """

    def __init__(
        self,
        api_key: str,
        model: str = "whisper-1",
        timeout: int = 120,
    ):
        self._api_key = api_key
        self._model = model
        self._timeout = timeout

    @_WHISPER_RETRY
    async def transcribe(
        self,
        file_path: Path,
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        """Transcribe an audio file.

        Args:
            file_path: Path to audio file (.mp3, .wav, .m4a, .ogg, .flac, .webm)
            language: Optional language hint (ISO 639-1, e.g. 'en')

        Returns:
            TranscriptionResult with text, language, duration, segments

        Raises:
            ProcessingError: If file too large or transcription fails
        """
        from app.platform.exceptions import ProcessingError

        file_size_mb = file_path.stat().st_size / (1024 * 1024)
        if file_size_mb > _WHISPER_MAX_FILE_SIZE_MB:
            raise ProcessingError(
                f"Audio file too large for Whisper API "
                f"({file_size_mb:.1f}MB > {_WHISPER_MAX_FILE_SIZE_MB}MB limit). "
                f"Consider splitting the file.",
                stage="audio_transcription",
            )

        try:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(api_key=self._api_key, timeout=self._timeout)

            with open(file_path, "rb") as audio_file:
                kwargs = {
                    "model": self._model,
                    "file": audio_file,
                    "response_format": "verbose_json",
                }
                if language:
                    kwargs["language"] = language

                response = await client.audio.transcriptions.create(**kwargs)

            text = response.text or ""
            result_language = getattr(response, "language", language)
            duration = getattr(response, "duration", None)
            segments = []
            if hasattr(response, "segments") and response.segments:
                segments = [
                    {
                        "start": s.start if hasattr(s, "start") else s.get("start", 0),
                        "end": s.end if hasattr(s, "end") else s.get("end", 0),
                        "text": s.text if hasattr(s, "text") else s.get("text", ""),
                    }
                    for s in response.segments
                ]

            logger.info(
                "whisper_transcription_completed",
                model=self._model,
                file_path=str(file_path),
                file_size_mb=round(file_size_mb, 1),
                text_length=len(text),
                language=result_language,
                duration_seconds=duration,
                segment_count=len(segments),
            )

            return TranscriptionResult(
                text=text.strip(),
                language=result_language,
                duration_seconds=duration,
                segments=segments,
            )

        except Exception as e:
            if "ProcessingError" in type(e).__name__:
                raise
            logger.error(
                "whisper_transcription_failed",
                file_path=str(file_path),
                error=str(e),
                error_type=type(e).__name__,
            )
            raise ProcessingError(
                f"Audio transcription failed: {e}",
                stage="audio_transcription",
            ) from e
