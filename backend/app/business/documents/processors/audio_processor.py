"""
Audio processor for extracting text via OpenAI Whisper API.

Transcribes audio files (.mp3, .wav, .m4a, .ogg, .flac) into
searchable text for the RAG pipeline.
"""

from pathlib import Path
from typing import List, ClassVar, Optional

from app.platform.logging import get_logger
from app.platform.exceptions import ProcessingError
from app.business.documents.processors.base import (
    ExtractedContent,
    PageContent,
)

logger = get_logger(__name__)


def _format_duration(seconds: float) -> str:
    """Format seconds into HH:MM:SS or MM:SS."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


class AudioProcessor:
    """Processor for audio files using OpenAI Whisper API.

    Transcribes audio content and returns it as searchable text
    in the standard ExtractedContent format.

    Args:
        api_key: OpenAI API key for Whisper
        model: Whisper model name
        language: Optional language hint (ISO 639-1)
        timeout: API call timeout in seconds
    """

    supported_types: ClassVar[List[str]] = [
        "audio/mpeg",       # .mp3
        "audio/mp3",        # .mp3 alt
        "audio/wav",        # .wav
        "audio/x-wav",      # .wav alt
        "audio/mp4",        # .m4a
        "audio/x-m4a",      # .m4a alt
        "audio/ogg",        # .ogg
        "audio/flac",       # .flac
        "audio/x-flac",     # .flac alt
        "audio/webm",       # .webm audio
    ]

    def __init__(
        self,
        api_key: str,
        model: str = "whisper-1",
        language: Optional[str] = None,
        timeout: int = 120,
    ):
        self._api_key = api_key
        self._model = model
        self._language = language
        self._timeout = timeout

    def can_process(self, mime_type: str) -> bool:
        """Check if this processor can handle the given MIME type."""
        return mime_type.lower() in self.supported_types

    async def extract(self, file_path: Path) -> ExtractedContent:
        """Transcribe an audio file and return as ExtractedContent.

        Args:
            file_path: Path to the audio file

        Returns:
            ExtractedContent with transcript text

        Raises:
            ProcessingError: If transcription fails
        """
        logger.info("audio_extraction_started", file_path=str(file_path))

        try:
            from app.platform.llm.whisper_service import WhisperTranscriptionService

            service = WhisperTranscriptionService(
                api_key=self._api_key,
                model=self._model,
                timeout=self._timeout,
            )
            result = await service.transcribe(
                file_path=file_path,
                language=self._language,
            )

            # Build structured text with metadata header
            parts = ["[Audio Transcript]", ""]
            parts.append(result.text)

            if result.duration_seconds:
                parts.append("")
                parts.append(f"[Duration: {_format_duration(result.duration_seconds)}]")
            if result.language:
                parts.append(f"[Language: {result.language}]")

            text = "\n".join(parts)

            metadata = {
                "source_type": "audio",
                "transcription_model": self._model,
                "language": result.language,
                "duration_seconds": result.duration_seconds,
                "word_count": len(result.text.split()) if result.text else 0,
                "segment_count": len(result.segments),
                "file_size_bytes": file_path.stat().st_size,
            }

            logger.info(
                "audio_extraction_completed",
                file_path=str(file_path),
                word_count=metadata["word_count"],
                duration=result.duration_seconds,
            )

            return ExtractedContent(
                text=text,
                pages=[PageContent(page_number=1, text=text)],
                tables=[],
                images=[],
                metadata=metadata,
            )

        except ProcessingError:
            raise
        except Exception as e:
            logger.error(
                "audio_extraction_failed",
                file_path=str(file_path),
                error=str(e),
            )
            raise ProcessingError(
                f"Audio extraction failed: {e}",
                stage="audio_extraction",
            ) from e
