"""
Tests for AudioProcessor — audio file transcription via Whisper API.

Covers: can_process routing, successful extraction, metadata population,
duration formatting, language detection, error propagation, and empty transcripts.
"""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.business.documents.processors.audio_processor import (
    AudioProcessor,
    _format_duration,
)
from app.business.documents.processors.base import ExtractedContent
from app.platform.exceptions import ProcessingError
from app.platform.llm.whisper_service import TranscriptionResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def processor() -> AudioProcessor:
    """AudioProcessor with a dummy API key."""
    return AudioProcessor(api_key="sk-test-key", model="whisper-1")


@pytest.fixture
def sample_transcription_result() -> TranscriptionResult:
    """A realistic transcription result with segments."""
    return TranscriptionResult(
        text="Hello world. This is a test transcript.",
        language="en",
        duration_seconds=125.4,
        segments=[
            {"start": 0.0, "end": 2.5, "text": "Hello world."},
            {"start": 2.5, "end": 5.0, "text": "This is a test transcript."},
        ],
    )


@pytest.fixture
def audio_file(tmp_path: Path) -> Path:
    """Create a small dummy audio file on disk."""
    file = tmp_path / "test_audio.mp3"
    file.write_bytes(b"\x00" * 1024)  # 1 KB dummy content
    return file


# ---------------------------------------------------------------------------
# 1. can_process — supported MIME types
# ---------------------------------------------------------------------------

class TestCanProcess:
    """Tests for AudioProcessor.can_process()."""

    @pytest.mark.parametrize(
        "mime_type",
        [
            "audio/mpeg",
            "audio/mp3",
            "audio/wav",
            "audio/x-wav",
            "audio/mp4",
            "audio/x-m4a",
            "audio/ogg",
            "audio/flac",
            "audio/x-flac",
            "audio/webm",
        ],
    )
    def test_can_process_returns_true_for_supported_audio_types(
        self, processor: AudioProcessor, mime_type: str
    ) -> None:
        assert processor.can_process(mime_type) is True

    def test_can_process_returns_true_case_insensitive(
        self, processor: AudioProcessor
    ) -> None:
        assert processor.can_process("AUDIO/MPEG") is True
        assert processor.can_process("Audio/Wav") is True

    def test_can_process_returns_false_for_non_audio_types(
        self, processor: AudioProcessor
    ) -> None:
        assert processor.can_process("application/pdf") is False
        assert processor.can_process("text/plain") is False
        assert processor.can_process("image/png") is False
        assert processor.can_process("video/mp4") is False


# ---------------------------------------------------------------------------
# 3. Successful extraction
# ---------------------------------------------------------------------------

class TestExtract:
    """Tests for AudioProcessor.extract() — happy paths."""

    @pytest.mark.asyncio
    async def test_extract_returns_extracted_content_with_transcript(
        self,
        processor: AudioProcessor,
        sample_transcription_result: TranscriptionResult,
        audio_file: Path,
    ) -> None:
        with patch(
            "app.platform.llm.whisper_service.WhisperTranscriptionService"
        ) as MockService:
            mock_instance = AsyncMock()
            mock_instance.transcribe = AsyncMock(return_value=sample_transcription_result)
            MockService.return_value = mock_instance

            result = await processor.extract(audio_file)

        assert isinstance(result, ExtractedContent)
        assert "Hello world. This is a test transcript." in result.text
        assert len(result.pages) == 1
        assert result.pages[0].page_number == 1
        assert result.tables == []
        assert result.images == []

    @pytest.mark.asyncio
    async def test_extract_text_includes_audio_transcript_header(
        self,
        processor: AudioProcessor,
        sample_transcription_result: TranscriptionResult,
        audio_file: Path,
    ) -> None:
        with patch(
            "app.platform.llm.whisper_service.WhisperTranscriptionService"
        ) as MockService:
            mock_instance = AsyncMock()
            mock_instance.transcribe = AsyncMock(return_value=sample_transcription_result)
            MockService.return_value = mock_instance

            result = await processor.extract(audio_file)

        assert result.text.startswith("[Audio Transcript]")

    @pytest.mark.asyncio
    async def test_extract_metadata_contains_expected_fields(
        self,
        processor: AudioProcessor,
        sample_transcription_result: TranscriptionResult,
        audio_file: Path,
    ) -> None:
        with patch(
            "app.platform.llm.whisper_service.WhisperTranscriptionService"
        ) as MockService:
            mock_instance = AsyncMock()
            mock_instance.transcribe = AsyncMock(return_value=sample_transcription_result)
            MockService.return_value = mock_instance

            result = await processor.extract(audio_file)

        meta = result.metadata
        assert meta["source_type"] == "audio"
        assert meta["transcription_model"] == "whisper-1"
        assert meta["language"] == "en"
        assert meta["duration_seconds"] == 125.4
        assert meta["word_count"] == 7  # "Hello world. This is a test transcript."
        assert meta["segment_count"] == 2
        assert meta["file_size_bytes"] == 1024

    @pytest.mark.asyncio
    async def test_extract_text_includes_duration_and_language_tags(
        self,
        processor: AudioProcessor,
        sample_transcription_result: TranscriptionResult,
        audio_file: Path,
    ) -> None:
        with patch(
            "app.platform.llm.whisper_service.WhisperTranscriptionService"
        ) as MockService:
            mock_instance = AsyncMock()
            mock_instance.transcribe = AsyncMock(return_value=sample_transcription_result)
            MockService.return_value = mock_instance

            result = await processor.extract(audio_file)

        assert "[Duration: 2:05]" in result.text
        assert "[Language: en]" in result.text


# ---------------------------------------------------------------------------
# 6. Duration formatting
# ---------------------------------------------------------------------------

class TestFormatDuration:
    """Tests for the _format_duration helper function."""

    def test_format_duration_seconds_only(self) -> None:
        assert _format_duration(45.0) == "0:45"

    def test_format_duration_minutes_and_seconds(self) -> None:
        assert _format_duration(125.0) == "2:05"

    def test_format_duration_hours_minutes_seconds(self) -> None:
        assert _format_duration(3661.0) == "1:01:01"

    def test_format_duration_zero(self) -> None:
        assert _format_duration(0.0) == "0:00"

    def test_format_duration_exact_hour(self) -> None:
        assert _format_duration(3600.0) == "1:00:00"


# ---------------------------------------------------------------------------
# 7. Language detection metadata
# ---------------------------------------------------------------------------

class TestLanguageDetection:
    """Tests verifying language metadata is passed through correctly."""

    @pytest.mark.asyncio
    async def test_extract_propagates_detected_language(
        self, processor: AudioProcessor, audio_file: Path
    ) -> None:
        result_fr = TranscriptionResult(
            text="Bonjour le monde.",
            language="fr",
            duration_seconds=10.0,
            segments=[{"start": 0, "end": 3, "text": "Bonjour le monde."}],
        )
        with patch(
            "app.platform.llm.whisper_service.WhisperTranscriptionService"
        ) as MockService:
            mock_instance = AsyncMock()
            mock_instance.transcribe = AsyncMock(return_value=result_fr)
            MockService.return_value = mock_instance

            result = await processor.extract(audio_file)

        assert result.metadata["language"] == "fr"
        assert "[Language: fr]" in result.text


# ---------------------------------------------------------------------------
# 8–9. Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    """Tests for error propagation in AudioProcessor.extract()."""

    @pytest.mark.asyncio
    async def test_extract_reraises_processing_error(
        self, processor: AudioProcessor, audio_file: Path
    ) -> None:
        with patch(
            "app.platform.llm.whisper_service.WhisperTranscriptionService"
        ) as MockService:
            mock_instance = AsyncMock()
            mock_instance.transcribe = AsyncMock(
                side_effect=ProcessingError(
                    "Audio file too large", stage="audio_transcription"
                )
            )
            MockService.return_value = mock_instance

            with pytest.raises(ProcessingError, match="Audio file too large"):
                await processor.extract(audio_file)

    @pytest.mark.asyncio
    async def test_extract_wraps_generic_exception_as_processing_error(
        self, processor: AudioProcessor, audio_file: Path
    ) -> None:
        with patch(
            "app.platform.llm.whisper_service.WhisperTranscriptionService"
        ) as MockService:
            mock_instance = AsyncMock()
            mock_instance.transcribe = AsyncMock(
                side_effect=RuntimeError("Connection refused")
            )
            MockService.return_value = mock_instance

            with pytest.raises(ProcessingError, match="Audio extraction failed"):
                await processor.extract(audio_file)


# ---------------------------------------------------------------------------
# 10. Empty transcript handling
# ---------------------------------------------------------------------------

class TestEmptyTranscript:
    """Tests for empty or blank transcription results."""

    @pytest.mark.asyncio
    async def test_extract_handles_empty_transcript_text(
        self, processor: AudioProcessor, audio_file: Path
    ) -> None:
        empty_result = TranscriptionResult(
            text="",
            language="en",
            duration_seconds=0.5,
            segments=[],
        )
        with patch(
            "app.platform.llm.whisper_service.WhisperTranscriptionService"
        ) as MockService:
            mock_instance = AsyncMock()
            mock_instance.transcribe = AsyncMock(return_value=empty_result)
            MockService.return_value = mock_instance

            result = await processor.extract(audio_file)

        assert isinstance(result, ExtractedContent)
        assert "[Audio Transcript]" in result.text
        assert result.metadata["word_count"] == 0
        assert result.metadata["segment_count"] == 0
