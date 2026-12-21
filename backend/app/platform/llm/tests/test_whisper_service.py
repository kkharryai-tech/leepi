"""
Tests for WhisperTranscriptionService.

Covers: successful transcription, segment extraction, file size validation,
error handling, language hints, custom model config, edge cases.
"""

import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from app.platform.llm.whisper_service import (
    WhisperTranscriptionService,
    TranscriptionResult,
    _WHISPER_MAX_FILE_SIZE_MB,
)
from app.platform.exceptions import ProcessingError


@pytest.fixture
def service() -> WhisperTranscriptionService:
    """Default service with test API key."""
    return WhisperTranscriptionService(api_key="test-key-123")


@pytest.fixture
def mock_response() -> MagicMock:
    """Standard Whisper API response mock with segments."""
    segment_1 = MagicMock()
    segment_1.start = 0.0
    segment_1.end = 3.5
    segment_1.text = "Hello world."

    segment_2 = MagicMock()
    segment_2.start = 3.5
    segment_2.end = 7.2
    segment_2.text = "This is a test."

    response = MagicMock()
    response.text = "Hello world. This is a test."
    response.language = "en"
    response.duration = 7.2
    response.segments = [segment_1, segment_2]
    return response


@pytest.fixture
def small_audio_file(tmp_path: Path) -> Path:
    """Create a small dummy audio file (1KB)."""
    audio_path = tmp_path / "test_audio.mp3"
    audio_path.write_bytes(b"\x00" * 1024)
    return audio_path


@pytest.fixture
def oversized_audio_file(tmp_path: Path) -> Path:
    """Create an audio file exceeding the 25MB limit."""
    audio_path = tmp_path / "large_audio.mp3"
    size_bytes = (_WHISPER_MAX_FILE_SIZE_MB + 1) * 1024 * 1024
    audio_path.write_bytes(b"\x00" * size_bytes)
    return audio_path


class TestWhisperTranscriptionService:
    """Tests for WhisperTranscriptionService.transcribe()."""

    @pytest.mark.asyncio
    async def test_transcribe_success_returns_text_language_duration(
        self, service: WhisperTranscriptionService, small_audio_file: Path, mock_response: MagicMock
    ):
        """Successful transcription returns text, language, and duration."""
        mock_client = AsyncMock()
        mock_client.audio.transcriptions.create = AsyncMock(return_value=mock_response)

        with patch("openai.AsyncOpenAI", return_value=mock_client):
            result = await service.transcribe(small_audio_file)

        assert isinstance(result, TranscriptionResult)
        assert result.text == "Hello world. This is a test."
        assert result.language == "en"
        assert result.duration_seconds == 7.2

    @pytest.mark.asyncio
    async def test_transcribe_success_extracts_segments(
        self, service: WhisperTranscriptionService, small_audio_file: Path, mock_response: MagicMock
    ):
        """Segments from response are extracted into list of dicts."""
        mock_client = AsyncMock()
        mock_client.audio.transcriptions.create = AsyncMock(return_value=mock_response)

        with patch("openai.AsyncOpenAI", return_value=mock_client):
            result = await service.transcribe(small_audio_file)

        assert len(result.segments) == 2
        assert result.segments[0] == {"start": 0.0, "end": 3.5, "text": "Hello world."}
        assert result.segments[1] == {"start": 3.5, "end": 7.2, "text": "This is a test."}

    @pytest.mark.asyncio
    async def test_transcribe_file_too_large_raises_processing_error(
        self, service: WhisperTranscriptionService, oversized_audio_file: Path
    ):
        """File exceeding 25MB limit raises ProcessingError before API call."""
        with pytest.raises(ProcessingError) as exc_info:
            await service.transcribe(oversized_audio_file)

        assert "too large" in str(exc_info.value)
        assert "audio_transcription" in str(exc_info.value.details.get("stage", ""))

    @pytest.mark.asyncio
    async def test_transcribe_api_failure_raises_processing_error(
        self, service: WhisperTranscriptionService, small_audio_file: Path
    ):
        """API exception is wrapped in ProcessingError."""
        mock_client = AsyncMock()
        mock_client.audio.transcriptions.create = AsyncMock(
            side_effect=RuntimeError("API connection timeout")
        )

        with patch("openai.AsyncOpenAI", return_value=mock_client):
            with pytest.raises(ProcessingError) as exc_info:
                await service.transcribe(small_audio_file)

        assert "Audio transcription failed" in str(exc_info.value)
        assert "API connection timeout" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_transcribe_language_hint_passed_to_api(
        self, service: WhisperTranscriptionService, small_audio_file: Path, mock_response: MagicMock
    ):
        """Language hint is forwarded as kwarg to the Whisper API call."""
        mock_client = AsyncMock()
        mock_client.audio.transcriptions.create = AsyncMock(return_value=mock_response)

        with patch("openai.AsyncOpenAI", return_value=mock_client):
            await service.transcribe(small_audio_file, language="fr")

        call_kwargs = mock_client.audio.transcriptions.create.call_args[1]
        assert call_kwargs["language"] == "fr"

    @pytest.mark.asyncio
    async def test_transcribe_no_language_hint_omits_language_kwarg(
        self, service: WhisperTranscriptionService, small_audio_file: Path, mock_response: MagicMock
    ):
        """When no language hint is provided, language kwarg is not sent to API."""
        mock_client = AsyncMock()
        mock_client.audio.transcriptions.create = AsyncMock(return_value=mock_response)

        with patch("openai.AsyncOpenAI", return_value=mock_client):
            await service.transcribe(small_audio_file)

        call_kwargs = mock_client.audio.transcriptions.create.call_args[1]
        assert "language" not in call_kwargs

    @pytest.mark.asyncio
    async def test_transcribe_custom_model_configuration(
        self, small_audio_file: Path, mock_response: MagicMock
    ):
        """Custom model name is passed to the Whisper API call."""
        custom_service = WhisperTranscriptionService(
            api_key="test-key", model="whisper-large-v3", timeout=60
        )
        mock_client = AsyncMock()
        mock_client.audio.transcriptions.create = AsyncMock(return_value=mock_response)

        with patch("openai.AsyncOpenAI", return_value=mock_client) as mock_cls:
            await custom_service.transcribe(small_audio_file)

        # Verify model passed to API
        call_kwargs = mock_client.audio.transcriptions.create.call_args[1]
        assert call_kwargs["model"] == "whisper-large-v3"

        # Verify timeout passed to client constructor
        mock_cls.assert_called_once_with(api_key="test-key", timeout=60)

    @pytest.mark.asyncio
    async def test_transcribe_response_no_segments_returns_empty_list(
        self, service: WhisperTranscriptionService, small_audio_file: Path
    ):
        """Response without segments attribute returns empty segments list."""
        response = MagicMock()
        response.text = "Transcribed text."
        response.language = "en"
        response.duration = 5.0
        # No segments attribute
        del response.segments

        mock_client = AsyncMock()
        mock_client.audio.transcriptions.create = AsyncMock(return_value=response)

        with patch("openai.AsyncOpenAI", return_value=mock_client):
            result = await service.transcribe(small_audio_file)

        assert result.segments == []
        assert result.text == "Transcribed text."

    @pytest.mark.asyncio
    async def test_transcribe_response_no_duration_returns_none(
        self, service: WhisperTranscriptionService, small_audio_file: Path
    ):
        """Response without duration attribute returns None for duration_seconds."""
        response = MagicMock(spec=[])
        response.text = "Some text."
        # Explicitly set only text -- no language, no duration, no segments

        mock_client = AsyncMock()
        mock_client.audio.transcriptions.create = AsyncMock(return_value=response)

        with patch("openai.AsyncOpenAI", return_value=mock_client):
            result = await service.transcribe(small_audio_file)

        assert result.duration_seconds is None
        assert result.text == "Some text."

    @pytest.mark.asyncio
    async def test_transcribe_processing_error_passthrough_not_double_wrapped(
        self, service: WhisperTranscriptionService, small_audio_file: Path
    ):
        """ProcessingError raised inside the try block is re-raised directly, not wrapped."""
        original_error = ProcessingError("Original error", stage="custom_stage")

        mock_client = AsyncMock()
        mock_client.audio.transcriptions.create = AsyncMock(side_effect=original_error)

        with patch("openai.AsyncOpenAI", return_value=mock_client):
            with pytest.raises(ProcessingError) as exc_info:
                await service.transcribe(small_audio_file)

        # Should be the original error, not wrapped in another ProcessingError
        assert exc_info.value is original_error
        assert "Original error" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_transcribe_file_path_opened_correctly(
        self, service: WhisperTranscriptionService, small_audio_file: Path, mock_response: MagicMock
    ):
        """File at given path is opened in binary mode and passed to API."""
        mock_client = AsyncMock()
        mock_client.audio.transcriptions.create = AsyncMock(return_value=mock_response)

        with patch("openai.AsyncOpenAI", return_value=mock_client):
            result = await service.transcribe(small_audio_file)

        # Verify the file argument was passed
        call_kwargs = mock_client.audio.transcriptions.create.call_args[1]
        assert "file" in call_kwargs
        # Verify response_format is verbose_json
        assert call_kwargs["response_format"] == "verbose_json"
        # Verify the result was produced
        assert result.text == "Hello world. This is a test."


class TestTranscriptionResult:
    """Tests for the TranscriptionResult dataclass."""

    def test_dataclass_defaults(self):
        """TranscriptionResult has correct defaults."""
        result = TranscriptionResult(text="hello")
        assert result.text == "hello"
        assert result.language is None
        assert result.duration_seconds is None
        assert result.segments == []

    def test_dataclass_full_construction(self):
        """TranscriptionResult accepts all fields."""
        result = TranscriptionResult(
            text="test",
            language="de",
            duration_seconds=10.5,
            segments=[{"start": 0, "end": 5, "text": "test"}],
        )
        assert result.language == "de"
        assert result.duration_seconds == 10.5
        assert len(result.segments) == 1
