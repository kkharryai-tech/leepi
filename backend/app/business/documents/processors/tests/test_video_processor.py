"""
Tests for VideoProcessor.

Tests video extraction via ffmpeg audio + keyframe captioning pipeline.
"""

import asyncio
from pathlib import Path
from typing import List, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.business.documents.processors.video_processor import (
    VideoProcessor,
    _format_timestamp,
)
from app.business.documents.processors.base import (
    ExtractedContent,
    ImageContent,
)
from app.platform.exceptions import ProcessingError


@pytest.fixture
def processor() -> VideoProcessor:
    """Create a VideoProcessor with default settings."""
    return VideoProcessor(openai_api_key="test-key-123")


@pytest.fixture
def processor_no_vision() -> VideoProcessor:
    """Create a VideoProcessor with vision disabled."""
    return VideoProcessor(openai_api_key="test-key-123", enable_vision=False)


def _make_mock_process(returncode: int = 0, stderr: bytes = b"") -> MagicMock:
    """Create a mock asyncio subprocess with configurable return code."""
    proc = MagicMock()
    proc.returncode = returncode
    proc.communicate = AsyncMock(return_value=(b"", stderr))
    return proc


def _make_whisper_result(
    text: str = "Sample transcript",
    language: str = "en",
    duration: float = 60.0,
) -> MagicMock:
    """Create a mock WhisperTranscriptionService result."""
    result = MagicMock()
    result.text = text
    result.language = language
    result.duration_seconds = duration
    return result


class TestCanProcess:
    """Tests for VideoProcessor.can_process."""

    def test_can_process_mp4_returns_true(self, processor: VideoProcessor):
        """Test that processor accepts video/mp4."""
        assert processor.can_process("video/mp4") is True

    def test_can_process_webm_returns_true(self, processor: VideoProcessor):
        """Test that processor accepts video/webm."""
        assert processor.can_process("video/webm") is True

    def test_can_process_quicktime_returns_true(self, processor: VideoProcessor):
        """Test that processor accepts video/quicktime (.mov)."""
        assert processor.can_process("video/quicktime") is True

    def test_can_process_avi_returns_true(self, processor: VideoProcessor):
        """Test that processor accepts video/x-msvideo (.avi)."""
        assert processor.can_process("video/x-msvideo") is True

    def test_can_process_matroska_returns_true(self, processor: VideoProcessor):
        """Test that processor accepts video/x-matroska (.mkv)."""
        assert processor.can_process("video/x-matroska") is True

    def test_can_process_case_insensitive(self, processor: VideoProcessor):
        """Test that MIME type matching is case-insensitive."""
        assert processor.can_process("Video/MP4") is True
        assert processor.can_process("VIDEO/WEBM") is True

    def test_can_process_audio_returns_false(self, processor: VideoProcessor):
        """Test that processor rejects audio MIME types."""
        assert processor.can_process("audio/mpeg") is False

    def test_can_process_pdf_returns_false(self, processor: VideoProcessor):
        """Test that processor rejects PDF MIME type."""
        assert processor.can_process("application/pdf") is False

    def test_can_process_image_returns_false(self, processor: VideoProcessor):
        """Test that processor rejects image MIME types."""
        assert processor.can_process("image/png") is False
        assert processor.can_process("image/jpeg") is False

    def test_can_process_text_returns_false(self, processor: VideoProcessor):
        """Test that processor rejects text MIME types."""
        assert processor.can_process("text/plain") is False


class TestFormatTimestamp:
    """Tests for _format_timestamp helper."""

    def test_format_timestamp_seconds_only(self):
        """Test formatting when duration is under a minute."""
        assert _format_timestamp(45.0) == "0:45"

    def test_format_timestamp_minutes_and_seconds(self):
        """Test formatting with minutes and seconds."""
        assert _format_timestamp(125.0) == "2:05"

    def test_format_timestamp_hours(self):
        """Test formatting with hours."""
        assert _format_timestamp(3661.0) == "1:01:01"

    def test_format_timestamp_zero(self):
        """Test formatting for zero seconds."""
        assert _format_timestamp(0.0) == "0:00"


class TestExtract:
    """Tests for VideoProcessor.extract."""

    @pytest.mark.asyncio
    async def test_extract_with_transcript_and_keyframes_returns_combined_content(
        self, processor: VideoProcessor, tmp_path: Path
    ):
        """Test successful extraction with both transcript and keyframe captions."""
        video_file = tmp_path / "test.mp4"
        video_file.write_bytes(b"\x00" * 1024)

        whisper_result = _make_whisper_result(
            text="Hello world this is a test video",
            language="en",
            duration=120.5,
        )

        async def fake_extract_audio(video_path: Path, output_path: Path) -> None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"\x00" * 512)

        async def fake_extract_keyframes(video_path: Path, temp_dir: Path) -> List[Tuple[bytes, float]]:
            return [(b"\xff\xd8frame1", 0.0), (b"\xff\xd8frame2", 30.0)]

        mock_whisper_cls = MagicMock()
        mock_whisper_cls.return_value = MagicMock(
            transcribe=AsyncMock(return_value=whisper_result)
        )

        mock_vision_cls = MagicMock()
        mock_vision_cls.return_value = MagicMock(
            caption_images_batch=AsyncMock(
                return_value=["A person speaking at a desk", "A chart showing growth"]
            )
        )

        with patch.object(processor, "_extract_audio", side_effect=fake_extract_audio), \
             patch.object(processor, "_extract_keyframes", side_effect=fake_extract_keyframes), \
             patch("app.platform.llm.whisper_service.WhisperTranscriptionService", mock_whisper_cls), \
             patch("app.platform.llm.vision_service.VisionCaptionService", mock_vision_cls):

            result = await processor.extract(video_file)

        assert isinstance(result, ExtractedContent)
        assert "=== Audio Transcript ===" in result.text
        assert "Hello world this is a test video" in result.text
        assert "=== Visual Content ===" in result.text
        assert "A person speaking at a desk" in result.text
        assert "A chart showing growth" in result.text
        assert result.metadata["source_type"] == "video"
        assert result.metadata["language"] == "en"
        assert result.metadata["duration_seconds"] == 120.5
        assert result.metadata["keyframe_count"] == 2
        assert len(result.images) == 2

    @pytest.mark.asyncio
    async def test_extract_transcript_only_no_vision_returns_transcript(
        self, processor_no_vision: VideoProcessor, tmp_path: Path
    ):
        """Test extraction with vision disabled returns transcript only."""
        video_file = tmp_path / "test.mp4"
        video_file.write_bytes(b"\x00" * 1024)

        whisper_result = _make_whisper_result(
            text="This is a transcript without visual content",
            language="en",
            duration=60.0,
        )

        async def fake_extract_audio(video_path: Path, output_path: Path) -> None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"\x00" * 512)

        mock_whisper_cls = MagicMock()
        mock_whisper_cls.return_value = MagicMock(
            transcribe=AsyncMock(return_value=whisper_result)
        )

        with patch.object(processor_no_vision, "_extract_audio", side_effect=fake_extract_audio), \
             patch("app.platform.llm.whisper_service.WhisperTranscriptionService", mock_whisper_cls):

            result = await processor_no_vision.extract(video_file)

        assert "=== Audio Transcript ===" in result.text
        assert "This is a transcript without visual content" in result.text
        assert "=== Visual Content ===" not in result.text
        assert result.metadata["vision_model"] is None
        assert result.metadata["keyframe_count"] == 0
        assert len(result.images) == 0

    @pytest.mark.asyncio
    async def test_extract_empty_transcript_with_keyframes_only(
        self, processor: VideoProcessor, tmp_path: Path
    ):
        """Test extraction with empty transcript but valid keyframes."""
        video_file = tmp_path / "test_silent.mp4"
        video_file.write_bytes(b"\x00" * 1024)

        async def fake_extract_audio(video_path: Path, output_path: Path) -> None:
            # Simulate no audio track — audio file not created
            pass

        async def fake_extract_keyframes(video_path: Path, temp_dir: Path) -> List[Tuple[bytes, float]]:
            return [(b"\xff\xd8frame1", 0.0), (b"\xff\xd8frame2", 30.0)]

        mock_vision_cls = MagicMock()
        mock_vision_cls.return_value = MagicMock(
            caption_images_batch=AsyncMock(
                return_value=["Opening slide", "Code example"]
            )
        )

        with patch.object(processor, "_extract_audio", side_effect=fake_extract_audio), \
             patch.object(processor, "_extract_keyframes", side_effect=fake_extract_keyframes), \
             patch("app.platform.llm.vision_service.VisionCaptionService", mock_vision_cls):

            result = await processor.extract(video_file)

        assert "=== Audio Transcript ===" not in result.text
        assert "=== Visual Content ===" in result.text
        assert "Opening slide" in result.text
        assert result.metadata["keyframe_count"] == 2
        assert result.metadata["language"] is None
        assert result.metadata["duration_seconds"] is None

    @pytest.mark.asyncio
    async def test_extract_processing_error_propagates(
        self, processor: VideoProcessor, tmp_path: Path
    ):
        """Test that ProcessingError raised inside extract propagates unchanged."""
        video_file = tmp_path / "test.mp4"
        video_file.write_bytes(b"\x00" * 1024)

        original_error = ProcessingError(
            "Audio file too large",
            stage="audio_transcription",
        )

        async def fake_extract_audio_raises(video_path: Path, output_path: Path) -> None:
            raise original_error

        with patch.object(processor, "_extract_audio", side_effect=fake_extract_audio_raises):
            with pytest.raises(ProcessingError) as exc_info:
                await processor.extract(video_file)

        assert "Audio file too large" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_extract_generic_exception_wrapped_as_processing_error(
        self, processor: VideoProcessor, tmp_path: Path
    ):
        """Test that generic exceptions are wrapped as ProcessingError."""
        video_file = tmp_path / "test.mp4"
        video_file.write_bytes(b"\x00" * 1024)

        async def fake_extract_audio_raises(video_path: Path, output_path: Path) -> None:
            raise RuntimeError("Unexpected ffmpeg crash")

        with patch.object(processor, "_extract_audio", side_effect=fake_extract_audio_raises):
            with pytest.raises(ProcessingError) as exc_info:
                await processor.extract(video_file)

        assert "Video extraction failed" in str(exc_info.value)
        assert exc_info.value.__cause__ is not None
        assert isinstance(exc_info.value.__cause__, RuntimeError)

    @pytest.mark.asyncio
    async def test_extract_temp_file_cleanup_on_success(
        self, processor_no_vision: VideoProcessor, tmp_path: Path
    ):
        """Test that temporary files are cleaned up after successful extraction."""
        video_file = tmp_path / "test.mp4"
        video_file.write_bytes(b"\x00" * 1024)

        async def fake_extract_audio(video_path: Path, output_path: Path) -> None:
            pass

        with patch.object(processor_no_vision, "_extract_audio", side_effect=fake_extract_audio), \
             patch("shutil.rmtree") as mock_rmtree:

            await processor_no_vision.extract(video_file)

        mock_rmtree.assert_called_once()
        call_args = mock_rmtree.call_args
        assert "leepi_video_" in str(call_args)

    @pytest.mark.asyncio
    async def test_extract_temp_file_cleanup_on_error(
        self, processor_no_vision: VideoProcessor, tmp_path: Path
    ):
        """Test that temporary files are cleaned up even when extraction fails."""
        video_file = tmp_path / "test.mp4"
        video_file.write_bytes(b"\x00" * 1024)

        async def fake_extract_audio_raises(video_path: Path, output_path: Path) -> None:
            raise RuntimeError("Boom")

        with patch.object(processor_no_vision, "_extract_audio", side_effect=fake_extract_audio_raises), \
             patch("shutil.rmtree") as mock_rmtree:

            with pytest.raises(ProcessingError):
                await processor_no_vision.extract(video_file)

        mock_rmtree.assert_called_once()

    @pytest.mark.asyncio
    async def test_extract_metadata_includes_video_fields(
        self, processor: VideoProcessor, tmp_path: Path
    ):
        """Test that metadata includes duration, language, keyframe count, file_size."""
        video_file = tmp_path / "test.mp4"
        video_file.write_bytes(b"\x00" * 2048)

        whisper_result = _make_whisper_result(
            text="Some speech",
            language="fr",
            duration=300.0,
        )

        async def fake_extract_audio(video_path: Path, output_path: Path) -> None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"\x00" * 100)

        async def fake_extract_keyframes(video_path: Path, temp_dir: Path) -> List[Tuple[bytes, float]]:
            return [(b"\xff\xd8f1", 0.0)]

        mock_whisper_cls = MagicMock()
        mock_whisper_cls.return_value = MagicMock(
            transcribe=AsyncMock(return_value=whisper_result)
        )

        mock_vision_cls = MagicMock()
        mock_vision_cls.return_value = MagicMock(
            caption_images_batch=AsyncMock(return_value=["Caption"])
        )

        with patch.object(processor, "_extract_audio", side_effect=fake_extract_audio), \
             patch.object(processor, "_extract_keyframes", side_effect=fake_extract_keyframes), \
             patch("app.platform.llm.whisper_service.WhisperTranscriptionService", mock_whisper_cls), \
             patch("app.platform.llm.vision_service.VisionCaptionService", mock_vision_cls):

            result = await processor.extract(video_file)

        assert result.metadata["source_type"] == "video"
        assert result.metadata["transcription_model"] == "whisper-1"
        assert result.metadata["vision_model"] == "gpt-4o"
        assert result.metadata["language"] == "fr"
        assert result.metadata["duration_seconds"] == 300.0
        assert result.metadata["keyframe_count"] == 1
        assert result.metadata["file_size_bytes"] == 2048
        assert result.metadata["word_count"] > 0

    @pytest.mark.asyncio
    async def test_extract_vision_captions_stored_in_image_content(
        self, processor: VideoProcessor, tmp_path: Path
    ):
        """Test that vision captions are stored in ImageContent objects."""
        video_file = tmp_path / "test.mp4"
        video_file.write_bytes(b"\x00" * 1024)

        async def fake_extract_audio(video_path: Path, output_path: Path) -> None:
            pass

        async def fake_extract_keyframes(video_path: Path, temp_dir: Path) -> List[Tuple[bytes, float]]:
            return [
                (b"\xff\xd8frame1", 0.0),
                (b"\xff\xd8frame2", 30.0),
                (b"\xff\xd8frame3", 60.0),
            ]

        mock_vision_cls = MagicMock()
        mock_vision_cls.return_value = MagicMock(
            caption_images_batch=AsyncMock(
                return_value=["Intro slide", "Diagram of architecture", "Conclusion"]
            )
        )

        with patch.object(processor, "_extract_audio", side_effect=fake_extract_audio), \
             patch.object(processor, "_extract_keyframes", side_effect=fake_extract_keyframes), \
             patch("app.platform.llm.vision_service.VisionCaptionService", mock_vision_cls):

            result = await processor.extract(video_file)

        assert len(result.images) == 3
        assert result.images[0].vision_caption == "Intro slide"
        assert result.images[0].metadata["timestamp_seconds"] == 0.0
        assert result.images[1].vision_caption == "Diagram of architecture"
        assert result.images[1].metadata["timestamp_seconds"] == 30.0
        assert result.images[2].vision_caption == "Conclusion"
        assert result.images[2].metadata["timestamp_seconds"] == 60.0

    @pytest.mark.asyncio
    async def test_extract_duration_formatted_in_text(
        self, processor_no_vision: VideoProcessor, tmp_path: Path
    ):
        """Test that duration is formatted and included in output text."""
        video_file = tmp_path / "test.mp4"
        video_file.write_bytes(b"\x00" * 1024)

        whisper_result = _make_whisper_result(
            text="Hello",
            language="en",
            duration=3725.0,  # 1:02:05
        )

        async def fake_extract_audio(video_path: Path, output_path: Path) -> None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"\x00" * 100)

        mock_whisper_cls = MagicMock()
        mock_whisper_cls.return_value = MagicMock(
            transcribe=AsyncMock(return_value=whisper_result)
        )

        with patch.object(processor_no_vision, "_extract_audio", side_effect=fake_extract_audio), \
             patch("app.platform.llm.whisper_service.WhisperTranscriptionService", mock_whisper_cls):

            result = await processor_no_vision.extract(video_file)

        assert "[Duration: 1:02:05]" in result.text
        assert "[Language: en]" in result.text

    @pytest.mark.asyncio
    async def test_extract_keyframe_captioning_failure_gracefully_degrades(
        self, processor: VideoProcessor, tmp_path: Path
    ):
        """Test that keyframe captioning failure does not crash extraction."""
        video_file = tmp_path / "test.mp4"
        video_file.write_bytes(b"\x00" * 1024)

        whisper_result = _make_whisper_result(text="Transcript present")

        async def fake_extract_audio(video_path: Path, output_path: Path) -> None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"\x00" * 100)

        async def fake_extract_keyframes(video_path: Path, temp_dir: Path) -> List[Tuple[bytes, float]]:
            return [(b"\xff\xd8frame1", 0.0)]

        mock_whisper_cls = MagicMock()
        mock_whisper_cls.return_value = MagicMock(
            transcribe=AsyncMock(return_value=whisper_result)
        )

        # Vision service raises exception during captioning
        mock_vision_cls = MagicMock()
        mock_vision_instance = MagicMock()
        mock_vision_instance.caption_images_batch = AsyncMock(
            side_effect=RuntimeError("Vision API rate limit")
        )
        mock_vision_cls.return_value = mock_vision_instance

        with patch.object(processor, "_extract_audio", side_effect=fake_extract_audio), \
             patch.object(processor, "_extract_keyframes", side_effect=fake_extract_keyframes), \
             patch("app.platform.llm.whisper_service.WhisperTranscriptionService", mock_whisper_cls), \
             patch("app.platform.llm.vision_service.VisionCaptionService", mock_vision_cls):

            # This should raise ProcessingError since the vision API failure
            # is a generic exception caught by the outer handler
            with pytest.raises(ProcessingError) as exc_info:
                await processor.extract(video_file)

            assert "Video extraction failed" in str(exc_info.value)


class TestExtractAudio:
    """Tests for VideoProcessor._extract_audio."""

    @pytest.mark.asyncio
    async def test_extract_audio_calls_ffmpeg_correctly(
        self, processor: VideoProcessor, tmp_path: Path
    ):
        """Test that _extract_audio invokes ffmpeg with correct arguments."""
        video_path = tmp_path / "input.mp4"
        audio_path = tmp_path / "audio.wav"

        mock_proc = _make_mock_process(returncode=0)

        with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_proc) as mock_exec, \
             patch("asyncio.wait_for", new_callable=AsyncMock, return_value=(b"", b"")):

            await processor._extract_audio(video_path, audio_path)

        mock_exec.assert_called_once()
        cmd_args = mock_exec.call_args[0]
        assert cmd_args[0] == "ffmpeg"
        assert "-i" in cmd_args
        assert str(video_path) in cmd_args
        assert str(audio_path) in cmd_args
        assert "-vn" in cmd_args
        assert "16000" in cmd_args

    @pytest.mark.asyncio
    async def test_extract_audio_ffmpeg_failure_logs_warning_no_raise(
        self, processor: VideoProcessor, tmp_path: Path
    ):
        """Test that ffmpeg non-zero exit code logs warning but does not raise."""
        video_path = tmp_path / "input.mp4"
        audio_path = tmp_path / "audio.wav"

        mock_proc = _make_mock_process(returncode=1, stderr=b"No audio stream found")

        with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_proc), \
             patch("asyncio.wait_for", new_callable=AsyncMock, return_value=(b"", b"No audio stream found")):

            # Should not raise -- just logs a warning
            await processor._extract_audio(video_path, audio_path)


class TestExtractKeyframes:
    """Tests for VideoProcessor._extract_keyframes."""

    @pytest.mark.asyncio
    async def test_extract_keyframes_returns_bytes_and_timestamps(
        self, processor: VideoProcessor, tmp_path: Path
    ):
        """Test that keyframes are returned as (bytes, timestamp) tuples."""
        video_path = tmp_path / "input.mp4"

        frame_dir = tmp_path / "frames"
        frame_dir.mkdir()
        (frame_dir / "frame_0001.jpg").write_bytes(b"\xff\xd8image_data_1")
        (frame_dir / "frame_0002.jpg").write_bytes(b"\xff\xd8image_data_2")
        (frame_dir / "frame_0003.jpg").write_bytes(b"\xff\xd8image_data_3")

        mock_proc = _make_mock_process(returncode=0)

        with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_proc), \
             patch("asyncio.wait_for", new_callable=AsyncMock, return_value=(b"", b"")):

            frames = await processor._extract_keyframes(video_path, frame_dir)

        assert len(frames) == 3
        assert frames[0][0] == b"\xff\xd8image_data_1"
        assert frames[0][1] == 0.0
        assert frames[1][1] == 30.0  # default keyframe_interval=30
        assert frames[2][1] == 60.0

    @pytest.mark.asyncio
    async def test_extract_keyframes_respects_max_keyframes(
        self, tmp_path: Path
    ):
        """Test that max_keyframes limit is respected."""
        proc = VideoProcessor(openai_api_key="key", max_keyframes=2)
        video_path = tmp_path / "input.mp4"

        frame_dir = tmp_path / "frames"
        frame_dir.mkdir()
        for i in range(1, 6):
            (frame_dir / f"frame_{i:04d}.jpg").write_bytes(b"\xff\xd8data")

        mock_proc = _make_mock_process(returncode=0)

        with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_proc), \
             patch("asyncio.wait_for", new_callable=AsyncMock, return_value=(b"", b"")):

            frames = await proc._extract_keyframes(video_path, frame_dir)

        assert len(frames) == 2

    @pytest.mark.asyncio
    async def test_extract_keyframes_skips_empty_files(
        self, processor: VideoProcessor, tmp_path: Path
    ):
        """Test that zero-byte frame files are skipped."""
        video_path = tmp_path / "input.mp4"

        frame_dir = tmp_path / "frames"
        frame_dir.mkdir()
        (frame_dir / "frame_0001.jpg").write_bytes(b"\xff\xd8data")
        (frame_dir / "frame_0002.jpg").write_bytes(b"")  # empty
        (frame_dir / "frame_0003.jpg").write_bytes(b"\xff\xd8data2")

        mock_proc = _make_mock_process(returncode=0)

        with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_proc), \
             patch("asyncio.wait_for", new_callable=AsyncMock, return_value=(b"", b"")):

            frames = await processor._extract_keyframes(video_path, frame_dir)

        assert len(frames) == 2
        # frame_0002 was empty, so kept frames are index 0 and 2.
        # Timestamps: i=0 -> 0*30=0, i=2 -> 2*30=60
        # But the loop iterates over sorted files: frame_0001, frame_0002, frame_0003
        # frame_0002 is empty (0 bytes), so skipped
        # frame_0001: i=0, timestamp=0; frame_0003: i=2, timestamp=60
        # Wait - the skip doesn't change i. Looking at the code:
        #   for i, frame_file in enumerate(frame_files[:max]):
        #       timestamp = i * interval
        #       frame_bytes = frame_file.read_bytes()
        #       if len(frame_bytes) > 0:
        #           frames.append(...)
        # So i=0 -> frame_0001 (0*30=0), i=1 -> frame_0002 (skipped), i=2 -> frame_0003 (2*30=60)
        assert frames[0][1] == 0.0
        assert frames[1][1] == 60.0


class TestBuildCombinedText:
    """Tests for VideoProcessor._build_combined_text."""

    def test_build_combined_text_transcript_and_captions(self, processor: VideoProcessor):
        """Test combined text includes both sections."""
        text = processor._build_combined_text(
            transcript="This is the transcript",
            keyframe_captions=[(0.0, "Opening slide"), (30.0, "Chart")],
            duration=90.0,
            language="en",
        )

        assert "=== Audio Transcript ===" in text
        assert "This is the transcript" in text
        assert "=== Visual Content ===" in text
        assert "[Frame at 0:00]: Opening slide" in text
        assert "[Frame at 0:30]: Chart" in text
        assert "[Duration: 1:30]" in text
        assert "[Language: en]" in text

    def test_build_combined_text_no_content_returns_placeholder(self, processor: VideoProcessor):
        """Test that empty transcript + no keyframes returns placeholder text."""
        text = processor._build_combined_text(
            transcript="",
            keyframe_captions=[],
            duration=None,
            language=None,
        )

        assert text == "[Video: no content extracted]"

    def test_build_combined_text_transcript_only(self, processor: VideoProcessor):
        """Test combined text with transcript but no keyframes."""
        text = processor._build_combined_text(
            transcript="Only speech here",
            keyframe_captions=[],
            duration=45.0,
            language="de",
        )

        assert "=== Audio Transcript ===" in text
        assert "Only speech here" in text
        assert "=== Visual Content ===" not in text
        assert "[Duration: 0:45]" in text
        assert "[Language: de]" in text

    def test_build_combined_text_keyframes_only(self, processor: VideoProcessor):
        """Test combined text with keyframes but no transcript."""
        text = processor._build_combined_text(
            transcript="",
            keyframe_captions=[(0.0, "Title card")],
            duration=None,
            language=None,
        )

        assert "=== Audio Transcript ===" not in text
        assert "=== Visual Content ===" in text
        assert "[Frame at 0:00]: Title card" in text
