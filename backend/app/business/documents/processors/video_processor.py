"""
Video processor for extracting text via audio transcription + keyframe captioning.

Pipeline:
1. Extract audio track with ffmpeg → Whisper transcription
2. Extract keyframes at intervals with ffmpeg → GPT-4o captioning
3. Combine into structured searchable text
"""

import asyncio
import tempfile
from pathlib import Path
from typing import List, ClassVar, Optional, Tuple

from app.platform.logging import get_logger
from app.platform.exceptions import ProcessingError
from app.business.documents.processors.base import (
    ExtractedContent,
    ImageContent,
    PageContent,
)

logger = get_logger(__name__)


def _format_timestamp(seconds: float) -> str:
    """Format seconds into HH:MM:SS or MM:SS."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


class VideoProcessor:
    """Processor for video files using ffmpeg + Whisper + GPT-4o vision.

    Extracts both audio transcript and visual keyframe descriptions,
    combining them into a single searchable document.

    Args:
        openai_api_key: OpenAI API key for Whisper + GPT-4o
        whisper_model: Whisper model name
        vision_model: Vision model name
        keyframe_interval_seconds: Seconds between keyframe captures
        max_keyframes: Maximum keyframes to extract
        vision_max_tokens: Max tokens per vision caption
        enable_vision: Whether to caption keyframes (can be disabled per tier)
        timeout: API call timeout
    """

    supported_types: ClassVar[List[str]] = [
        "video/mp4",
        "video/webm",
        "video/quicktime",   # .mov
        "video/x-msvideo",   # .avi
        "video/x-matroska",  # .mkv
    ]

    def __init__(
        self,
        openai_api_key: str,
        whisper_model: str = "whisper-1",
        vision_model: str = "gpt-4o",
        keyframe_interval_seconds: int = 30,
        max_keyframes: int = 20,
        vision_max_tokens: int = 300,
        enable_vision: bool = True,
        timeout: int = 120,
    ):
        self._api_key = openai_api_key
        self._whisper_model = whisper_model
        self._vision_model = vision_model
        self._keyframe_interval = keyframe_interval_seconds
        self._max_keyframes = max_keyframes
        self._vision_max_tokens = vision_max_tokens
        self._enable_vision = enable_vision
        self._timeout = timeout

    def can_process(self, mime_type: str) -> bool:
        """Check if this processor can handle the given MIME type."""
        return mime_type.lower() in self.supported_types

    async def extract(self, file_path: Path) -> ExtractedContent:
        """Extract text from a video via audio transcription + keyframe captioning.

        Args:
            file_path: Path to the video file

        Returns:
            ExtractedContent with combined transcript + visual descriptions
        """
        logger.info("video_extraction_started", file_path=str(file_path))

        temp_dir = None
        try:
            temp_dir = tempfile.mkdtemp(prefix="leepi_video_")
            temp_path = Path(temp_dir)

            # Step 1 & 2: Extract audio and keyframes in parallel
            audio_path = temp_path / "audio.wav"
            transcript_text = ""
            transcript_language = None
            transcript_duration = None
            keyframe_captions: List[Tuple[float, str]] = []

            # Extract audio track
            await self._extract_audio(file_path, audio_path)

            # Transcribe audio
            if audio_path.exists() and audio_path.stat().st_size > 0:
                from app.platform.llm.whisper_service import WhisperTranscriptionService
                whisper = WhisperTranscriptionService(
                    api_key=self._api_key,
                    model=self._whisper_model,
                    timeout=self._timeout,
                )
                result = await whisper.transcribe(audio_path)
                transcript_text = result.text
                transcript_language = result.language
                transcript_duration = result.duration_seconds

            # Extract and caption keyframes (if vision enabled)
            images: List[ImageContent] = []
            if self._enable_vision:
                frames = await self._extract_keyframes(file_path, temp_path)
                if frames:
                    from app.platform.llm.vision_service import VisionCaptionService
                    vision = VisionCaptionService(
                        api_key=self._api_key,
                        model=self._vision_model,
                        max_tokens=self._vision_max_tokens,
                    )
                    captions = await vision.caption_images_batch(
                        [(fb, "image/jpeg") for fb, _ in frames],
                        context="Video keyframe from a document",
                    )
                    for (frame_bytes, timestamp), caption in zip(frames, captions):
                        keyframe_captions.append((timestamp, caption))
                        images.append(ImageContent(
                            page_number=None,
                            vision_caption=caption,
                            metadata={"timestamp_seconds": timestamp},
                        ))

            # Combine into structured text
            text = self._build_combined_text(
                transcript_text,
                keyframe_captions,
                transcript_duration,
                transcript_language,
            )

            metadata = {
                "source_type": "video",
                "transcription_model": self._whisper_model,
                "vision_model": self._vision_model if self._enable_vision else None,
                "language": transcript_language,
                "duration_seconds": transcript_duration,
                "keyframe_count": len(keyframe_captions),
                "word_count": len(text.split()),
                "file_size_bytes": file_path.stat().st_size,
            }

            logger.info(
                "video_extraction_completed",
                file_path=str(file_path),
                transcript_words=len(transcript_text.split()) if transcript_text else 0,
                keyframe_count=len(keyframe_captions),
                duration=transcript_duration,
            )

            return ExtractedContent(
                text=text,
                pages=[PageContent(page_number=1, text=text)],
                tables=[],
                images=images,
                metadata=metadata,
            )

        except ProcessingError:
            raise
        except Exception as e:
            logger.error(
                "video_extraction_failed",
                file_path=str(file_path),
                error=str(e),
            )
            raise ProcessingError(
                f"Video extraction failed: {e}",
                stage="video_extraction",
            ) from e
        finally:
            # Clean up temp files
            if temp_dir:
                import shutil
                try:
                    shutil.rmtree(temp_dir, ignore_errors=True)
                except Exception:
                    pass

    async def _extract_audio(self, video_path: Path, output_path: Path) -> None:
        """Extract audio track from video using ffmpeg."""
        cmd = [
            "ffmpeg", "-i", str(video_path),
            "-vn",                 # No video
            "-acodec", "pcm_s16le",  # WAV PCM
            "-ar", "16000",        # 16kHz for Whisper
            "-ac", "1",            # Mono
            "-y",                  # Overwrite
            str(output_path),
        ]

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=120)

        if proc.returncode != 0:
            logger.warning(
                "ffmpeg_audio_extraction_failed",
                returncode=proc.returncode,
                stderr=stderr.decode()[:500] if stderr else "",
            )

    async def _extract_keyframes(
        self,
        video_path: Path,
        temp_dir: Path,
    ) -> List[Tuple[bytes, float]]:
        """Extract keyframes from video at regular intervals.

        Returns:
            List of (jpeg_bytes, timestamp_seconds) tuples
        """
        pattern = str(temp_dir / "frame_%04d.jpg")
        cmd = [
            "ffmpeg", "-i", str(video_path),
            "-vf", f"fps=1/{self._keyframe_interval},scale=1024:-1",
            "-q:v", "2",  # JPEG quality
            "-y",
            pattern,
        ]

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await asyncio.wait_for(proc.communicate(), timeout=120)

        # Collect extracted frames
        frames: List[Tuple[bytes, float]] = []
        frame_files = sorted(temp_dir.glob("frame_*.jpg"))

        for i, frame_file in enumerate(frame_files[:self._max_keyframes]):
            timestamp = i * self._keyframe_interval
            frame_bytes = frame_file.read_bytes()
            if len(frame_bytes) > 0:
                frames.append((frame_bytes, float(timestamp)))

        logger.info(
            "keyframes_extracted",
            total_files=len(frame_files),
            kept=len(frames),
            max_keyframes=self._max_keyframes,
        )
        return frames

    def _build_combined_text(
        self,
        transcript: str,
        keyframe_captions: List[Tuple[float, str]],
        duration: Optional[float],
        language: Optional[str],
    ) -> str:
        """Build combined structured text from transcript and keyframe captions."""
        parts = []

        if transcript:
            parts.append("=== Audio Transcript ===")
            parts.append("")
            parts.append(transcript)
            parts.append("")

        if keyframe_captions:
            parts.append("=== Visual Content ===")
            parts.append("")
            for timestamp, caption in keyframe_captions:
                ts_str = _format_timestamp(timestamp)
                parts.append(f"[Frame at {ts_str}]: {caption}")
                parts.append("")

        if duration:
            parts.append(f"[Duration: {_format_timestamp(duration)}]")
        if language:
            parts.append(f"[Language: {language}]")

        return "\n".join(parts) if parts else "[Video: no content extracted]"
