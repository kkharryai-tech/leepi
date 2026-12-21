"""
Processor factory for creating appropriate document processors.

The factory determines the correct processor based on file type or MIME type.
"""

from pathlib import Path
from typing import Optional, Dict, Type, List
import mimetypes
import threading

from app.platform.logging import get_logger
from app.platform.exceptions import ProcessingError
from app.identity.tenants.models import SubscriptionTier
from app.business.documents.processors.base import IDocumentProcessor, ExtractedContent
from app.business.documents.processors.text_processor import TextProcessor
from app.business.documents.processors.pdf_processor import PDFProcessor
from app.business.documents.processors.office_processor import OfficeProcessor
from app.business.documents.processors.image_processor import ImageProcessor
from app.business.documents.processors.audio_processor import AudioProcessor
from app.business.documents.processors.video_processor import VideoProcessor
from app.business.documents.processors.universal_processor import UniversalDocumentProcessor

logger = get_logger(__name__)


class ProcessorFactory:
    """
    Factory for creating document processors.

    The factory maintains a registry of processors and their supported types,
    automatically selecting the appropriate processor based on file type.
    """

    # Default processor instances
    _processors: Dict[str, IDocumentProcessor] = {}

    # MIME type to processor class mapping
    _mime_type_registry: Dict[str, Type[IDocumentProcessor]] = {}

    # File extension to MIME type mapping (custom overrides)
    _extension_overrides: Dict[str, str] = {
        ".md": "text/markdown",
        ".markdown": "text/markdown",
        ".py": "text/x-python",
        ".js": "text/javascript",
        ".ts": "text/x-typescript",
        ".tsx": "text/x-typescript",
        ".jsx": "text/javascript",
        ".json": "application/json",
        ".yaml": "application/x-yaml",
        ".yml": "application/x-yaml",
        ".xml": "application/xml",
        ".csv": "text/csv",
        ".txt": "text/plain",
        ".log": "text/plain",
        ".sh": "application/x-sh",
        ".bash": "application/x-sh",
        ".sql": "application/sql",
        ".html": "text/html",
        ".htm": "text/html",
        ".css": "text/css",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".doc": "application/msword",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".xls": "application/vnd.ms-excel",
        ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".ppt": "application/vnd.ms-powerpoint",
        ".pdf": "application/pdf",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".bmp": "image/bmp",
        ".tiff": "image/tiff",
        ".tif": "image/tiff",
        ".webp": "image/webp",
        # Audio
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".m4a": "audio/mp4",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        # Video
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
        ".avi": "video/x-msvideo",
        ".mkv": "video/x-matroska",
    }

    def __init__(self, user_tier: Optional[str] = None, org_id: Optional[str] = None):
        """
        Initialize the processor factory with default processors.

        Args:
            user_tier: User's subscription tier for intelligent PDF routing (free, starter, pro, business)
            org_id: Organization ID for logging
        """
        # Initialize mimetypes database
        mimetypes.init()

        # Store tier and org for intelligent routing
        self.user_tier = user_tier
        self.org_id = org_id

        # Create default processor instances
        self._text_processor = TextProcessor()

        # Pass DocLing flag to OfficeProcessor when enabled
        try:
            from app.platform.config import get_settings
            settings = get_settings()
            office_use_docling = getattr(settings, 'ENABLE_DOCLING_EXTRACTION', False)
        except Exception:
            office_use_docling = False
        self._office_processor = OfficeProcessor(use_docling=office_use_docling)

        # Use UniversalDocumentProcessor for PDFs and images if tier is provided
        if user_tier and org_id:
            try:
                # Convert string tier to SubscriptionTier enum
                tier_enum = SubscriptionTier(user_tier.lower())

                # Create universal processor (handles PDFs and images with tier-based routing)
                self._universal_processor = UniversalDocumentProcessor(
                    tier=tier_enum,
                    org_id=org_id
                )
                logger.info(
                    "universal_processor_enabled",
                    tier=user_tier,
                    org_id=org_id,
                    message="Using tier-based intelligent routing for PDFs and images"
                )

                # Universal processor handles both PDFs and images
                self._pdf_processor = self._universal_processor
                self._image_processor = self._universal_processor

            except Exception as e:
                logger.warning(
                    "universal_processor_failed",
                    error=str(e),
                    error_type=type(e).__name__,
                    falling_back_to="basic processors",
                )
                # Fallback to basic processors — respect DocLing setting
                self._pdf_processor = PDFProcessor(use_docling=office_use_docling)
                self._image_processor = ImageProcessor()
        else:
            # No tier provided - use basic processors with DocLing setting
            self._pdf_processor = PDFProcessor(use_docling=office_use_docling)
            self._image_processor = ImageProcessor()

        # Audio/Video processors (feature-flagged via settings)
        self._audio_processor: Optional[AudioProcessor] = None
        self._video_processor: Optional[VideoProcessor] = None
        try:
            from app.platform.config import get_settings
            s = get_settings()
            api_key = s.openai_api_key
            if api_key and getattr(s, "ENABLE_AUDIO_TRANSCRIPTION", False):
                self._audio_processor = AudioProcessor(
                    api_key=api_key,
                    model=getattr(s, "whisper_model", "whisper-1"),
                    language=getattr(s, "whisper_language", None),
                )
            if api_key and getattr(s, "ENABLE_VIDEO_PROCESSING", False):
                self._video_processor = VideoProcessor(
                    openai_api_key=api_key,
                    whisper_model=getattr(s, "whisper_model", "whisper-1"),
                    vision_model=getattr(s, "vision_model", "gpt-4o"),
                    keyframe_interval_seconds=getattr(s, "video_keyframe_interval_seconds", 30),
                    max_keyframes=getattr(s, "video_max_keyframes", 20),
                    vision_max_tokens=getattr(s, "vision_max_tokens", 300),
                    enable_vision=getattr(s, "ENABLE_VISION_CAPTIONING", False),
                )
        except Exception as e:
            logger.debug(f"Audio/video processor init skipped: {e}")

        # Build MIME type registry
        self._build_registry()

    def _build_registry(self) -> None:
        """Build the MIME type to processor mapping."""
        # Text processor types
        for mime_type in TextProcessor.supported_types:
            self._mime_type_registry[mime_type] = TextProcessor

        # PDF processor types
        for mime_type in PDFProcessor.supported_types:
            self._mime_type_registry[mime_type] = PDFProcessor

        # Office processor types
        for mime_type in OfficeProcessor.supported_types:
            self._mime_type_registry[mime_type] = OfficeProcessor

        # Image processor types
        for mime_type in ImageProcessor.supported_types:
            self._mime_type_registry[mime_type] = ImageProcessor

        # Audio processor types (feature-flagged)
        if self._audio_processor:
            for mime_type in AudioProcessor.supported_types:
                self._mime_type_registry[mime_type] = AudioProcessor

        # Video processor types (feature-flagged)
        if self._video_processor:
            for mime_type in VideoProcessor.supported_types:
                self._mime_type_registry[mime_type] = VideoProcessor

    def get_processor(
        self,
        file_path: Optional[Path] = None,
        mime_type: Optional[str] = None,
    ) -> IDocumentProcessor:
        """
        Get the appropriate processor for a file.

        Args:
            file_path: Path to the file (used to detect MIME type)
            mime_type: Explicit MIME type (takes precedence)

        Returns:
            Appropriate IDocumentProcessor instance

        Raises:
            ProcessingError: If no processor is found for the file type
        """
        # Determine MIME type
        if mime_type is None and file_path is not None:
            mime_type = self.detect_mime_type(file_path)

        if mime_type is None:
            raise ProcessingError(
                "Could not determine file type",
                stage="processor_selection",
            )

        mime_type = mime_type.lower()
        logger.debug("Getting processor for MIME type", mime_type=mime_type)

        # Find processor
        processor_class = self._mime_type_registry.get(mime_type)

        if processor_class is None:
            # Try to find by base type (e.g., text/*)
            base_type = mime_type.split("/")[0]
            if base_type == "text":
                return self._text_processor
            elif base_type == "image":
                return self._image_processor
            elif base_type == "audio" and self._audio_processor:
                return self._audio_processor
            elif base_type == "video" and self._video_processor:
                return self._video_processor

            raise ProcessingError(
                f"Unsupported file type: {mime_type}",
                stage="processor_selection",
            )

        # Return appropriate processor instance
        if processor_class == TextProcessor:
            return self._text_processor
        elif processor_class == PDFProcessor:
            return self._pdf_processor
        elif processor_class == OfficeProcessor:
            return self._office_processor
        elif processor_class == ImageProcessor:
            return self._image_processor
        elif processor_class == AudioProcessor and self._audio_processor:
            return self._audio_processor
        elif processor_class == VideoProcessor and self._video_processor:
            return self._video_processor
        else:
            # Create new instance for custom processors
            return processor_class()

    def detect_mime_type(self, file_path: Path) -> str:
        """
        Detect MIME type from file path.

        Args:
            file_path: Path to the file

        Returns:
            MIME type string
        """
        extension = file_path.suffix.lower()

        # Check custom overrides first
        if extension in self._extension_overrides:
            return self._extension_overrides[extension]

        # Use mimetypes library
        mime_type, _ = mimetypes.guess_type(str(file_path))

        if mime_type:
            return mime_type

        # Default to binary if unknown
        return "application/octet-stream"

    def get_supported_extensions(self) -> List[str]:
        """Get list of all supported file extensions."""
        return list(self._extension_overrides.keys())

    def get_supported_mime_types(self) -> List[str]:
        """Get list of all supported MIME types."""
        return list(self._mime_type_registry.keys())

    def is_supported(
        self,
        file_path: Optional[Path] = None,
        mime_type: Optional[str] = None,
    ) -> bool:
        """
        Check if a file type is supported.

        Args:
            file_path: Path to the file
            mime_type: Explicit MIME type

        Returns:
            True if the file type is supported
        """
        try:
            if mime_type is None and file_path is not None:
                mime_type = self.detect_mime_type(file_path)

            if mime_type is None:
                return False

            mime_type = mime_type.lower()

            # Check direct match
            if mime_type in self._mime_type_registry:
                return True

            # Check base type
            base_type = mime_type.split("/")[0]
            if base_type in ("text", "image"):
                return True
            if base_type == "audio" and self._audio_processor:
                return True
            if base_type == "video" and self._video_processor:
                return True
            return False

        except Exception:
            return False

    async def extract(
        self,
        file_path: Path,
        mime_type: Optional[str] = None,
    ) -> ExtractedContent:
        """
        Extract content from a file using the appropriate processor.

        Convenience method that combines get_processor and extract.

        Args:
            file_path: Path to the file
            mime_type: Optional explicit MIME type

        Returns:
            ExtractedContent with all extracted content

        Raises:
            ProcessingError: If extraction fails
        """
        processor = self.get_processor(file_path=file_path, mime_type=mime_type)
        return await processor.extract(file_path)


# ---------------------------------------------------------------------------
# Module-level cache: one ProcessorFactory per tier per worker process.
# Bounded to 5 entries max (4 tiers + None). No TTL — adapters are lightweight
# (~1-5MB), unlike ML model singletons (DocLing ~500MB, enrichment ~780MB)
# which have their own idle-TTL caches.
# ---------------------------------------------------------------------------
_factory_cache: Dict[Optional[str], ProcessorFactory] = {}
_factory_lock = threading.Lock()


def get_cached_processor_factory(
    user_tier: Optional[str] = None,
    org_id: Optional[str] = None,
) -> ProcessorFactory:
    """Get or create a cached ProcessorFactory keyed by user_tier.

    Thread-safe via threading.Lock. Prevents thundering herd where N
    concurrent uploads all create expensive ProcessorFactory instances
    (5-7s each due to UniversalDocumentProcessor + engine adapter init).

    Args:
        user_tier: Subscription tier (free/starter/pro/business/None).
        org_id: Organization ID (logging only, not part of cache key).

    Returns:
        Cached ProcessorFactory instance for the given tier.
    """
    with _factory_lock:
        if user_tier in _factory_cache:
            return _factory_cache[user_tier]

        factory = ProcessorFactory(user_tier=user_tier, org_id=org_id)
        _factory_cache[user_tier] = factory
        logger.info(
            "processor_factory_cached",
            tier=user_tier,
            cache_size=len(_factory_cache),
        )
        return factory


def release_processor_factory_cache() -> None:
    """Clear cache for graceful shutdown. Called from main.py lifespan."""
    with _factory_lock:
        _factory_cache.clear()
    logger.info("processor_factory_cache_released")
