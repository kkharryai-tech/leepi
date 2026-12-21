"""
Image processor for extracting text via OCR.

Uses Tesseract OCR (pytesseract) or optional vision models for text extraction.
"""

from pathlib import Path
from typing import List, ClassVar, Optional
import asyncio

from app.platform.logging import get_logger
from app.platform.exceptions import ProcessingError
from app.business.documents.processors.base import (
    IDocumentProcessor,
    ExtractedContent,
    PageContent,
    ImageContent,
)

logger = get_logger(__name__)


# Check for available libraries
_pil_available = False
_pytesseract_available = False

try:
    from PIL import Image
    _pil_available = True
except ImportError:
    pass

try:
    import pytesseract
    _pytesseract_available = True
except ImportError:
    pass


class ImageProcessor:
    """
    Processor for image files using OCR.

    Uses pytesseract (Tesseract OCR) for text extraction from images.
    Falls back to image description if OCR produces no results.

    Supports:
    - JPEG/JPG
    - PNG
    - GIF
    - BMP
    - TIFF
    - WebP
    """

    supported_types: ClassVar[List[str]] = [
        "image/jpeg",
        "image/png",
        "image/gif",
        "image/bmp",
        "image/tiff",
        "image/webp",
        "image/x-ms-bmp",
    ]

    def __init__(
        self,
        language: str = "eng",
        ocr_config: Optional[str] = None,
        min_confidence: float = 0.0,
        preprocess: bool = True,
        vision_service: Optional[object] = None,
    ):
        """
        Initialize image processor.

        Args:
            language: Tesseract language code (e.g., 'eng', 'fra', 'deu')
            ocr_config: Custom Tesseract config string
            min_confidence: Minimum OCR confidence threshold (0-100)
            preprocess: Apply image preprocessing for better OCR
            vision_service: Optional VisionCaptionService for GPT-4o captioning
        """
        self.language = language
        self.ocr_config = ocr_config or "--oem 3 --psm 3"
        self.min_confidence = min_confidence
        self.preprocess = preprocess
        self._vision_service = vision_service

        if not _pil_available:
            logger.warning("PIL not installed. Install with: pip install pillow")
        if not _pytesseract_available:
            logger.warning("pytesseract not installed. Install with: pip install pytesseract")

    def can_process(self, mime_type: str) -> bool:
        """Check if this processor can handle the given MIME type."""
        return mime_type.lower() in self.supported_types

    async def extract(self, file_path: Path) -> ExtractedContent:
        """
        Extract text from an image using OCR.

        Args:
            file_path: Path to the image file

        Returns:
            ExtractedContent with extracted text

        Raises:
            ProcessingError: If extraction fails
        """
        logger.info("Extracting image content via OCR", file_path=str(file_path))

        if not _pil_available:
            raise ProcessingError(
                "PIL not installed. Install with: pip install pillow",
                stage="image_extraction",
            )

        if not _pytesseract_available:
            # No OCR available — return image with bytes for vision captioning
            logger.info("pytesseract_not_available, returning image for vision captioning")
            image_bytes = None
            mime_type = "image/jpeg"
            try:
                raw = file_path.read_bytes()
                if len(raw) <= 4 * 1024 * 1024:
                    image_bytes = raw
                suffix = file_path.suffix.lower()
                mime_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                            ".gif": "image/gif", ".bmp": "image/bmp", ".webp": "image/webp",
                            ".tiff": "image/tiff"}
                mime_type = mime_map.get(suffix, "image/jpeg")
            except Exception:
                pass
            from app.business.documents.processors.base import ImageContent
            return ExtractedContent(
                text="[Image: awaiting vision captioning]",
                pages=[PageContent(page_number=1, text="[Image: awaiting vision captioning]")],
                tables=[],
                images=[ImageContent(
                    page_number=1,
                    image_bytes=image_bytes,
                    metadata={"mime_type": mime_type, "source": "standalone_upload"},
                )],
                metadata={"source_type": "image", "ocr_available": False,
                           "file_size_bytes": file_path.stat().st_size},
            )

        try:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                None, self._extract_sync, file_path
            )
        except ProcessingError:
            raise
        except Exception as e:
            logger.exception("Image extraction failed", file_path=str(file_path))
            raise ProcessingError(
                f"Image extraction failed: {e}",
                stage="image_extraction",
            )

    def _extract_sync(self, file_path: Path) -> ExtractedContent:
        """Synchronous image extraction."""
        from PIL import Image
        import pytesseract

        # Open image
        image = Image.open(str(file_path))

        # Get image metadata
        width, height = image.size
        mode = image.mode
        image_format = image.format

        # Preprocess image if enabled
        if self.preprocess:
            image = self._preprocess_image(image)

        # Perform OCR
        try:
            ocr_text = pytesseract.image_to_string(
                image,
                lang=self.language,
                config=self.ocr_config,
            )
        except pytesseract.TesseractNotFoundError:
            raise ProcessingError(
                "Tesseract not installed or not in PATH. "
                "Install Tesseract OCR: https://github.com/tesseract-ocr/tesseract",
                stage="image_extraction",
            )

        # Clean up extracted text
        text = ocr_text.strip()

        # Get OCR confidence data if possible
        try:
            ocr_data = pytesseract.image_to_data(
                image,
                lang=self.language,
                config=self.ocr_config,
                output_type=pytesseract.Output.DICT,
            )
            confidences = [
                int(c) for c in ocr_data.get("conf", [])
                if c != "-1" and str(c).isdigit()
            ]
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0
        except Exception:
            avg_confidence = 0

        # Read raw bytes for vision captioning
        raw_bytes = file_path.read_bytes() if file_path.stat().st_size <= 4 * 1024 * 1024 else None

        # Create image content object
        image_content = ImageContent(
            page_number=1,
            ocr_text=text,
            image_bytes=raw_bytes,
            metadata={
                "width": width,
                "height": height,
                "mode": mode,
                "format": image_format,
                "ocr_confidence": avg_confidence,
                "mime_type": f"image/{(image_format or 'jpeg').lower()}",
            },
        )

        # Build page content
        pages = [
            PageContent(
                page_number=1,
                text=text,
                images=[image_content],
            )
        ]

        # Build metadata
        metadata = {
            "width": width,
            "height": height,
            "mode": mode,
            "format": image_format,
            "ocr_language": self.language,
            "ocr_confidence": avg_confidence,
            "word_count": len(text.split()) if text else 0,
            "source_type": "image",
        }

        logger.info(
            "Image OCR complete",
            file_path=str(file_path),
            word_count=metadata["word_count"],
            ocr_confidence=avg_confidence,
        )

        return ExtractedContent(
            text=text,
            pages=pages,
            images=[image_content],
            metadata=metadata,
        )

    def _preprocess_image(self, image: "Image.Image") -> "Image.Image":
        """
        Preprocess image for better OCR results.

        Args:
            image: PIL Image object

        Returns:
            Preprocessed PIL Image
        """
        from PIL import Image, ImageFilter, ImageEnhance

        # Convert to RGB if necessary
        if image.mode not in ("L", "RGB"):
            image = image.convert("RGB")

        # Convert to grayscale for OCR
        if image.mode == "RGB":
            image = image.convert("L")

        # Resize if too small
        min_dimension = 300
        width, height = image.size
        if width < min_dimension or height < min_dimension:
            scale = max(min_dimension / width, min_dimension / height)
            new_size = (int(width * scale), int(height * scale))
            image = image.resize(new_size, Image.Resampling.LANCZOS)

        # Enhance contrast
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(1.5)

        # Sharpen
        image = image.filter(ImageFilter.SHARPEN)

        return image

    @staticmethod
    def get_available_languages() -> List[str]:
        """
        Get list of available Tesseract languages.

        Returns:
            List of language codes
        """
        if not _pytesseract_available:
            return []

        try:
            import pytesseract
            return pytesseract.get_languages()
        except Exception:
            return ["eng"]  # Default
