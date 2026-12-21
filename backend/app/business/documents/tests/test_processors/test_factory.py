"""
Tests for processor factory.

Tests processor selection based on file type and MIME type.
"""

import pytest
from pathlib import Path
from unittest.mock import MagicMock, AsyncMock, patch

from app.business.documents.processors.factory import (
    ProcessorFactory,
)
from app.business.documents.processors.text_processor import TextProcessor
from app.business.documents.processors.pdf_processor import PDFProcessor
from app.business.documents.processors.office_processor import OfficeProcessor
from app.business.documents.processors.image_processor import ImageProcessor
from app.platform.exceptions import ProcessingError


class TestProcessorFactory:
    """Tests for ProcessorFactory."""

    @pytest.fixture
    def factory(self):
        """Create processor factory instance."""
        return ProcessorFactory()

    def test_get_processor_for_text(self, factory):
        """Test getting processor for text files."""
        processor = factory.get_processor(mime_type="text/plain")
        assert isinstance(processor, TextProcessor)

    def test_get_processor_for_markdown(self, factory):
        """Test getting processor for markdown files."""
        processor = factory.get_processor(mime_type="text/markdown")
        assert isinstance(processor, TextProcessor)

    def test_get_processor_for_pdf(self, factory):
        """Test getting processor for PDF files."""
        processor = factory.get_processor(mime_type="application/pdf")
        assert isinstance(processor, PDFProcessor)

    def test_get_processor_for_docx(self, factory):
        """Test getting processor for Word documents."""
        processor = factory.get_processor(
            mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
        assert isinstance(processor, OfficeProcessor)

    def test_get_processor_for_xlsx(self, factory):
        """Test getting processor for Excel documents."""
        processor = factory.get_processor(
            mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
        assert isinstance(processor, OfficeProcessor)

    def test_get_processor_for_pptx(self, factory):
        """Test getting processor for PowerPoint documents."""
        processor = factory.get_processor(
            mime_type="application/vnd.openxmlformats-officedocument.presentationml.presentation"
        )
        assert isinstance(processor, OfficeProcessor)

    def test_get_processor_for_image(self, factory):
        """Test getting processor for images."""
        processor = factory.get_processor(mime_type="image/png")
        assert isinstance(processor, ImageProcessor)

        processor = factory.get_processor(mime_type="image/jpeg")
        assert isinstance(processor, ImageProcessor)

    def test_get_processor_from_file_path(self, factory):
        """Test getting processor from file path."""
        processor = factory.get_processor(file_path=Path("test.txt"))
        assert isinstance(processor, TextProcessor)

        processor = factory.get_processor(file_path=Path("test.pdf"))
        assert isinstance(processor, PDFProcessor)

    def test_get_processor_unknown_type(self, factory):
        """Test getting processor for unknown type."""
        with pytest.raises(ProcessingError) as exc_info:
            factory.get_processor(mime_type="application/x-unknown")

        assert "Unsupported" in str(exc_info.value)

    def test_get_processor_no_type(self, factory):
        """Test getting processor without type info."""
        with pytest.raises(ProcessingError):
            factory.get_processor()

    def test_get_processor_generic_text(self, factory):
        """Test getting processor for generic text types."""
        # Unknown text type should fall back to text processor
        processor = factory.get_processor(mime_type="text/x-custom")
        assert isinstance(processor, TextProcessor)

    def test_get_processor_generic_image(self, factory):
        """Test getting processor for generic image types."""
        # Unknown image type should fall back to image processor
        processor = factory.get_processor(mime_type="image/x-custom")
        assert isinstance(processor, ImageProcessor)

    def test_detect_mime_type_txt(self, factory):
        """Test MIME type detection for .txt files."""
        mime_type = factory.detect_mime_type(Path("test.txt"))
        assert mime_type == "text/plain"

    def test_detect_mime_type_py(self, factory):
        """Test MIME type detection for .py files."""
        mime_type = factory.detect_mime_type(Path("test.py"))
        assert mime_type == "text/x-python"

    def test_detect_mime_type_md(self, factory):
        """Test MIME type detection for .md files."""
        mime_type = factory.detect_mime_type(Path("test.md"))
        assert mime_type == "text/markdown"

    def test_detect_mime_type_pdf(self, factory):
        """Test MIME type detection for .pdf files."""
        mime_type = factory.detect_mime_type(Path("document.pdf"))
        assert mime_type == "application/pdf"

    def test_detect_mime_type_docx(self, factory):
        """Test MIME type detection for .docx files."""
        mime_type = factory.detect_mime_type(Path("document.docx"))
        assert "wordprocessingml" in mime_type

    def test_detect_mime_type_xlsx(self, factory):
        """Test MIME type detection for .xlsx files."""
        mime_type = factory.detect_mime_type(Path("spreadsheet.xlsx"))
        assert "spreadsheetml" in mime_type

    def test_detect_mime_type_json(self, factory):
        """Test MIME type detection for .json files."""
        mime_type = factory.detect_mime_type(Path("config.json"))
        assert mime_type == "application/json"

    def test_detect_mime_type_yaml(self, factory):
        """Test MIME type detection for .yaml files."""
        mime_type = factory.detect_mime_type(Path("config.yaml"))
        assert "yaml" in mime_type.lower()

    def test_detect_mime_type_image(self, factory):
        """Test MIME type detection for image files."""
        assert factory.detect_mime_type(Path("image.png")) == "image/png"
        assert factory.detect_mime_type(Path("image.jpg")) == "image/jpeg"
        assert factory.detect_mime_type(Path("image.gif")) == "image/gif"

    def test_detect_mime_type_unknown(self, factory):
        """Test MIME type detection for unknown extensions."""
        mime_type = factory.detect_mime_type(Path("file.xyz123"))
        assert mime_type == "application/octet-stream"

    def test_get_supported_extensions(self, factory):
        """Test getting list of supported extensions."""
        extensions = factory.get_supported_extensions()

        assert ".txt" in extensions
        assert ".pdf" in extensions
        assert ".docx" in extensions
        assert ".png" in extensions

    def test_get_supported_mime_types(self, factory):
        """Test getting list of supported MIME types."""
        mime_types = factory.get_supported_mime_types()

        assert "text/plain" in mime_types
        assert "application/pdf" in mime_types
        assert "image/png" in mime_types

    def test_is_supported_text(self, factory):
        """Test checking if text files are supported."""
        assert factory.is_supported(mime_type="text/plain") is True
        assert factory.is_supported(file_path=Path("test.txt")) is True

    def test_is_supported_pdf(self, factory):
        """Test checking if PDF files are supported."""
        assert factory.is_supported(mime_type="application/pdf") is True
        assert factory.is_supported(file_path=Path("doc.pdf")) is True

    def test_is_supported_unknown(self, factory):
        """Test checking if unknown types are not supported."""
        assert factory.is_supported(mime_type="application/x-unknown") is False

    def test_is_supported_no_type(self, factory):
        """Test is_supported without type info."""
        assert factory.is_supported() is False

    @pytest.mark.asyncio
    async def test_extract_convenience_method(self, factory, temp_text_file):
        """Test extract convenience method."""
        content = await factory.extract(temp_text_file)

        assert content.text is not None
        assert len(content.pages) >= 1


class TestProcessorFactoryEdgeCases:
    """Tests for edge cases and error handling."""

    @pytest.fixture
    def factory(self):
        """Create processor factory instance."""
        return ProcessorFactory()

    def test_case_insensitive_mime_type(self, factory):
        """Test that MIME type matching is case-insensitive."""
        processor = factory.get_processor(mime_type="TEXT/PLAIN")
        assert isinstance(processor, TextProcessor)

        processor = factory.get_processor(mime_type="Application/PDF")
        assert isinstance(processor, PDFProcessor)

    def test_mime_type_precedence(self, factory):
        """Test that explicit MIME type takes precedence over file path."""
        # File path suggests text, but MIME type is PDF
        processor = factory.get_processor(
            file_path=Path("test.txt"),
            mime_type="application/pdf",
        )
        assert isinstance(processor, PDFProcessor)

    def test_processor_instances_reused(self, factory):
        """Test that processor instances are reused."""
        processor1 = factory.get_processor(mime_type="text/plain")
        processor2 = factory.get_processor(mime_type="text/markdown")

        # Both should return the same text processor instance
        assert processor1 is processor2

    def test_handles_file_path_with_dots(self, factory):
        """Test handling of file paths with multiple dots."""
        mime_type = factory.detect_mime_type(Path("document.backup.txt"))
        assert mime_type == "text/plain"

    def test_handles_hidden_files(self, factory):
        """Test handling of hidden files."""
        # Hidden file with extension
        mime_type = factory.detect_mime_type(Path(".config.json"))
        assert mime_type == "application/json"

    def test_handles_uppercase_extensions(self, factory):
        """Test handling of uppercase file extensions."""
        mime_type = factory.detect_mime_type(Path("DOCUMENT.PDF"))
        assert mime_type == "application/pdf"

        mime_type = factory.detect_mime_type(Path("README.MD"))
        assert mime_type == "text/markdown"
