"""
Document processors for extracting content from various file types.

This module provides a plugin-style architecture for document processing:
- IDocumentProcessor: Protocol interface for processors
- ExtractedContent: Standard output format
- ProcessorFactory: Factory for creating appropriate processors
"""

from app.business.documents.processors.base import (
    IDocumentProcessor,
    ExtractedContent,
    PageContent,
    TableContent,
    ImageContent,
)
from app.business.documents.processors.factory import (
    ProcessorFactory,
    get_cached_processor_factory,
    release_processor_factory_cache,
)
from app.business.documents.processors.text_processor import TextProcessor
from app.business.documents.processors.pdf_processor import PDFProcessor
from app.business.documents.processors.office_processor import OfficeProcessor
from app.business.documents.processors.image_processor import ImageProcessor

__all__ = [
    "IDocumentProcessor",
    "ExtractedContent",
    "PageContent",
    "TableContent",
    "ImageContent",
    "ProcessorFactory",
    "get_cached_processor_factory",
    "release_processor_factory_cache",
    "TextProcessor",
    "PDFProcessor",
    "OfficeProcessor",
    "ImageProcessor",
]
