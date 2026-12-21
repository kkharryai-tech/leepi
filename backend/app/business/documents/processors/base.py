"""
Base protocol and data classes for document processors.

All document processors must implement the IDocumentProcessor protocol
and return ExtractedContent.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional, Protocol, ClassVar, runtime_checkable


@dataclass
class PageContent:
    """Content extracted from a single page."""
    page_number: int
    text: str
    tables: List["TableContent"] = field(default_factory=list)
    images: List["ImageContent"] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TableContent:
    """Content extracted from a table."""
    page_number: Optional[int] = None
    rows: List[List[str]] = field(default_factory=list)
    headers: List[str] = field(default_factory=list)
    caption: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def as_text(self) -> str:
        """Convert table to self-describing row-linearized text.

        Each row becomes a key-value block where every value carries its
        column header, ensuring column semantics survive chunking.
        """
        if not self.headers and not self.rows:
            return ""

        lines = []
        if self.caption:
            lines.append(f"[Table: {self.caption}]")

        # Build clean headers — None/empty get Column N fallback
        clean_headers = []
        max_cols = max(
            len(self.headers),
            max((len(row) for row in self.rows), default=0),
        )
        for i in range(max_cols):
            if i < len(self.headers):
                h = self.headers[i]
                if h is not None and str(h).strip() and str(h).strip().lower() != "none":
                    clean_headers.append(str(h).strip())
                else:
                    clean_headers.append(f"Column {i + 1}")
            else:
                clean_headers.append(f"Column {i + 1}")

        for row_idx, row in enumerate(self.rows):
            lines.append(f"\n--- Row {row_idx + 1} ---")
            for col_idx, cell in enumerate(row):
                cell_str = str(cell).strip() if cell is not None else ""
                if not cell_str or cell_str.lower() == "none":
                    continue
                header = clean_headers[col_idx] if col_idx < len(clean_headers) else f"Column {col_idx + 1}"
                lines.append(f"{header}: {cell_str}")

        return "\n".join(lines)

    @property
    def as_markdown(self) -> str:
        """Convert table to markdown format."""
        lines = []
        if self.caption:
            lines.append(f"**Table: {self.caption}**\n")
        if self.headers:
            lines.append("| " + " | ".join(self.headers) + " |")
            lines.append("| " + " | ".join(["---"] * len(self.headers)) + " |")
        for row in self.rows:
            lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
        return "\n".join(lines)


@dataclass
class ImageContent:
    """Content extracted from an image or figure."""
    page_number: Optional[int] = None
    caption: Optional[str] = None
    alt_text: Optional[str] = None
    ocr_text: Optional[str] = None
    image_path: Optional[str] = None
    vision_caption: Optional[str] = None  # Rich GPT-4o description
    image_bytes: Optional[bytes] = None  # Raw image data for vision captioning
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def as_text(self) -> str:
        """Convert image to text representation.

        Priority: vision_caption > caption > alt_text > ocr_text > placeholder.
        """
        if self.vision_caption:
            page_ref = f" on page {self.page_number}" if self.page_number else ""
            return f"[Figure{page_ref}]: {self.vision_caption}"
        parts = []
        if self.caption:
            parts.append(f"[Image: {self.caption}]")
        elif self.alt_text:
            parts.append(f"[Image: {self.alt_text}]")
        if self.ocr_text:
            parts.append(self.ocr_text)
        return "\n".join(parts) if parts else "[Image]"


@dataclass
class ExtractedContent:
    """
    Standard output format for document extraction.

    All processors return this structure, which contains:
    - Full text of the document
    - Per-page content breakdown
    - Extracted tables
    - Extracted images with captions/OCR
    - Document metadata
    """
    text: str
    pages: List[PageContent] = field(default_factory=list)
    tables: List[TableContent] = field(default_factory=list)
    images: List[ImageContent] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        """Get number of pages."""
        return len(self.pages)

    @property
    def word_count(self) -> int:
        """Approximate word count."""
        return len(self.text.split())

    @property
    def has_tables(self) -> bool:
        """Check if document contains tables."""
        return len(self.tables) > 0

    @property
    def has_images(self) -> bool:
        """Check if document contains images."""
        return len(self.images) > 0

    def get_full_text_with_tables(self) -> str:
        """Get full text with tables converted to text."""
        parts = [self.text]
        for table in self.tables:
            table_text = table.as_text
            if table_text.strip():
                parts.append(f"\n<TABLE_START>\n{table_text}\n<TABLE_END>\n")
        return "\n".join(parts)

    def get_full_text(self) -> str:
        """Get full text with tables and image captions merged.

        This is the primary method for multimodal document processing.
        Tables are wrapped with markers for table-aware chunking.
        Images with vision captions or OCR text are inserted inline.
        """
        parts = [self.text]
        for table in self.tables:
            table_text = table.as_text
            if table_text.strip():
                parts.append(f"\n<TABLE_START>\n{table_text}\n<TABLE_END>\n")
        for image in self.images:
            text = image.as_text
            if text and text != "[Image]":
                parts.append("\n" + text + "\n")
        return "\n".join(parts)


@runtime_checkable
class IDocumentProcessor(Protocol):
    """
    Protocol for document processors.

    All processors must implement:
    - supported_types: Class variable listing supported MIME types
    - extract(): Async method to extract content from a file
    - can_process(): Method to check if a MIME type is supported
    """

    supported_types: ClassVar[List[str]]

    async def extract(self, file_path: Path) -> ExtractedContent:
        """
        Extract content from a document.

        Args:
            file_path: Path to the document file

        Returns:
            ExtractedContent with all extracted text, pages, tables, and images

        Raises:
            ProcessingError: If extraction fails
        """
        ...

    def can_process(self, mime_type: str) -> bool:
        """
        Check if this processor can handle the given MIME type.

        Args:
            mime_type: MIME type to check

        Returns:
            True if this processor supports the MIME type
        """
        ...
