"""
Office document processor for Word, Excel, and PowerPoint files.

Uses python-docx, openpyxl, and python-pptx for lightweight extraction.
Complex documents are routed to DocLing when ENABLE_DOCLING_EXTRACTION=True.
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
    TableContent,
    ImageContent,
)
from app.business.documents.processors.complexity_scanner import (
    DocumentComplexityScanner,
)

logger = get_logger(__name__)

# Check if DocLing is available
_docling_available = False
try:
    from docling.document_converter import DocumentConverter
    from docling.datamodel.base_models import InputFormat
    _docling_available = True
except (ImportError, TypeError):
    pass


# Check for available libraries
_docx_available = False
_openpyxl_available = False
_pptx_available = False

try:
    from docx import Document as DocxDocument
    from docx.table import Table as DocxTable
    _docx_available = True
except ImportError:
    pass

try:
    from openpyxl import load_workbook
    _openpyxl_available = True
except ImportError:
    pass

try:
    from pptx import Presentation
    _pptx_available = True
except ImportError:
    pass


class OfficeProcessor:
    """
    Processor for Microsoft Office documents.

    Supports:
    - Word (.docx): application/vnd.openxmlformats-officedocument.wordprocessingml.document
    - Excel (.xlsx): application/vnd.openxmlformats-officedocument.spreadsheetml.sheet
    - PowerPoint (.pptx): application/vnd.openxmlformats-officedocument.presentationml.presentation
    - Legacy formats with appropriate libraries
    """

    supported_types: ClassVar[List[str]] = [
        # Word
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/msword",
        # Excel
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/vnd.ms-excel",
        # PowerPoint
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "application/vnd.ms-powerpoint",
        # OpenDocument
        "application/vnd.oasis.opendocument.text",
        "application/vnd.oasis.opendocument.spreadsheet",
        "application/vnd.oasis.opendocument.presentation",
    ]

    # Map MIME types to processing methods
    _mime_type_handlers = {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "_extract_docx",
        "application/msword": "_extract_docx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "_extract_xlsx",
        "application/vnd.ms-excel": "_extract_xlsx",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation": "_extract_pptx",
        "application/vnd.ms-powerpoint": "_extract_pptx",
    }

    def __init__(
        self,
        extract_tables: bool = True,
        max_sheets: Optional[int] = None,
        max_slides: Optional[int] = None,
        use_docling: bool = False,
    ):
        """
        Initialize Office processor.

        Args:
            extract_tables: Extract tables from documents
            max_sheets: Maximum Excel sheets to process (None for all)
            max_slides: Maximum PowerPoint slides to process (None for all)
            use_docling: Route complex docs to DocLing when True and available
        """
        self.extract_tables = extract_tables
        self.max_sheets = max_sheets
        self.max_slides = max_slides
        self.use_docling = use_docling and _docling_available
        self._scanner = DocumentComplexityScanner() if self.use_docling else None

    def can_process(self, mime_type: str) -> bool:
        """Check if this processor can handle the given MIME type."""
        return mime_type.lower() in self.supported_types

    async def extract(self, file_path: Path) -> ExtractedContent:
        """
        Extract content from an Office document.

        When use_docling=True, scans file complexity first. Complex files
        are routed to DocLing with automatic fallback to legacy extractors.

        Args:
            file_path: Path to the Office file

        Returns:
            ExtractedContent with extracted text and tables

        Raises:
            ProcessingError: If extraction fails
        """
        logger.info(f"office_extraction_start file={file_path.name}")

        extension = file_path.suffix.lower()

        # DocLing primary path for modern Office formats (DOCX/XLSX/PPTX)
        # No ComplexityScanner gate — DocLing handles ALL modern Office files
        # Legacy binary formats (.doc/.xls/.ppt) bypass DocLing entirely
        if self.use_docling and extension in (".docx", ".xlsx", ".pptx"):
            try:
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None, self._extract_with_docling_sync, file_path
                )
                result.metadata["extraction_method"] = "docling"
                # Log complexity for metrics if scanner available
                if self._scanner:
                    complexity = self._scanner.scan(file_path)
                    result.metadata["complexity"] = complexity.reasoning
                logger.info(
                    f"docling_office_extraction_complete file={file_path.name}"
                )
                return result
            except Exception as e:
                logger.warning(
                    f"docling_office_extraction_failed file={file_path.name} "
                    f"error={e} falling_back_to=legacy"
                )
                # Fall through to legacy extraction

        # Legacy extraction path
        try:
            loop = asyncio.get_event_loop()

            if extension in (".docx", ".doc"):
                if not _docx_available:
                    raise ProcessingError(
                        "python-docx not installed. Install with: pip install python-docx",
                        stage="office_extraction",
                    )
                return await loop.run_in_executor(
                    None, self._extract_docx_sync, file_path
                )
            elif extension in (".xlsx", ".xls"):
                if not _openpyxl_available:
                    raise ProcessingError(
                        "openpyxl not installed. Install with: pip install openpyxl",
                        stage="office_extraction",
                    )
                return await loop.run_in_executor(
                    None, self._extract_xlsx_sync, file_path
                )
            elif extension in (".pptx", ".ppt"):
                if not _pptx_available:
                    raise ProcessingError(
                        "python-pptx not installed. Install with: pip install python-pptx",
                        stage="office_extraction",
                    )
                return await loop.run_in_executor(
                    None, self._extract_pptx_sync, file_path
                )
            else:
                raise ProcessingError(
                    f"Unsupported Office format: {extension}",
                    stage="office_extraction",
                )

        except ProcessingError:
            raise
        except Exception as e:
            logger.error(f"office_extraction_failed file={file_path.name} error={e}")
            raise ProcessingError(
                f"Office extraction failed: {e}",
                stage="office_extraction",
            )

    def _extract_docx_sync(self, file_path: Path) -> ExtractedContent:
        """Extract content from a Word document."""
        from docx import Document as DocxDocument
        from docx.table import Table as DocxTable

        doc = DocxDocument(str(file_path))

        text_parts: List[str] = []
        tables: List[TableContent] = []

        # Extract paragraphs
        for para in doc.paragraphs:
            if para.text.strip():
                text_parts.append(para.text)

        # Extract tables
        if self.extract_tables:
            for table_idx, table in enumerate(doc.tables):
                rows: List[List[str]] = []
                for row in table.rows:
                    row_data = [cell.text.strip() for cell in row.cells]
                    rows.append(row_data)

                if rows:
                    # First row as headers
                    headers = rows[0] if rows else []
                    data_rows = rows[1:] if len(rows) > 1 else []

                    table_content = TableContent(
                        headers=headers,
                        rows=data_rows,
                        metadata={"table_index": table_idx},
                    )
                    tables.append(table_content)
                    text_parts.append(table_content.as_text)

        full_text = "\n\n".join(text_parts)

        # Get document properties
        core_props = doc.core_properties
        metadata = {
            "title": core_props.title or "",
            "author": core_props.author or "",
            "subject": core_props.subject or "",
            "created": str(core_props.created) if core_props.created else "",
            "modified": str(core_props.modified) if core_props.modified else "",
            "paragraph_count": len(doc.paragraphs),
            "table_count": len(tables),
            "extraction_method": "python-docx",
        }

        # Create single page content (Word docs don't have page breaks we can detect easily)
        pages = [PageContent(page_number=1, text=full_text, tables=tables)]

        logger.info(
            "Word extraction complete",
            file_path=str(file_path),
            word_count=len(full_text.split()),
            table_count=len(tables),
        )

        return ExtractedContent(
            text=full_text,
            pages=pages,
            tables=tables,
            metadata=metadata,
        )

    def _extract_xlsx_sync(self, file_path: Path) -> ExtractedContent:
        """Extract content from an Excel workbook."""
        from openpyxl import load_workbook

        wb = load_workbook(str(file_path), read_only=True, data_only=True)

        text_parts: List[str] = []
        tables: List[TableContent] = []
        pages: List[PageContent] = []

        sheet_names = wb.sheetnames
        if self.max_sheets:
            sheet_names = sheet_names[:self.max_sheets]

        for sheet_idx, sheet_name in enumerate(sheet_names):
            ws = wb[sheet_name]

            # Extract all rows from sheet
            sheet_rows: List[List[str]] = []
            for row in ws.iter_rows(values_only=True):
                row_data = [
                    str(cell).strip() if cell is not None and str(cell).strip().lower() != "none" else ""
                    for cell in row
                ]
                if any(cell.strip() for cell in row_data):  # Skip empty rows
                    sheet_rows.append(row_data)

            if sheet_rows:
                # Treat entire sheet as a table
                headers = sheet_rows[0] if sheet_rows else []
                data_rows = sheet_rows[1:] if len(sheet_rows) > 1 else []

                table_content = TableContent(
                    page_number=sheet_idx + 1,
                    headers=headers,
                    rows=data_rows,
                    caption=sheet_name,
                    metadata={"sheet_name": sheet_name},
                )
                tables.append(table_content)

                # Add to text
                sheet_text = f"Sheet: {sheet_name}\n{table_content.as_text}"
                text_parts.append(sheet_text)

                pages.append(PageContent(
                    page_number=sheet_idx + 1,
                    text=sheet_text,
                    tables=[table_content],
                    metadata={"sheet_name": sheet_name},
                ))

        wb.close()

        full_text = "\n\n".join(text_parts)

        metadata = {
            "sheet_count": len(wb.sheetnames),
            "processed_sheets": len(sheet_names),
            "table_count": len(tables),
            "extraction_method": "openpyxl",
        }

        logger.info(
            "Excel extraction complete",
            file_path=str(file_path),
            sheet_count=len(pages),
            table_count=len(tables),
        )

        return ExtractedContent(
            text=full_text,
            pages=pages,
            tables=tables,
            metadata=metadata,
        )

    def _extract_pptx_sync(self, file_path: Path) -> ExtractedContent:
        """Extract content from a PowerPoint presentation."""
        from pptx import Presentation
        from pptx.util import Inches

        prs = Presentation(str(file_path))

        text_parts: List[str] = []
        tables: List[TableContent] = []
        pages: List[PageContent] = []
        images: List[ImageContent] = []

        slides = list(prs.slides)
        if self.max_slides:
            slides = slides[:self.max_slides]

        for slide_idx, slide in enumerate(slides):
            slide_text_parts: List[str] = []
            slide_tables: List[TableContent] = []
            slide_images: List[ImageContent] = []

            # Add slide number
            slide_text_parts.append(f"--- Slide {slide_idx + 1} ---")

            for shape in slide.shapes:
                # Extract text
                if hasattr(shape, "text") and shape.text.strip():
                    slide_text_parts.append(shape.text)

                # Extract tables
                if shape.has_table and self.extract_tables:
                    table = shape.table
                    rows: List[List[str]] = []
                    for row in table.rows:
                        row_data = [cell.text.strip() for cell in row.cells]
                        rows.append(row_data)

                    if rows:
                        headers = rows[0] if rows else []
                        data_rows = rows[1:] if len(rows) > 1 else []

                        table_content = TableContent(
                            page_number=slide_idx + 1,
                            headers=headers,
                            rows=data_rows,
                        )
                        slide_tables.append(table_content)
                        tables.append(table_content)
                        slide_text_parts.append(table_content.as_text)

            slide_text = "\n".join(slide_text_parts)
            text_parts.append(slide_text)

            pages.append(PageContent(
                page_number=slide_idx + 1,
                text=slide_text,
                tables=slide_tables,
                images=slide_images,
            ))

        full_text = "\n\n".join(text_parts)

        metadata = {
            "slide_count": len(prs.slides),
            "processed_slides": len(slides),
            "table_count": len(tables),
            "extraction_method": "python-pptx",
        }

        logger.info(
            "PowerPoint extraction complete",
            file_path=str(file_path),
            slide_count=len(pages),
            table_count=len(tables),
        )

        return ExtractedContent(
            text=full_text,
            pages=pages,
            tables=tables,
            images=images,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # DocLing extraction (complex Office files)
    # ------------------------------------------------------------------

    def _extract_with_docling_sync(self, file_path: Path) -> ExtractedContent:
        """Extract Office content using DocLing v2 DocumentConverter.

        Args:
            file_path: Path to the Office file (.docx/.xlsx/.pptx)

        Returns:
            ExtractedContent with DocLing-extracted markdown content

        Raises:
            ProcessingError: If DocLing extraction fails
        """
        from docling.document_converter import DocumentConverter
        from docling.datamodel.base_models import InputFormat

        ext = file_path.suffix.lower()
        format_map = {
            ".docx": InputFormat.DOCX,
            ".pptx": InputFormat.PPTX,
            ".xlsx": InputFormat.XLSX,
        }
        input_format = format_map.get(ext)
        if not input_format:
            raise ProcessingError(
                f"DocLing unsupported Office format: {ext}",
                stage="docling_office_extraction",
            )

        converter = DocumentConverter(allowed_formats=[input_format])
        result = converter.convert(str(file_path))
        full_text = result.document.export_to_markdown()

        # Build tables from DocLing's structured output
        tables: List[TableContent] = []
        if hasattr(result.document, "tables"):
            for table in result.document.tables:
                headers = []
                rows = []
                if hasattr(table, "data") and table.data:
                    try:
                        grid = table.data
                        if grid and len(grid) > 0:
                            headers = [
                                str(cell).strip() if cell is not None and str(cell).strip().lower() != "none" else ""
                                for cell in grid[0]
                            ]
                            rows = [
                                [
                                    str(cell).strip() if cell is not None and str(cell).strip().lower() != "none" else ""
                                    for cell in row
                                ]
                                for row in grid[1:]
                            ]
                    except Exception:
                        pass
                tables.append(TableContent(
                    headers=headers,
                    rows=rows,
                    caption=getattr(table, "caption", None),
                ))

        pages = [PageContent(page_number=1, text=full_text, tables=tables)]

        metadata = {
            "processor": "docling",
            "word_count": len(full_text.split()),
            "table_count": len(tables),
        }

        return ExtractedContent(
            text=full_text,
            pages=pages,
            tables=tables,
            metadata=metadata,
        )
