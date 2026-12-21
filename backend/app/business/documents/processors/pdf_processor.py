"""
PDF processor using various extraction methods.

Uses PyMuPDF (fitz) for basic extraction, with optional Docling for advanced extraction.

DocLing DocumentConverter is cached as a module-level singleton to avoid
reloading ~500MB of ML models (layout, TableFormer, Tesseract) on every upload.
Cache is thread-safe (threading.Lock) and auto-releases after idle TTL.
"""

from pathlib import Path
from typing import List, ClassVar, Optional
import asyncio
import threading

from app.platform.logging import get_logger
from app.platform.exceptions import ProcessingError
from app.business.documents.processors.base import (
    IDocumentProcessor,
    ExtractedContent,
    PageContent,
    TableContent,
    ImageContent,
)

logger = get_logger(__name__)


# Check for available PDF libraries
_pymupdf_available = False
_docling_available = False
_pypdf_available = False

try:
    import fitz  # PyMuPDF
    _pymupdf_available = True
except ImportError:
    pass

try:
    from docling.document_converter import DocumentConverter
    from docling.datamodel.base_models import InputFormat
    _docling_available = True
except ImportError:
    pass

try:
    import pypdf
    _pypdf_available = True
except ImportError:
    pass


# === DocLing DocumentConverter Cache ===
# Singleton with threading.Lock (DocLing is NOT thread-safe — GitHub #115, #1191)
# and idle TTL release (matches enrichment pipeline pattern, frees ~500MB RAM).
_converter_lock = threading.Lock()
_cached_converter = None
_cached_config_key: Optional[tuple] = None
_idle_timer: Optional[threading.Timer] = None
_CONVERTER_IDLE_TTL = 300  # 5 min idle → release (matches ENRICHMENT_PIPELINE_IDLE_TTL_SECONDS)


def _release_converter() -> None:
    """Release cached DocumentConverter to free ~500MB RAM after idle period."""
    global _cached_converter, _cached_config_key
    with _converter_lock:
        _cached_converter = None
        _cached_config_key = None
    logger.info("docling_converter_released", reason="idle_ttl")


def _reset_idle_timer() -> None:
    """Reset the idle TTL timer. Call after every convert() completes."""
    global _idle_timer
    if _idle_timer is not None:
        _idle_timer.cancel()
    _idle_timer = threading.Timer(_CONVERTER_IDLE_TTL, _release_converter)
    _idle_timer.daemon = True
    _idle_timer.start()


def _build_converter(
    ocr_enabled: bool, table_mode: str, num_threads: int, ocr_batch_size: int
) -> "DocumentConverter":
    """Build a DocumentConverter with full pipeline configuration.

    Extracted from _docling_extract_sync() so it can be called once and cached.
    Always enables OCR (do_ocr=True) — for text PDFs, Tesseract finds nothing
    to OCR (negligible overhead), avoiding cache thrashing between scanned/text.
    """
    from docling.document_converter import DocumentConverter
    from docling.datamodel.base_models import InputFormat

    # Try threaded pipeline first (parallel OCR/layout/table batching)
    try:
        from docling.datamodel.pipeline_options import ThreadedPdfPipelineOptions
        pipeline_options = ThreadedPdfPipelineOptions(
            ocr_batch_size=ocr_batch_size,
            layout_batch_size=ocr_batch_size,
            table_batch_size=max(1, ocr_batch_size // 2),
        )
        logger.debug(
            f"docling_threaded_pipeline ocr_batch={ocr_batch_size} "
            f"num_threads={num_threads}"
        )
    except ImportError:
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        pipeline_options = PdfPipelineOptions()

    pipeline_options.do_ocr = ocr_enabled
    pipeline_options.do_table_structure = True

    # Configure Tesseract as OCR engine with force_full_page_ocr=True
    # so scanned PDFs work without needing a separate converter instance
    if ocr_enabled:
        try:
            from docling.datamodel.pipeline_options import TesseractOcrOptions
            ocr_options = TesseractOcrOptions(lang=["eng"])
            ocr_options.force_full_page_ocr = True
            pipeline_options.ocr_options = ocr_options
        except ImportError:
            logger.warning("docling_tesseract_unavailable falling_back_to=default_ocr")

    # Set table structure mode (accurate = TableFormer, fast = heuristic)
    if hasattr(pipeline_options, 'table_structure_options'):
        try:
            from docling.datamodel.pipeline_options import TableStructureOptions, TableFormerMode
            mode = TableFormerMode.ACCURATE if table_mode == "accurate" else TableFormerMode.FAST
            pipeline_options.table_structure_options = TableStructureOptions(mode=mode)
        except ImportError:
            logger.warning(
                f"docling_table_mode_unavailable requested_mode={table_mode} "
                "falling_back_to=default"
            )

    # Use PdfFormatOption (v2 API)
    # NOTE: accelerator_options is already set inside ThreadedPdfPipelineOptions
    # — do NOT pass it separately to DocumentConverter (TypeError on Railway's DocLing version)
    try:
        from docling.document_converter import PdfFormatOption
        return DocumentConverter(
            allowed_formats=[InputFormat.PDF],
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)},
        )
    except ImportError:
        return DocumentConverter(
            allowed_formats=[InputFormat.PDF],
            format_options={InputFormat.PDF: {"pipeline_options": pipeline_options}},
        )


def _get_or_create_converter(
    ocr_enabled: bool, table_mode: str, num_threads: int, ocr_batch_size: int
) -> "DocumentConverter":
    """Return cached DocumentConverter, creating if config changed. Thread-safe.

    Lock covers both creation and reuse because DocLing's convert() is NOT
    thread-safe (PyPDFium has documented thread-incompatibility).
    """
    global _cached_converter, _cached_config_key
    config_key = (ocr_enabled, table_mode, num_threads)

    if _cached_converter is not None and _cached_config_key == config_key:
        return _cached_converter

    # Config changed or first call — build new converter (loads ML models)
    logger.info("docling_converter_creating", config=str(config_key))
    converter = _build_converter(ocr_enabled, table_mode, num_threads, ocr_batch_size)
    _cached_converter = converter
    _cached_config_key = config_key
    logger.info("docling_converter_created", config=str(config_key))
    return converter


def release_docling_converter() -> None:
    """Explicitly release cached converter. For graceful shutdown."""
    global _idle_timer
    if _idle_timer is not None:
        _idle_timer.cancel()
        _idle_timer = None
    _release_converter()


class PDFProcessor:
    """
    Processor for PDF documents.

    Uses PyMuPDF (fitz) for basic text extraction.
    Optionally uses Docling for advanced extraction with tables and images.

    Supports:
    - application/pdf
    """

    supported_types: ClassVar[List[str]] = [
        "application/pdf",
    ]

    def __init__(
        self,
        use_docling: bool = False,
        extract_images: bool = True,
        extract_tables: bool = True,
        max_pages: Optional[int] = None,
        force_full_page_ocr: bool = False,
    ):
        """
        Initialize PDF processor.

        Args:
            use_docling: Use Docling for advanced extraction (if available)
            extract_images: Extract images and captions
            extract_tables: Extract tables
            max_pages: Maximum pages to process (None for all)
            force_full_page_ocr: Force OCR on all pages (for scanned PDFs)
        """
        self.use_docling = use_docling and _docling_available
        self.extract_images = extract_images
        self.extract_tables = extract_tables
        self.max_pages = max_pages
        self.force_full_page_ocr = force_full_page_ocr

        if not _pymupdf_available and not _docling_available:
            logger.warning(
                "No PDF library available. Install PyMuPDF: pip install pymupdf"
            )

    def can_process(self, mime_type: str) -> bool:
        """Check if this processor can handle the given MIME type."""
        return mime_type.lower() in self.supported_types

    async def extract(self, file_path: Path) -> ExtractedContent:
        """
        Extract content from a PDF file.

        Args:
            file_path: Path to the PDF file

        Returns:
            ExtractedContent with extracted text, pages, tables, and images

        Raises:
            ProcessingError: If extraction fails
        """
        logger.info("Extracting PDF content", file_path=str(file_path))

        if self.use_docling:
            return await self._extract_with_docling(file_path)
        elif _pymupdf_available:
            return await self._extract_with_pymupdf(file_path)
        elif _pypdf_available:
            logger.warning("Using pypdf fallback - table extraction not available")
            return await self._extract_with_pypdf(file_path)
        else:
            raise ProcessingError(
                "No PDF library available. Install PyMuPDF: pip install pymupdf",
                stage="pdf_extraction",
            )

    async def _extract_with_pymupdf(self, file_path: Path) -> ExtractedContent:
        """Extract using PyMuPDF (fitz)."""
        try:
            # Run in executor since fitz is synchronous
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                None, self._pymupdf_extract_sync, file_path
            )
        except Exception as e:
            logger.exception("PyMuPDF extraction failed", file_path=str(file_path))
            raise ProcessingError(
                f"PDF extraction failed: {e}",
                stage="pdf_extraction",
            )

    async def _extract_with_pypdf(self, file_path: Path) -> ExtractedContent:
        """Extract using pypdf (fallback, no table support)."""
        try:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                None, self._pypdf_extract_sync, file_path
            )
        except Exception as e:
            logger.exception("pypdf extraction failed", file_path=str(file_path))
            raise ProcessingError(
                f"PDF extraction failed: {e}",
                stage="pdf_extraction",
            )

    def _pypdf_extract_sync(self, file_path: Path) -> ExtractedContent:
        """Synchronous pypdf extraction (basic text only)."""
        import pypdf

        reader = pypdf.PdfReader(str(file_path))
        pages: List[PageContent] = []
        all_text_parts: List[str] = []

        total_pages = min(len(reader.pages), self.max_pages or len(reader.pages))

        for page_num in range(total_pages):
            page = reader.pages[page_num]
            page_text = page.extract_text() or ""
            all_text_parts.append(page_text)

            pages.append(PageContent(
                page_number=page_num + 1,
                text=page_text,
                tables=[],  # pypdf doesn't support table extraction
                images=[],
            ))

        full_text = "\n\n".join(all_text_parts)

        metadata = {
            "page_count": len(reader.pages),
            "processed_pages": total_pages,
            "processor": "pypdf",
            "table_count": 0,  # pypdf doesn't extract tables
            "image_count": 0,
        }

        logger.info(
            "pypdf extraction complete",
            file_path=str(file_path),
            page_count=total_pages,
            word_count=len(full_text.split()),
        )

        return ExtractedContent(
            text=full_text,
            pages=pages,
            tables=[],
            images=[],
            metadata=metadata,
        )

    def _pymupdf_extract_sync(self, file_path: Path) -> ExtractedContent:
        """Synchronous PyMuPDF extraction."""
        import fitz

        doc = fitz.open(str(file_path))
        try:
            pages: List[PageContent] = []
            all_text_parts: List[str] = []
            tables: List[TableContent] = []
            images: List[ImageContent] = []

            total_pages = min(doc.page_count, self.max_pages or doc.page_count)

            for page_num in range(total_pages):
                page = doc[page_num]

                # Extract text
                page_text = page.get_text("text")
                all_text_parts.append(page_text)

                page_tables: List[TableContent] = []
                page_images: List[ImageContent] = []

                # Extract tables (basic detection)
                if self.extract_tables:
                    try:
                        table_finder = page.find_tables()
                        for table in table_finder.tables:
                            table_data = table.extract()
                            if table_data and len(table_data) > 1:
                                headers = [
                                    str(h).strip() if h is not None and str(h).strip().lower() != "none" else ""
                                    for h in table_data[0]
                                ] if table_data else []
                                rows = [
                                    [
                                        str(cell).strip() if cell is not None and str(cell).strip().lower() != "none" else ""
                                        for cell in row
                                    ]
                                    for row in table_data[1:]
                                ]
                                table_content = TableContent(
                                    page_number=page_num + 1,
                                    headers=headers,
                                    rows=rows,
                                )
                                page_tables.append(table_content)
                                tables.append(table_content)
                    except Exception as e:
                        logger.debug(f"Table extraction failed on page {page_num + 1}: {e}")

                # Extract images with actual pixel data for vision captioning
                if self.extract_images:
                    try:
                        image_list = page.get_images()
                        for img_index, img in enumerate(image_list):
                            xref = img[0]
                            img_bytes = None
                            img_mime = "image/png"
                            try:
                                extracted_img = doc.extract_image(xref)
                                if extracted_img and extracted_img.get("image"):
                                    raw = extracted_img["image"]
                                    # Cap at 4MB per image (GPT-4o limit)
                                    if len(raw) <= 4 * 1024 * 1024:
                                        img_bytes = raw
                                    ext = extracted_img.get("ext", "png")
                                    img_mime = f"image/{ext}" if ext != "jpeg" else "image/jpeg"
                            except Exception as e:
                                logger.debug(
                                    f"pymupdf_image_extract_failed page={page_num + 1} "
                                    f"xref={xref} error={e}"
                                )
                            img_content = ImageContent(
                                page_number=page_num + 1,
                                image_bytes=img_bytes,
                                metadata={
                                    "xref": xref,
                                    "index": img_index,
                                    "mime_type": img_mime,
                                    "has_bytes": img_bytes is not None,
                                },
                            )
                            page_images.append(img_content)
                            images.append(img_content)
                    except Exception as e:
                        logger.debug(f"Image extraction failed on page {page_num + 1}: {e}")

                pages.append(PageContent(
                    page_number=page_num + 1,
                    text=page_text,
                    tables=page_tables,
                    images=page_images,
                ))

            # Build metadata
            metadata = {
                "page_count": doc.page_count,
                "processed_pages": total_pages,
                "title": doc.metadata.get("title", ""),
                "author": doc.metadata.get("author", ""),
                "subject": doc.metadata.get("subject", ""),
                "creator": doc.metadata.get("creator", ""),
                "producer": doc.metadata.get("producer", ""),
                "creation_date": doc.metadata.get("creationDate", ""),
                "mod_date": doc.metadata.get("modDate", ""),
                "table_count": len(tables),
                "image_count": len(images),
            }

            full_text = "\n\n".join(all_text_parts)

            logger.info(
                "PDF extraction complete",
                file_path=str(file_path),
                page_count=total_pages,
                word_count=len(full_text.split()),
                table_count=len(tables),
                image_count=len(images),
            )

            return ExtractedContent(
                text=full_text,
                pages=pages,
                tables=tables,
                images=images,
                metadata=metadata,
            )

        finally:
            doc.close()

    async def _extract_with_docling(self, file_path: Path) -> ExtractedContent:
        """Extract using Docling for advanced extraction."""
        try:
            # Run in executor since Docling is synchronous
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                None, self._docling_extract_sync, file_path
            )
        except Exception as e:
            logger.exception("Docling extraction failed", file_path=str(file_path))
            # Fall back to PyMuPDF
            if _pymupdf_available:
                logger.info("Falling back to PyMuPDF")
                return await self._extract_with_pymupdf(file_path)
            raise ProcessingError(
                f"PDF extraction failed: {e}",
                stage="pdf_extraction",
            )

    @staticmethod
    def _unload_docling_result(result: object) -> None:
        """Unload DocLing backend to free parsed PDF data.

        Fixes memory leak documented in GitHub #2209 — DoclingParseV2DocumentBackend
        holds parsed pages, images, and layout results until explicitly unloaded.
        """
        try:
            if result and hasattr(result, "input") and hasattr(result.input, "_backend"):
                result.input._backend.unload()
        except Exception:
            pass

    @staticmethod
    def _get_page_count_fast(file_path: Path) -> int:
        """Get PDF page count using PyMuPDF (fast, no ML models, <10ms).

        Falls back to 0 on error, which disables batching (safe default).
        """
        if not _pymupdf_available:
            return 0
        try:
            import fitz
            doc = fitz.open(str(file_path))
            count = doc.page_count
            doc.close()
            return count
        except Exception:
            return 0

    def _extract_docling_tables(self, result: object) -> List[TableContent]:
        """Extract tables from a DocLing conversion result.

        Args:
            result: DocLing ConversionResult with result.document.

        Returns:
            List of TableContent objects.
        """
        tables: List[TableContent] = []
        if not self.extract_tables or not hasattr(result.document, "tables"):
            return tables

        for table in result.document.tables:
            headers: List[str] = []
            rows: List[List[str]] = []
            caption = getattr(table, "caption", None)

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
                except Exception as e:
                    logger.warning(
                        f"docling_table_parse_failed error={e} "
                        f"error_type={type(e).__name__}"
                    )

            tables.append(TableContent(
                page_number=getattr(table, "page_number", None),
                headers=headers,
                rows=rows,
                caption=caption,
            ))
        return tables

    def _pdfplumber_table_fallback(self, file_path: Path) -> List[TableContent]:
        """Detect borderless tables using pdfplumber text-alignment analysis.

        Called when DocLing finds 0 tables. Uses vertical_strategy="text" which
        infers column boundaries from character x-positions and whitespace gaps,
        unlike DocLing's heuristic mode which only detects drawn lines/borders.

        Args:
            file_path: Path to the PDF file.

        Returns:
            List of TableContent objects. Empty list on failure.
        """
        try:
            import pdfplumber
        except ImportError:
            logger.warning("pdfplumber_not_available skipping table fallback")
            return []

        tables: List[TableContent] = []
        table_settings = {
            "vertical_strategy": "text",
            "horizontal_strategy": "text",
        }

        try:
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    try:
                        page_tables = page.extract_tables(
                            table_settings=table_settings
                        )
                    except Exception as e:
                        logger.debug(
                            f"pdfplumber_table_fallback_page_failed "
                            f"page={page_num} error={e}"
                        )
                        continue

                    if not page_tables:
                        continue

                    for raw_table in page_tables:
                        if not raw_table or len(raw_table) < 2:
                            continue
                        # Need at least 2 columns to be a real table
                        if not raw_table[0] or len(raw_table[0]) < 2:
                            continue

                        # First row → headers, rest → data rows
                        headers = [
                            str(cell).strip() if cell is not None else ""
                            for cell in raw_table[0]
                        ]
                        rows = [
                            [
                                str(cell).strip() if cell is not None else ""
                                for cell in row
                            ]
                            for row in raw_table[1:]
                        ]

                        tables.append(TableContent(
                            page_number=page_num,
                            headers=headers,
                            rows=rows,
                        ))

                logger.info(
                    f"pdfplumber_table_fallback "
                    f"count={len(tables)} pages={len(pdf.pages)}"
                )

        except Exception as e:
            logger.warning(
                f"pdfplumber_table_fallback_failed error={e}"
            )
            return []

        return tables

    @staticmethod
    def _table_cell_set(table: TableContent) -> set:
        """Extract a normalized set of cell values from a TableContent.

        Used for Jaccard similarity comparison during pdfplumber/DocLing merge.
        Filters out None, empty strings, and "none" string values.

        Args:
            table: A TableContent object with headers and rows.

        Returns:
            Set of lowercased, stripped cell strings.
        """
        cells: set = set()
        all_values = list(table.headers or [])
        for row in (table.rows or []):
            all_values.extend(row)
        for val in all_values:
            if val is None:
                continue
            s = str(val).strip().lower()
            if s and s != "none":
                cells.add(s)
        return cells

    def _merge_pdfplumber_tables(
        self,
        docling_tables: List[TableContent],
        pdfplumber_tables: List[TableContent],
    ) -> List[TableContent]:
        """Merge pdfplumber tables into DocLing tables with Jaccard dedup.

        DocLing tables are kept first (primary). For each pdfplumber table,
        check if any DocLing table on the same page has Jaccard similarity
        >= 0.5 on normalized cell values. If so, the pdfplumber table is a
        duplicate and is dropped. Otherwise it is appended.

        Args:
            docling_tables: Tables found by DocLing (kept as-is).
            pdfplumber_tables: Tables found by pdfplumber (deduped before appending).

        Returns:
            Merged list: all DocLing tables first, then unique pdfplumber tables.
        """
        if not pdfplumber_tables:
            return docling_tables
        if not docling_tables:
            return pdfplumber_tables

        result = list(docling_tables)

        # Pre-compute DocLing cell sets grouped by page
        docling_by_page: dict = {}
        for dt in docling_tables:
            page = dt.page_number
            if page not in docling_by_page:
                docling_by_page[page] = []
            docling_by_page[page].append(self._table_cell_set(dt))

        for pt in pdfplumber_tables:
            page = pt.page_number
            if page not in docling_by_page:
                # No DocLing tables on this page — keep pdfplumber table
                result.append(pt)
                continue

            pt_cells = self._table_cell_set(pt)
            is_duplicate = False

            for dt_cells in docling_by_page[page]:
                union = dt_cells | pt_cells
                if not union:
                    continue
                intersection = dt_cells & pt_cells
                jaccard = len(intersection) / max(len(union), 1)
                if jaccard >= 0.5:
                    is_duplicate = True
                    break

            if not is_duplicate:
                result.append(pt)

        return result

    def _extract_docling_images(self, result: object) -> List[ImageContent]:
        """Extract images from a DocLing conversion result.

        Args:
            result: DocLing ConversionResult with result.document.

        Returns:
            List of ImageContent objects.
        """
        images: List[ImageContent] = []
        if not self.extract_images or not hasattr(result.document, "pictures"):
            return images

        for pic in result.document.pictures:
            images.append(ImageContent(
                page_number=getattr(pic, "page_number", None),
                caption=getattr(pic, "caption", None),
            ))
        return images

    def _extract_docling_pages(self, result: object, page_offset: int = 0) -> List[PageContent]:
        """Extract per-page content from a DocLing conversion result.

        Args:
            result: DocLing ConversionResult with result.document.
            page_offset: Offset to add to page numbers (for batched extraction).

        Returns:
            List of PageContent objects with absolute page numbers.
        """
        pages: List[PageContent] = []
        if not hasattr(result.document, "pages"):
            return pages

        for page_idx, page in enumerate(result.document.pages):
            page_text = getattr(page, "text", "") if hasattr(page, "text") else ""
            pages.append(PageContent(
                page_number=page_offset + page_idx + 1,
                text=page_text,
                tables=[],
                images=[],
            ))
        return pages

    def _pymupdf_extract_range(
        self,
        file_path: Path,
        start_page: int,
        end_page: int,
        text_parts: List[str],
        pages: List[PageContent],
        tables: List[TableContent],
        images: List[ImageContent],
    ) -> None:
        """Extract a page range using PyMuPDF as fallback. Appends to provided lists.

        Used when a DocLing batch fails — extracts just the failed pages via PyMuPDF
        and appends to the same accumulator lists that successful batches populated.

        Args:
            file_path: Path to the PDF file.
            start_page: First page (1-based inclusive).
            end_page: Last page (1-based inclusive).
            text_parts: Accumulator for text strings.
            pages: Accumulator for PageContent objects.
            tables: Accumulator for TableContent objects.
            images: Accumulator for ImageContent objects.
        """
        import fitz

        doc = fitz.open(str(file_path))
        try:
            page_texts: List[str] = []
            for page_num in range(start_page - 1, end_page):  # fitz is 0-indexed
                page = doc[page_num]
                page_text = page.get_text("text")
                page_texts.append(page_text)

                page_tables: List[TableContent] = []
                if self.extract_tables:
                    try:
                        for table in page.find_tables().tables:
                            table_data = table.extract()
                            if table_data and len(table_data) > 1:
                                headers = [
                                    str(h).strip() if h is not None and str(h).strip().lower() != "none" else ""
                                    for h in table_data[0]
                                ]
                                rows = [
                                    [
                                        str(cell).strip() if cell is not None and str(cell).strip().lower() != "none" else ""
                                        for cell in row
                                    ]
                                    for row in table_data[1:]
                                ]
                                tc = TableContent(
                                    page_number=page_num + 1,
                                    headers=headers,
                                    rows=rows,
                                )
                                page_tables.append(tc)
                                tables.append(tc)
                    except Exception as e:
                        logger.debug(f"pymupdf_fallback_table_failed page={page_num + 1} error={e}")

                page_images: List[ImageContent] = []
                if self.extract_images:
                    try:
                        for img_index, img in enumerate(page.get_images()):
                            xref = img[0]
                            img_bytes = None
                            img_mime = "image/png"
                            try:
                                extracted_img = doc.extract_image(xref)
                                if extracted_img and extracted_img.get("image"):
                                    raw = extracted_img["image"]
                                    if len(raw) <= 4 * 1024 * 1024:
                                        img_bytes = raw
                                    ext = extracted_img.get("ext", "png")
                                    img_mime = f"image/{ext}" if ext != "jpeg" else "image/jpeg"
                            except Exception:
                                pass
                            ic = ImageContent(
                                page_number=page_num + 1,
                                image_bytes=img_bytes,
                                metadata={"xref": xref, "index": img_index, "mime_type": img_mime, "has_bytes": img_bytes is not None},
                            )
                            page_images.append(ic)
                            images.append(ic)
                    except Exception as e:
                        logger.debug(f"pymupdf_fallback_image_failed page={page_num + 1} error={e}")

                pages.append(PageContent(
                    page_number=page_num + 1,
                    text=page_text,
                    tables=page_tables,
                    images=page_images,
                ))

            text_parts.append("\n\n".join(page_texts))
        finally:
            doc.close()

    def _get_docling_settings(self) -> tuple:
        """Load DocLing settings and return (settings, ocr_enabled, table_mode, num_threads, ocr_batch_size, batch_enabled, batch_page_size)."""
        settings = None
        try:
            from app.platform.config import get_settings
            settings = get_settings()
            ocr_enabled = getattr(settings, "DOCLING_OCR_ENABLED", True)
            table_mode = getattr(settings, "DOCLING_TABLE_MODE", "fast")
        except Exception as e:
            logger.warning(f"docling_settings_load_failed error={e}")
            ocr_enabled = True
            table_mode = "fast"

        num_threads = getattr(settings, "DOCLING_NUM_THREADS", 4) if settings else 4
        ocr_batch_size = getattr(settings, "DOCLING_OCR_BATCH_SIZE", 4) if settings else 4
        batch_enabled = getattr(settings, "DOCLING_BATCH_ENABLED", True) if settings else True
        batch_page_size = getattr(settings, "DOCLING_BATCH_PAGE_SIZE", 30) if settings else 30

        return settings, ocr_enabled, table_mode, num_threads, ocr_batch_size, batch_enabled, batch_page_size

    def _get_docling_converter(self, ocr_enabled: bool, table_mode: str, num_threads: int, ocr_batch_size: int) -> object:
        """Get or create the cached DocLing converter with fallback."""
        try:
            return _get_or_create_converter(ocr_enabled, table_mode, num_threads, ocr_batch_size)
        except ImportError as e:
            logger.warning(f"docling_using_basic_converter reason=missing_import error={e}")
            from docling.document_converter import DocumentConverter
            return DocumentConverter()
        except Exception as e:
            logger.error(
                f"docling_pipeline_setup_failed error={e} error_type={type(e).__name__}",
                exc_info=True,
            )
            from docling.document_converter import DocumentConverter
            return DocumentConverter()

    def _docling_extract_sync(self, file_path: Path) -> ExtractedContent:
        """Synchronous Docling extraction — dispatcher for single-pass vs batched.

        Uses module-level cached converter (avoids reloading ~500MB of ML models
        on every call). Thread-safe via _converter_lock (DocLing is NOT thread-safe).
        Batching uses DocLing's native page_range parameter to cap per-batch memory.

        Args:
            file_path: Path to the PDF file.

        Returns:
            ExtractedContent with text, pages, tables, images, and metadata.
        """
        (settings, ocr_enabled, table_mode, num_threads,
         ocr_batch_size, batch_enabled, batch_page_size) = self._get_docling_settings()

        converter = self._get_docling_converter(ocr_enabled, table_mode, num_threads, ocr_batch_size)

        total_pages = self._get_page_count_fast(file_path) if batch_enabled else 0

        if batch_enabled and total_pages > 0:
            return self._docling_extract_batched(
                file_path, converter, total_pages, batch_page_size,
                ocr_enabled, table_mode,
            )
        else:
            return self._docling_extract_single_pass(
                file_path, converter, ocr_enabled, table_mode,
            )

    def _docling_extract_single_pass(
        self, file_path: Path, converter: object,
        ocr_enabled: bool, table_mode: str,
    ) -> ExtractedContent:
        """Single-pass DocLing extraction (existing logic + memory leak fix).

        Used when batching is disabled or page count is unknown.
        """
        import gc
        import time as _time

        t_convert_start = _time.monotonic()
        with _converter_lock:
            result = converter.convert(str(file_path))
        t_convert_ms = int((_time.monotonic() - t_convert_start) * 1000)

        _reset_idle_timer()

        if result is None or not hasattr(result, "document") or result.document is None:
            raise ProcessingError(
                "DocLing converter returned invalid result (no document)",
                stage="docling_extraction",
            )

        # Export text
        t_export_start = _time.monotonic()
        full_text = result.document.export_to_markdown()
        t_export_ms = int((_time.monotonic() - t_export_start) * 1000)

        if not full_text or not full_text.strip():
            logger.warning(f"docling_empty_text file_path={file_path}")
            full_text = ""

        # Extract structured content
        pages = self._extract_docling_pages(result)
        tables = self._extract_docling_tables(result)
        images = self._extract_docling_images(result)

        # pdfplumber table extraction: parallel (always-run) or fallback (0-table-only)
        pdfplumber_parallel = False
        if self.extract_tables:
            try:
                from app.platform.config import get_settings
                _settings = get_settings()
                parallel = getattr(_settings, "DOCLING_PDFPLUMBER_PARALLEL", True)
                fallback = getattr(_settings, "DOCLING_PDFPLUMBER_TABLE_FALLBACK", True)
            except Exception:
                parallel = True
                fallback = True

            if parallel:
                pdfplumber_tables = self._pdfplumber_table_fallback(file_path)
                if pdfplumber_tables:
                    tables = self._merge_pdfplumber_tables(tables, pdfplumber_tables)
                pdfplumber_parallel = True
            elif not tables and fallback:
                tables = self._pdfplumber_table_fallback(file_path)

        page_count = len(pages) if pages else (
            getattr(result.document, "page_count", None)
            or len(getattr(result.document, "pages", []))
            or 1
        )

        # Fix memory leak (GitHub #2209): unload backend + gc
        self._unload_docling_result(result)
        del result
        gc.collect()

        metadata = {
            "page_count": page_count,
            "word_count": len(full_text.split()),
            "processor": "docling",
            "docling_ocr_enabled": ocr_enabled,
            "docling_table_mode": table_mode,
            "table_count": len(tables),
            "image_count": len(images),
            "convert_ms": t_convert_ms,
            "export_ms": t_export_ms,
            "pdfplumber_parallel": pdfplumber_parallel,
        }

        logger.info(
            f"docling_extraction_complete file_path={file_path} "
            f"page_count={page_count} word_count={len(full_text.split())} "
            f"table_count={len(tables)} image_count={len(images)} "
            f"ocr={ocr_enabled} table_mode={table_mode} "
            f"convert_ms={t_convert_ms} export_ms={t_export_ms} "
            f"pdfplumber_parallel={pdfplumber_parallel}"
        )

        return ExtractedContent(
            text=full_text,
            pages=pages,
            tables=tables,
            images=images,
            metadata=metadata,
        )

    def _docling_extract_batched(
        self, file_path: Path, converter: object,
        total_pages: int, batch_page_size: int,
        ocr_enabled: bool, table_mode: str,
    ) -> ExtractedContent:
        """Batched DocLing extraction using page_range to cap per-batch memory.

        Processes the PDF in batches of batch_page_size pages. Each batch:
        1. Acquires _converter_lock (per-batch, not entire extraction)
        2. Calls converter.convert(path, page_range=(start, end))
        3. Extracts text/tables/images and appends to accumulators
        4. Unloads backend + gc.collect() to free batch memory immediately

        On batch failure (after first batch): falls back to PyMuPDF for that
        page range only. First-batch failure raises to trigger full PyMuPDF fallback.

        Args:
            file_path: Path to the PDF file.
            converter: Cached DocLing DocumentConverter.
            total_pages: Total page count (from _get_page_count_fast).
            batch_page_size: Pages per batch.
            ocr_enabled: Whether OCR is enabled.
            table_mode: Table detection mode.

        Returns:
            ExtractedContent with text, pages, tables, images, and metadata.
        """
        import gc
        import time as _time

        # Respect max_pages limit
        effective_pages = min(total_pages, self.max_pages or total_pages)

        all_text_parts: List[str] = []
        all_pages: List[PageContent] = []
        all_tables: List[TableContent] = []
        all_images: List[ImageContent] = []
        fallback_batches: List[int] = []

        t_total_start = _time.monotonic()
        batch_count = 0

        for batch_start in range(1, effective_pages + 1, batch_page_size):
            batch_end = min(batch_start + batch_page_size - 1, effective_pages)
            batch_count += 1
            t_batch_start = _time.monotonic()

            try:
                # DocLing page_range: 1-based inclusive (start, end)
                with _converter_lock:
                    # Re-check converter hasn't been replaced by another thread
                    if _cached_converter is not None and _cached_converter is not converter:
                        converter = _cached_converter
                    result = converter.convert(str(file_path), page_range=(batch_start, batch_end))

                # Validate
                if result is None or not hasattr(result, "document") or result.document is None:
                    logger.warning(
                        f"docling_batch_empty batch={batch_count} pages={batch_start}-{batch_end}"
                    )
                    self._unload_docling_result(result)
                    gc.collect()
                    continue

                # Extract text
                batch_text = result.document.export_to_markdown()
                if batch_text and batch_text.strip():
                    all_text_parts.append(batch_text)

                # Extract pages with absolute page numbers
                batch_pages = self._extract_docling_pages(result, page_offset=batch_start - 1)
                all_pages.extend(batch_pages)

                # Extract tables (page numbers from DocLing may be batch-relative)
                batch_tables = self._extract_docling_tables(result)
                for t in batch_tables:
                    if t.page_number is not None:
                        t.page_number = t.page_number + batch_start - 1
                all_tables.extend(batch_tables)

                # Extract images (same page number adjustment)
                batch_images = self._extract_docling_images(result)
                for img in batch_images:
                    if img.page_number is not None:
                        img.page_number = img.page_number + batch_start - 1
                all_images.extend(batch_images)

                # Free batch memory immediately (GitHub #2209)
                self._unload_docling_result(result)
                del result
                gc.collect()

                t_batch_ms = int((_time.monotonic() - t_batch_start) * 1000)
                logger.info(
                    f"docling_batch_complete batch={batch_count} "
                    f"pages={batch_start}-{batch_end} batch_ms={t_batch_ms}"
                )

            except Exception as e:
                if batch_start == 1:
                    # First batch failed — systemic issue, bail to full PyMuPDF fallback
                    raise

                # Later batch failed — per-batch PyMuPDF fallback
                logger.warning(
                    f"docling_batch_failed batch={batch_count} "
                    f"pages={batch_start}-{batch_end} error={e} "
                    "falling_back_to=pymupdf_range"
                )
                fallback_batches.append(batch_count)

                if _pymupdf_available:
                    self._pymupdf_extract_range(
                        file_path, batch_start, batch_end,
                        all_text_parts, all_pages, all_tables, all_images,
                    )
                else:
                    logger.error(
                        f"docling_batch_failed_no_fallback batch={batch_count} "
                        f"pages={batch_start}-{batch_end} pymupdf_available=False"
                    )

        _reset_idle_timer()

        # pdfplumber table extraction: parallel (always-run) or fallback (0-table-only)
        pdfplumber_parallel = False
        if self.extract_tables:
            try:
                from app.platform.config import get_settings
                _settings = get_settings()
                parallel = getattr(_settings, "DOCLING_PDFPLUMBER_PARALLEL", True)
                fallback = getattr(_settings, "DOCLING_PDFPLUMBER_TABLE_FALLBACK", True)
            except Exception:
                parallel = True
                fallback = True

            if parallel:
                pdfplumber_tables = self._pdfplumber_table_fallback(file_path)
                if pdfplumber_tables:
                    all_tables = self._merge_pdfplumber_tables(all_tables, pdfplumber_tables)
                pdfplumber_parallel = True
            elif not all_tables and fallback:
                all_tables = self._pdfplumber_table_fallback(file_path)

        full_text = "\n\n".join(all_text_parts)
        t_total_ms = int((_time.monotonic() - t_total_start) * 1000)

        metadata = {
            "page_count": effective_pages,
            "word_count": len(full_text.split()),
            "processor": "docling",
            "docling_ocr_enabled": ocr_enabled,
            "docling_table_mode": table_mode,
            "table_count": len(all_tables),
            "image_count": len(all_images),
            "convert_ms": t_total_ms,
            "export_ms": 0,
            "batch_count": batch_count,
            "batch_page_size": batch_page_size,
            "fallback_batches": fallback_batches,
            "pdfplumber_parallel": pdfplumber_parallel,
        }

        logger.info(
            f"docling_batched_extraction_complete file_path={file_path} "
            f"pages={effective_pages} batches={batch_count} "
            f"fallback_batches={len(fallback_batches)} "
            f"total_ms={t_total_ms} pdfplumber_parallel={pdfplumber_parallel}"
        )

        return ExtractedContent(
            text=full_text,
            pages=all_pages,
            tables=all_tables,
            images=all_images,
            metadata=metadata,
        )
