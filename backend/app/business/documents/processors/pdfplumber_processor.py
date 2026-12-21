"""
pdfplumber-based PDF processor.

Good table extraction (70% accuracy), free, Railway free tier compatible.
"""

import asyncio
from pathlib import Path
from typing import Dict, List

from app.platform.logging import get_logger

logger = get_logger(__name__)

# Check if pdfplumber is available
_pdfplumber_available = False
try:
    import pdfplumber

    _pdfplumber_available = True
except ImportError:
    logger.warning(
        "pdfplumber_not_installed",
        message="pdfplumber not available - install with: pip install pdfplumber",
    )


class PDFPlumberProcessor:
    """PDF processor using pdfplumber for table extraction."""

    def __init__(self):
        """Initialize processor."""
        if not _pdfplumber_available:
            raise ImportError(
                "pdfplumber is not installed. Install with: pip install pdfplumber"
            )

    async def extract(self, file_path: Path) -> Dict:
        """
        Extract text and tables from PDF using pdfplumber.

        Args:
            file_path: Path to PDF file

        Returns:
            Dict with extracted text, tables, and metadata
        """
        # Run blocking I/O in thread pool
        return await asyncio.to_thread(self._extract_sync, file_path)

    def _extract_sync(self, file_path: Path) -> Dict:
        """Synchronous extraction (runs in thread pool)."""
        pages_text = []
        tables_data = []
        total_tables = 0

        try:
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    # Extract text
                    text = page.extract_text()
                    if text:
                        pages_text.append(text)

                    # Extract tables
                    tables = page.extract_tables()
                    if tables:
                        total_tables += len(tables)
                        # Convert tables to markdown format
                        for table_idx, table in enumerate(tables, start=1):
                            markdown_table = self._table_to_markdown(
                                table, page_num, table_idx
                            )
                            tables_data.append(
                                {
                                    "page": page_num,
                                    "table_index": table_idx,
                                    "markdown": markdown_table,
                                    "rows": len(table),
                                    "cols": len(table[0]) if table else 0,
                                }
                            )
                            # Append table to text
                            pages_text.append(f"\n\n{markdown_table}\n\n")

            # Combine all text
            full_text = "\n\n".join(pages_text)

            logger.info(
                "pdfplumber_extraction_success",
                file=file_path.name,
                pages=len(pdf.pages),
                tables=total_tables,
                text_length=len(full_text),
            )

            return {
                "text": full_text,
                "pages": len(pdf.pages),
                "tables": tables_data,
                "table_count": total_tables,
                "extraction_method": "pdfplumber",
            }

        except Exception as e:
            logger.error(
                "pdfplumber_extraction_failed",
                file=str(file_path),
                error=str(e),
                exc_info=True,
            )
            raise

    def _table_to_markdown(
        self, table: List[List[str]], page_num: int, table_idx: int
    ) -> str:
        """
        Convert pdfplumber table to markdown format.

        Args:
            table: List of rows (each row is a list of cells)
            page_num: Page number
            table_idx: Table index on page

        Returns:
            Markdown-formatted table string
        """
        if not table or not table[0]:
            return ""

        # Add table header
        markdown = f"**Table {table_idx} (Page {page_num})**\n\n"

        # First row is header
        header = table[0]
        markdown += "| " + " | ".join(str(cell or "") for cell in header) + " |\n"

        # Separator
        markdown += "| " + " | ".join("---" for _ in header) + " |\n"

        # Data rows
        for row in table[1:]:
            # Pad row to match header length
            padded_row = row + [""] * (len(header) - len(row))
            markdown += "| " + " | ".join(str(cell or "") for cell in padded_row) + " |\n"

        return markdown
