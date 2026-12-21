"""Excel exporter for document tables.

Thin adapter over the shared platform ExcelExporter. Converts document
table dicts (headers + rows) into ExportTable and delegates XLSX
generation to the platform module (openpyxl, branded styling).
"""

from typing import List

from app.platform.export.excel_exporter import ExcelExporter as PlatformExcelExporter
from app.platform.export.types import ExportTable

from app.platform.logging import get_logger

logger = get_logger(__name__)


class ExcelExporter:
    """Export document tables to Excel format via shared platform exporter."""

    def __init__(self) -> None:
        """Initialize with the shared platform Excel exporter."""
        self._platform = PlatformExcelExporter()

    def export_table(
        self,
        headers: List[str],
        rows: List[List[str]],
        sheet_name: str = "Table",
    ) -> bytes:
        """Export a single table to Excel.

        Args:
            headers: Column headers.
            rows: Table rows.
            sheet_name: Name for the worksheet.

        Returns:
            Excel file as bytes.
        """
        table = ExportTable(title=sheet_name, headers=headers, rows=rows)
        buf = self._platform.generate([table])
        return buf.getvalue()

    def export_tables(
        self,
        tables: List[dict],
        doc_title: str = "Document",
    ) -> bytes:
        """Export multiple tables to Excel (one sheet per table).

        Args:
            tables: List of table dicts with 'headers', 'rows', 'page_number'.
            doc_title: Document title (used as first sheet title).

        Returns:
            Excel file as bytes.
        """
        export_tables = []
        for idx, table in enumerate(tables):
            headers = table.get("headers", [])
            rows = table.get("rows", [])
            title = f"Table_{idx + 1}"
            export_tables.append(ExportTable(title=title, headers=headers, rows=rows))

        buf = self._platform.generate(export_tables)
        logger.info("Exported tables to Excel", table_count=len(tables))
        return buf.getvalue()
