"""Excel Exporter — generates XLSX from ExportTable or ExportSection data.

Uses openpyxl for workbook creation with branded header styling.
Each table becomes a separate worksheet.
"""

import io
import logging
from typing import TYPE_CHECKING

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

if TYPE_CHECKING:
    from app.platform.export.types import BrandConfig, ExportSection, ExportTable

logger = logging.getLogger(__name__)


class ExcelExporter:
    """Generates Excel workbooks from tabular data with branded styling.

    Usage:
        exporter = ExcelExporter()
        buf = exporter.generate([table1, table2])
        # Each table → separate worksheet
    """

    def __init__(self, brand: "BrandConfig | None" = None):
        """Initialize with optional branding.

        Args:
            brand: BrandConfig for header styling. Uses defaults if None.
        """
        from app.platform.export.types import BrandConfig
        self._brand = brand or BrandConfig()

    def generate(self, tables: list["ExportTable"]) -> io.BytesIO:
        """Generate Excel workbook from ExportTable list.

        Each table becomes a separate worksheet named by title.

        Args:
            tables: List of ExportTable instances.

        Returns:
            BytesIO buffer containing the XLSX file.
        """
        wb = Workbook()
        # Remove default sheet
        wb.remove(wb.active)

        header_fill = PatternFill(
            start_color=self._brand.dark_color.lstrip("#"),
            end_color=self._brand.dark_color.lstrip("#"),
            fill_type="solid",
        )
        header_font = Font(bold=True, color="FFFFFF", size=11)
        header_alignment = Alignment(horizontal="center", vertical="center")

        for table in tables:
            # Sanitize sheet name (max 31 chars, no special chars)
            sheet_name = self._sanitize_sheet_name(table.title)
            ws = wb.create_sheet(title=sheet_name)

            # Write headers
            for col_idx, header in enumerate(table.headers, 1):
                cell = ws.cell(row=1, column=col_idx, value=header)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = header_alignment

            # Write data rows
            for row_idx, row in enumerate(table.rows, 2):
                for col_idx, value in enumerate(row, 1):
                    ws.cell(row=row_idx, column=col_idx, value=value)

            # Auto-size columns
            for col_idx in range(1, len(table.headers) + 1):
                col_letter = get_column_letter(col_idx)
                max_width = len(str(table.headers[col_idx - 1])) if col_idx <= len(table.headers) else 10
                for row in table.rows:
                    if col_idx <= len(row):
                        max_width = max(max_width, len(str(row[col_idx - 1])))
                ws.column_dimensions[col_letter].width = min(max(max_width + 2, 10), 50)

        # If no tables, keep at least one empty sheet
        if not tables:
            wb.create_sheet(title="Sheet1")

        buf = io.BytesIO()
        wb.save(buf)
        buf.seek(0)
        return buf

    def generate_from_sections(self, sections: list["ExportSection"]) -> io.BytesIO:
        """Generate Excel from ExportSection list.

        Converts each section to an ExportTable via to_table(), then
        generates Excel.

        Args:
            sections: List of ExportSection instances.

        Returns:
            BytesIO buffer containing the XLSX file.
        """
        tables = [s.to_table() for s in sections]
        return self.generate(tables)

    @staticmethod
    def _sanitize_sheet_name(name: str) -> str:
        """Sanitize a string for use as an Excel sheet name.

        Args:
            name: Raw sheet name.

        Returns:
            Sanitized name (max 31 chars, invalid chars replaced).
        """
        # Remove chars invalid in Excel sheet names
        for char in ["\\", "/", "*", "?", ":", "[", "]"]:
            name = name.replace(char, "_")
        return name[:31] or "Sheet"
