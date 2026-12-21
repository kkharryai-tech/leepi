"""CSV Exporter — generates CSV from ExportTable or ExportSection data.

Uses stdlib csv module. Sections are separated by blank rows with section
title as a header row.
"""

import csv
import io
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.platform.export.types import ExportSection, ExportTable


class CsvExporter:
    """Generates CSV files from tabular data.

    Usage:
        exporter = CsvExporter()
        buf = exporter.generate([table1, table2])
        # buf is io.StringIO with CSV content

        # Or from sections:
        buf = exporter.generate_from_sections([section1, section2])
    """

    def generate(
        self,
        tables: list["ExportTable"],
        include_title: bool = True,
    ) -> io.StringIO:
        """Generate CSV from ExportTable list.

        Tables are separated by a blank row. Each table optionally starts
        with a section title row, then headers, then data rows.

        Args:
            tables: List of ExportTable instances.
            include_title: If True, write the table title as the first
                row of each section. Set to False when the caller already
                has the context (e.g., analytics domain exporters).

        Returns:
            StringIO buffer with CSV content.
        """
        buf = io.StringIO()
        writer = csv.writer(buf)

        for i, table in enumerate(tables):
            if i > 0:
                writer.writerow([])  # blank separator

            if include_title:
                writer.writerow([table.title])

            if table.headers:
                writer.writerow(table.headers)

            for row in table.rows:
                writer.writerow(row)

        writer.writerow([])
        writer.writerow(["Generated with leepi.ai — https://leepi.ai"])

        buf.seek(0)
        return buf

    def generate_from_sections(self, sections: list["ExportSection"]) -> io.StringIO:
        """Generate CSV from ExportSection list.

        Converts each section to an ExportTable via to_table(), then
        generates CSV.

        Args:
            sections: List of ExportSection instances.

        Returns:
            StringIO buffer with CSV content.
        """
        tables = [s.to_table() for s in sections]
        return self.generate(tables)
