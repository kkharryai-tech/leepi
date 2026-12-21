"""Tests for platform CSV exporter."""

import pytest

from app.platform.export.csv_exporter import CsvExporter
from app.platform.export.types import ExportSection, ExportTable


def _lines(buf) -> list[str]:
    """Split CSV output into lines, handling \\r\\n line endings."""
    return buf.getvalue().replace("\r\n", "\n").strip().split("\n")


class TestCsvExporterGenerate:
    """Tests for CsvExporter.generate() from ExportTable list."""

    def test_single_table(self):
        table = ExportTable(
            title="Revenue",
            headers=["Region", "Q1"],
            rows=[["US", "$1.2M"], ["EU", "$0.8M"]],
        )
        lines = _lines(CsvExporter().generate([table]))
        assert lines[0] == "Revenue"
        assert lines[1] == "Region,Q1"
        assert lines[2] == "US,$1.2M"
        assert lines[3] == "EU,$0.8M"

    def test_multiple_tables_separated_by_blank_row(self):
        t1 = ExportTable(title="T1", headers=["A"], rows=[["1"]])
        t2 = ExportTable(title="T2", headers=["B"], rows=[["2"]])
        content = CsvExporter().generate([t1, t2]).getvalue().replace("\r\n", "\n")
        lines = content.split("\n")
        # T1 title, T1 header, T1 row, blank, T2 title, T2 header, T2 row
        assert lines[0] == "T1"
        assert lines[1] == "A"
        assert lines[2] == "1"
        assert lines[3] == ""  # blank separator
        assert lines[4] == "T2"

    def test_empty_table_list(self):
        buf = CsvExporter().generate([])
        assert buf.getvalue() == ""

    def test_special_characters_handled(self):
        table = ExportTable(
            title="Data",
            headers=["Name", "Notes"],
            rows=[["O'Brien", 'Has "quotes" and, commas']],
        )
        buf = CsvExporter().generate([table])
        content = buf.getvalue()
        # csv module should handle quoting
        assert "O'Brien" in content
        assert "quotes" in content

    def test_empty_rows(self):
        table = ExportTable(title="Empty", headers=["A", "B"], rows=[])
        lines = _lines(CsvExporter().generate([table]))
        assert len(lines) == 2  # title + headers only


class TestCsvExporterGenerateFromSections:
    """Tests for CsvExporter.generate_from_sections()."""

    def test_converts_sections_to_csv(self):
        sections = [
            ExportSection(type="metric", title="Growth", data={"value": "23%", "label": "YoY"}),
            ExportSection(type="list", title="Items", data={"items": ["A", "B"]}),
        ]
        content = CsvExporter().generate_from_sections(sections).getvalue()
        assert "Growth" in content
        assert "23%" in content
        assert "Items" in content
        assert "A" in content
        assert "B" in content

    def test_table_section_produces_correct_csv(self):
        sections = [
            ExportSection(
                type="table",
                title="Sales",
                data={"headers": ["Product", "Units"], "rows": [["Widget", "100"]]},
            ),
        ]
        lines = _lines(CsvExporter().generate_from_sections(sections))
        assert lines[0] == "Sales"
        assert lines[1] == "Product,Units"
        assert lines[2] == "Widget,100"
