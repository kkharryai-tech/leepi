"""Tests for platform Excel exporter."""

import io

import pytest
from openpyxl import load_workbook

from app.platform.export.excel_exporter import ExcelExporter
from app.platform.export.types import BrandConfig, ExportSection, ExportTable


class TestExcelExporterGenerate:
    """Tests for ExcelExporter.generate() from ExportTable list."""

    def test_single_table_creates_worksheet(self):
        table = ExportTable(
            title="Revenue",
            headers=["Region", "Q1"],
            rows=[["US", "$1.2M"], ["EU", "$0.8M"]],
        )
        buf = ExcelExporter().generate([table])
        wb = load_workbook(buf)
        assert "Revenue" in wb.sheetnames
        ws = wb["Revenue"]
        assert ws.cell(1, 1).value == "Region"
        assert ws.cell(1, 2).value == "Q1"
        assert ws.cell(2, 1).value == "US"
        assert ws.cell(2, 2).value == "$1.2M"
        assert ws.cell(3, 1).value == "EU"

    def test_multiple_tables_create_separate_worksheets(self):
        t1 = ExportTable(title="Sheet1", headers=["A"], rows=[["1"]])
        t2 = ExportTable(title="Sheet2", headers=["B"], rows=[["2"]])
        buf = ExcelExporter().generate([t1, t2])
        wb = load_workbook(buf)
        assert len(wb.sheetnames) == 2
        assert "Sheet1" in wb.sheetnames
        assert "Sheet2" in wb.sheetnames

    def test_empty_tables_creates_default_sheet(self):
        buf = ExcelExporter().generate([])
        wb = load_workbook(buf)
        assert len(wb.sheetnames) == 1
        assert "Sheet1" in wb.sheetnames

    def test_branded_header_styling(self):
        brand = BrandConfig(dark_color="#FF0000")
        table = ExportTable(title="Test", headers=["Col"], rows=[["val"]])
        buf = ExcelExporter(brand=brand).generate([table])
        wb = load_workbook(buf)
        ws = wb["Test"]
        cell = ws.cell(1, 1)
        assert cell.font.bold is True
        assert cell.font.color.rgb == "00FFFFFF"  # white font

    def test_long_sheet_name_truncated(self):
        long_name = "A" * 50
        table = ExportTable(title=long_name, headers=["X"], rows=[])
        buf = ExcelExporter().generate([table])
        wb = load_workbook(buf)
        assert len(wb.sheetnames[0]) <= 31

    def test_special_chars_in_sheet_name(self):
        table = ExportTable(title="Revenue [Q1/Q2]", headers=["X"], rows=[])
        buf = ExcelExporter().generate([table])
        wb = load_workbook(buf)
        # Should not raise — invalid chars replaced
        assert len(wb.sheetnames) == 1

    def test_returns_bytesio(self):
        table = ExportTable(title="T", headers=["A"], rows=[])
        buf = ExcelExporter().generate([table])
        assert isinstance(buf, io.BytesIO)
        buf.seek(0)
        assert len(buf.read()) > 0


class TestExcelExporterGenerateFromSections:
    """Tests for ExcelExporter.generate_from_sections()."""

    def test_sections_become_worksheets(self):
        sections = [
            ExportSection(type="metric", title="Growth", data={"value": "23%", "label": "YoY"}),
            ExportSection(type="list", title="Items", data={"items": ["A", "B"]}),
        ]
        buf = ExcelExporter().generate_from_sections(sections)
        wb = load_workbook(buf)
        assert len(wb.sheetnames) == 2
        assert "Growth" in wb.sheetnames
        assert "Items" in wb.sheetnames
