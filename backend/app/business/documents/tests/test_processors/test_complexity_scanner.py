"""TDD tests for DocumentComplexityScanner.

Tests written FIRST — all RED until complexity_scanner.py is implemented.
Uses real zip files created in-memory (no mocking of stdlib).
"""

import io
import zipfile
from pathlib import Path
from typing import Dict, Optional

import pytest

from app.business.documents.processors.complexity_scanner import (
    ComplexityResult,
    DocumentComplexityScanner,
)


# ---------------------------------------------------------------------------
# Helpers: create minimal Office zip files in-memory
# ---------------------------------------------------------------------------

def _make_docx(tmp_path: Path, name: str, document_xml: str) -> Path:
    """Create a minimal .docx (zip with word/document.xml)."""
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", document_xml)
        zf.writestr("[Content_Types].xml", "<Types/>")
    return path


def _make_xlsx(tmp_path: Path, name: str, workbook_xml: str, sheet_xmls: Optional[Dict[str, str]] = None) -> Path:
    """Create a minimal .xlsx (zip with xl/workbook.xml + optional sheet XMLs)."""
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("[Content_Types].xml", "<Types/>")
        if sheet_xmls:
            for sheet_name, sheet_content in sheet_xmls.items():
                zf.writestr(f"xl/worksheets/{sheet_name}", sheet_content)
    return path


def _make_pptx(tmp_path: Path, name: str, presentation_xml: str, slide_xmls: Optional[Dict[str, str]] = None) -> Path:
    """Create a minimal .pptx (zip with ppt/presentation.xml + optional slides)."""
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("ppt/presentation.xml", presentation_xml)
        zf.writestr("[Content_Types].xml", "<Types/>")
        if slide_xmls:
            for slide_name, slide_content in slide_xmls.items():
                zf.writestr(f"ppt/slides/{slide_name}", slide_content)
    return path


# ---------------------------------------------------------------------------
# DOCX XML Fixtures
# ---------------------------------------------------------------------------

DOCX_SIMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>Hello world</w:t></w:r></w:p>
    <w:p><w:r><w:t>Simple paragraph</w:t></w:r></w:p>
  </w:body>
</w:document>"""

DOCX_WITH_TABLES = """<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>Report header</w:t></w:r></w:p>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>Col1</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>Col2</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"""

DOCX_WITH_IMAGES = """<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">
  <w:body>
    <w:p><w:r><w:drawing><wp:inline/></w:drawing></w:r></w:p>
    <w:p><w:r><w:drawing><wp:inline/></w:drawing></w:r></w:p>
    <w:p><w:r><w:drawing><wp:anchor/></w:drawing></w:r></w:p>
    <w:p><w:r><w:drawing><wp:inline/></w:drawing></w:r></w:p>
  </w:body>
</w:document>"""

DOCX_WITH_DEEP_HEADINGS = """<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>H1</w:t></w:r></w:p>
    <w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr><w:r><w:t>H2</w:t></w:r></w:p>
    <w:p><w:pPr><w:pStyle w:val="Heading3"/></w:pPr><w:r><w:t>H3</w:t></w:r></w:p>
    <w:p><w:pPr><w:pStyle w:val="Heading4"/></w:pPr><w:r><w:t>H4</w:t></w:r></w:p>
    <w:p><w:pPr><w:pStyle w:val="Heading5"/></w:pPr><w:r><w:t>H5</w:t></w:r></w:p>
  </w:body>
</w:document>"""


# ---------------------------------------------------------------------------
# XLSX XML Fixtures
# ---------------------------------------------------------------------------

XLSX_SINGLE_SHEET = """<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheets>
    <sheet name="Sheet1" sheetId="1"/>
  </sheets>
</workbook>"""

XLSX_MULTI_SHEET = """<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheets>
    <sheet name="Summary" sheetId="1"/>
    <sheet name="Q1" sheetId="2"/>
    <sheet name="Q2" sheetId="3"/>
    <sheet name="Q3" sheetId="4"/>
    <sheet name="Q4" sheetId="5"/>
  </sheets>
</workbook>"""

XLSX_SHEET_WITH_MERGES = """<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <mergeCells count="6">
    <mergeCell ref="A1:D1"/>
    <mergeCell ref="A2:B2"/>
    <mergeCell ref="C2:D2"/>
    <mergeCell ref="A5:D5"/>
    <mergeCell ref="A8:D8"/>
    <mergeCell ref="A10:D10"/>
  </mergeCells>
</worksheet>"""

XLSX_SHEET_NO_MERGES = """<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1"><c r="A1"><v>1</v></c></row>
  </sheetData>
</worksheet>"""


# ---------------------------------------------------------------------------
# PPTX XML Fixtures
# ---------------------------------------------------------------------------

PPTX_FEW_SLIDES = """<?xml version="1.0" encoding="UTF-8"?>
<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <p:sldIdLst>
    <p:sldId id="256" r:id="rId2"/>
    <p:sldId id="257" r:id="rId3"/>
    <p:sldId id="258" r:id="rId4"/>
  </p:sldIdLst>
</p:presentation>"""

PPTX_MANY_SLIDES_XML = """<?xml version="1.0" encoding="UTF-8"?>
<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <p:sldIdLst>
    {slides}
  </p:sldIdLst>
</p:presentation>"""

PPTX_SLIDE_WITH_TABLE = """<?xml version="1.0" encoding="UTF-8"?>
<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
       xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <p:cSld>
    <p:spTree>
      <a:tbl>
        <a:tr><a:tc><a:txBody><a:p><a:r><a:t>Cell</a:t></a:r></a:p></a:txBody></a:tc></a:tr>
      </a:tbl>
    </p:spTree>
  </p:cSld>
</p:sld>"""

PPTX_SLIDE_NO_TABLE = """<?xml version="1.0" encoding="UTF-8"?>
<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
       xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <p:cSld>
    <p:spTree>
      <p:sp><p:txBody><a:p><a:r><a:t>Hello</a:t></a:r></a:p></p:txBody></p:sp>
    </p:spTree>
  </p:cSld>
</p:sld>"""


# ===========================================================================
# Tests
# ===========================================================================


class TestDocxScanning:
    """DOCX complexity scanning tests."""

    def test_scan_docx_no_tables_returns_simple(self, tmp_path: Path):
        """Plain paragraphs only → not complex."""
        path = _make_docx(tmp_path, "simple.docx", DOCX_SIMPLE)
        scanner = DocumentComplexityScanner()
        result = scanner.scan(path)

        assert isinstance(result, ComplexityResult)
        assert result.is_complex is False
        assert result.table_count == 0
        assert result.image_count == 0

    def test_scan_docx_with_tables_returns_complex(self, tmp_path: Path):
        """Document with tables → complex."""
        path = _make_docx(tmp_path, "tables.docx", DOCX_WITH_TABLES)
        scanner = DocumentComplexityScanner()
        result = scanner.scan(path)

        assert result.is_complex is True
        assert result.table_count == 2
        assert "table" in result.reasoning.lower()

    def test_scan_docx_with_images_returns_complex(self, tmp_path: Path):
        """Document with 4 images (>= threshold 3) → complex."""
        path = _make_docx(tmp_path, "images.docx", DOCX_WITH_IMAGES)
        scanner = DocumentComplexityScanner()
        result = scanner.scan(path)

        assert result.is_complex is True
        assert result.image_count == 4
        assert "image" in result.reasoning.lower()

    def test_scan_docx_with_deep_headings_returns_complex(self, tmp_path: Path):
        """Document with 5 heading levels (>= threshold 4) → complex."""
        path = _make_docx(tmp_path, "headings.docx", DOCX_WITH_DEEP_HEADINGS)
        scanner = DocumentComplexityScanner()
        result = scanner.scan(path)

        assert result.is_complex is True
        assert result.heading_depth >= 4


class TestXlsxScanning:
    """XLSX complexity scanning tests."""

    def test_scan_xlsx_single_sheet_returns_simple(self, tmp_path: Path):
        """Single sheet, no merged cells → simple."""
        path = _make_xlsx(
            tmp_path, "single.xlsx", XLSX_SINGLE_SHEET,
            sheet_xmls={"sheet1.xml": XLSX_SHEET_NO_MERGES},
        )
        scanner = DocumentComplexityScanner()
        result = scanner.scan(path)

        assert result.is_complex is False
        assert result.sheet_count == 1
        assert result.merged_cell_count == 0

    def test_scan_xlsx_multi_sheet_returns_complex(self, tmp_path: Path):
        """5 sheets (>= threshold 3) → complex."""
        path = _make_xlsx(tmp_path, "multi.xlsx", XLSX_MULTI_SHEET)
        scanner = DocumentComplexityScanner()
        result = scanner.scan(path)

        assert result.is_complex is True
        assert result.sheet_count == 5
        assert "sheet" in result.reasoning.lower()

    def test_scan_xlsx_merged_cells_returns_complex(self, tmp_path: Path):
        """6 merged cells (>= threshold 5) → complex."""
        path = _make_xlsx(
            tmp_path, "merged.xlsx", XLSX_SINGLE_SHEET,
            sheet_xmls={"sheet1.xml": XLSX_SHEET_WITH_MERGES},
        )
        scanner = DocumentComplexityScanner()
        result = scanner.scan(path)

        assert result.is_complex is True
        assert result.merged_cell_count == 6
        assert "merge" in result.reasoning.lower()


class TestPptxScanning:
    """PPTX complexity scanning tests."""

    def test_scan_pptx_few_slides_returns_simple(self, tmp_path: Path):
        """3 slides, no tables → simple."""
        path = _make_pptx(
            tmp_path, "few.pptx", PPTX_FEW_SLIDES,
            slide_xmls={"slide1.xml": PPTX_SLIDE_NO_TABLE},
        )
        scanner = DocumentComplexityScanner()
        result = scanner.scan(path)

        assert result.is_complex is False
        assert result.slide_count == 3
        assert result.table_count == 0

    def test_scan_pptx_many_slides_returns_complex(self, tmp_path: Path):
        """25 slides (>= threshold 20) → complex."""
        slides = "\n".join(
            f'<p:sldId id="{256 + i}" r:id="rId{i + 2}"/>'
            for i in range(25)
        )
        xml = PPTX_MANY_SLIDES_XML.format(slides=slides)
        path = _make_pptx(tmp_path, "many.pptx", xml)
        scanner = DocumentComplexityScanner()
        result = scanner.scan(path)

        assert result.is_complex is True
        assert result.slide_count == 25
        assert "slide" in result.reasoning.lower()

    def test_scan_pptx_with_tables_returns_complex(self, tmp_path: Path):
        """Slides contain <a:tbl> tables → complex."""
        path = _make_pptx(
            tmp_path, "tables.pptx", PPTX_FEW_SLIDES,
            slide_xmls={
                "slide1.xml": PPTX_SLIDE_WITH_TABLE,
                "slide2.xml": PPTX_SLIDE_NO_TABLE,
            },
        )
        scanner = DocumentComplexityScanner()
        result = scanner.scan(path)

        assert result.is_complex is True
        assert result.table_count >= 1
        assert "table" in result.reasoning.lower()


class TestEdgeCases:
    """Edge case and error handling tests."""

    def test_scan_corrupted_file_returns_simple(self, tmp_path: Path):
        """Corrupted (non-zip) file → defaults to simple (safe fallback)."""
        path = tmp_path / "corrupt.docx"
        path.write_bytes(b"not a zip file")
        scanner = DocumentComplexityScanner()
        result = scanner.scan(path)

        assert result.is_complex is False
        assert result.table_count == 0

    def test_scan_unknown_extension_returns_simple(self, tmp_path: Path):
        """Unknown extension (.odt) → simple."""
        path = tmp_path / "document.odt"
        path.write_bytes(b"dummy content")
        scanner = DocumentComplexityScanner()
        result = scanner.scan(path)

        assert result.is_complex is False

    def test_custom_thresholds(self, tmp_path: Path):
        """Custom threshold: require 5 tables instead of 1 → 2 tables is simple."""
        path = _make_docx(tmp_path, "tables.docx", DOCX_WITH_TABLES)
        scanner = DocumentComplexityScanner(
            thresholds={"table_count": 5},
        )
        result = scanner.scan(path)

        assert result.is_complex is False
        assert result.table_count == 2
