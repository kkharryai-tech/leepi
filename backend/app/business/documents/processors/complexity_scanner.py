"""
Quick complexity scanner for Office documents (DOCX/PPTX/XLSX).

Inspects the XML structure inside Office zip files (~5ms, zero ML models)
to determine whether a document has complex layout (tables, images, deep
headings, merged cells) that would benefit from DocLing extraction.

Simple documents continue using lightweight python-docx/openpyxl/python-pptx.
Complex documents are routed to DocLing for higher-quality extraction.
"""

import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional
from xml.etree import ElementTree

from app.platform.logging import get_logger

logger = get_logger(__name__)

# Default thresholds for complexity detection
DEFAULT_THRESHOLDS: Dict[str, int] = {
    "table_count": 1,       # any table → complex
    "image_count": 3,       # 3+ images → complex
    "heading_depth": 4,     # 4+ heading levels → complex
    "sheet_count": 3,       # 3+ sheets → complex
    "merged_cell_count": 5, # 5+ merged cells → complex
    "slide_count": 20,      # 20+ slides → complex
}

# Office Open XML namespaces
_NS_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_NS_WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
_NS_SPREADSHEET = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_NS_PRESENTATION = "http://schemas.openxmlformats.org/presentationml/2006/main"
_NS_DRAWING = "http://schemas.openxmlformats.org/drawingml/2006/main"


@dataclass
class ComplexityResult:
    """Result of a quick document complexity scan."""

    is_complex: bool
    table_count: int = 0
    image_count: int = 0
    heading_depth: int = 0
    sheet_count: int = 0
    merged_cell_count: int = 0
    slide_count: int = 0
    reasoning: str = ""


class DocumentComplexityScanner:
    """Quick XML-level pre-scan to decide DocLing vs lightweight extraction.

    Opens the Office file as a zip archive, parses relevant XML entries,
    and counts structural elements (tables, images, headings, sheets, merges).
    Compares counts against configurable thresholds to determine complexity.

    Args:
        thresholds: Optional override for default complexity thresholds.
            Keys: table_count, image_count, heading_depth, sheet_count,
            merged_cell_count, slide_count.
    """

    def __init__(self, thresholds: Optional[Dict[str, int]] = None):
        self._thresholds = {**DEFAULT_THRESHOLDS}
        if thresholds:
            self._thresholds.update(thresholds)

    def scan(self, file_path: Path) -> ComplexityResult:
        """Scan an Office file and return complexity assessment.

        Args:
            file_path: Path to the Office file (.docx/.xlsx/.pptx).

        Returns:
            ComplexityResult with element counts and is_complex flag.
        """
        ext = file_path.suffix.lower()
        try:
            if ext in (".docx", ".doc"):
                return self._scan_docx(file_path)
            elif ext in (".xlsx", ".xls"):
                return self._scan_xlsx(file_path)
            elif ext in (".pptx", ".ppt"):
                return self._scan_pptx(file_path)
        except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as e:
            logger.debug(f"complexity_scan_failed file={file_path.name} error={e}")
        except Exception as e:
            logger.warning(f"complexity_scan_unexpected_error file={file_path.name} error={e}")

        # Unknown extension or scan failed → default to simple (safe fallback)
        return ComplexityResult(is_complex=False, reasoning="unknown_or_scan_failed")

    # ------------------------------------------------------------------
    # DOCX scanning
    # ------------------------------------------------------------------

    def _scan_docx(self, file_path: Path) -> ComplexityResult:
        """Count tables, images, and heading depth in a DOCX file."""
        with zipfile.ZipFile(file_path, "r") as zf:
            tree = ElementTree.parse(zf.open("word/document.xml"))

        root = tree.getroot()

        # Count tables: <w:tbl>
        table_count = len(root.findall(f".//{{{_NS_W}}}tbl"))

        # Count images: <wp:inline> and <wp:anchor>
        inline_count = len(root.findall(f".//{{{_NS_WP}}}inline"))
        anchor_count = len(root.findall(f".//{{{_NS_WP}}}anchor"))
        image_count = inline_count + anchor_count

        # Heading depth: <w:pStyle w:val="HeadingN">
        heading_depth = 0
        for pstyle in root.findall(f".//{{{_NS_W}}}pStyle"):
            val = pstyle.get(f"{{{_NS_W}}}val", "")
            if val.startswith("Heading"):
                try:
                    level = int(val.replace("Heading", ""))
                    heading_depth = max(heading_depth, level)
                except ValueError:
                    pass

        # Determine complexity
        reasons = []
        if table_count >= self._thresholds["table_count"]:
            reasons.append(f"{table_count} tables")
        if image_count >= self._thresholds["image_count"]:
            reasons.append(f"{image_count} images")
        if heading_depth >= self._thresholds["heading_depth"]:
            reasons.append(f"heading depth {heading_depth}")

        is_complex = len(reasons) > 0
        reasoning = f"docx: {', '.join(reasons)}" if reasons else "docx: simple"

        return ComplexityResult(
            is_complex=is_complex,
            table_count=table_count,
            image_count=image_count,
            heading_depth=heading_depth,
            reasoning=reasoning,
        )

    # ------------------------------------------------------------------
    # XLSX scanning
    # ------------------------------------------------------------------

    def _scan_xlsx(self, file_path: Path) -> ComplexityResult:
        """Count sheets and merged cells in an XLSX file."""
        with zipfile.ZipFile(file_path, "r") as zf:
            # Count sheets from workbook.xml
            wb_tree = ElementTree.parse(zf.open("xl/workbook.xml"))
            wb_root = wb_tree.getroot()
            sheets = wb_root.findall(f".//{{{_NS_SPREADSHEET}}}sheet")
            sheet_count = len(sheets)

            # Count merged cells across all sheet XMLs
            merged_cell_count = 0
            for name in zf.namelist():
                if name.startswith("xl/worksheets/") and name.endswith(".xml"):
                    sheet_tree = ElementTree.parse(zf.open(name))
                    sheet_root = sheet_tree.getroot()
                    merged_cell_count += len(
                        sheet_root.findall(f".//{{{_NS_SPREADSHEET}}}mergeCell")
                    )

        reasons = []
        if sheet_count >= self._thresholds["sheet_count"]:
            reasons.append(f"{sheet_count} sheets")
        if merged_cell_count >= self._thresholds["merged_cell_count"]:
            reasons.append(f"{merged_cell_count} merged cells")

        is_complex = len(reasons) > 0
        reasoning = f"xlsx: {', '.join(reasons)}" if reasons else "xlsx: simple"

        return ComplexityResult(
            is_complex=is_complex,
            sheet_count=sheet_count,
            merged_cell_count=merged_cell_count,
            reasoning=reasoning,
        )

    # ------------------------------------------------------------------
    # PPTX scanning
    # ------------------------------------------------------------------

    def _scan_pptx(self, file_path: Path) -> ComplexityResult:
        """Count slides and tables in a PPTX file."""
        with zipfile.ZipFile(file_path, "r") as zf:
            # Count slides from presentation.xml
            pres_tree = ElementTree.parse(zf.open("ppt/presentation.xml"))
            pres_root = pres_tree.getroot()
            slide_ids = pres_root.findall(f".//{{{_NS_PRESENTATION}}}sldId")
            slide_count = len(slide_ids)

            # Count tables across all slide XMLs
            table_count = 0
            for name in zf.namelist():
                if name.startswith("ppt/slides/") and name.endswith(".xml"):
                    slide_tree = ElementTree.parse(zf.open(name))
                    slide_root = slide_tree.getroot()
                    table_count += len(
                        slide_root.findall(f".//{{{_NS_DRAWING}}}tbl")
                    )

        reasons = []
        if slide_count >= self._thresholds["slide_count"]:
            reasons.append(f"{slide_count} slides")
        if table_count >= self._thresholds["table_count"]:
            reasons.append(f"{table_count} tables")

        is_complex = len(reasons) > 0
        reasoning = f"pptx: {', '.join(reasons)}" if reasons else "pptx: simple"

        return ComplexityResult(
            is_complex=is_complex,
            slide_count=slide_count,
            table_count=table_count,
            reasoning=reasoning,
        )
