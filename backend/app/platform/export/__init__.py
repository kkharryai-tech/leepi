"""Platform Export Module — unified export infrastructure for all domains.

Provides shared data models and format-specific exporters that any domain
(agents, analytics, research, documents, tools) can use.

Public API:
    ExportSection, ExportTable, BrandConfig — shared data models
    PdfExporter — WeasyPrint + Jinja2 → BytesIO
    CsvExporter — stdlib csv → StringIO
    ExcelExporter — openpyxl → BytesIO
    PptxExporter — python-pptx → BytesIO
"""

from app.platform.export.types import BrandConfig, ExportSection, ExportTable
from app.platform.export.csv_exporter import CsvExporter
from app.platform.export.excel_exporter import ExcelExporter
from app.platform.export.pdf_exporter import ExportUnavailableError, PdfExporter
from app.platform.export.pptx_exporter import PptxExporter

__all__ = [
    "BrandConfig",
    "ExportSection",
    "ExportTable",
    "CsvExporter",
    "ExcelExporter",
    "ExportUnavailableError",
    "PdfExporter",
    "PptxExporter",
]
