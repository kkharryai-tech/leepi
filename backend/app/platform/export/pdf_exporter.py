"""PDF Exporter — generates branded PDF from ExportSection or raw HTML.

Uses WeasyPrint for HTML → PDF conversion and Jinja2 for template rendering.
Supports three generation modes:
  - generate(): Rich rendering from ExportSection list (15 section types)
  - generate_from_tables(): Simple table-only PDF from ExportTable list
  - generate_from_html(): Raw HTML → PDF (for pre-built templates)
"""

import io
import logging
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from jinja2 import Environment, FileSystemLoader

if TYPE_CHECKING:
    from app.platform.export.types import BrandConfig, ExportSection, ExportTable

logger = logging.getLogger(__name__)

TEMPLATE_DIR = Path(__file__).parent / "templates"

# Lazy-loaded WeasyPrint — may not be installed in all environments
_weasyprint_HTML = None


class ExportUnavailableError(Exception):
    """Raised when WeasyPrint is not installed or unavailable."""


class PdfExporter:
    """Generates branded PDF documents via WeasyPrint.

    Usage:
        exporter = PdfExporter()
        buf = exporter.generate(sections, title="Q1 Report")
        # buf is io.BytesIO with PDF content
    """

    def __init__(self, brand: "BrandConfig | None" = None):
        """Initialize with optional branding.

        Args:
            brand: BrandConfig for styling. Uses defaults if None.
        """
        from app.platform.export.types import BrandConfig
        self._brand = brand or BrandConfig()
        self._jinja_env = Environment(
            loader=FileSystemLoader(str(TEMPLATE_DIR)),
            autoescape=True,
        )

    def generate(
        self,
        sections: list["ExportSection"],
        title: str = "Report",
        subtitle: str = "",
    ) -> io.BytesIO:
        """Render sections to a branded PDF.

        Args:
            sections: List of ExportSection instances.
            title: Document title for cover page.
            subtitle: Optional subtitle.

        Returns:
            BytesIO buffer containing the PDF.

        Raises:
            ExportUnavailableError: If WeasyPrint is not installed.
        """
        template = self._jinja_env.get_template("report.html")
        html_string = template.render(
            sections=sections,
            title=title,
            subtitle=subtitle,
            brand=self._brand,
            generated_at=datetime.utcnow().strftime("%B %d, %Y at %H:%M UTC"),
        )
        return self._html_to_pdf(html_string)

    def generate_from_tables(
        self,
        tables: list["ExportTable"],
        title: str = "Report",
        subtitle: str = "",
    ) -> io.BytesIO:
        """Generate a simple table-only PDF.

        Args:
            tables: List of ExportTable instances.
            title: Document title.
            subtitle: Optional subtitle (e.g. org info, date range).

        Returns:
            BytesIO buffer containing the PDF.

        Raises:
            ExportUnavailableError: If WeasyPrint is not installed.
        """
        template = self._jinja_env.get_template("tables_report.html")
        html_string = template.render(
            tables=tables,
            title=title,
            subtitle=subtitle,
            brand=self._brand,
            generated_at=datetime.utcnow().strftime("%B %d, %Y at %H:%M UTC"),
        )
        return self._html_to_pdf(html_string)

    def generate_from_html(self, html_string: str) -> io.BytesIO:
        """Convert raw HTML to PDF.

        Escape hatch for domains that build their own HTML
        (e.g., research reports with custom Jinja2 templates).

        Args:
            html_string: Complete HTML document string.

        Returns:
            BytesIO buffer containing the PDF.

        Raises:
            ExportUnavailableError: If WeasyPrint is not installed.
        """
        return self._html_to_pdf(html_string)

    def _html_to_pdf(self, html_string: str) -> io.BytesIO:
        """Convert HTML string to PDF bytes via WeasyPrint.

        Args:
            html_string: HTML content to render.

        Returns:
            BytesIO buffer containing the PDF.

        Raises:
            ExportUnavailableError: If WeasyPrint is not available.
        """
        HTML = _get_weasyprint_html()
        pdf_bytes = HTML(string=html_string).write_pdf()
        buf = io.BytesIO(pdf_bytes)
        buf.seek(0)
        return buf


def _get_weasyprint_html():
    """Lazy-load WeasyPrint HTML class.

    Returns:
        The weasyprint.HTML class.

    Raises:
        ExportUnavailableError: If WeasyPrint is not installed.
    """
    global _weasyprint_HTML
    if _weasyprint_HTML is None:
        try:
            from weasyprint import HTML
            _weasyprint_HTML = HTML
        except ImportError as e:
            raise ExportUnavailableError(
                "WeasyPrint is not installed. Install with: pip install weasyprint"
            ) from e
    return _weasyprint_HTML
