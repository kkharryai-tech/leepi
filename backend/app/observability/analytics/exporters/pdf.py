"""PDF exporter for analytics data.

Thin adapter over the shared platform PdfExporter. Converts analytics
domain objects (UsageAggregate, CostBreakdown) into ExportTable and
delegates PDF generation to the platform module (WeasyPrint + Jinja2).
"""

from datetime import datetime
from typing import Any, List, Optional

from app.platform.export.pdf_exporter import PdfExporter
from app.platform.export.types import BrandConfig, ExportTable


class PDFExporter:
    """Exports analytics data to PDF format via shared platform exporter.

    Creates professional branded PDF reports with usage statistics
    and cost breakdowns.
    """

    def __init__(
        self,
        company_name: Optional[str] = None,
        logo_path: Optional[str] = None,
    ):
        """Initialize the PDF exporter.

        Args:
            company_name: Company name for branding.
            logo_path: Path to logo image.
        """
        self.company_name = company_name or "Leepi.ai"
        self.logo_path = logo_path
        brand = BrandConfig(company_name=self.company_name, logo_path=logo_path)
        self._platform = PdfExporter(brand=brand)

    def export_report(
        self,
        aggregates: List[Any],
        title: str,
        org_id: str,
        cost_breakdowns: Optional[List[Any]] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        include_summary: bool = True,
        include_charts: bool = True,
    ) -> bytes:
        """Export a PDF report.

        Args:
            aggregates: List of UsageAggregate objects.
            title: Report title.
            org_id: Organization ID.
            cost_breakdowns: Optional list of CostBreakdown objects.
            start_date: Optional start date for the report period.
            end_date: Optional end date for the report period.
            include_summary: Whether to include the summary section.
            include_charts: Whether to include charts section.

        Returns:
            PDF content as bytes.
        """
        tables: list[ExportTable] = []

        # Build subtitle from period
        subtitle_parts = [f"Organization: {org_id}"]
        if start_date and end_date:
            subtitle_parts.append(
                f"Period: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}"
            )
        subtitle = " | ".join(subtitle_parts)

        # Summary table
        if include_summary and aggregates:
            total_events = sum(getattr(a, "total_events", 0) for a in aggregates)
            total_tokens = sum(getattr(a, "total_tokens_used", 0) for a in aggregates)
            total_cost = sum(getattr(a, "total_cost_usd", 0.0) for a in aggregates)
            tables.append(ExportTable(
                title="Summary",
                headers=["Metric", "Value"],
                rows=[
                    ["Total Events", str(total_events)],
                    ["Total Tokens", str(total_tokens)],
                    ["Total Cost", f"${total_cost:.2f}"],
                ],
            ))

        # Cost breakdown table
        if cost_breakdowns:
            cost_rows = []
            for breakdown in cost_breakdowns:
                llm_cost = getattr(breakdown, "llm_cost_usd", 0.0)
                embedding_cost = getattr(breakdown, "embedding_cost_usd", 0.0)
                storage_cost = getattr(breakdown, "storage_cost_usd", 0.0)
                cost_rows.append([f"${llm_cost:.2f}", f"${embedding_cost:.2f}", f"${storage_cost:.2f}"])
            tables.append(ExportTable(
                title="Cost Breakdown",
                headers=["LLM Cost", "Embedding Cost", "Storage Cost"],
                rows=cost_rows,
            ))

        buf = self._platform.generate_from_tables(tables, title=title, subtitle=subtitle)
        return buf.getvalue()
