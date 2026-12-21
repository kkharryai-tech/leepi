"""
Tests for PDF exporter.

TDD: These tests are written FIRST, before implementation.
"""

import pytest
from datetime import datetime
from unittest.mock import MagicMock, patch


class TestPDFExporter:
    """Tests for PDFExporter."""

    def test_export_report_returns_bytes(self):
        """Test that PDF export returns bytes."""
        from app.observability.analytics.exporters.pdf import PDFExporter

        aggregates = [
            MagicMock(
                id="agg-1",
                organization_id="org-123",
                period_type="daily",
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                period_end=datetime(2024, 1, 16, 0, 0, 0),
                total_events=100,
                total_tokens_used=5000,
                total_storage_bytes=100000,
                total_cost_usd=2.50,
                unique_users=10,
                event_counts={"query_executed": 50, "search_executed": 50},
            ),
        ]

        exporter = PDFExporter()
        result = exporter.export_report(
            aggregates=aggregates,
            title="Usage Report",
            org_id="org-123",
        )

        assert isinstance(result, bytes)
        # PDF files start with %PDF
        assert result.startswith(b"%PDF")

    def test_export_report_with_cost_breakdown(self):
        """Test PDF export with cost breakdown included."""
        from app.observability.analytics.exporters.pdf import PDFExporter

        aggregates = [
            MagicMock(
                id="agg-1",
                organization_id="org-123",
                period_type="daily",
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                period_end=datetime(2024, 1, 16, 0, 0, 0),
                total_events=100,
                total_tokens_used=5000,
                total_storage_bytes=100000,
                total_cost_usd=2.50,
                unique_users=10,
                event_counts={},
            ),
        ]

        cost_breakdowns = [
            MagicMock(
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                llm_cost_usd=1.50,
                embedding_cost_usd=0.30,
                storage_cost_usd=0.10,
                total_cost_usd=1.90,
                cost_by_model={"gpt-4": 1.20, "gpt-3.5-turbo": 0.30},
            ),
        ]

        exporter = PDFExporter()
        result = exporter.export_report(
            aggregates=aggregates,
            title="Usage Report with Costs",
            org_id="org-123",
            cost_breakdowns=cost_breakdowns,
        )

        assert isinstance(result, bytes)
        assert result.startswith(b"%PDF")

    def test_export_empty_report(self):
        """Test PDF export with no data."""
        from app.observability.analytics.exporters.pdf import PDFExporter

        exporter = PDFExporter()
        result = exporter.export_report(
            aggregates=[],
            title="Empty Report",
            org_id="org-123",
        )

        assert isinstance(result, bytes)
        assert result.startswith(b"%PDF")

    def test_export_with_date_range(self):
        """Test PDF export specifying date range."""
        from app.observability.analytics.exporters.pdf import PDFExporter

        aggregates = [
            MagicMock(
                id="agg-1",
                organization_id="org-123",
                period_type="daily",
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                period_end=datetime(2024, 1, 16, 0, 0, 0),
                total_events=100,
                total_tokens_used=5000,
                total_storage_bytes=100000,
                total_cost_usd=2.50,
                unique_users=10,
                event_counts={},
            ),
        ]

        exporter = PDFExporter()
        result = exporter.export_report(
            aggregates=aggregates,
            title="Weekly Report",
            org_id="org-123",
            start_date=datetime(2024, 1, 15, 0, 0, 0),
            end_date=datetime(2024, 1, 22, 0, 0, 0),
        )

        assert isinstance(result, bytes)

    def test_export_with_custom_branding(self):
        """Test PDF export with custom branding options."""
        from app.observability.analytics.exporters.pdf import PDFExporter

        aggregates = [
            MagicMock(
                id="agg-1",
                organization_id="org-123",
                period_type="daily",
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                period_end=datetime(2024, 1, 16, 0, 0, 0),
                total_events=100,
                total_tokens_used=5000,
                total_storage_bytes=100000,
                total_cost_usd=2.50,
                unique_users=10,
                event_counts={},
            ),
        ]

        exporter = PDFExporter(
            company_name="Acme Corp",
            logo_path=None,  # No logo for test
        )
        result = exporter.export_report(
            aggregates=aggregates,
            title="Custom Report",
            org_id="org-123",
        )

        assert isinstance(result, bytes)


class TestPDFExporterSections:
    """Tests for specific PDF report sections."""

    def test_summary_section_included(self):
        """Test that summary section is generated."""
        from app.observability.analytics.exporters.pdf import PDFExporter

        aggregates = [
            MagicMock(
                id="agg-1",
                organization_id="org-123",
                period_type="daily",
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                period_end=datetime(2024, 1, 16, 0, 0, 0),
                total_events=100,
                total_tokens_used=5000,
                total_storage_bytes=100000,
                total_cost_usd=2.50,
                unique_users=10,
                event_counts={"query_executed": 50},
            ),
        ]

        exporter = PDFExporter()
        result = exporter.export_report(
            aggregates=aggregates,
            title="Test Report",
            org_id="org-123",
            include_summary=True,
        )

        assert isinstance(result, bytes)

    def test_charts_section_optional(self):
        """Test that charts section can be excluded."""
        from app.observability.analytics.exporters.pdf import PDFExporter

        aggregates = [
            MagicMock(
                id="agg-1",
                organization_id="org-123",
                period_type="daily",
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                period_end=datetime(2024, 1, 16, 0, 0, 0),
                total_events=100,
                total_tokens_used=5000,
                total_storage_bytes=100000,
                total_cost_usd=2.50,
                unique_users=10,
                event_counts={},
            ),
        ]

        exporter = PDFExporter()
        result = exporter.export_report(
            aggregates=aggregates,
            title="Test Report",
            org_id="org-123",
            include_charts=False,
        )

        assert isinstance(result, bytes)
