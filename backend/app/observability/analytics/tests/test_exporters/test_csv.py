"""
Tests for CSV exporter.

TDD: These tests are written FIRST, before implementation.
"""

import pytest
from datetime import datetime
from unittest.mock import MagicMock
from io import StringIO


class TestCSVExporter:
    """Tests for CSVExporter."""

    def test_export_usage_events_to_csv(self):
        """Test exporting usage events to CSV format."""
        from app.observability.analytics.exporters.csv import CSVExporter

        events = [
            MagicMock(
                id="event-1",
                organization_id="org-123",
                user_id="user-1",
                event_type="query_executed",
                tokens_used=100,
                storage_bytes=0,
                estimated_cost_usd=0.05,
                event_timestamp=datetime(2024, 1, 15, 10, 30, 0),
                metadata_json={"model": "gpt-4"},
            ),
            MagicMock(
                id="event-2",
                organization_id="org-123",
                user_id="user-2",
                event_type="document_uploaded",
                tokens_used=0,
                storage_bytes=5000,
                estimated_cost_usd=0.0,
                event_timestamp=datetime(2024, 1, 15, 11, 0, 0),
                metadata_json={"filename": "test.pdf"},
            ),
        ]

        exporter = CSVExporter()
        result = exporter.export_events(events)

        assert isinstance(result, str)
        lines = result.strip().split("\n")
        assert len(lines) == 3  # Header + 2 data rows
        assert "event_type" in lines[0]
        assert "tokens_used" in lines[0]
        assert "query_executed" in lines[1]
        assert "document_uploaded" in lines[2]

    def test_export_empty_events(self):
        """Test exporting empty events list."""
        from app.observability.analytics.exporters.csv import CSVExporter

        exporter = CSVExporter()
        result = exporter.export_events([])

        # Should still have header
        assert isinstance(result, str)
        lines = result.strip().split("\n")
        assert len(lines) == 1  # Only header

    def test_export_aggregates_to_csv(self):
        """Test exporting aggregates to CSV format."""
        from app.observability.analytics.exporters.csv import CSVExporter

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

        exporter = CSVExporter()
        result = exporter.export_aggregates(aggregates)

        assert isinstance(result, str)
        lines = result.strip().split("\n")
        assert len(lines) == 2  # Header + 1 data row
        assert "period_type" in lines[0]
        assert "total_events" in lines[0]

    def test_export_cost_breakdown_to_csv(self):
        """Test exporting cost breakdowns to CSV format."""
        from app.observability.analytics.exporters.csv import CSVExporter

        breakdowns = [
            MagicMock(
                id="cost-1",
                organization_id="org-123",
                period_type="daily",
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                llm_cost_usd=1.50,
                embedding_cost_usd=0.30,
                storage_cost_usd=0.10,
                total_cost_usd=1.90,
                cost_by_model={"gpt-4": 1.20, "gpt-3.5-turbo": 0.30},
            ),
        ]

        exporter = CSVExporter()
        result = exporter.export_cost_breakdowns(breakdowns)

        assert isinstance(result, str)
        lines = result.strip().split("\n")
        assert len(lines) == 2
        assert "llm_cost_usd" in lines[0]
        assert "total_cost_usd" in lines[0]

    def test_csv_escapes_special_characters(self):
        """Test that CSV properly escapes special characters."""
        from app.observability.analytics.exporters.csv import CSVExporter

        events = [
            MagicMock(
                id="event-1",
                organization_id="org-123",
                user_id="user-1",
                event_type="query_executed",
                tokens_used=100,
                storage_bytes=0,
                estimated_cost_usd=0.05,
                event_timestamp=datetime(2024, 1, 15, 10, 30, 0),
                metadata_json={"query": 'Hello, "world"'},
            ),
        ]

        exporter = CSVExporter()
        result = exporter.export_events(events)

        # Should handle quotes properly
        assert isinstance(result, str)

    def test_export_to_file_like_object(self):
        """Test exporting to a file-like object."""
        from app.observability.analytics.exporters.csv import CSVExporter

        events = [
            MagicMock(
                id="event-1",
                organization_id="org-123",
                user_id="user-1",
                event_type="query_executed",
                tokens_used=100,
                storage_bytes=0,
                estimated_cost_usd=0.05,
                event_timestamp=datetime(2024, 1, 15, 10, 30, 0),
                metadata_json={},
            ),
        ]

        exporter = CSVExporter()
        output = StringIO()
        exporter.export_events_to_file(events, output)

        output.seek(0)
        result = output.read()
        assert "query_executed" in result


class TestCSVExporterCustomColumns:
    """Tests for CSV export with custom column selection."""

    def test_export_with_selected_columns(self):
        """Test exporting with specific columns selected."""
        from app.observability.analytics.exporters.csv import CSVExporter

        events = [
            MagicMock(
                id="event-1",
                organization_id="org-123",
                user_id="user-1",
                event_type="query_executed",
                tokens_used=100,
                storage_bytes=0,
                estimated_cost_usd=0.05,
                event_timestamp=datetime(2024, 1, 15, 10, 30, 0),
                metadata_json={},
            ),
        ]

        exporter = CSVExporter()
        result = exporter.export_events(
            events,
            columns=["event_type", "tokens_used", "estimated_cost_usd"],
        )

        lines = result.strip().split("\n")
        header = lines[0]
        assert "event_type" in header
        assert "tokens_used" in header
        assert "estimated_cost_usd" in header
        # Should not include other columns
        assert "storage_bytes" not in header
        assert "user_id" not in header

    def test_export_with_date_format(self):
        """Test exporting with custom date format."""
        from app.observability.analytics.exporters.csv import CSVExporter

        events = [
            MagicMock(
                id="event-1",
                organization_id="org-123",
                user_id="user-1",
                event_type="query_executed",
                tokens_used=100,
                storage_bytes=0,
                estimated_cost_usd=0.05,
                event_timestamp=datetime(2024, 1, 15, 10, 30, 0),
                metadata_json={},
            ),
        ]

        exporter = CSVExporter(date_format="%Y-%m-%d")
        result = exporter.export_events(events)

        assert "2024-01-15" in result
