"""
Tests for JSON exporter.

TDD: These tests are written FIRST, before implementation.
"""

import pytest
import json
from datetime import datetime
from unittest.mock import MagicMock


class TestJSONExporter:
    """Tests for JSONExporter."""

    def test_export_usage_events_to_json(self):
        """Test exporting usage events to JSON format."""
        from app.observability.analytics.exporters.json_exporter import JSONExporter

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
        ]

        exporter = JSONExporter()
        result = exporter.export_events(events)

        assert isinstance(result, str)
        data = json.loads(result)
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["event_type"] == "query_executed"
        assert data[0]["tokens_used"] == 100

    def test_export_empty_events(self):
        """Test exporting empty events list."""
        from app.observability.analytics.exporters.json_exporter import JSONExporter

        exporter = JSONExporter()
        result = exporter.export_events([])

        data = json.loads(result)
        assert data == []

    def test_export_aggregates_to_json(self):
        """Test exporting aggregates to JSON format."""
        from app.observability.analytics.exporters.json_exporter import JSONExporter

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

        exporter = JSONExporter()
        result = exporter.export_aggregates(aggregates)

        data = json.loads(result)
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["period_type"] == "daily"
        assert data[0]["total_events"] == 100

    def test_export_with_pretty_print(self):
        """Test exporting with pretty printing enabled."""
        from app.observability.analytics.exporters.json_exporter import JSONExporter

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

        exporter = JSONExporter(pretty=True)
        result = exporter.export_events(events)

        # Pretty printed JSON has newlines
        assert "\n" in result
        assert "  " in result  # Indentation

    def test_export_without_pretty_print(self):
        """Test exporting without pretty printing."""
        from app.observability.analytics.exporters.json_exporter import JSONExporter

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

        exporter = JSONExporter(pretty=False)
        result = exporter.export_events(events)

        # Compact JSON is a single line (excluding the data array line breaks)
        data = json.loads(result)
        assert data is not None

    def test_datetime_serialization(self):
        """Test that datetime objects are properly serialized."""
        from app.observability.analytics.exporters.json_exporter import JSONExporter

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

        exporter = JSONExporter()
        result = exporter.export_events(events)

        data = json.loads(result)
        # Should be ISO format string
        assert "2024-01-15" in data[0]["event_timestamp"]


class TestJSONExporterWithMetadata:
    """Tests for JSON export with additional metadata."""

    def test_export_with_metadata_wrapper(self):
        """Test exporting with metadata wrapper."""
        from app.observability.analytics.exporters.json_exporter import JSONExporter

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

        exporter = JSONExporter()
        result = exporter.export_events_with_metadata(
            events,
            org_id="org-123",
            export_timestamp=datetime(2024, 1, 20, 12, 0, 0),
        )

        data = json.loads(result)
        assert "metadata" in data
        assert "data" in data
        assert data["metadata"]["org_id"] == "org-123"
        assert data["metadata"]["record_count"] == 1
        assert isinstance(data["data"], list)

    def test_export_with_custom_fields(self):
        """Test exporting with custom metadata fields."""
        from app.observability.analytics.exporters.json_exporter import JSONExporter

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

        exporter = JSONExporter()
        result = exporter.export_events_with_metadata(
            events,
            org_id="org-123",
            export_timestamp=datetime(2024, 1, 20, 12, 0, 0),
            custom_fields={"version": "1.0", "source": "analytics"},
        )

        data = json.loads(result)
        assert data["metadata"]["version"] == "1.0"
        assert data["metadata"]["source"] == "analytics"


class TestJSONExporterCostBreakdowns:
    """Tests for JSON export of cost breakdowns."""

    def test_export_cost_breakdowns(self):
        """Test exporting cost breakdowns to JSON."""
        from app.observability.analytics.exporters.json_exporter import JSONExporter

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
                token_count=5000,
                storage_bytes=10000,
            ),
        ]

        exporter = JSONExporter()
        result = exporter.export_cost_breakdowns(breakdowns)

        data = json.loads(result)
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["total_cost_usd"] == 1.90
        assert "cost_by_model" in data[0]

    def test_export_cost_breakdowns_empty(self):
        """Test exporting empty cost breakdowns."""
        from app.observability.analytics.exporters.json_exporter import JSONExporter

        exporter = JSONExporter()
        result = exporter.export_cost_breakdowns([])

        data = json.loads(result)
        assert data == []

    def test_export_multiple_cost_breakdowns(self):
        """Test exporting multiple cost breakdowns."""
        from app.observability.analytics.exporters.json_exporter import JSONExporter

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
                cost_by_model={},
                token_count=5000,
                storage_bytes=10000,
            ),
            MagicMock(
                id="cost-2",
                organization_id="org-123",
                period_type="daily",
                period_start=datetime(2024, 1, 16, 0, 0, 0),
                llm_cost_usd=2.00,
                embedding_cost_usd=0.40,
                storage_cost_usd=0.10,
                total_cost_usd=2.50,
                cost_by_model={},
                token_count=6000,
                storage_bytes=12000,
            ),
        ]

        exporter = JSONExporter()
        result = exporter.export_cost_breakdowns(breakdowns)

        data = json.loads(result)
        assert len(data) == 2
        total_cost = sum(b["total_cost_usd"] for b in data)
        assert total_cost == 4.40
