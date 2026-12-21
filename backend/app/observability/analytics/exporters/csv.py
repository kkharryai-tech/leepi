"""CSV exporter for analytics data.

Thin adapter over the shared platform CsvExporter. Converts analytics
domain objects (UsageEvent, UsageAggregate, CostBreakdown) into
ExportTable and delegates CSV generation to the platform module.
"""

from datetime import datetime
from io import StringIO
from typing import Any, List, Optional, TextIO

from app.platform.export.csv_exporter import CsvExporter
from app.platform.export.types import ExportTable


class CSVExporter:
    """Exports analytics data to CSV format via shared platform exporter.

    Supports exporting usage events, aggregates, and cost breakdowns
    with configurable columns and date formatting.
    """

    DEFAULT_EVENT_COLUMNS = [
        "id",
        "organization_id",
        "user_id",
        "event_type",
        "tokens_used",
        "storage_bytes",
        "estimated_cost_usd",
        "event_timestamp",
        "metadata_json",
    ]

    DEFAULT_AGGREGATE_COLUMNS = [
        "id",
        "organization_id",
        "period_type",
        "period_start",
        "period_end",
        "total_events",
        "total_tokens_used",
        "total_storage_bytes",
        "total_cost_usd",
        "unique_users",
        "event_counts",
    ]

    DEFAULT_COST_COLUMNS = [
        "id",
        "organization_id",
        "period_type",
        "period_start",
        "llm_cost_usd",
        "embedding_cost_usd",
        "storage_cost_usd",
        "total_cost_usd",
        "cost_by_model",
    ]

    def __init__(self, date_format: str = "%Y-%m-%d %H:%M:%S"):
        """Initialize the CSV exporter.

        Args:
            date_format: Format string for datetime values.
        """
        self.date_format = date_format
        self._platform = CsvExporter()

    def _format_value(self, value: Any) -> str:
        """Format a value for CSV output."""
        if value is None:
            return ""
        if isinstance(value, datetime):
            return value.strftime(self.date_format)
        if isinstance(value, dict):
            return str(value)
        return str(value)

    def _objects_to_table(
        self, objects: List[Any], columns: List[str], title: str = "Data",
    ) -> ExportTable:
        """Convert a list of domain objects to an ExportTable.

        Args:
            objects: Domain model instances (UsageEvent, UsageAggregate, etc.).
            columns: Attribute names to extract from each object.
            title: Table title for the CSV section header.

        Returns:
            ExportTable ready for the platform CsvExporter.
        """
        rows = []
        for obj in objects:
            row = []
            for col in columns:
                value = getattr(obj, col, None)
                row.append(self._format_value(value))
            rows.append(row)
        return ExportTable(title=title, headers=columns, rows=rows)

    def export_events(
        self,
        events: List[Any],
        columns: Optional[List[str]] = None,
    ) -> str:
        """Export usage events to CSV string.

        Args:
            events: List of UsageEvent objects.
            columns: Optional list of column names to include.

        Returns:
            CSV formatted string.
        """
        cols = columns or self.DEFAULT_EVENT_COLUMNS
        table = self._objects_to_table(events, cols, "Usage Events")
        return self._platform.generate([table], include_title=False).getvalue()

    def export_events_to_file(
        self,
        events: List[Any],
        file: TextIO,
        columns: Optional[List[str]] = None,
    ) -> None:
        """Export usage events to a file-like object.

        Args:
            events: List of UsageEvent objects.
            file: File-like object to write to.
            columns: Optional list of column names to include.
        """
        cols = columns or self.DEFAULT_EVENT_COLUMNS
        table = self._objects_to_table(events, cols, "Usage Events")
        file.write(self._platform.generate([table], include_title=False).getvalue())

    def export_aggregates(
        self,
        aggregates: List[Any],
        columns: Optional[List[str]] = None,
    ) -> str:
        """Export usage aggregates to CSV string.

        Args:
            aggregates: List of UsageAggregate objects.
            columns: Optional list of column names to include.

        Returns:
            CSV formatted string.
        """
        cols = columns or self.DEFAULT_AGGREGATE_COLUMNS
        table = self._objects_to_table(aggregates, cols, "Usage Aggregates")
        return self._platform.generate([table], include_title=False).getvalue()

    def export_cost_breakdowns(
        self,
        breakdowns: List[Any],
        columns: Optional[List[str]] = None,
    ) -> str:
        """Export cost breakdowns to CSV string.

        Args:
            breakdowns: List of CostBreakdown objects.
            columns: Optional list of column names to include.

        Returns:
            CSV formatted string.
        """
        cols = columns or self.DEFAULT_COST_COLUMNS
        table = self._objects_to_table(breakdowns, cols, "Cost Breakdowns")
        return self._platform.generate([table], include_title=False).getvalue()
