"""
Log export functionality.

Supports exporting logs to CSV and JSON formats for analysis and archival.
"""

import csv
import json
from datetime import datetime, timedelta
from io import StringIO
from typing import Optional, Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.observability.logging.models import LogRecord, LogSource, LogLevel
from app.platform.database.connection import SessionLocal
from app.platform.logging import get_logger

logger = get_logger(__name__)

ExportFormat = Literal["csv", "json"]


class LogExporter:
    """Service for exporting log records to various formats."""

    def __init__(self):
        pass

    def export_logs(
        self,
        format: ExportFormat,
        org_id: Optional[str] = None,
        source: Optional[LogSource] = None,
        level: Optional[LogLevel] = None,
        log_type: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 10000,
        session: Optional[Session] = None,
    ) -> str:
        """
        Export logs matching the filters to the specified format.

        Args:
            format: Export format (csv or json)
            org_id: Filter by organization
            source: Filter by source
            level: Filter by log level
            log_type: Filter by log type
            start_time: Start of time range
            end_time: End of time range
            limit: Maximum number of records (default 10000)
            session: Database session

        Returns:
            String content of the export file
        """
        should_close = session is None
        if session is None:
            session = SessionLocal()

        try:
            logger.info(
                "log_export_started",
                format=format,
                org_id=org_id,
                source=source.value if source else None,
                level=level.value if level else None,
                log_type=log_type,
                start_time=start_time.isoformat() if start_time else None,
                end_time=end_time.isoformat() if end_time else None,
                limit=limit,
            )

            # Build query
            stmt = select(LogRecord).order_by(LogRecord.logged_at.desc())

            if org_id:
                stmt = stmt.where(LogRecord.org_id == org_id)
            if source:
                stmt = stmt.where(LogRecord.source == source)
            if level:
                stmt = stmt.where(LogRecord.level == level)
            if log_type:
                stmt = stmt.where(LogRecord.log_type == log_type)
            if start_time:
                stmt = stmt.where(LogRecord.logged_at >= start_time)
            if end_time:
                stmt = stmt.where(LogRecord.logged_at <= end_time)

            stmt = stmt.limit(limit)

            # Execute query
            results = session.execute(stmt).scalars().all()

            logger.info(
                "log_export_query_completed",
                record_count=len(results),
                format=format,
            )

            # Export to requested format
            if format == "csv":
                content = self._export_to_csv(results)
            elif format == "json":
                content = self._export_to_json(results)
            else:
                raise ValueError(f"Unsupported export format: {format}")

            logger.info(
                "log_export_completed",
                format=format,
                record_count=len(results),
                content_size_bytes=len(content),
            )

            return content

        except Exception as e:
            logger.error(
                "log_export_failed",
                format=format,
                error=str(e),
                error_type=type(e).__name__,
                exc_info=True,
            )
            raise
        finally:
            if should_close:
                session.close()

    def _export_to_csv(self, records: list[LogRecord]) -> str:
        """
        Export log records to CSV format.

        Args:
            records: List of LogRecord objects

        Returns:
            CSV string content
        """
        if not records:
            return ""

        output = StringIO()
        writer = csv.writer(output)

        # Write header
        writer.writerow([
            "id",
            "logged_at",
            "org_id",
            "user_id",
            "source",
            "level",
            "log_type",
            "message",
            "correlation_id",
            "stack_trace",
            "metadata",
        ])

        # Write rows
        for record in records:
            writer.writerow([
                str(record.id),
                record.logged_at.isoformat(),
                record.org_id or "",
                record.user_id or "",
                record.source.value,
                record.level.value,
                record.log_type or "",
                record.message or "",
                record.correlation_id or "",
                record.stack_trace or "",
                json.dumps(record.metadata_json) if record.metadata_json else "",
            ])

        return output.getvalue()

    def _export_to_json(self, records: list[LogRecord]) -> str:
        """
        Export log records to JSON format.

        Args:
            records: List of LogRecord objects

        Returns:
            JSON string content
        """
        data = []

        for record in records:
            data.append({
                "id": str(record.id),
                "logged_at": record.logged_at.isoformat(),
                "org_id": record.org_id,
                "user_id": record.user_id,
                "source": record.source.value,
                "level": record.level.value,
                "log_type": record.log_type,
                "message": record.message,
                "correlation_id": record.correlation_id,
                "stack_trace": record.stack_trace,
                "metadata": record.metadata_json,
            })

        return json.dumps({
            "export_timestamp": datetime.utcnow().isoformat(),
            "record_count": len(data),
            "logs": data,
        }, indent=2)

    def export_summary(
        self,
        org_id: Optional[str] = None,
        period_hours: int = 24,
        format: ExportFormat = "json",
        session: Optional[Session] = None,
    ) -> str:
        """
        Export log summary statistics.

        Args:
            org_id: Filter by organization
            period_hours: Time period in hours
            format: Export format (csv or json)
            session: Database session

        Returns:
            String content of the export file
        """
        should_close = session is None
        if session is None:
            session = SessionLocal()

        try:
            start_time = datetime.utcnow() - timedelta(hours=period_hours)

            # Build query
            stmt = select(LogRecord).where(LogRecord.logged_at >= start_time)
            if org_id:
                stmt = stmt.where(LogRecord.org_id == org_id)

            records = session.execute(stmt).scalars().all()

            # Calculate summary statistics
            summary = {
                "period_hours": period_hours,
                "start_time": start_time.isoformat(),
                "end_time": datetime.utcnow().isoformat(),
                "total_logs": len(records),
                "by_source": {},
                "by_level": {},
                "by_type": {},
            }

            # Count by source
            for source in LogSource:
                count = sum(1 for r in records if r.source == source)
                if count > 0:
                    summary["by_source"][source.value] = count

            # Count by level
            for level in LogLevel:
                count = sum(1 for r in records if r.level == level)
                if count > 0:
                    summary["by_level"][level.value] = count

            # Count by type (top 10)
            type_counts = {}
            for record in records:
                if record.log_type:
                    type_counts[record.log_type] = type_counts.get(record.log_type, 0) + 1

            top_types = sorted(type_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            summary["by_type"] = dict(top_types)

            if format == "json":
                return json.dumps(summary, indent=2)
            elif format == "csv":
                # Simple CSV format for summary
                output = StringIO()
                writer = csv.writer(output)
                writer.writerow(["Metric", "Value"])
                writer.writerow(["Period (hours)", period_hours])
                writer.writerow(["Total Logs", summary["total_logs"]])
                writer.writerow([])
                writer.writerow(["Source", "Count"])
                for source, count in summary["by_source"].items():
                    writer.writerow([source, count])
                writer.writerow([])
                writer.writerow(["Level", "Count"])
                for level, count in summary["by_level"].items():
                    writer.writerow([level, count])
                writer.writerow([])
                writer.writerow(["Type", "Count"])
                for log_type, count in summary["by_type"].items():
                    writer.writerow([log_type, count])
                return output.getvalue()
            else:
                raise ValueError(f"Unsupported export format: {format}")

        finally:
            if should_close:
                session.close()


# Singleton instance
_exporter: Optional[LogExporter] = None


def get_log_exporter() -> LogExporter:
    """Get the log exporter singleton."""
    global _exporter
    if _exporter is None:
        _exporter = LogExporter()
    return _exporter
