"""
JSON exporter for analytics data.

Exports analytics data to JSON format with optional metadata.
"""

import json
from datetime import datetime
from typing import List, Any, Optional, Dict


class JSONExporter:
    """
    Exports analytics data to JSON format.

    Supports exporting usage events, aggregates, and cost breakdowns
    with optional pretty printing and metadata wrappers.
    """

    def __init__(self, pretty: bool = False, date_format: str = "iso"):
        """
        Initialize the JSON exporter.

        Args:
            pretty: Whether to pretty print the JSON output
            date_format: Format for datetime values ('iso' or strftime format)
        """
        self.pretty = pretty
        self.date_format = date_format

    def _format_datetime(self, dt: datetime) -> str:
        """Format a datetime value for JSON."""
        if self.date_format == "iso":
            return dt.isoformat()
        return dt.strftime(self.date_format)

    def _serialize_value(self, value: Any) -> Any:
        """Serialize a value for JSON output."""
        if value is None:
            return None
        if isinstance(value, datetime):
            return self._format_datetime(value)
        if isinstance(value, dict):
            return {k: self._serialize_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._serialize_value(v) for v in value]
        return value

    def _object_to_dict(self, obj: Any) -> Dict[str, Any]:
        """Convert an object to a dictionary."""
        if hasattr(obj, "__dict__"):
            # For regular objects, try to get relevant attributes
            attrs = {}
            for key in dir(obj):
                if not key.startswith("_") and not callable(getattr(obj, key)):
                    try:
                        value = getattr(obj, key)
                        # Skip SQLAlchemy internal attributes
                        if key not in ("metadata", "registry"):
                            attrs[key] = self._serialize_value(value)
                    except Exception:
                        pass
            return attrs
        return {"value": str(obj)}

    def _to_json(self, data: Any) -> str:
        """Convert data to JSON string."""
        if self.pretty:
            return json.dumps(data, indent=2, default=str)
        return json.dumps(data, default=str)

    def export_events(self, events: List[Any]) -> str:
        """
        Export usage events to JSON string.

        Args:
            events: List of UsageEvent objects

        Returns:
            JSON formatted string
        """
        data = []
        for event in events:
            event_dict = {
                "id": getattr(event, "id", None),
                "organization_id": getattr(event, "organization_id", None),
                "user_id": getattr(event, "user_id", None),
                "event_type": getattr(event, "event_type", None),
                "tokens_used": getattr(event, "tokens_used", 0),
                "storage_bytes": getattr(event, "storage_bytes", 0),
                "estimated_cost_usd": getattr(event, "estimated_cost_usd", 0.0),
                "event_timestamp": self._serialize_value(
                    getattr(event, "event_timestamp", None)
                ),
                "metadata": getattr(event, "metadata_json", {}),
            }
            data.append(event_dict)

        return self._to_json(data)

    def export_aggregates(self, aggregates: List[Any]) -> str:
        """
        Export usage aggregates to JSON string.

        Args:
            aggregates: List of UsageAggregate objects

        Returns:
            JSON formatted string
        """
        data = []
        for agg in aggregates:
            agg_dict = {
                "id": getattr(agg, "id", None),
                "organization_id": getattr(agg, "organization_id", None),
                "period_type": getattr(agg, "period_type", None),
                "period_start": self._serialize_value(
                    getattr(agg, "period_start", None)
                ),
                "period_end": self._serialize_value(getattr(agg, "period_end", None)),
                "total_events": getattr(agg, "total_events", 0),
                "total_tokens_used": getattr(agg, "total_tokens_used", 0),
                "total_storage_bytes": getattr(agg, "total_storage_bytes", 0),
                "total_cost_usd": getattr(agg, "total_cost_usd", 0.0),
                "unique_users": getattr(agg, "unique_users", 0),
                "event_counts": getattr(agg, "event_counts", {}),
            }
            data.append(agg_dict)

        return self._to_json(data)

    def export_cost_breakdowns(self, breakdowns: List[Any]) -> str:
        """
        Export cost breakdowns to JSON string.

        Args:
            breakdowns: List of CostBreakdown objects

        Returns:
            JSON formatted string
        """
        data = []
        for breakdown in breakdowns:
            breakdown_dict = {
                "id": getattr(breakdown, "id", None),
                "organization_id": getattr(breakdown, "organization_id", None),
                "period_type": getattr(breakdown, "period_type", None),
                "period_start": self._serialize_value(
                    getattr(breakdown, "period_start", None)
                ),
                "llm_cost_usd": getattr(breakdown, "llm_cost_usd", 0.0),
                "embedding_cost_usd": getattr(breakdown, "embedding_cost_usd", 0.0),
                "storage_cost_usd": getattr(breakdown, "storage_cost_usd", 0.0),
                "total_cost_usd": getattr(breakdown, "total_cost_usd", 0.0),
                "cost_by_model": getattr(breakdown, "cost_by_model", {}),
            }
            data.append(breakdown_dict)

        return self._to_json(data)

    def export_events_with_metadata(
        self,
        events: List[Any],
        org_id: str,
        export_timestamp: datetime,
        custom_fields: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Export usage events with metadata wrapper.

        Args:
            events: List of UsageEvent objects
            org_id: Organization ID
            export_timestamp: Timestamp of the export
            custom_fields: Optional custom metadata fields

        Returns:
            JSON formatted string with metadata and data sections
        """
        data = []
        for event in events:
            event_dict = {
                "id": getattr(event, "id", None),
                "organization_id": getattr(event, "organization_id", None),
                "user_id": getattr(event, "user_id", None),
                "event_type": getattr(event, "event_type", None),
                "tokens_used": getattr(event, "tokens_used", 0),
                "storage_bytes": getattr(event, "storage_bytes", 0),
                "estimated_cost_usd": getattr(event, "estimated_cost_usd", 0.0),
                "event_timestamp": self._serialize_value(
                    getattr(event, "event_timestamp", None)
                ),
                "metadata": getattr(event, "metadata_json", {}),
            }
            data.append(event_dict)

        metadata = {
            "org_id": org_id,
            "export_timestamp": self._format_datetime(export_timestamp),
            "record_count": len(events),
        }

        if custom_fields:
            metadata.update(custom_fields)

        result = {
            "metadata": metadata,
            "data": data,
        }

        return self._to_json(result)
