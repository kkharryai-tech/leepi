"""
Date range filter implementation.

Provides filtering based on date/time fields.
"""

from datetime import datetime, timedelta
from typing import Any, Dict, Optional
from enum import Enum

from app.platform.logging import get_logger

logger = get_logger(__name__)


class DateField(str, Enum):
    """Common date fields in documents."""

    CREATED_AT = "created_at"
    UPDATED_AT = "updated_at"
    INDEXED_AT = "indexed_at"
    DOCUMENT_DATE = "document_date"


class DateRangeFilter:
    """
    Date range filter for documents.

    Filters documents based on a date field falling within a specified range.
    """

    def __init__(
        self,
        field: str = DateField.CREATED_AT,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        include_start: bool = True,
        include_end: bool = True,
    ):
        """
        Initialize date range filter.

        Args:
            field: Date field to filter on
            start_date: Start of date range (inclusive by default)
            end_date: End of date range (inclusive by default)
            include_start: Whether to include start date
            include_end: Whether to include end date
        """
        self.field = field if isinstance(field, str) else field.value
        self.start_date = start_date
        self.end_date = end_date
        self.include_start = include_start
        self.include_end = include_end

    @classmethod
    def last_n_days(
        cls,
        days: int,
        field: str = DateField.CREATED_AT,
    ) -> "DateRangeFilter":
        """
        Create filter for last N days.

        Args:
            days: Number of days to include
            field: Date field to filter on

        Returns:
            DateRangeFilter instance
        """
        end_date = datetime.utcnow()
        start_date = end_date - timedelta(days=days)
        return cls(
            field=field,
            start_date=start_date,
            end_date=end_date,
        )

    @classmethod
    def last_n_hours(
        cls,
        hours: int,
        field: str = DateField.CREATED_AT,
    ) -> "DateRangeFilter":
        """
        Create filter for last N hours.

        Args:
            hours: Number of hours to include
            field: Date field to filter on

        Returns:
            DateRangeFilter instance
        """
        end_date = datetime.utcnow()
        start_date = end_date - timedelta(hours=hours)
        return cls(
            field=field,
            start_date=start_date,
            end_date=end_date,
        )

    @classmethod
    def today(cls, field: str = DateField.CREATED_AT) -> "DateRangeFilter":
        """Create filter for today only."""
        now = datetime.utcnow()
        start_date = now.replace(hour=0, minute=0, second=0, microsecond=0)
        end_date = now
        return cls(field=field, start_date=start_date, end_date=end_date)

    @classmethod
    def this_week(cls, field: str = DateField.CREATED_AT) -> "DateRangeFilter":
        """Create filter for this week (Monday to now)."""
        now = datetime.utcnow()
        days_since_monday = now.weekday()
        start_date = (now - timedelta(days=days_since_monday)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        return cls(field=field, start_date=start_date, end_date=now)

    @classmethod
    def this_month(cls, field: str = DateField.CREATED_AT) -> "DateRangeFilter":
        """Create filter for this month."""
        now = datetime.utcnow()
        start_date = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        return cls(field=field, start_date=start_date, end_date=now)

    @classmethod
    def before(
        cls,
        date: datetime,
        field: str = DateField.CREATED_AT,
    ) -> "DateRangeFilter":
        """Create filter for dates before a specific date."""
        return cls(field=field, end_date=date, include_end=False)

    @classmethod
    def after(
        cls,
        date: datetime,
        field: str = DateField.CREATED_AT,
    ) -> "DateRangeFilter":
        """Create filter for dates after a specific date."""
        return cls(field=field, start_date=date, include_start=False)

    def matches(self, metadata: Dict[str, Any]) -> bool:
        """
        Check if metadata matches this date range filter.

        Args:
            metadata: Document metadata to check

        Returns:
            True if date field is within range
        """
        field_value = metadata.get(self.field)

        if field_value is None:
            return False

        # Parse date if it's a string
        if isinstance(field_value, str):
            try:
                field_value = datetime.fromisoformat(
                    field_value.replace("Z", "+00:00")
                )
            except ValueError:
                return False

        if not isinstance(field_value, datetime):
            return False

        # Check start bound
        if self.start_date:
            if self.include_start:
                if field_value < self.start_date:
                    return False
            else:
                if field_value <= self.start_date:
                    return False

        # Check end bound
        if self.end_date:
            if self.include_end:
                if field_value > self.end_date:
                    return False
            else:
                if field_value >= self.end_date:
                    return False

        return True

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "field": self.field,
            "start_date": self.start_date.isoformat() if self.start_date else None,
            "end_date": self.end_date.isoformat() if self.end_date else None,
            "include_start": self.include_start,
            "include_end": self.include_end,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DateRangeFilter":
        """Create from dictionary representation."""
        start_date = None
        end_date = None

        if data.get("start_date"):
            start_date = datetime.fromisoformat(data["start_date"])
        if data.get("end_date"):
            end_date = datetime.fromisoformat(data["end_date"])

        return cls(
            field=data.get("field", DateField.CREATED_AT),
            start_date=start_date,
            end_date=end_date,
            include_start=data.get("include_start", True),
            include_end=data.get("include_end", True),
        )

    def to_vector_store_filter(self) -> Dict[str, Any]:
        """
        Convert to vector store filter format.

        Returns a filter dictionary compatible with most vector stores.
        """
        filter_dict: Dict[str, Any] = {}

        if self.start_date:
            op = "$gte" if self.include_start else "$gt"
            filter_dict[self.field] = {op: self.start_date.isoformat()}

        if self.end_date:
            op = "$lte" if self.include_end else "$lt"
            if self.field in filter_dict:
                filter_dict[self.field][op] = self.end_date.isoformat()
            else:
                filter_dict[self.field] = {op: self.end_date.isoformat()}

        return filter_dict
