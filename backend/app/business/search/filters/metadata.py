"""
Metadata filter implementation.

Provides filtering based on document metadata fields.
"""

from typing import Any, Dict, List, Optional, Tuple
from enum import Enum

from app.platform.logging import get_logger

logger = get_logger(__name__)


class MetadataOperator(str, Enum):
    """Operators for metadata filtering."""

    EQUALS = "eq"
    NOT_EQUALS = "ne"
    GREATER_THAN = "gt"
    GREATER_THAN_OR_EQUAL = "gte"
    LESS_THAN = "lt"
    LESS_THAN_OR_EQUAL = "lte"
    IN = "in"
    NOT_IN = "nin"
    CONTAINS = "contains"
    NOT_CONTAINS = "not_contains"
    EXISTS = "exists"
    REGEX = "regex"


class MetadataCondition:
    """
    A single metadata filter condition.

    Represents a comparison like field == value or field in [values].
    """

    def __init__(
        self,
        field: str,
        operator: MetadataOperator,
        value: Any,
    ):
        """
        Initialize metadata condition.

        Args:
            field: Metadata field name
            operator: Comparison operator
            value: Value to compare against
        """
        self.field = field
        self.operator = operator
        self.value = value

    def matches(self, metadata: Dict[str, Any]) -> bool:
        """
        Check if metadata matches this condition.

        Args:
            metadata: Document metadata to check

        Returns:
            True if condition matches
        """
        field_value = metadata.get(self.field)

        if self.operator == MetadataOperator.EXISTS:
            return (self.field in metadata) == self.value

        if field_value is None:
            return False

        if self.operator == MetadataOperator.EQUALS:
            return field_value == self.value

        if self.operator == MetadataOperator.NOT_EQUALS:
            return field_value != self.value

        if self.operator == MetadataOperator.GREATER_THAN:
            return field_value > self.value

        if self.operator == MetadataOperator.GREATER_THAN_OR_EQUAL:
            return field_value >= self.value

        if self.operator == MetadataOperator.LESS_THAN:
            return field_value < self.value

        if self.operator == MetadataOperator.LESS_THAN_OR_EQUAL:
            return field_value <= self.value

        if self.operator == MetadataOperator.IN:
            return field_value in self.value

        if self.operator == MetadataOperator.NOT_IN:
            return field_value not in self.value

        if self.operator == MetadataOperator.CONTAINS:
            if isinstance(field_value, str):
                return self.value in field_value
            if isinstance(field_value, (list, tuple)):
                return self.value in field_value
            return False

        if self.operator == MetadataOperator.NOT_CONTAINS:
            if isinstance(field_value, str):
                return self.value not in field_value
            if isinstance(field_value, (list, tuple)):
                return self.value not in field_value
            return True

        if self.operator == MetadataOperator.REGEX:
            import re
            if isinstance(field_value, str):
                return bool(re.search(self.value, field_value))
            return False

        return False

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "field": self.field,
            "operator": self.operator.value,
            "value": self.value,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MetadataCondition":
        """Create from dictionary representation."""
        return cls(
            field=data["field"],
            operator=MetadataOperator(data["operator"]),
            value=data["value"],
        )


class MetadataFilter:
    """
    Metadata filter with multiple conditions.

    Supports AND/OR combinations of conditions.
    """

    def __init__(
        self,
        conditions: Optional[List[MetadataCondition]] = None,
        match_all: bool = True,
    ):
        """
        Initialize metadata filter.

        Args:
            conditions: List of conditions to apply
            match_all: If True, all conditions must match (AND).
                      If False, any condition can match (OR).
        """
        self.conditions = conditions or []
        self.match_all = match_all

    def add_condition(
        self,
        field: str,
        operator: MetadataOperator,
        value: Any,
    ) -> "MetadataFilter":
        """
        Add a condition to the filter.

        Args:
            field: Metadata field name
            operator: Comparison operator
            value: Value to compare against

        Returns:
            Self for chaining
        """
        self.conditions.append(
            MetadataCondition(field=field, operator=operator, value=value)
        )
        return self

    def equals(self, field: str, value: Any) -> "MetadataFilter":
        """Add an equals condition."""
        return self.add_condition(field, MetadataOperator.EQUALS, value)

    def not_equals(self, field: str, value: Any) -> "MetadataFilter":
        """Add a not equals condition."""
        return self.add_condition(field, MetadataOperator.NOT_EQUALS, value)

    def in_list(self, field: str, values: List[Any]) -> "MetadataFilter":
        """Add an 'in list' condition."""
        return self.add_condition(field, MetadataOperator.IN, values)

    def not_in_list(self, field: str, values: List[Any]) -> "MetadataFilter":
        """Add a 'not in list' condition."""
        return self.add_condition(field, MetadataOperator.NOT_IN, values)

    def contains(self, field: str, value: str) -> "MetadataFilter":
        """Add a contains condition."""
        return self.add_condition(field, MetadataOperator.CONTAINS, value)

    def exists(self, field: str, should_exist: bool = True) -> "MetadataFilter":
        """Add an exists condition."""
        return self.add_condition(field, MetadataOperator.EXISTS, should_exist)

    def greater_than(self, field: str, value: Any) -> "MetadataFilter":
        """Add a greater than condition."""
        return self.add_condition(field, MetadataOperator.GREATER_THAN, value)

    def less_than(self, field: str, value: Any) -> "MetadataFilter":
        """Add a less than condition."""
        return self.add_condition(field, MetadataOperator.LESS_THAN, value)

    def matches(self, metadata: Dict[str, Any]) -> bool:
        """
        Check if metadata matches this filter.

        Args:
            metadata: Document metadata to check

        Returns:
            True if filter matches
        """
        if not self.conditions:
            return True

        if self.match_all:
            return all(c.matches(metadata) for c in self.conditions)
        else:
            return any(c.matches(metadata) for c in self.conditions)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "conditions": [c.to_dict() for c in self.conditions],
            "match_all": self.match_all,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MetadataFilter":
        """Create from dictionary representation."""
        conditions = [
            MetadataCondition.from_dict(c)
            for c in data.get("conditions", [])
        ]
        return cls(
            conditions=conditions,
            match_all=data.get("match_all", True),
        )

    # --- Convenience builders for RAG metadata fields ---

    def children_only(self) -> "MetadataFilter":
        """Filter to only return child chunks (not parents)."""
        return self.equals("is_parent", False)

    def parents_only(self) -> "MetadataFilter":
        """Filter to only return parent chunks."""
        return self.equals("is_parent", True)

    def with_tags(self, tags: List[str]) -> "MetadataFilter":
        """Filter chunks whose document has any of these tags."""
        for tag in tags:
            self.add_condition("tags", MetadataOperator.CONTAINS, tag)
        return self

    def with_collections(self, collections: List[str]) -> "MetadataFilter":
        """Filter chunks whose document belongs to any of these collections."""
        for collection in collections:
            self.add_condition("collections", MetadataOperator.CONTAINS, collection)
        return self

    def with_chunk_types(self, chunk_types: List[str]) -> "MetadataFilter":
        """Filter by chunk type (text, table, code, etc.)."""
        return self.in_list("chunk_type", chunk_types)

    def with_page_range(self, start: int, end: int) -> "MetadataFilter":
        """Filter chunks within a page range."""
        self.add_condition("start_page", MetadataOperator.GREATER_THAN_OR_EQUAL, start)
        self.add_condition("end_page", MetadataOperator.LESS_THAN_OR_EQUAL, end)
        return self

    def with_entity_type(self, entity_type: str, value: Optional[str] = None) -> "MetadataFilter":
        """Filter chunks containing a specific entity type (and optionally value)."""
        field = f"entities_{entity_type}"
        if value:
            return self.add_condition(field, MetadataOperator.CONTAINS, value)
        return self.exists(field, True)

    def has_people(self) -> "MetadataFilter":
        """Filter chunks mentioning people."""
        return self.equals("has_people", True)

    def has_money(self) -> "MetadataFilter":
        """Filter chunks mentioning monetary amounts."""
        return self.equals("has_money", True)

    def has_dates(self) -> "MetadataFilter":
        """Filter chunks mentioning dates."""
        return self.equals("has_dates", True)

    def has_locations(self) -> "MetadataFilter":
        """Filter chunks mentioning locations."""
        return self.equals("has_locations", True)

    def with_keywords(self, keywords: List[str]) -> "MetadataFilter":
        """Filter chunks matching extracted keywords."""
        for kw in keywords:
            self.add_condition("meta_keywords", MetadataOperator.CONTAINS, kw)
        return self

    def to_vector_store_filter(self) -> Dict[str, Any]:
        """
        Convert to vector store filter format.

        Returns a filter dictionary compatible with most vector stores.
        Keys are prefixed with 'metadata.' because LangChain's QdrantVectorStore
        nests all user metadata under a 'metadata' key in the Qdrant payload.
        """
        if not self.conditions:
            return {}

        filter_dict: Dict[str, Any] = {}

        for condition in self.conditions:
            field = f"metadata.{condition.field}"
            op = condition.operator
            value = condition.value

            if op == MetadataOperator.EQUALS:
                filter_dict[field] = value
            elif op == MetadataOperator.NOT_EQUALS:
                filter_dict[field] = {"$ne": value}
            elif op == MetadataOperator.IN:
                filter_dict[field] = {"$in": value}
            elif op == MetadataOperator.NOT_IN:
                filter_dict[field] = {"$nin": value}
            elif op == MetadataOperator.GREATER_THAN:
                filter_dict[field] = {"$gt": value}
            elif op == MetadataOperator.GREATER_THAN_OR_EQUAL:
                filter_dict[field] = {"$gte": value}
            elif op == MetadataOperator.LESS_THAN:
                filter_dict[field] = {"$lt": value}
            elif op == MetadataOperator.LESS_THAN_OR_EQUAL:
                filter_dict[field] = {"$lte": value}
            elif op == MetadataOperator.EXISTS:
                filter_dict[field] = {"$exists": value}

        return filter_dict
