"""
Filter builder for composing search filters.

Provides a fluent interface for building complex search filters
from multiple filter types.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional, Union

from app.platform.logging import get_logger
from app.business.search.filters.metadata import (
    MetadataFilter,
    MetadataOperator,
)
from app.business.search.filters.date_range import DateRangeFilter
from app.business.search.schemas import SearchFilters

logger = get_logger(__name__)


class SearchFilter:
    """
    Composite search filter combining multiple filter types.

    Wraps metadata filters, date range filters, and other filter types
    into a unified filter that can be applied to search results.
    """

    def __init__(
        self,
        metadata_filter: Optional[MetadataFilter] = None,
        date_range_filter: Optional[DateRangeFilter] = None,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        file_types: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
    ):
        """
        Initialize composite search filter.

        Args:
            metadata_filter: Metadata-based filter
            date_range_filter: Date range filter
            document_ids: Specific document IDs to include
            collection_ids: Specific collection IDs to include
            file_types: File types to include
            tags: Tags to filter by
        """
        self.metadata_filter = metadata_filter
        self.date_range_filter = date_range_filter
        self.document_ids = document_ids
        self.collection_ids = collection_ids
        self.file_types = file_types
        self.tags = tags

    def matches(self, metadata: Dict[str, Any]) -> bool:
        """
        Check if metadata matches all filters.

        Args:
            metadata: Document metadata to check

        Returns:
            True if all filters match
        """
        # Check metadata filter
        if self.metadata_filter and not self.metadata_filter.matches(metadata):
            return False

        # Check date range filter
        if self.date_range_filter and not self.date_range_filter.matches(metadata):
            return False

        # Check document ID filter
        if self.document_ids:
            doc_id = metadata.get("document_id")
            if doc_id not in self.document_ids:
                return False

        # Check collection ID filter
        if self.collection_ids:
            collection_id = metadata.get("collection_id")
            if collection_id not in self.collection_ids:
                return False

        # Check file type filter
        if self.file_types:
            file_type = metadata.get("file_type") or metadata.get("document_type")
            if file_type not in self.file_types:
                return False

        # Check tags filter
        if self.tags:
            doc_tags = metadata.get("tags", [])
            if not isinstance(doc_tags, list):
                doc_tags = [doc_tags]
            if not any(tag in doc_tags for tag in self.tags):
                return False

        return True

    def to_vector_store_filter(self, org_id: str) -> Dict[str, Any]:
        """
        Convert to vector store filter format.

        Args:
            org_id: Organization ID to include in filter

        Returns:
            Filter dictionary for vector store
        """
        filter_dict: Dict[str, Any] = {"metadata.org_id": org_id}

        # Add metadata filter conditions
        if self.metadata_filter:
            filter_dict.update(self.metadata_filter.to_vector_store_filter())

        # Add date range filter conditions
        if self.date_range_filter:
            filter_dict.update(self.date_range_filter.to_vector_store_filter())

        # Add document ID filter
        if self.document_ids:
            filter_dict["metadata.document_id"] = {"$in": self.document_ids}

        # Add collection ID filter
        if self.collection_ids:
            filter_dict["metadata.collection_id"] = {"$in": self.collection_ids}

        # Add file type filter
        if self.file_types:
            filter_dict["metadata.file_type"] = {"$in": self.file_types}

        # Add tags filter (any match)
        # NOTE: tags are not stored in Qdrant metadata, only in PostgreSQL
        # This filter will be ignored for vector search, only applied to DB queries
        if self.tags:
            filter_dict["tags"] = {"$in": self.tags}

        return filter_dict

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "metadata_filter": (
                self.metadata_filter.to_dict() if self.metadata_filter else None
            ),
            "date_range_filter": (
                self.date_range_filter.to_dict() if self.date_range_filter else None
            ),
            "document_ids": self.document_ids,
            "collection_ids": self.collection_ids,
            "file_types": self.file_types,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SearchFilter":
        """Create from dictionary representation."""
        metadata_filter = None
        date_range_filter = None

        if data.get("metadata_filter"):
            metadata_filter = MetadataFilter.from_dict(data["metadata_filter"])
        if data.get("date_range_filter"):
            date_range_filter = DateRangeFilter.from_dict(data["date_range_filter"])

        return cls(
            metadata_filter=metadata_filter,
            date_range_filter=date_range_filter,
            document_ids=data.get("document_ids"),
            collection_ids=data.get("collection_ids"),
            file_types=data.get("file_types"),
            tags=data.get("tags"),
        )


class FilterBuilder:
    """
    Fluent builder for creating search filters.

    Provides a chainable API for constructing complex filters.
    """

    def __init__(self):
        """Initialize filter builder."""
        self._metadata_filter: Optional[MetadataFilter] = None
        self._date_range_filter: Optional[DateRangeFilter] = None
        self._document_ids: Optional[List[str]] = None
        self._collection_ids: Optional[List[str]] = None
        self._file_types: Optional[List[str]] = None
        self._tags: Optional[List[str]] = None

    def with_metadata(
        self,
        field: str,
        operator: MetadataOperator,
        value: Any,
    ) -> "FilterBuilder":
        """
        Add a metadata filter condition.

        Args:
            field: Metadata field name
            operator: Comparison operator
            value: Value to compare against

        Returns:
            Self for chaining
        """
        if self._metadata_filter is None:
            self._metadata_filter = MetadataFilter()
        self._metadata_filter.add_condition(field, operator, value)
        return self

    def where_equals(self, field: str, value: Any) -> "FilterBuilder":
        """Add an equals condition."""
        return self.with_metadata(field, MetadataOperator.EQUALS, value)

    def where_not_equals(self, field: str, value: Any) -> "FilterBuilder":
        """Add a not equals condition."""
        return self.with_metadata(field, MetadataOperator.NOT_EQUALS, value)

    def where_in(self, field: str, values: List[Any]) -> "FilterBuilder":
        """Add an 'in list' condition."""
        return self.with_metadata(field, MetadataOperator.IN, values)

    def where_contains(self, field: str, value: str) -> "FilterBuilder":
        """Add a contains condition."""
        return self.with_metadata(field, MetadataOperator.CONTAINS, value)

    def where_greater_than(self, field: str, value: Any) -> "FilterBuilder":
        """Add a greater than condition."""
        return self.with_metadata(field, MetadataOperator.GREATER_THAN, value)

    def where_less_than(self, field: str, value: Any) -> "FilterBuilder":
        """Add a less than condition."""
        return self.with_metadata(field, MetadataOperator.LESS_THAN, value)

    def with_date_range(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        field: str = "created_at",
    ) -> "FilterBuilder":
        """
        Add a date range filter.

        Args:
            start_date: Start of date range
            end_date: End of date range
            field: Date field to filter on

        Returns:
            Self for chaining
        """
        self._date_range_filter = DateRangeFilter(
            field=field,
            start_date=start_date,
            end_date=end_date,
        )
        return self

    def from_last_days(self, days: int, field: str = "created_at") -> "FilterBuilder":
        """Filter to last N days."""
        self._date_range_filter = DateRangeFilter.last_n_days(days, field)
        return self

    def from_today(self, field: str = "created_at") -> "FilterBuilder":
        """Filter to today only."""
        self._date_range_filter = DateRangeFilter.today(field)
        return self

    def from_this_week(self, field: str = "created_at") -> "FilterBuilder":
        """Filter to this week."""
        self._date_range_filter = DateRangeFilter.this_week(field)
        return self

    def from_this_month(self, field: str = "created_at") -> "FilterBuilder":
        """Filter to this month."""
        self._date_range_filter = DateRangeFilter.this_month(field)
        return self

    def in_documents(self, document_ids: List[str]) -> "FilterBuilder":
        """
        Filter to specific documents.

        Args:
            document_ids: List of document IDs to include

        Returns:
            Self for chaining
        """
        self._document_ids = document_ids
        return self

    def in_collections(self, collection_ids: List[str]) -> "FilterBuilder":
        """
        Filter to specific collections.

        Args:
            collection_ids: List of collection IDs to include

        Returns:
            Self for chaining
        """
        self._collection_ids = collection_ids
        return self

    def with_file_types(self, file_types: List[str]) -> "FilterBuilder":
        """
        Filter to specific file types.

        Args:
            file_types: List of file types (e.g., ['pdf', 'docx'])

        Returns:
            Self for chaining
        """
        self._file_types = file_types
        return self

    def with_tags(self, tags: List[str]) -> "FilterBuilder":
        """
        Filter to documents with specific tags.

        Args:
            tags: List of tags (any match)

        Returns:
            Self for chaining
        """
        self._tags = tags
        return self

    def build(self) -> SearchFilter:
        """
        Build the final search filter.

        Returns:
            Configured SearchFilter instance
        """
        return SearchFilter(
            metadata_filter=self._metadata_filter,
            date_range_filter=self._date_range_filter,
            document_ids=self._document_ids,
            collection_ids=self._collection_ids,
            file_types=self._file_types,
            tags=self._tags,
        )

    @classmethod
    def from_search_filters(cls, filters: SearchFilters) -> SearchFilter:
        """
        Create a SearchFilter from a SearchFilters schema.

        Args:
            filters: SearchFilters schema from request

        Returns:
            SearchFilter instance
        """
        builder = cls()

        if filters.file_types:
            builder.with_file_types(filters.file_types)

        if filters.tags:
            builder.with_tags(filters.tags)

        if filters.collections:
            builder.in_collections(filters.collections)

        if filters.date_from or filters.date_to:
            builder.with_date_range(
                start_date=filters.date_from,
                end_date=filters.date_to,
            )

        if filters.metadata:
            for field, value in filters.metadata.items():
                # Support operator dicts from metadata query filters:
                #   {"entities_organization": {"$in": ["TechCrunch", "Reuters"]}}
                # Plain values use equality:
                #   {"department": "engineering"}
                if isinstance(value, dict):
                    if "$in" in value:
                        builder.where_in(field, value["$in"])
                    elif "$gt" in value:
                        builder.where_greater_than(field, value["$gt"])
                    elif "$gte" in value:
                        builder.with_metadata(field, MetadataOperator.GREATER_THAN_OR_EQUAL, value["$gte"])
                    elif "$lt" in value:
                        builder.with_metadata(field, MetadataOperator.LESS_THAN, value["$lt"])
                    elif "$lte" in value:
                        builder.with_metadata(field, MetadataOperator.LESS_THAN_OR_EQUAL, value["$lte"])
                    elif "$ne" in value:
                        builder.where_not_equals(field, value["$ne"])
                    elif "$contains" in value:
                        builder.where_contains(field, value["$contains"])
                else:
                    builder.where_equals(field, value)

        # Entity-aware filters
        if filters.has_people is not None:
            builder.where_equals("has_people", filters.has_people)
        if filters.has_organizations is not None:
            builder.where_equals("has_organizations", filters.has_organizations)
        if filters.has_dates is not None:
            builder.where_equals("has_dates", filters.has_dates)
        if filters.has_money is not None:
            builder.where_equals("has_money", filters.has_money)
        if filters.has_locations is not None:
            builder.where_equals("has_locations", filters.has_locations)
        if filters.required_keywords:
            for kw in filters.required_keywords:
                builder.where_contains("meta_keywords", kw)

        return builder.build()
