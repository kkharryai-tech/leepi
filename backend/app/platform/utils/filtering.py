"""
Filtering utilities.

Provides standardized filtering for API endpoints.
"""

from enum import Enum
from typing import Optional, List, Any, Dict, Type
from dataclasses import dataclass, field

from pydantic import BaseModel, Field
from sqlalchemy.orm import Query
from sqlalchemy import Column, desc, asc


class SortOrder(str, Enum):
    """Sort order options."""
    ASC = "asc"
    DESC = "desc"


class FilterParams(BaseModel):
    """
    Base filter parameters.

    Extend this class for specific filter implementations.
    """
    search: Optional[str] = Field(default=None, description="Search query")
    sort_by: Optional[str] = Field(default=None, description="Field to sort by")
    sort_order: SortOrder = Field(default=SortOrder.DESC, description="Sort order")

    # Common filters
    created_after: Optional[str] = Field(default=None, description="Filter by created_at after")
    created_before: Optional[str] = Field(default=None, description="Filter by created_at before")

    def get_sort_column(self, model: Type, default: str = "created_at") -> Column:
        """Get the column to sort by."""
        sort_field = self.sort_by or default
        return getattr(model, sort_field, getattr(model, default))


@dataclass
class FilterCondition:
    """A single filter condition."""
    field: str
    operator: str  # eq, ne, gt, gte, lt, lte, in, like, ilike
    value: Any


@dataclass
class FilterBuilder:
    """
    Builder for constructing filter queries.

    Usage:
        builder = FilterBuilder()
        builder.add("status", "eq", "active")
        builder.add("created_at", "gte", start_date)
        query = builder.apply(query, Model)
    """
    conditions: List[FilterCondition] = field(default_factory=list)

    def add(
        self,
        field_name: str,
        operator: str,
        value: Any,
    ) -> "FilterBuilder":
        """Add a filter condition."""
        if value is not None:
            self.conditions.append(
                FilterCondition(field=field_name, operator=operator, value=value)
            )
        return self

    def add_if(
        self,
        condition: bool,
        field_name: str,
        operator: str,
        value: Any,
    ) -> "FilterBuilder":
        """Add a filter condition if condition is True."""
        if condition:
            return self.add(field_name, operator, value)
        return self

    def apply(self, query: Query, model: Type) -> Query:
        """Apply all conditions to a query."""
        for condition in self.conditions:
            column = getattr(model, condition.field, None)
            if column is None:
                continue

            if condition.operator == "eq":
                query = query.filter(column == condition.value)
            elif condition.operator == "ne":
                query = query.filter(column != condition.value)
            elif condition.operator == "gt":
                query = query.filter(column > condition.value)
            elif condition.operator == "gte":
                query = query.filter(column >= condition.value)
            elif condition.operator == "lt":
                query = query.filter(column < condition.value)
            elif condition.operator == "lte":
                query = query.filter(column <= condition.value)
            elif condition.operator == "in":
                query = query.filter(column.in_(condition.value))
            elif condition.operator == "like":
                query = query.filter(column.like(f"%{condition.value}%"))
            elif condition.operator == "ilike":
                query = query.filter(column.ilike(f"%{condition.value}%"))

        return query


def build_filter_query(
    query: Query,
    model: Type,
    filters: Dict[str, Any],
    search_fields: Optional[List[str]] = None,
    sort_by: Optional[str] = None,
    sort_order: SortOrder = SortOrder.DESC,
) -> Query:
    """
    Build a filtered and sorted query.

    Args:
        query: Base SQLAlchemy query
        model: SQLAlchemy model class
        filters: Dictionary of field -> value filters
        search_fields: Fields to search in (for 'search' filter)
        sort_by: Field to sort by
        sort_order: Sort direction

    Returns:
        Filtered and sorted query
    """
    builder = FilterBuilder()

    # Handle search across multiple fields
    search_value = filters.pop("search", None)
    if search_value and search_fields:
        from sqlalchemy import or_
        search_conditions = []
        for field_name in search_fields:
            column = getattr(model, field_name, None)
            if column is not None:
                search_conditions.append(column.ilike(f"%{search_value}%"))
        if search_conditions:
            query = query.filter(or_(*search_conditions))

    # Apply other filters
    for field_name, value in filters.items():
        if value is not None:
            # Handle special operators in field name
            if "__" in field_name:
                field, op = field_name.rsplit("__", 1)
                builder.add(field, op, value)
            else:
                builder.add(field_name, "eq", value)

    query = builder.apply(query, model)

    # Apply sorting
    if sort_by:
        column = getattr(model, sort_by, None)
        if column is not None:
            if sort_order == SortOrder.DESC:
                query = query.order_by(desc(column))
            else:
                query = query.order_by(asc(column))

    return query
