"""
Pagination utilities.

Provides standardized pagination for API endpoints.
"""

from __future__ import annotations

from typing import TypeVar, Generic, List, Optional, Any
from dataclasses import dataclass

from pydantic import BaseModel, Field
from sqlalchemy.orm import Query

T = TypeVar("T")


class PaginationParams(BaseModel):
    """
    Pagination parameters for API requests.

    Usage as a FastAPI dependency:
        @app.get("/items")
        def list_items(pagination: PaginationParams = Depends()):
            ...
    """
    page: int = Field(default=1, ge=1, description="Page number (1-indexed)")
    per_page: int = Field(default=20, ge=1, le=100, description="Items per page")

    @property
    def offset(self) -> int:
        """Calculate offset for database query."""
        return (self.page - 1) * self.per_page

    @property
    def limit(self) -> int:
        """Alias for per_page."""
        return self.per_page


class PaginatedResponse(BaseModel, Generic[T]):
    """
    Standard paginated response structure.

    Includes items, pagination metadata, and navigation info.
    """
    items: List[Any]
    total: int
    page: int
    per_page: int
    pages: int
    has_next: bool
    has_prev: bool

    @classmethod
    def create(
        cls,
        items: List[Any],
        total: int,
        pagination: PaginationParams,
    ) -> "PaginatedResponse":
        """Create a paginated response from items and pagination params."""
        pages = (total + pagination.per_page - 1) // pagination.per_page if total > 0 else 1

        return cls(
            items=items,
            total=total,
            page=pagination.page,
            per_page=pagination.per_page,
            pages=pages,
            has_next=pagination.page < pages,
            has_prev=pagination.page > 1,
        )


def paginate(
    query: Query,
    pagination: PaginationParams,
) -> tuple[List[Any], int]:
    """
    Apply pagination to a SQLAlchemy query.

    Args:
        query: SQLAlchemy query
        pagination: Pagination parameters

    Returns:
        Tuple of (items, total_count)

    Usage:
        query = db.query(Document).filter(Document.org_id == org_id)
        items, total = paginate(query, pagination)
    """
    # Get total count
    total = query.count()

    # Apply pagination
    items = query.offset(pagination.offset).limit(pagination.limit).all()

    return items, total


def paginate_list(
    items: List[T],
    pagination: PaginationParams,
) -> tuple[List[T], int]:
    """
    Paginate an in-memory list.

    Args:
        items: List of items
        pagination: Pagination parameters

    Returns:
        Tuple of (paginated_items, total_count)
    """
    total = len(items)
    start = pagination.offset
    end = start + pagination.limit

    return items[start:end], total


@dataclass
class CursorPagination:
    """
    Cursor-based pagination for large datasets.

    More efficient for large datasets as it doesn't require COUNT.
    """
    cursor: Optional[str] = None
    limit: int = 20

    @property
    def has_more(self) -> bool:
        """Check if there are more results."""
        return self.cursor is not None


class CursorPaginatedResponse(BaseModel, Generic[T]):
    """Response structure for cursor-based pagination."""
    items: List[Any]
    next_cursor: Optional[str]
    has_more: bool

    @classmethod
    def create(
        cls,
        items: List[Any],
        limit: int,
        cursor_field: str = "id",
    ) -> "CursorPaginatedResponse":
        """Create a cursor-paginated response."""
        has_more = len(items) > limit

        if has_more:
            items = items[:limit]

        next_cursor = None
        if has_more and items:
            last_item = items[-1]
            next_cursor = str(getattr(last_item, cursor_field, None))

        return cls(
            items=items,
            next_cursor=next_cursor,
            has_more=has_more,
        )
