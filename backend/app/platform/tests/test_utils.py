"""
Tests for utils module.
"""

import pytest
from unittest.mock import MagicMock


class TestPaginationParams:
    """Tests for PaginationParams."""

    def test_default_values(self):
        """Test default pagination values."""
        from app.platform.utils.pagination import PaginationParams

        params = PaginationParams()

        assert params.page == 1
        assert params.per_page == 20

    def test_custom_values(self):
        """Test custom pagination values."""
        from app.platform.utils.pagination import PaginationParams

        params = PaginationParams(page=3, per_page=50)

        assert params.page == 3
        assert params.per_page == 50

    def test_offset_calculation(self):
        """Test offset property calculation."""
        from app.platform.utils.pagination import PaginationParams

        params = PaginationParams(page=3, per_page=20)

        # Offset should be (page - 1) * per_page
        assert params.offset == 40

    def test_offset_first_page(self):
        """Test offset on first page."""
        from app.platform.utils.pagination import PaginationParams

        params = PaginationParams(page=1, per_page=10)

        assert params.offset == 0

    def test_limit_property(self):
        """Test limit property is alias for per_page."""
        from app.platform.utils.pagination import PaginationParams

        params = PaginationParams(per_page=25)

        assert params.limit == 25
        assert params.limit == params.per_page


class TestPaginatedResponse:
    """Tests for PaginatedResponse."""

    def test_response_creation_via_create(self):
        """Test creating a paginated response via create method."""
        from app.platform.utils.pagination import PaginatedResponse, PaginationParams

        pagination = PaginationParams(page=1, per_page=3)
        response = PaginatedResponse.create(
            items=["item1", "item2", "item3"],
            total=100,
            pagination=pagination,
        )

        assert len(response.items) == 3
        assert response.total == 100
        assert response.page == 1
        assert response.per_page == 3

    def test_pages_calculation(self):
        """Test pages calculation."""
        from app.platform.utils.pagination import PaginatedResponse, PaginationParams

        pagination = PaginationParams(page=1, per_page=20)
        response = PaginatedResponse.create(
            items=[],
            total=100,
            pagination=pagination,
        )

        assert response.pages == 5

    def test_pages_remainder(self):
        """Test pages with remainder."""
        from app.platform.utils.pagination import PaginatedResponse, PaginationParams

        pagination = PaginationParams(page=1, per_page=20)
        response = PaginatedResponse.create(
            items=[],
            total=105,
            pagination=pagination,
        )

        # Should round up
        assert response.pages == 6

    def test_has_next(self):
        """Test has_next property."""
        from app.platform.utils.pagination import PaginatedResponse, PaginationParams

        # Has more pages
        pagination1 = PaginationParams(page=1, per_page=20)
        response1 = PaginatedResponse.create(
            items=[],
            total=100,
            pagination=pagination1,
        )
        assert response1.has_next is True

        # Last page
        pagination2 = PaginationParams(page=5, per_page=20)
        response2 = PaginatedResponse.create(
            items=[],
            total=100,
            pagination=pagination2,
        )
        assert response2.has_next is False

    def test_has_prev(self):
        """Test has_prev property."""
        from app.platform.utils.pagination import PaginatedResponse, PaginationParams

        # First page
        pagination1 = PaginationParams(page=1, per_page=20)
        response1 = PaginatedResponse.create(
            items=[],
            total=100,
            pagination=pagination1,
        )
        assert response1.has_prev is False

        # Not first page
        pagination2 = PaginationParams(page=3, per_page=20)
        response2 = PaginatedResponse.create(
            items=[],
            total=100,
            pagination=pagination2,
        )
        assert response2.has_prev is True


class TestPaginateList:
    """Tests for paginate_list function."""

    def test_paginate_list(self):
        """Test paginating an in-memory list."""
        from app.platform.utils.pagination import paginate_list, PaginationParams

        items = list(range(100))
        pagination = PaginationParams(page=2, per_page=10)

        paginated, total = paginate_list(items, pagination)

        assert total == 100
        assert len(paginated) == 10
        assert paginated[0] == 10  # First item on page 2
        assert paginated[-1] == 19


class TestFilterParams:
    """Tests for FilterParams."""

    def test_default_values(self):
        """Test default filter values."""
        from app.platform.utils.filtering import FilterParams, SortOrder

        params = FilterParams()

        assert params.search is None
        assert params.sort_by is None
        assert params.sort_order == SortOrder.DESC

    def test_custom_values(self):
        """Test custom filter values."""
        from app.platform.utils.filtering import FilterParams, SortOrder

        params = FilterParams(
            search="test query",
            sort_by="created_at",
            sort_order=SortOrder.ASC,
        )

        assert params.search == "test query"
        assert params.sort_by == "created_at"
        assert params.sort_order == SortOrder.ASC


class TestFilterBuilder:
    """Tests for FilterBuilder."""

    def test_add_condition(self):
        """Test adding filter conditions."""
        from app.platform.utils.filtering import FilterBuilder

        builder = FilterBuilder()
        builder.add("status", "eq", "active")
        builder.add("count", "gt", 10)

        assert len(builder.conditions) == 2

    def test_add_if_condition(self):
        """Test conditional filter addition."""
        from app.platform.utils.filtering import FilterBuilder

        builder = FilterBuilder()
        builder.add_if(True, "status", "eq", "active")
        builder.add_if(False, "name", "eq", "test")

        assert len(builder.conditions) == 1

    def test_add_ignores_none(self):
        """Test that None values are ignored."""
        from app.platform.utils.filtering import FilterBuilder

        builder = FilterBuilder()
        builder.add("status", "eq", None)
        builder.add("name", "eq", "test")

        assert len(builder.conditions) == 1


class TestAPIResponse:
    """Tests for APIResponse."""

    def test_success_response(self):
        """Test creating a success response."""
        from app.platform.utils.responses import APIResponse

        response = APIResponse.ok(data={"key": "value"})

        assert response.success is True
        assert response.data == {"key": "value"}

    def test_error_response_method(self):
        """Test creating an error response via class method."""
        from app.platform.utils.responses import APIResponse

        response = APIResponse.error(message="Something went wrong")

        assert response.success is False
        assert response.message == "Something went wrong"

    def test_response_with_message(self):
        """Test response with message."""
        from app.platform.utils.responses import APIResponse

        response = APIResponse.ok(
            data={"items": [1, 2, 3]},
            message="Success",
        )

        assert response.success is True
        assert response.data == {"items": [1, 2, 3]}
        assert response.message == "Success"

    def test_timestamp_included(self):
        """Test that timestamp is included."""
        from app.platform.utils.responses import APIResponse

        response = APIResponse.ok()

        assert response.timestamp is not None


class TestErrorResponse:
    """Tests for ErrorResponse."""

    def test_error_response_from_exception(self):
        """Test creating an error response from exception."""
        from app.platform.utils.responses import ErrorResponse

        response = ErrorResponse.from_exception(
            code="VALIDATION_ERROR",
            message="Invalid input",
            details={"field": "email", "reason": "invalid format"},
        )

        assert response.success is False
        assert response.error["code"] == "VALIDATION_ERROR"
        assert response.error["message"] == "Invalid input"
        assert response.error["details"]["field"] == "email"

    def test_error_response_minimal(self):
        """Test error response with minimal info."""
        from app.platform.utils.responses import ErrorResponse

        response = ErrorResponse.from_exception(
            code="INTERNAL_ERROR",
            message="An error occurred",
        )

        assert response.error["code"] == "INTERNAL_ERROR"
        assert response.error["details"] == {}

    def test_validation_error(self):
        """Test validation error response."""
        from app.platform.utils.responses import ErrorResponse

        response = ErrorResponse.validation_error(
            errors=[
                {"field": "email", "message": "Invalid format"},
                {"field": "name", "message": "Required"},
            ]
        )

        assert response.error["code"] == "VALIDATION_ERROR"
        assert len(response.error["details"]["errors"]) == 2


class TestResponseHelpers:
    """Tests for response helper functions."""

    def test_success_helper(self):
        """Test success response helper."""
        from app.platform.utils.responses import success_response

        response = success_response(data={"result": "ok"})

        assert response.success is True
        assert response.data == {"result": "ok"}

    def test_error_helper(self):
        """Test error response helper."""
        from app.platform.utils.responses import error_response

        response = error_response(
            code="NOT_FOUND",
            message="Resource not found",
        )

        assert response.error["code"] == "NOT_FOUND"
        assert response.error["message"] == "Resource not found"


class TestSuccessResponse:
    """Tests for SuccessResponse."""

    def test_default_message(self):
        """Test default success message."""
        from app.platform.utils.responses import SuccessResponse

        response = SuccessResponse()

        assert response.success is True
        assert response.message == "Operation completed successfully"

    def test_custom_message(self):
        """Test custom success message."""
        from app.platform.utils.responses import SuccessResponse

        response = SuccessResponse.create(message="Item created")

        assert response.message == "Item created"


class TestListResponse:
    """Tests for ListResponse."""

    def test_create_list_response(self):
        """Test creating a list response."""
        from app.platform.utils.responses import ListResponse

        items = [1, 2, 3, 4, 5]
        response = ListResponse.create(items)

        assert response.items == items
        assert response.count == 5


class TestBulkOperationResponse:
    """Tests for BulkOperationResponse."""

    def test_successful_bulk_operation(self):
        """Test successful bulk operation response."""
        from app.platform.utils.responses import BulkOperationResponse

        response = BulkOperationResponse.create(processed=10)

        assert response.success is True
        assert response.processed == 10
        assert response.failed == 0

    def test_partial_failure_bulk_operation(self):
        """Test partial failure bulk operation response."""
        from app.platform.utils.responses import BulkOperationResponse

        response = BulkOperationResponse.create(
            processed=8,
            failed=2,
            errors=[
                {"id": "1", "error": "Invalid"},
                {"id": "2", "error": "Not found"},
            ]
        )

        assert response.success is False
        assert response.processed == 8
        assert response.failed == 2
        assert len(response.errors) == 2
