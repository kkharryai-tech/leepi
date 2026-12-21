"""
API response utilities.

Provides standardized response schemas for API endpoints.
"""

from typing import TypeVar, Generic, Optional, Any, Dict, List
from datetime import datetime

from pydantic import BaseModel, Field

T = TypeVar("T")


class APIResponse(BaseModel, Generic[T]):
    """
    Standard API response wrapper.

    Provides a consistent structure for all API responses.
    """
    success: bool = True
    data: Optional[Any] = None
    message: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    @classmethod
    def ok(
        cls,
        data: Any = None,
        message: Optional[str] = None,
    ) -> "APIResponse":
        """Create a successful response."""
        return cls(success=True, data=data, message=message)

    @classmethod
    def error(
        cls,
        message: str,
        data: Any = None,
    ) -> "APIResponse":
        """Create an error response."""
        return cls(success=False, data=data, message=message)


class SuccessResponse(BaseModel):
    """Simple success response."""
    success: bool = True
    message: str = "Operation completed successfully"

    @classmethod
    def create(cls, message: str = "Operation completed successfully") -> "SuccessResponse":
        return cls(message=message)


class ErrorResponse(BaseModel):
    """
    Standard error response structure.

    Used for consistent error handling across the API.
    """
    success: bool = False
    error: Dict[str, Any]
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    @classmethod
    def from_exception(
        cls,
        code: str,
        message: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> "ErrorResponse":
        """Create an error response from exception details."""
        return cls(
            error={
                "code": code,
                "message": message,
                "details": details or {},
            }
        )

    @classmethod
    def validation_error(
        cls,
        errors: List[Dict[str, Any]],
    ) -> "ErrorResponse":
        """Create a validation error response."""
        return cls(
            error={
                "code": "VALIDATION_ERROR",
                "message": "Validation failed",
                "details": {"errors": errors},
            }
        )


class ListResponse(BaseModel, Generic[T]):
    """Response for list endpoints without pagination."""
    items: List[Any]
    count: int

    @classmethod
    def create(cls, items: List[Any]) -> "ListResponse":
        return cls(items=items, count=len(items))


class CreatedResponse(BaseModel):
    """Response for resource creation."""
    success: bool = True
    id: str
    message: str = "Resource created successfully"


class DeletedResponse(BaseModel):
    """Response for resource deletion."""
    success: bool = True
    id: str
    message: str = "Resource deleted successfully"


class BulkOperationResponse(BaseModel):
    """Response for bulk operations."""
    success: bool = True
    processed: int
    failed: int
    errors: List[Dict[str, Any]] = Field(default_factory=list)

    @classmethod
    def create(
        cls,
        processed: int,
        failed: int = 0,
        errors: Optional[List[Dict[str, Any]]] = None,
    ) -> "BulkOperationResponse":
        return cls(
            processed=processed,
            failed=failed,
            errors=errors or [],
            success=failed == 0,
        )


# Helper functions for creating responses

def success_response(
    data: Any = None,
    message: Optional[str] = None,
) -> APIResponse:
    """Create a successful API response."""
    return APIResponse.ok(data=data, message=message)


def error_response(
    code: str,
    message: str,
    details: Optional[Dict[str, Any]] = None,
) -> ErrorResponse:
    """Create an error response."""
    return ErrorResponse.from_exception(code=code, message=message, details=details)
