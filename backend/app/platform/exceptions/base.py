"""
Exception hierarchy for Leepi.ai.

Provides a structured exception system with error codes
for consistent error handling across the application.
"""

from typing import Optional, Dict, Any


class LeepiException(Exception):
    """
    Base exception for all Leepi.ai errors.

    All application exceptions should inherit from this class.

    Attributes:
        message: Human-readable error message
        code: Machine-readable error code
        status_code: HTTP status code (for API responses)
        details: Additional error context
    """

    def __init__(
        self,
        message: str,
        code: str = "INTERNAL_ERROR",
        status_code: int = 500,
        details: Optional[Dict[str, Any]] = None,
    ):
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details or {}
        super().__init__(message)

    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to dictionary for API response."""
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "details": self.details,
            }
        }


class NotFoundError(LeepiException):
    """Resource not found."""

    def __init__(
        self,
        resource: str,
        id: str,
        message: Optional[str] = None,
    ):
        self.resource = resource
        self.resource_id = id
        super().__init__(
            message=message or f"{resource} with id '{id}' not found",
            code="NOT_FOUND",
            status_code=404,
            details={"resource": resource, "id": id},
        )


class ValidationError(LeepiException):
    """Input validation failed."""

    def __init__(
        self,
        message: str,
        field: Optional[str] = None,
        errors: Optional[list] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        error_details = details or {}
        if field:
            error_details["field"] = field
        if errors:
            error_details["errors"] = errors

        super().__init__(
            message=message,
            code="VALIDATION_ERROR",
            status_code=422,
            details=error_details,
        )


class BadRequestError(LeepiException):
    """Bad request - general client error."""

    def __init__(
        self,
        message: str,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            code="BAD_REQUEST",
            status_code=400,
            details=details,
        )


class AuthenticationError(LeepiException):
    """Authentication failed."""

    def __init__(
        self,
        message: str = "Authentication required",
        reason: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        error_details = details or {}
        if reason:
            error_details["reason"] = reason

        super().__init__(
            message=message,
            code="AUTHENTICATION_ERROR",
            status_code=401,
            details=error_details,
        )


class AuthorizationError(LeepiException):
    """User not authorized for this action."""

    def __init__(
        self,
        message: str = "Permission denied",
        required_permission: Optional[str] = None,
        resource: Optional[str] = None,
    ):
        details = {}
        if required_permission:
            details["required_permission"] = required_permission
        if resource:
            details["resource"] = resource

        super().__init__(
            message=message,
            code="AUTHORIZATION_ERROR",
            status_code=403,
            details=details,
        )


class ConflictError(LeepiException):
    """Resource conflict (e.g., duplicate key)."""

    def __init__(
        self,
        message: str,
        resource: Optional[str] = None,
        conflict_field: Optional[str] = None,
    ):
        details = {}
        if resource:
            details["resource"] = resource
        if conflict_field:
            details["conflict_field"] = conflict_field

        super().__init__(
            message=message,
            code="CONFLICT",
            status_code=409,
            details=details,
        )


class RateLimitError(LeepiException):
    """Rate limit exceeded."""

    def __init__(
        self,
        message: str = "Rate limit exceeded",
        retry_after: Optional[int] = None,
        limit: Optional[str] = None,
    ):
        details: Dict[str, Any] = {}
        if retry_after:
            details["retry_after"] = retry_after
        if limit:
            details["limit"] = limit

        super().__init__(
            message=message,
            code="RATE_LIMIT_ERROR",
            status_code=429,
            details=details,
        )


class QuotaExceededError(LeepiException):
    """Usage quota exceeded."""

    def __init__(
        self,
        quota_type: str,
        current_usage: Optional[int] = None,
        limit: Optional[int] = None,
    ):
        details: Dict[str, Any] = {"quota_type": quota_type}
        if current_usage is not None:
            details["current_usage"] = current_usage
        if limit is not None:
            details["limit"] = limit

        super().__init__(
            message=f"{quota_type} quota exceeded",
            code="QUOTA_EXCEEDED",
            status_code=402,  # Payment Required
            details=details,
        )


class ExternalServiceError(LeepiException):
    """External service (LLM, vector store, etc.) error."""

    def __init__(
        self,
        service: str,
        message: str,
        original_error: Optional[Exception] = None,
    ):
        details = {"service": service}
        if original_error:
            details["original_error"] = str(original_error)

        super().__init__(
            message=f"{service} error: {message}",
            code="EXTERNAL_SERVICE_ERROR",
            status_code=502,  # Bad Gateway
            details=details,
        )


class ConfigurationError(LeepiException):
    """Application configuration error."""

    def __init__(
        self,
        message: str,
        setting: Optional[str] = None,
    ):
        details = {}
        if setting:
            details["setting"] = setting

        super().__init__(
            message=message,
            code="CONFIGURATION_ERROR",
            status_code=500,
            details=details,
        )


class TierLimitError(LeepiException):
    """Feature requires a higher subscription tier.

    Returned as 402 Payment Required so the frontend can show
    an upgrade nudge instead of a generic error.

    Attributes:
        required_tier: Tier needed to use this feature (e.g. "starter", "pro").
        feature: Machine-readable feature key (e.g. "vision_captioning").
    """

    def __init__(
        self,
        message: str,
        required_tier: str,
        feature: str,
    ):
        super().__init__(
            message=message,
            code="TIER_LIMIT",
            status_code=402,
            details={"required_tier": required_tier, "feature": feature},
        )


class ProcessingError(LeepiException):
    """Document processing error."""

    def __init__(
        self,
        message: str,
        document_id: Optional[str] = None,
        stage: Optional[str] = None,
    ):
        details = {}
        if document_id:
            details["document_id"] = document_id
        if stage:
            details["stage"] = stage

        super().__init__(
            message=message,
            code="PROCESSING_ERROR",
            status_code=500,
            details=details,
        )
