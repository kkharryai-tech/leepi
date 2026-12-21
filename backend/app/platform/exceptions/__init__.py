"""Exceptions module for Leepi.ai."""

from app.platform.exceptions.base import (
    LeepiException,
    NotFoundError,
    ValidationError,
    AuthenticationError,
    AuthorizationError,
    RateLimitError,
    QuotaExceededError,
    ExternalServiceError,
    ConflictError,
    BadRequestError,
    ConfigurationError,
    ProcessingError,
)

__all__ = [
    "LeepiException",
    "NotFoundError",
    "ValidationError",
    "AuthenticationError",
    "AuthorizationError",
    "RateLimitError",
    "QuotaExceededError",
    "ExternalServiceError",
    "ConflictError",
    "BadRequestError",
    "ConfigurationError",
    "ProcessingError",
]
