"""
Tests for exceptions module.
"""

import pytest


class TestLeepiException:
    """Tests for LeepiException base class."""

    def test_exception_creation(self):
        """Test creating a base exception."""
        from app.platform.exceptions import LeepiException

        exc = LeepiException("Something went wrong")

        assert str(exc) == "Something went wrong"
        assert exc.message == "Something went wrong"
        assert exc.code == "INTERNAL_ERROR"

    def test_exception_with_code(self):
        """Test creating exception with custom code."""
        from app.platform.exceptions import LeepiException

        exc = LeepiException("Error occurred", code="CUSTOM_ERROR")

        assert exc.code == "CUSTOM_ERROR"


class TestNotFoundError:
    """Tests for NotFoundError."""

    def test_not_found_error(self):
        """Test NotFoundError creation."""
        from app.platform.exceptions import NotFoundError

        exc = NotFoundError("Document", "doc-123")

        assert "Document" in str(exc)
        assert "doc-123" in str(exc)
        assert exc.code == "NOT_FOUND"

    def test_not_found_resource_types(self):
        """Test various resource types."""
        from app.platform.exceptions import NotFoundError

        user_exc = NotFoundError("User", "user-456")
        assert "User" in str(user_exc)

        session_exc = NotFoundError("Session", "sess-789")
        assert "Session" in str(session_exc)


class TestValidationError:
    """Tests for ValidationError."""

    def test_validation_error(self):
        """Test ValidationError creation."""
        from app.platform.exceptions import ValidationError

        exc = ValidationError("Invalid email format")

        assert "Invalid email format" in str(exc)
        assert exc.code == "VALIDATION_ERROR"

    def test_validation_error_details(self):
        """Test ValidationError with detailed message."""
        from app.platform.exceptions import ValidationError

        exc = ValidationError("Field 'name' is required and cannot be empty")

        assert "name" in str(exc)
        assert "required" in str(exc)


class TestAuthenticationError:
    """Tests for AuthenticationError."""

    def test_authentication_error_default(self):
        """Test AuthenticationError with default message."""
        from app.platform.exceptions import AuthenticationError

        exc = AuthenticationError()

        assert "Authentication required" in str(exc)
        assert exc.code == "AUTHENTICATION_ERROR"

    def test_authentication_error_custom(self):
        """Test AuthenticationError with custom message."""
        from app.platform.exceptions import AuthenticationError

        exc = AuthenticationError("Invalid token")

        assert "Invalid token" in str(exc)


class TestAuthorizationError:
    """Tests for AuthorizationError."""

    def test_authorization_error_default(self):
        """Test AuthorizationError with default message."""
        from app.platform.exceptions import AuthorizationError

        exc = AuthorizationError()

        assert "Permission denied" in str(exc)
        assert exc.code == "AUTHORIZATION_ERROR"

    def test_authorization_error_custom(self):
        """Test AuthorizationError with custom message."""
        from app.platform.exceptions import AuthorizationError

        exc = AuthorizationError("Admin access required")

        assert "Admin access required" in str(exc)


class TestRateLimitError:
    """Tests for RateLimitError."""

    def test_rate_limit_error_default(self):
        """Test RateLimitError with default message."""
        from app.platform.exceptions import RateLimitError

        exc = RateLimitError()

        assert "Rate limit exceeded" in str(exc)
        assert exc.code == "RATE_LIMIT_ERROR"

    def test_rate_limit_error_custom(self):
        """Test RateLimitError with custom message."""
        from app.platform.exceptions import RateLimitError

        exc = RateLimitError("Too many requests. Try again in 60 seconds.")

        assert "60 seconds" in str(exc)


class TestQuotaExceededError:
    """Tests for QuotaExceededError."""

    def test_quota_exceeded_error(self):
        """Test QuotaExceededError creation."""
        from app.platform.exceptions import QuotaExceededError

        exc = QuotaExceededError("queries")

        assert "queries" in str(exc)
        assert "quota exceeded" in str(exc).lower()
        assert exc.code == "QUOTA_EXCEEDED"

    def test_quota_types(self):
        """Test various quota types."""
        from app.platform.exceptions import QuotaExceededError

        queries_exc = QuotaExceededError("queries")
        assert "queries" in str(queries_exc)

        storage_exc = QuotaExceededError("storage")
        assert "storage" in str(storage_exc)

        documents_exc = QuotaExceededError("documents")
        assert "documents" in str(documents_exc)


class TestExternalServiceError:
    """Tests for ExternalServiceError."""

    def test_external_service_error(self):
        """Test ExternalServiceError creation."""
        from app.platform.exceptions import ExternalServiceError

        exc = ExternalServiceError("Groq", "Connection refused")

        assert "Groq" in str(exc)
        assert "Connection refused" in str(exc)
        assert exc.code == "EXTERNAL_SERVICE_ERROR"

    def test_various_services(self):
        """Test errors from various services."""
        from app.platform.exceptions import ExternalServiceError

        groq_exc = ExternalServiceError("Groq", "Model not found")
        assert "Groq" in str(groq_exc)

        qdrant_exc = ExternalServiceError("Qdrant", "Collection not found")
        assert "Qdrant" in str(qdrant_exc)

        redis_exc = ExternalServiceError("Redis", "Connection timeout")
        assert "Redis" in str(redis_exc)


class TestExceptionInheritance:
    """Tests for exception inheritance."""

    def test_all_exceptions_inherit_base(self):
        """Test all exceptions inherit from LeepiException."""
        from app.platform.exceptions import (
            LeepiException,
            NotFoundError,
            ValidationError,
            AuthenticationError,
            AuthorizationError,
            RateLimitError,
            QuotaExceededError,
            ExternalServiceError,
        )

        assert issubclass(NotFoundError, LeepiException)
        assert issubclass(ValidationError, LeepiException)
        assert issubclass(AuthenticationError, LeepiException)
        assert issubclass(AuthorizationError, LeepiException)
        assert issubclass(RateLimitError, LeepiException)
        assert issubclass(QuotaExceededError, LeepiException)
        assert issubclass(ExternalServiceError, LeepiException)

    def test_exceptions_catchable_as_base(self):
        """Test exceptions can be caught as base type."""
        from app.platform.exceptions import (
            LeepiException,
            NotFoundError,
        )

        try:
            raise NotFoundError("User", "123")
        except LeepiException as e:
            assert e.code == "NOT_FOUND"
