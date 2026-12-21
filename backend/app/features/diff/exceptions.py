"""
Custom exceptions for the Diff module.
"""

from typing import Optional, Dict, Any


class DiffError(Exception):
    """Base exception for diff operations."""

    def __init__(
        self,
        message: str,
        code: str = "DIFF_ERROR",
        details: Optional[Dict[str, Any]] = None,
    ):
        self.message = message
        self.code = code
        self.details = details or {}
        super().__init__(message)


class DiffNotFoundError(DiffError):
    """Raised when a diff result is not found."""

    def __init__(self, diff_id: str):
        super().__init__(
            message=f"Diff not found: {diff_id}",
            code="DIFF_NOT_FOUND",
            details={"diff_id": diff_id},
        )


class DocumentNotFoundError(DiffError):
    """Raised when a document for diff is not found."""

    def __init__(self, document_id: str):
        super().__init__(
            message=f"Document not found: {document_id}",
            code="DOCUMENT_NOT_FOUND",
            details={"document_id": document_id},
        )


class VersionNotFoundError(DiffError):
    """Raised when a document version is not found."""

    def __init__(self, document_id: str, version: int):
        super().__init__(
            message=f"Version {version} not found for document: {document_id}",
            code="VERSION_NOT_FOUND",
            details={"document_id": document_id, "version": version},
        )


class BinaryContentError(DiffError):
    """Raised when trying to diff binary content."""

    def __init__(self, message: str = "Cannot diff binary content"):
        super().__init__(
            message=message,
            code="BINARY_CONTENT",
        )


class DiffSizeExceededError(DiffError):
    """Raised when content exceeds maximum size for diff."""

    def __init__(self, size: int, max_size: int):
        super().__init__(
            message=f"Content size {size} exceeds maximum {max_size}",
            code="SIZE_EXCEEDED",
            details={"size": size, "max_size": max_size},
        )


class InvalidContentError(DiffError):
    """Raised when content is invalid for the specified diff type."""

    def __init__(self, content_type: str, message: str):
        super().__init__(
            message=f"Invalid {content_type} content: {message}",
            code="INVALID_CONTENT",
            details={"content_type": content_type},
        )


class DiffSessionNotFoundError(DiffError):
    """Raised when a diff session is not found."""

    def __init__(self, session_id: str):
        super().__init__(
            message=f"Diff session not found: {session_id}",
            code="SESSION_NOT_FOUND",
            details={"session_id": session_id},
        )
