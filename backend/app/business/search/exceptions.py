"""
Search-specific exceptions.

Extends the base Leepi.ai exception hierarchy with search-related errors.
"""

from typing import Optional, Dict, Any

from app.platform.exceptions.base import LeepiException


class SearchError(LeepiException):
    """Base exception for all search-related errors."""

    def __init__(
        self,
        message: str,
        code: str = "SEARCH_ERROR",
        status_code: int = 500,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            code=code,
            status_code=status_code,
            details=details,
        )


class SearchTimeoutError(SearchError):
    """Search operation timed out."""

    def __init__(
        self,
        message: str = "Search operation timed out",
        timeout_seconds: Optional[float] = None,
        operation: Optional[str] = None,
    ):
        details = {}
        if timeout_seconds is not None:
            details["timeout_seconds"] = timeout_seconds
        if operation:
            details["operation"] = operation

        super().__init__(
            message=message,
            code="SEARCH_TIMEOUT",
            status_code=504,  # Gateway Timeout
            details=details,
        )


class EmbeddingError(SearchError):
    """Failed to generate embeddings for search query."""

    def __init__(
        self,
        message: str = "Failed to generate query embedding",
        query: Optional[str] = None,
        provider: Optional[str] = None,
        original_error: Optional[Exception] = None,
    ):
        details = {}
        if query:
            # Truncate long queries for logging
            details["query_preview"] = query[:100] + "..." if len(query) > 100 else query
        if provider:
            details["provider"] = provider
        if original_error:
            details["original_error"] = str(original_error)

        super().__init__(
            message=message,
            code="EMBEDDING_ERROR",
            status_code=502,  # Bad Gateway
            details=details,
        )


class VectorStoreError(SearchError):
    """Vector store operation failed."""

    def __init__(
        self,
        message: str = "Vector store operation failed",
        operation: Optional[str] = None,
        store_type: Optional[str] = None,
        original_error: Optional[Exception] = None,
    ):
        details = {}
        if operation:
            details["operation"] = operation
        if store_type:
            details["store_type"] = store_type
        if original_error:
            details["original_error"] = str(original_error)

        super().__init__(
            message=message,
            code="VECTOR_STORE_ERROR",
            status_code=502,  # Bad Gateway
            details=details,
        )


class RerankerError(SearchError):
    """Reranking operation failed."""

    def __init__(
        self,
        message: str = "Reranking operation failed",
        reranker_type: Optional[str] = None,
        original_error: Optional[Exception] = None,
    ):
        details = {}
        if reranker_type:
            details["reranker_type"] = reranker_type
        if original_error:
            details["original_error"] = str(original_error)

        super().__init__(
            message=message,
            code="RERANKER_ERROR",
            status_code=502,  # Bad Gateway
            details=details,
        )


class InvalidSearchQueryError(SearchError):
    """Invalid or malformed search query."""

    def __init__(
        self,
        message: str = "Invalid search query",
        query: Optional[str] = None,
        reason: Optional[str] = None,
    ):
        details = {}
        if query:
            details["query_preview"] = query[:100] + "..." if len(query) > 100 else query
        if reason:
            details["reason"] = reason

        super().__init__(
            message=message,
            code="INVALID_SEARCH_QUERY",
            status_code=400,  # Bad Request
            details=details,
        )


class SavedSearchNotFoundError(SearchError):
    """Saved search not found."""

    def __init__(
        self,
        saved_search_id: str,
        message: Optional[str] = None,
    ):
        super().__init__(
            message=message or f"Saved search with id '{saved_search_id}' not found",
            code="SAVED_SEARCH_NOT_FOUND",
            status_code=404,
            details={"saved_search_id": saved_search_id},
        )


class SearchIndexError(SearchError):
    """Search index operation failed."""

    def __init__(
        self,
        message: str = "Search index operation failed",
        index_type: Optional[str] = None,
        operation: Optional[str] = None,
        original_error: Optional[Exception] = None,
    ):
        details = {}
        if index_type:
            details["index_type"] = index_type
        if operation:
            details["operation"] = operation
        if original_error:
            details["original_error"] = str(original_error)

        super().__init__(
            message=message,
            code="SEARCH_INDEX_ERROR",
            status_code=500,
            details=details,
        )


class SearchConfigurationError(SearchError):
    """Invalid search configuration."""

    def __init__(
        self,
        message: str = "Invalid search configuration",
        setting: Optional[str] = None,
        expected: Optional[str] = None,
        actual: Optional[str] = None,
    ):
        details = {}
        if setting:
            details["setting"] = setting
        if expected:
            details["expected"] = expected
        if actual:
            details["actual"] = actual

        super().__init__(
            message=message,
            code="SEARCH_CONFIGURATION_ERROR",
            status_code=400,
            details=details,
        )
