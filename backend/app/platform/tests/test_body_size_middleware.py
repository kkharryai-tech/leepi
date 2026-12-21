"""
Security regression tests for request body size limit.

M6: All non-upload endpoints must reject request bodies > MAX_BODY_SIZE.
"""

import inspect
import pytest


class TestBodySizeLimitMiddlewareExists:
    """M6: App must include a request body size limit middleware."""

    def test_middleware_registered_in_main(self):
        """main.py must register a body size limit middleware."""
        from app import main
        source = inspect.getsource(main)
        assert "RequestBodySizeLimitMiddleware" in source or \
               "BodySizeLimit" in source or \
               "ContentSizeLimit" in source, \
            "No request body size limit middleware found in main.py"

    def test_middleware_class_exists(self):
        """The middleware class must be importable."""
        from app.main import RequestBodySizeLimitMiddleware
        assert RequestBodySizeLimitMiddleware is not None

    def test_middleware_has_max_size(self):
        """Middleware must define a max body size constant."""
        from app.main import RequestBodySizeLimitMiddleware
        assert hasattr(RequestBodySizeLimitMiddleware, "MAX_BODY_BYTES")
        # 10MB default
        assert RequestBodySizeLimitMiddleware.MAX_BODY_BYTES == 10 * 1024 * 1024

    def test_middleware_skips_upload_paths(self):
        """Middleware must skip file upload endpoints (they have their own limits)."""
        from app.main import RequestBodySizeLimitMiddleware
        assert hasattr(RequestBodySizeLimitMiddleware, "SKIP_PREFIXES")
        skip = RequestBodySizeLimitMiddleware.SKIP_PREFIXES
        # Document upload and tool endpoints handle their own size limits
        assert any("/documents" in p for p in skip)
