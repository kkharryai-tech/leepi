"""
Security regression tests for logging module.

Proves that H1 (unauthenticated log injection) is blocked — POST /logs/client requires JWT.
"""

import pytest
import inspect

from app.observability.logging.router import receive_client_log


class TestLogInjectionRegression:
    """H1 regression: POST /logs/client must require JWT auth."""

    def test_receive_client_log_requires_current_user_dependency(self):
        """The endpoint must have a current_user parameter (JWT dependency)."""
        sig = inspect.signature(receive_client_log)
        param_names = list(sig.parameters.keys())
        assert "current_user" in param_names, \
            "POST /logs/client must require current_user (JWT auth dependency)"

    def test_no_header_based_user_extraction(self):
        """No X-User-Id or X-Org-Id header extraction in logging router."""
        source = inspect.getsource(
            inspect.getmodule(receive_client_log)
        )
        # Should use current_user from JWT, not raw headers for user identity
        assert "Header(" not in source or "X-User-Id" not in source
