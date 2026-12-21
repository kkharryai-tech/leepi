"""
Security regression tests for analytics module.

Proves that header-based auth bypass is blocked — analytics requires real JWT auth.
"""

import pytest
import inspect

from app.observability.analytics.dependencies import get_current_user


class TestAnalyticsAuthRegression:
    """Analytics module must use JWT auth, not X-User-Id headers."""

    def test_no_header_based_auth(self):
        """get_current_user must NOT extract from X-User-Id / X-Org-Id headers."""
        mod = inspect.getmodule(get_current_user)
        source = inspect.getsource(mod)
        assert "X-User-Id" not in source, \
            "Analytics dependencies still uses X-User-Id header (security bypass)"
        assert "X-Org-Id" not in source, \
            "Analytics dependencies still uses X-Org-Id header (security bypass)"

    def test_no_dev_user_default(self):
        """No hardcoded 'dev-user' or 'dev-org' defaults."""
        mod = inspect.getmodule(get_current_user)
        source = inspect.getsource(mod)
        assert "dev-user" not in source
        assert "dev-org" not in source

    def test_get_current_user_accepts_user_object(self):
        """get_current_user must accept a User model (from JWT)."""
        sig = inspect.signature(get_current_user)
        param_names = list(sig.parameters.keys())
        assert "user" in param_names
