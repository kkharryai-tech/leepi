"""
Security regression tests for templates module.

Proves that header-based auth bypass is blocked — templates requires real JWT auth.
"""

import pytest
import inspect

from app.features.templates.dependencies import get_current_user


class TestTemplatesAuthRegression:
    """Templates module must use JWT auth, not X-User-Id headers."""

    def test_no_header_based_auth(self):
        """get_current_user must NOT extract from X-User-Id / X-Org-Id headers."""
        mod = inspect.getmodule(get_current_user)
        source = inspect.getsource(mod)
        assert "X-User-Id" not in source, \
            "Templates dependencies still uses X-User-Id header (security bypass)"
        assert "X-Org-Id" not in source, \
            "Templates dependencies still uses X-Org-Id header (security bypass)"

    def test_get_current_user_accepts_user_object(self):
        """get_current_user must accept a User model (from JWT), not raw strings."""
        sig = inspect.signature(get_current_user)
        param_names = list(sig.parameters.keys())
        assert "user" in param_names, \
            "get_current_user should accept 'user' (JWT User model)"
        assert "x_user_id" not in [p.lower() for p in param_names]

    def test_no_get_current_user_id_function(self):
        """There should be no get_current_user_id that trusts headers."""
        mod = inspect.getmodule(get_current_user)
        assert not hasattr(mod, "get_current_user_id"), \
            "Dead get_current_user_id function still exists"

    def test_no_get_current_org_id_function(self):
        """There should be no get_current_org_id that trusts headers."""
        mod = inspect.getmodule(get_current_user)
        assert not hasattr(mod, "get_current_org_id"), \
            "Dead get_current_org_id function still exists"
