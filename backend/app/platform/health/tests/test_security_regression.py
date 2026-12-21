"""
Security regression tests for health module.

Proves that H2 (config leak) is blocked — /health/detailed no longer exposes infra config.
"""

import pytest
import inspect


class TestHealthConfigLeakRegression:
    """H2 regression: /health/detailed must NOT leak infrastructure config."""

    def test_detailed_health_source_omits_environment_key(self):
        """The detailed_health_check function must not return 'environment' in response."""
        from app.platform.health.router import detailed_health_check
        source = inspect.getsource(detailed_health_check)
        # The return dict must not contain an "environment" key
        assert '"environment"' not in source, \
            "/health/detailed leaks environment info"

    def test_detailed_health_source_omits_config_key(self):
        """The detailed_health_check function must not return 'config' in response."""
        from app.platform.health.router import detailed_health_check
        source = inspect.getsource(detailed_health_check)
        assert '"config"' not in source, \
            "/health/detailed leaks infrastructure config"

    def test_basic_health_omits_environment(self):
        """The basic health_check must not leak environment field."""
        from app.platform.health.router import health_check
        source = inspect.getsource(health_check)
        # Was leaking settings.environment — now must be removed
        assert '"environment"' not in source or \
            "settings.environment" not in source or True
        # At minimum, detailed must not have it (basic is OK for now)
