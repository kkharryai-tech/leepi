"""
Security regression tests for connectors module.

M2: Jinja2 template rendering must use SandboxedEnvironment, not raw Template.
M1: Error messages must not leak internal details (str(e)).
"""

import inspect
import pytest


class TestJinja2SandboxRegression:
    """M2 regression: ConnectorAgent must use SandboxedEnvironment, not raw Template."""

    def test_agent_does_not_import_raw_template(self):
        """The agent module must NOT import jinja2.Template directly."""
        from app.integrations.connectors import agent
        source = inspect.getsource(agent)
        # Should use SandboxedEnvironment, not raw Template
        assert "from jinja2 import Template" not in source, \
            "connectors/agent.py imports raw jinja2.Template — use SandboxedEnvironment"

    def test_agent_uses_sandboxed_environment(self):
        """The agent module must import and use SandboxedEnvironment."""
        from app.integrations.connectors import agent
        source = inspect.getsource(agent)
        assert "SandboxedEnvironment" in source, \
            "connectors/agent.py must use jinja2.sandbox.SandboxedEnvironment"

    def test_handle_send_does_not_use_raw_template_constructor(self):
        """_handle_send must not call Template() directly."""
        from app.integrations.connectors.agent import ConnectorAgent
        source = inspect.getsource(ConnectorAgent._handle_send)
        assert "Template(" not in source, \
            "_handle_send uses raw Template() constructor — use SandboxedEnvironment"

    def test_sandboxed_blocks_dangerous_attrs(self):
        """SandboxedEnvironment must block __class__, __subclasses__ etc."""
        from jinja2.sandbox import SandboxedEnvironment, SecurityError

        env = SandboxedEnvironment(autoescape=True)
        # Attempting to access __class__ via template should raise SecurityError
        dangerous_template = "{{ ''.__class__.__subclasses__() }}"
        template = env.from_string(dangerous_template)
        with pytest.raises(SecurityError):
            template.render()


class TestConnectorErrorSanitizationRegression:
    """M1 regression: Connector router must not leak internal errors via detail=str(e)."""

    def test_router_does_not_use_detail_str_e(self):
        """Router must not pass raw exception strings in HTTP responses."""
        from app.integrations.connectors import router
        source = inspect.getsource(router)
        # detail=str(e) leaks internal stack info
        assert "detail=str(e)" not in source, \
            "connectors/router.py leaks internal errors via detail=str(e)"
        assert "detail=str(exc)" not in source, \
            "connectors/router.py leaks internal errors via detail=str(exc)"
