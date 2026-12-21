"""
Template renderer using Jinja2.

Provides safe template rendering with variable substitution.
"""

import re
from typing import Dict, Any, List, Optional
from functools import lru_cache

from jinja2 import (
    Environment,
    BaseLoader,
    TemplateSyntaxError,
    UndefinedError,
    StrictUndefined,
    Undefined,
)
from jinja2.sandbox import SandboxedEnvironment

from app.features.templates.exceptions import TemplateRenderError


class StringLoader(BaseLoader):
    """Custom loader for string-based templates."""

    def get_source(self, environment, template):
        """Return the template source."""
        return template, None, lambda: True


class TemplateRenderer:
    """
    Jinja2-based template renderer.

    Provides safe template rendering with:
    - Variable substitution
    - Conditional logic
    - Loops
    - Filters
    - HTML escaping by default
    - Sandboxed execution for security
    """

    def __init__(self, autoescape: bool = True):
        """
        Initialize the renderer.

        Args:
            autoescape: Whether to auto-escape HTML (default True for security)
        """
        # Create sandboxed environment for security
        self._strict_env = SandboxedEnvironment(
            loader=StringLoader(),
            autoescape=autoescape,
            undefined=StrictUndefined,
        )

        self._lenient_env = SandboxedEnvironment(
            loader=StringLoader(),
            autoescape=autoescape,
            undefined=Undefined,
        )

        # Cache for compiled templates
        self._template_cache: Dict[str, Any] = {}

    def render(
        self,
        content: str,
        variables: Dict[str, Any],
        strict: bool = True,
    ) -> str:
        """
        Render a template with the given variables.

        Args:
            content: The template content (Jinja2 syntax)
            variables: Dictionary of variables to substitute
            strict: If True, raise error on undefined variables

        Returns:
            The rendered content

        Raises:
            TemplateRenderError: If rendering fails
        """
        try:
            env = self._strict_env if strict else self._lenient_env
            template = env.from_string(content)
            return template.render(**variables)
        except TemplateSyntaxError as e:
            raise TemplateRenderError(
                f"Template syntax error at line {e.lineno}: {e.message}"
            )
        except UndefinedError as e:
            raise TemplateRenderError(f"Missing required variable: {e.message}")
        except Exception as e:
            raise TemplateRenderError(f"Template render error: {str(e)}")

    def validate_syntax(self, content: str) -> bool:
        """
        Validate template syntax without rendering.

        Args:
            content: The template content to validate

        Returns:
            True if syntax is valid, False otherwise
        """
        try:
            self._strict_env.parse(content)
            return True
        except TemplateSyntaxError:
            return False
        except Exception:
            return False

    def extract_variables(self, content: str) -> List[str]:
        """
        Extract variable names from a template.

        Args:
            content: The template content

        Returns:
            List of variable names found in the template
        """
        try:
            ast = self._strict_env.parse(content)
            return self._find_undeclared_variables(ast)
        except Exception:
            # Fallback to regex-based extraction
            return self._extract_variables_regex(content)

    def _find_undeclared_variables(self, ast) -> List[str]:
        """Find undeclared variables in the AST."""
        from jinja2 import meta

        variables = meta.find_undeclared_variables(ast)
        return sorted(list(variables))

    def _extract_variables_regex(self, content: str) -> List[str]:
        """
        Fallback regex-based variable extraction.

        This handles cases where AST parsing fails.
        """
        # Match {{ variable }} patterns
        pattern = r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_\.]*)"
        matches = re.findall(pattern, content)

        # Extract base variable names (before any dots)
        variables = set()
        for match in matches:
            # Get the base variable name (before any filters or dots)
            base_name = match.split(".")[0].split("|")[0].strip()
            if base_name:
                variables.add(base_name)

        return sorted(list(variables))

    def render_safe(
        self,
        content: str,
        variables: Dict[str, Any],
        default_value: str = "",
    ) -> str:
        """
        Render a template with safe defaults for missing variables.

        Args:
            content: The template content
            variables: Dictionary of variables to substitute
            default_value: Default value for missing variables

        Returns:
            The rendered content with defaults for missing variables
        """
        try:
            # First, extract required variables
            required_vars = self.extract_variables(content)

            # Fill in missing variables with default
            filled_variables = variables.copy()
            for var in required_vars:
                if var not in filled_variables:
                    filled_variables[var] = default_value

            return self.render(content, filled_variables, strict=False)
        except TemplateRenderError:
            raise
        except Exception as e:
            raise TemplateRenderError(f"Template render error: {str(e)}")

    def preview(
        self,
        content: str,
        sample_variables: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Generate a preview of the template with sample/placeholder data.

        Args:
            content: The template content
            sample_variables: Optional sample values to use

        Returns:
            A preview rendering of the template
        """
        variables = sample_variables or {}

        # Extract variables and provide placeholders for missing ones
        required_vars = self.extract_variables(content)
        preview_vars = variables.copy()

        for var in required_vars:
            if var not in preview_vars:
                preview_vars[var] = f"[{var}]"

        return self.render(content, preview_vars, strict=False)
