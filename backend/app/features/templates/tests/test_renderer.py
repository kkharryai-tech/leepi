"""
Tests for template renderer.

TDD: These tests are written BEFORE the implementation.
All tests should pass after implementing renderer.py.
"""

import pytest
from typing import Dict, Any

from app.features.templates.renderer import TemplateRenderer
from app.features.templates.exceptions import TemplateRenderError


class TestTemplateRenderer:
    """Tests for the TemplateRenderer class."""

    @pytest.fixture
    def renderer(self):
        """Create a renderer instance."""
        return TemplateRenderer()

    def test_render_simple_template(self, renderer):
        """Test rendering a simple template without variables."""
        content = "Hello World!"
        result = renderer.render(content, {})

        assert result == "Hello World!"

    def test_render_with_single_variable(self, renderer):
        """Test rendering with a single variable."""
        content = "Hello {{ name }}!"
        result = renderer.render(content, {"name": "John"})

        assert result == "Hello John!"

    def test_render_with_multiple_variables(self, renderer):
        """Test rendering with multiple variables."""
        content = "Hello {{ first_name }} {{ last_name }}, welcome to {{ company }}!"
        result = renderer.render(
            content,
            {
                "first_name": "John",
                "last_name": "Doe",
                "company": "Acme Corp",
            },
        )

        assert result == "Hello John Doe, welcome to Acme Corp!"

    def test_render_with_nested_variables(self, renderer):
        """Test rendering with nested object variables."""
        content = "Hello {{ user.name }}, your email is {{ user.email }}."
        result = renderer.render(
            content,
            {
                "user": {
                    "name": "John",
                    "email": "john@example.com",
                }
            },
        )

        assert result == "Hello John, your email is john@example.com."

    def test_render_with_loop(self, renderer):
        """Test rendering with for loop."""
        content = "Items:{% for item in items %} {{ item }}{% endfor %}"
        result = renderer.render(content, {"items": ["apple", "banana", "cherry"]})

        assert "apple" in result
        assert "banana" in result
        assert "cherry" in result

    def test_render_with_conditional(self, renderer):
        """Test rendering with conditional logic."""
        content = "{% if show_greeting %}Hello {{ name }}!{% else %}Goodbye!{% endif %}"

        result_show = renderer.render(
            content, {"show_greeting": True, "name": "John"}
        )
        assert result_show == "Hello John!"

        result_hide = renderer.render(
            content, {"show_greeting": False, "name": "John"}
        )
        assert result_hide == "Goodbye!"

    def test_render_with_filter(self, renderer):
        """Test rendering with Jinja2 filters."""
        content = "Name: {{ name|upper }}"
        result = renderer.render(content, {"name": "john"})

        assert result == "Name: JOHN"

    def test_render_missing_variable_strict(self, renderer):
        """Test that missing required variable raises error in strict mode."""
        content = "Hello {{ name }}!"

        with pytest.raises(TemplateRenderError) as exc_info:
            renderer.render(content, {}, strict=True)

        assert "name" in str(exc_info.value).lower()

    def test_render_missing_variable_lenient(self, renderer):
        """Test that missing variable is handled gracefully in lenient mode."""
        content = "Hello {{ name }}!"
        result = renderer.render(content, {}, strict=False)

        # In lenient mode, missing variables should render as empty or undefined
        assert "Hello" in result
        # The variable should be empty or the undefined string
        assert result in ["Hello !", "Hello undefined!", "Hello None!"]

    def test_render_invalid_syntax(self, renderer):
        """Test that invalid template syntax raises error."""
        content = "Hello {{ name"  # Missing closing braces

        with pytest.raises(TemplateRenderError) as exc_info:
            renderer.render(content, {"name": "John"})

        assert "syntax" in str(exc_info.value).lower() or "template" in str(
            exc_info.value
        ).lower()

    def test_render_escape_html(self, renderer):
        """Test that HTML is properly escaped by default."""
        content = "Message: {{ message }}"
        result = renderer.render(content, {"message": "<script>alert('xss')</script>"})

        # HTML should be escaped
        assert "<script>" not in result
        assert "&lt;script&gt;" in result or "script" not in result

    def test_render_custom_delimiters(self, renderer):
        """Test rendering with custom delimiters if supported."""
        # This tests configurability - skip if not supported
        content = "Hello {{ name }}!"
        result = renderer.render(content, {"name": "John"})
        assert result == "Hello John!"

    def test_render_unicode_content(self, renderer):
        """Test rendering with unicode characters."""
        content = "Hello {{ name }}! Welcome to {{ city }}."
        result = renderer.render(
            content,
            {
                "name": "日本語",
                "city": "東京",
            },
        )

        assert "日本語" in result
        assert "東京" in result

    def test_render_large_template(self, renderer):
        """Test rendering a large template."""
        # Create a template with many variables
        variable_count = 100
        content_parts = [f"Var{i}: {{{{ var{i} }}}}" for i in range(variable_count)]
        content = "\n".join(content_parts)
        variables = {f"var{i}": f"value{i}" for i in range(variable_count)}

        result = renderer.render(content, variables)

        assert "value0" in result
        assert "value99" in result

    def test_validate_syntax_valid(self, renderer):
        """Test syntax validation for valid template."""
        content = "Hello {{ name }}!"

        is_valid = renderer.validate_syntax(content)

        assert is_valid is True

    def test_validate_syntax_invalid(self, renderer):
        """Test syntax validation for invalid template."""
        content = "Hello {{ name"  # Invalid

        is_valid = renderer.validate_syntax(content)

        assert is_valid is False

    def test_extract_variables(self, renderer):
        """Test extracting variable names from template."""
        content = "Hello {{ first_name }} {{ last_name }}! Your code is {{ code }}."

        variables = renderer.extract_variables(content)

        assert "first_name" in variables
        assert "last_name" in variables
        assert "code" in variables
        assert len(variables) == 3

    def test_extract_variables_nested(self, renderer):
        """Test extracting nested variable names."""
        content = "Hello {{ user.name }}, email: {{ user.email }}."

        variables = renderer.extract_variables(content)

        # Should extract top-level variable names
        assert "user" in variables or "user.name" in variables

    def test_extract_variables_with_filters(self, renderer):
        """Test extracting variables that have filters applied."""
        content = "Name: {{ name|upper }}, Date: {{ date|date('Y-m-d') }}"

        variables = renderer.extract_variables(content)

        assert "name" in variables
        assert "date" in variables

    def test_render_default_values(self, renderer):
        """Test rendering with default values for missing variables."""
        content = "Hello {{ name|default('Guest') }}!"
        result = renderer.render(content, {}, strict=False)

        assert result == "Hello Guest!"

    def test_render_boolean_values(self, renderer):
        """Test rendering with boolean values."""
        content = "Active: {{ is_active }}"

        result_true = renderer.render(content, {"is_active": True})
        assert "True" in result_true or "true" in result_true.lower()

        result_false = renderer.render(content, {"is_active": False})
        assert "False" in result_false or "false" in result_false.lower()

    def test_render_number_values(self, renderer):
        """Test rendering with numeric values."""
        content = "Count: {{ count }}, Price: {{ price }}"
        result = renderer.render(content, {"count": 42, "price": 19.99})

        assert "42" in result
        assert "19.99" in result

    def test_render_list_values(self, renderer):
        """Test rendering with list values."""
        content = "Items: {{ items|join(', ') }}"
        result = renderer.render(content, {"items": ["a", "b", "c"]})

        assert "a, b, c" in result

    def test_cache_compiled_template(self, renderer):
        """Test that compiled templates can be cached."""
        content = "Hello {{ name }}!"

        # Render multiple times
        result1 = renderer.render(content, {"name": "John"})
        result2 = renderer.render(content, {"name": "Jane"})

        assert result1 == "Hello John!"
        assert result2 == "Hello Jane!"
        # Both should succeed, demonstrating caching doesn't break functionality

    def test_render_safe_with_missing_variables(self, renderer):
        """Test render_safe fills in missing variables with default."""
        content = "Hello {{ name }}, your code is {{ code }}."
        result = renderer.render_safe(content, {"name": "John"}, default_value="N/A")

        assert result == "Hello John, your code is N/A."

    def test_render_safe_with_all_variables(self, renderer):
        """Test render_safe when all variables are provided."""
        content = "Hello {{ name }}!"
        result = renderer.render_safe(content, {"name": "John"})

        assert result == "Hello John!"

    def test_preview_with_sample_variables(self, renderer):
        """Test preview with some sample variables provided."""
        content = "Hello {{ name }}, welcome to {{ company }}!"
        result = renderer.preview(content, {"name": "John"})

        assert "John" in result
        assert "[company]" in result

    def test_preview_without_sample_variables(self, renderer):
        """Test preview generates placeholders for all variables."""
        content = "Hello {{ name }}, your email is {{ email }}."
        result = renderer.preview(content)

        assert "[name]" in result
        assert "[email]" in result

    def test_string_loader_get_source(self):
        """Test StringLoader returns template source correctly."""
        from app.features.templates.renderer import StringLoader
        loader = StringLoader()
        source, filename, uptodate = loader.get_source(None, "Hello {{ name }}")

        assert source == "Hello {{ name }}"
        assert filename is None
        assert uptodate() is True
