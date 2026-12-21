"""
Tests for organization branding module.
"""

import pytest

from app.identity.tenants.organization.branding import (
    BrandingConfig,
    BrandingManager,
    validate_hex_color,
    validate_url,
    sanitize_css,
    sanitize_html,
)


class TestValidateHexColor:
    """Tests for validate_hex_color function."""

    def test_valid_6_digit_hex(self):
        """Test valid 6-digit hex color."""
        assert validate_hex_color("#3B82F6") is True

    def test_valid_3_digit_hex(self):
        """Test valid 3-digit hex color."""
        assert validate_hex_color("#FFF") is True

    def test_valid_lowercase(self):
        """Test valid lowercase hex color."""
        assert validate_hex_color("#ffffff") is True

    def test_invalid_without_hash(self):
        """Test invalid color without hash."""
        assert validate_hex_color("3B82F6") is False

    def test_invalid_wrong_length(self):
        """Test invalid color with wrong length."""
        assert validate_hex_color("#12345") is False

    def test_invalid_characters(self):
        """Test invalid color with non-hex characters."""
        assert validate_hex_color("#GHIJKL") is False

    def test_empty_string(self):
        """Test empty string."""
        assert validate_hex_color("") is False

    def test_none_value(self):
        """Test None value."""
        assert validate_hex_color(None) is False


class TestValidateUrl:
    """Tests for validate_url function."""

    def test_valid_https_url(self):
        """Test valid HTTPS URL."""
        assert validate_url("https://example.com/logo.png") is True

    def test_valid_http_url(self):
        """Test valid HTTP URL."""
        assert validate_url("http://example.com/logo.png") is True

    def test_empty_string_valid(self):
        """Test that empty string is valid (optional field)."""
        assert validate_url("") is True

    def test_none_valid(self):
        """Test that None is valid (optional field)."""
        assert validate_url(None) is True

    def test_invalid_no_protocol(self):
        """Test invalid URL without protocol."""
        assert validate_url("example.com/logo.png") is False

    def test_invalid_ftp_protocol(self):
        """Test invalid FTP protocol."""
        assert validate_url("ftp://example.com/file") is False


class TestSanitizeCss:
    """Tests for sanitize_css function."""

    def test_removes_javascript_protocol(self):
        """Test removal of javascript: protocol."""
        css = "background: url(javascript:alert(1));"
        result = sanitize_css(css)
        assert "javascript:" not in result.lower()

    def test_removes_expression(self):
        """Test removal of expression()."""
        css = "width: expression(alert(1));"
        result = sanitize_css(css)
        assert "expression" not in result.lower()

    def test_removes_behavior(self):
        """Test removal of behavior:."""
        css = "behavior: url(script.htc);"
        result = sanitize_css(css)
        assert "behavior" not in result.lower()

    def test_removes_import(self):
        """Test removal of @import."""
        css = "@import url('malicious.css');"
        result = sanitize_css(css)
        assert "@import" not in result.lower()

    def test_truncates_long_css(self):
        """Test truncation of long CSS."""
        long_css = "a" * 20000
        result = sanitize_css(long_css, max_length=10000)
        assert len(result) == 10000

    def test_empty_string(self):
        """Test empty string handling."""
        assert sanitize_css("") == ""

    def test_none_value(self):
        """Test None value handling."""
        assert sanitize_css(None) == ""

    def test_preserves_valid_css(self):
        """Test that valid CSS is preserved."""
        valid_css = ".header { color: #333; font-size: 16px; }"
        result = sanitize_css(valid_css)
        assert result == valid_css


class TestSanitizeHtml:
    """Tests for sanitize_html function."""

    def test_removes_script_tags(self):
        """Test removal of script tags."""
        html = "<p>Hello</p><script>alert(1)</script>"
        result = sanitize_html(html)
        assert "<script" not in result.lower()

    def test_removes_event_handlers(self):
        """Test removal of event handlers."""
        html = '<img src="x" onerror="alert(1)">'
        result = sanitize_html(html)
        assert "onerror" not in result.lower()

    def test_removes_javascript_urls(self):
        """Test removal of javascript: URLs."""
        html = '<a href="javascript:alert(1)">Click</a>'
        result = sanitize_html(html)
        assert "javascript:" not in result.lower()

    def test_truncates_long_html(self):
        """Test truncation of long HTML."""
        long_html = "<p>" + "a" * 10000 + "</p>"
        result = sanitize_html(long_html, max_length=5000)
        assert len(result) == 5000

    def test_empty_string(self):
        """Test empty string handling."""
        assert sanitize_html("") == ""

    def test_preserves_valid_html(self):
        """Test that valid HTML is preserved."""
        valid_html = "<p>Hello <strong>World</strong></p>"
        result = sanitize_html(valid_html)
        assert result == valid_html


class TestBrandingConfig:
    """Tests for BrandingConfig dataclass."""

    def test_default_values(self):
        """Test default branding values."""
        config = BrandingConfig()

        assert config.logo_url is None
        assert config.primary_color == "#3B82F6"
        assert config.secondary_color == "#10B981"

    def test_custom_values(self):
        """Test custom branding values."""
        config = BrandingConfig(
            logo_url="https://example.com/logo.png",
            primary_color="#FF0000",
        )

        assert config.logo_url == "https://example.com/logo.png"
        assert config.primary_color == "#FF0000"

    def test_to_dict(self):
        """Test conversion to dictionary."""
        config = BrandingConfig(primary_color="#FF0000")
        result = config.to_dict()

        assert isinstance(result, dict)
        assert result["primary_color"] == "#FF0000"
        assert "logo_url" in result

    def test_from_dict(self):
        """Test creation from dictionary."""
        data = {
            "primary_color": "#FF0000",
            "logo_url": "https://example.com/logo.png",
        }
        config = BrandingConfig.from_dict(data)

        assert config.primary_color == "#FF0000"
        assert config.logo_url == "https://example.com/logo.png"

    def test_from_dict_with_defaults(self):
        """Test that missing fields get defaults."""
        config = BrandingConfig.from_dict({})

        assert config.primary_color == "#3B82F6"
        assert config.logo_url is None


class TestBrandingManager:
    """Tests for BrandingManager class."""

    @pytest.fixture
    def manager(self):
        """Create branding manager."""
        return BrandingManager()

    def test_get_branding_empty_settings(self, manager):
        """Test getting branding from empty settings."""
        branding = manager.get_branding({})

        assert branding.primary_color == "#3B82F6"

    def test_get_branding_with_data(self, manager):
        """Test getting branding with existing data."""
        settings = {
            "branding": {
                "primary_color": "#FF0000",
            }
        }
        branding = manager.get_branding(settings)

        assert branding.primary_color == "#FF0000"

    def test_update_branding_color(self, manager):
        """Test updating branding color."""
        settings = {}
        new_settings = manager.update_branding(
            settings, {"primary_color": "#FF0000"}
        )

        assert new_settings["branding"]["primary_color"] == "#FF0000"

    def test_update_branding_invalid_color(self, manager):
        """Test that invalid color raises error."""
        with pytest.raises(ValueError) as exc_info:
            manager.update_branding({}, {"primary_color": "red"})

        assert "Invalid hex color" in str(exc_info.value)

    def test_update_branding_url(self, manager):
        """Test updating branding URL."""
        settings = {}
        new_settings = manager.update_branding(
            settings, {"logo_url": "https://example.com/logo.png"}
        )

        assert new_settings["branding"]["logo_url"] == "https://example.com/logo.png"

    def test_update_branding_invalid_url(self, manager):
        """Test that invalid URL raises error."""
        with pytest.raises(ValueError):
            manager.update_branding({}, {"logo_url": "not-a-url"})

    def test_update_branding_custom_font(self, manager):
        """Test updating custom font."""
        new_settings = manager.update_branding({}, {"custom_font": "Inter"})

        assert new_settings["branding"]["custom_font"] == "Inter"

    def test_update_branding_invalid_font(self, manager):
        """Test that invalid font raises error."""
        with pytest.raises(ValueError) as exc_info:
            manager.update_branding({}, {"custom_font": "Comic Sans"})

        assert "not allowed" in str(exc_info.value)

    def test_update_branding_custom_css(self, manager):
        """Test updating custom CSS with sanitization."""
        css_with_danger = ".header { color: red; } javascript:alert(1)"
        new_settings = manager.update_branding({}, {"custom_css": css_with_danger})

        assert "javascript:" not in new_settings["branding"]["custom_css"]

    def test_reset_branding(self, manager):
        """Test resetting branding to defaults."""
        settings = {
            "branding": {
                "primary_color": "#FF0000",
                "logo_url": "https://example.com/logo.png",
            }
        }
        new_settings = manager.reset_branding(settings)

        assert new_settings["branding"]["primary_color"] == "#3B82F6"
        assert new_settings["branding"]["logo_url"] is None

    def test_generate_css_variables(self, manager):
        """Test generating CSS custom properties."""
        branding = BrandingConfig(primary_color="#FF0000")
        css = manager.generate_css_variables(branding)

        assert "--org-primary-color: #FF0000" in css
        assert ":root" in css

    def test_get_theme_config(self, manager):
        """Test getting theme configuration."""
        branding = BrandingConfig(
            primary_color="#FF0000",
            logo_url="https://example.com/logo.png",
        )
        theme = manager.get_theme_config(branding)

        assert theme["colors"]["primary"] == "#FF0000"
        assert theme["logo"]["light"] == "https://example.com/logo.png"
