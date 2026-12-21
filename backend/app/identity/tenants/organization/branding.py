"""
Organization branding management.

Handles organization-specific branding settings like logos,
colors, and custom themes.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional
import re


@dataclass
class BrandingConfig:
    """
    Organization branding configuration.

    Stores all branding-related settings for an organization.
    """

    logo_url: Optional[str] = None
    logo_dark_url: Optional[str] = None
    favicon_url: Optional[str] = None
    primary_color: str = "#3B82F6"  # Default blue
    secondary_color: str = "#10B981"  # Default green
    accent_color: str = "#F59E0B"  # Default amber
    background_color: str = "#FFFFFF"
    text_color: str = "#1F2937"
    custom_css: Optional[str] = None
    custom_font: Optional[str] = None
    email_header_html: Optional[str] = None
    email_footer_html: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert branding config to dictionary."""
        return {
            "logo_url": self.logo_url,
            "logo_dark_url": self.logo_dark_url,
            "favicon_url": self.favicon_url,
            "primary_color": self.primary_color,
            "secondary_color": self.secondary_color,
            "accent_color": self.accent_color,
            "background_color": self.background_color,
            "text_color": self.text_color,
            "custom_css": self.custom_css,
            "custom_font": self.custom_font,
            "email_header_html": self.email_header_html,
            "email_footer_html": self.email_footer_html,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BrandingConfig":
        """Create branding config from dictionary."""
        return cls(
            logo_url=data.get("logo_url"),
            logo_dark_url=data.get("logo_dark_url"),
            favicon_url=data.get("favicon_url"),
            primary_color=data.get("primary_color", "#3B82F6"),
            secondary_color=data.get("secondary_color", "#10B981"),
            accent_color=data.get("accent_color", "#F59E0B"),
            background_color=data.get("background_color", "#FFFFFF"),
            text_color=data.get("text_color", "#1F2937"),
            custom_css=data.get("custom_css"),
            custom_font=data.get("custom_font"),
            email_header_html=data.get("email_header_html"),
            email_footer_html=data.get("email_footer_html"),
        )


def validate_hex_color(color: str) -> bool:
    """
    Validate a hex color code.

    Args:
        color: Color string to validate

    Returns:
        True if valid hex color, False otherwise
    """
    if not color:
        return False
    pattern = r"^#([A-Fa-f0-9]{6}|[A-Fa-f0-9]{3})$"
    return bool(re.match(pattern, color))


def validate_url(url: str) -> bool:
    """
    Validate a URL.

    Args:
        url: URL string to validate

    Returns:
        True if valid URL, False otherwise
    """
    if not url:
        return True  # Empty URLs are allowed (optional field)
    pattern = r"^https?://[^\s]+$"
    return bool(re.match(pattern, url))


def sanitize_css(css: str, max_length: int = 10000) -> str:
    """
    Sanitize custom CSS to prevent injection attacks.

    Args:
        css: CSS string to sanitize
        max_length: Maximum allowed length

    Returns:
        Sanitized CSS string
    """
    if not css:
        return ""

    # Truncate to max length
    css = css[:max_length]

    # Remove potentially dangerous patterns
    dangerous_patterns = [
        r"javascript:",
        r"expression\s*\(",
        r"behavior\s*:",
        r"@import",
        r"@charset",
        r"url\s*\(\s*['\"]?\s*data:",
    ]

    for pattern in dangerous_patterns:
        css = re.sub(pattern, "", css, flags=re.IGNORECASE)

    return css


def sanitize_html(html: str, max_length: int = 5000) -> str:
    """
    Sanitize HTML for email templates.

    Args:
        html: HTML string to sanitize
        max_length: Maximum allowed length

    Returns:
        Sanitized HTML string
    """
    if not html:
        return ""

    # Truncate to max length
    html = html[:max_length]

    # Remove script tags
    html = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.IGNORECASE | re.DOTALL)

    # Remove event handlers
    html = re.sub(r"\s+on\w+\s*=\s*['\"][^'\"]*['\"]", "", html, flags=re.IGNORECASE)

    # Remove javascript: URLs
    html = re.sub(r"javascript:", "", html, flags=re.IGNORECASE)

    return html


class BrandingManager:
    """
    Manager for organization branding operations.

    Handles validation, storage, and retrieval of branding settings.
    """

    # Allowed fonts for custom font setting
    ALLOWED_FONTS = frozenset(
        {
            "Inter",
            "Roboto",
            "Open Sans",
            "Lato",
            "Montserrat",
            "Poppins",
            "Source Sans Pro",
            "Nunito",
            "Work Sans",
            "DM Sans",
        }
    )

    def __init__(self):
        """Initialize the branding manager."""
        pass

    def get_branding(self, settings: Dict[str, Any]) -> BrandingConfig:
        """
        Extract branding configuration from organization settings.

        Args:
            settings: Organization settings dictionary

        Returns:
            BrandingConfig object
        """
        branding_data = settings.get("branding", {})
        return BrandingConfig.from_dict(branding_data)

    def update_branding(
        self,
        settings: Dict[str, Any],
        updates: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Update branding settings.

        Args:
            settings: Current organization settings
            updates: Branding updates to apply

        Returns:
            Updated settings dictionary

        Raises:
            ValueError: If validation fails
        """
        # Get current branding
        current_branding = self.get_branding(settings)
        branding_dict = current_branding.to_dict()

        # Validate and apply updates
        for key, value in updates.items():
            if key in ("logo_url", "logo_dark_url", "favicon_url"):
                if value and not validate_url(value):
                    raise ValueError(f"Invalid URL for {key}")
                branding_dict[key] = value

            elif key in (
                "primary_color",
                "secondary_color",
                "accent_color",
                "background_color",
                "text_color",
            ):
                if value and not validate_hex_color(value):
                    raise ValueError(f"Invalid hex color for {key}")
                branding_dict[key] = value

            elif key == "custom_css":
                branding_dict[key] = sanitize_css(value) if value else None

            elif key == "custom_font":
                if value and value not in self.ALLOWED_FONTS:
                    raise ValueError(
                        f"Font '{value}' is not allowed. "
                        f"Allowed fonts: {', '.join(sorted(self.ALLOWED_FONTS))}"
                    )
                branding_dict[key] = value

            elif key in ("email_header_html", "email_footer_html"):
                branding_dict[key] = sanitize_html(value) if value else None

        # Update settings
        new_settings = dict(settings)
        new_settings["branding"] = branding_dict
        return new_settings

    def reset_branding(self, settings: Dict[str, Any]) -> Dict[str, Any]:
        """
        Reset branding to defaults.

        Args:
            settings: Current organization settings

        Returns:
            Updated settings with default branding
        """
        new_settings = dict(settings)
        new_settings["branding"] = BrandingConfig().to_dict()
        return new_settings

    def generate_css_variables(self, branding: BrandingConfig) -> str:
        """
        Generate CSS custom properties from branding config.

        Args:
            branding: Branding configuration

        Returns:
            CSS string with custom properties
        """
        return f""":root {{
  --org-primary-color: {branding.primary_color};
  --org-secondary-color: {branding.secondary_color};
  --org-accent-color: {branding.accent_color};
  --org-background-color: {branding.background_color};
  --org-text-color: {branding.text_color};
  {f'--org-custom-font: "{branding.custom_font}";' if branding.custom_font else ''}
}}"""

    def get_theme_config(self, branding: BrandingConfig) -> Dict[str, Any]:
        """
        Get theme configuration for frontend.

        Args:
            branding: Branding configuration

        Returns:
            Theme configuration dictionary
        """
        return {
            "colors": {
                "primary": branding.primary_color,
                "secondary": branding.secondary_color,
                "accent": branding.accent_color,
                "background": branding.background_color,
                "text": branding.text_color,
            },
            "logo": {
                "light": branding.logo_url,
                "dark": branding.logo_dark_url,
            },
            "favicon": branding.favicon_url,
            "font": branding.custom_font,
            "customCss": branding.custom_css,
        }
