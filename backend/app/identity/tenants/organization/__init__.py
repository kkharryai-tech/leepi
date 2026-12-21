"""
Organization submodule for tenants.

Provides organization management, branding, and settings functionality.
"""

from app.identity.tenants.organization.manager import (
    IOrganizationManager,
    OrganizationManager,
    generate_slug,
    validate_org_name,
    validate_slug,
)
from app.identity.tenants.organization.branding import (
    BrandingConfig,
    BrandingManager,
    validate_hex_color,
    validate_url,
    sanitize_css,
    sanitize_html,
)
from app.identity.tenants.organization.settings import (
    SettingCategory,
    GeneralSettings,
    SecuritySettings,
    NotificationSettings,
    FeatureSettings,
    DocumentSettings,
    ChatSettings,
    SettingsManager,
)

__all__ = [
    # Manager
    "IOrganizationManager",
    "OrganizationManager",
    "generate_slug",
    "validate_org_name",
    "validate_slug",
    # Branding
    "BrandingConfig",
    "BrandingManager",
    "validate_hex_color",
    "validate_url",
    "sanitize_css",
    "sanitize_html",
    # Settings
    "SettingCategory",
    "GeneralSettings",
    "SecuritySettings",
    "NotificationSettings",
    "FeatureSettings",
    "DocumentSettings",
    "ChatSettings",
    "SettingsManager",
]
