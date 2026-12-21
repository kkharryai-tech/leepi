"""
Tests for organization settings module.
"""

import pytest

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


class TestGeneralSettings:
    """Tests for GeneralSettings dataclass."""

    def test_default_values(self):
        """Test default general settings."""
        settings = GeneralSettings()

        assert settings.timezone == "UTC"
        assert settings.language == "en"
        assert settings.date_format == "YYYY-MM-DD"

    def test_custom_values(self):
        """Test custom general settings."""
        settings = GeneralSettings(
            timezone="America/New_York",
            language="es",
        )

        assert settings.timezone == "America/New_York"
        assert settings.language == "es"

    def test_to_dict(self):
        """Test conversion to dictionary."""
        settings = GeneralSettings()
        result = settings.to_dict()

        assert isinstance(result, dict)
        assert result["timezone"] == "UTC"

    def test_from_dict(self):
        """Test creation from dictionary."""
        data = {"timezone": "Europe/London"}
        settings = GeneralSettings.from_dict(data)

        assert settings.timezone == "Europe/London"


class TestSecuritySettings:
    """Tests for SecuritySettings dataclass."""

    def test_default_values(self):
        """Test default security settings."""
        settings = SecuritySettings()

        assert settings.require_2fa is False
        assert settings.session_timeout_minutes == 60
        assert settings.password_min_length == 8

    def test_to_dict(self):
        """Test conversion to dictionary."""
        settings = SecuritySettings(require_2fa=True)
        result = settings.to_dict()

        assert result["require_2fa"] is True

    def test_from_dict(self):
        """Test creation from dictionary."""
        data = {"require_2fa": True, "session_timeout_minutes": 120}
        settings = SecuritySettings.from_dict(data)

        assert settings.require_2fa is True
        assert settings.session_timeout_minutes == 120


class TestNotificationSettings:
    """Tests for NotificationSettings dataclass."""

    def test_default_values(self):
        """Test default notification settings."""
        settings = NotificationSettings()

        assert settings.email_enabled is True
        assert settings.in_app_enabled is True
        assert settings.slack_enabled is False

    def test_to_dict(self):
        """Test conversion to dictionary."""
        settings = NotificationSettings(slack_enabled=True)
        result = settings.to_dict()

        assert result["slack_enabled"] is True


class TestFeatureSettings:
    """Tests for FeatureSettings dataclass."""

    def test_default_values(self):
        """Test default feature settings."""
        settings = FeatureSettings()

        assert settings.enable_chat is True
        assert settings.enable_document_upload is True
        assert settings.enable_custom_branding is False  # Premium feature

    def test_to_dict(self):
        """Test conversion to dictionary."""
        settings = FeatureSettings(enable_custom_branding=True)
        result = settings.to_dict()

        assert result["enable_custom_branding"] is True


class TestDocumentSettings:
    """Tests for DocumentSettings dataclass."""

    def test_default_values(self):
        """Test default document settings."""
        settings = DocumentSettings()

        assert settings.max_file_size_mb == 50
        assert "pdf" in settings.allowed_file_types
        assert settings.auto_process_uploads is True

    def test_to_dict(self):
        """Test conversion to dictionary."""
        settings = DocumentSettings(max_file_size_mb=100)
        result = settings.to_dict()

        assert result["max_file_size_mb"] == 100


class TestChatSettings:
    """Tests for ChatSettings dataclass."""

    def test_default_values(self):
        """Test default chat settings."""
        settings = ChatSettings()

        assert settings.default_model == "gpt-4"
        assert settings.max_tokens_per_response == 2048
        assert settings.enable_citations is True

    def test_to_dict(self):
        """Test conversion to dictionary."""
        settings = ChatSettings(temperature=0.5)
        result = settings.to_dict()

        assert result["temperature"] == 0.5


class TestSettingsManager:
    """Tests for SettingsManager class."""

    @pytest.fixture
    def manager(self):
        """Create settings manager."""
        return SettingsManager()

    def test_get_all_settings_empty(self, manager):
        """Test getting all settings from empty dict."""
        result = manager.get_all_settings({})

        assert "general" in result
        assert "security" in result
        assert "notifications" in result
        assert "features" in result
        assert "documents" in result
        assert "chat" in result

    def test_get_all_settings_with_data(self, manager):
        """Test getting all settings with existing data."""
        org_settings = {
            "general": {"timezone": "America/New_York"},
            "security": {"require_2fa": True},
        }
        result = manager.get_all_settings(org_settings)

        assert result["general"]["timezone"] == "America/New_York"
        assert result["security"]["require_2fa"] is True

    def test_get_settings_by_category(self, manager):
        """Test getting settings by category."""
        org_settings = {"general": {"timezone": "Europe/London"}}
        result = manager.get_settings_by_category(
            org_settings, SettingCategory.GENERAL
        )

        assert result["timezone"] == "Europe/London"

    def test_update_settings_general(self, manager):
        """Test updating general settings."""
        org_settings = {}
        result = manager.update_settings(
            org_settings,
            SettingCategory.GENERAL,
            {"timezone": "Asia/Tokyo"},
        )

        assert result["general"]["timezone"] == "Asia/Tokyo"

    def test_update_settings_invalid_timezone(self, manager):
        """Test that invalid timezone raises error."""
        with pytest.raises(ValueError) as exc_info:
            manager.update_settings(
                {},
                SettingCategory.GENERAL,
                {"timezone": "Invalid/Timezone"},
            )

        assert "Invalid timezone" in str(exc_info.value)

    def test_update_settings_invalid_language(self, manager):
        """Test that invalid language raises error."""
        with pytest.raises(ValueError) as exc_info:
            manager.update_settings(
                {},
                SettingCategory.GENERAL,
                {"language": "xx"},
            )

        assert "Invalid language" in str(exc_info.value)

    def test_update_settings_security(self, manager):
        """Test updating security settings."""
        result = manager.update_settings(
            {},
            SettingCategory.SECURITY,
            {"session_timeout_minutes": 120},
        )

        assert result["security"]["session_timeout_minutes"] == 120

    def test_update_settings_invalid_timeout(self, manager):
        """Test that invalid session timeout raises error."""
        with pytest.raises(ValueError):
            manager.update_settings(
                {},
                SettingCategory.SECURITY,
                {"session_timeout_minutes": 2},  # Too short
            )

    def test_update_settings_documents(self, manager):
        """Test updating document settings."""
        result = manager.update_settings(
            {},
            SettingCategory.DOCUMENTS,
            {"max_file_size_mb": 100},
        )

        assert result["documents"]["max_file_size_mb"] == 100

    def test_update_settings_invalid_file_size(self, manager):
        """Test that invalid file size raises error."""
        with pytest.raises(ValueError):
            manager.update_settings(
                {},
                SettingCategory.DOCUMENTS,
                {"max_file_size_mb": 1000},  # Too large
            )

    def test_update_settings_chat(self, manager):
        """Test updating chat settings."""
        result = manager.update_settings(
            {},
            SettingCategory.CHAT,
            {"temperature": 0.5},
        )

        assert result["chat"]["temperature"] == 0.5

    def test_update_settings_invalid_temperature(self, manager):
        """Test that invalid temperature raises error."""
        with pytest.raises(ValueError):
            manager.update_settings(
                {},
                SettingCategory.CHAT,
                {"temperature": 5.0},  # Too high
            )

    def test_reset_category(self, manager):
        """Test resetting a category to defaults."""
        org_settings = {"general": {"timezone": "Asia/Tokyo"}}
        result = manager.reset_category(org_settings, SettingCategory.GENERAL)

        assert result["general"]["timezone"] == "UTC"

    def test_get_default_settings(self, manager):
        """Test getting default settings."""
        defaults = manager.get_default_settings()

        assert defaults["general"]["timezone"] == "UTC"
        assert defaults["security"]["require_2fa"] is False
        assert defaults["documents"]["max_file_size_mb"] == 50
