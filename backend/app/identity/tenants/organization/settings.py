"""
Organization settings management.

Handles organization-specific settings including feature flags,
notifications, security, and integrations.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from enum import Enum


class SettingCategory(str, Enum):
    """Categories for organization settings."""

    GENERAL = "general"
    SECURITY = "security"
    NOTIFICATIONS = "notifications"
    INTEGRATIONS = "integrations"
    FEATURES = "features"
    DOCUMENTS = "documents"
    CHAT = "chat"


@dataclass
class GeneralSettings:
    """General organization settings."""

    timezone: str = "UTC"
    language: str = "en"
    date_format: str = "YYYY-MM-DD"
    time_format: str = "HH:mm"
    week_start: str = "monday"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timezone": self.timezone,
            "language": self.language,
            "date_format": self.date_format,
            "time_format": self.time_format,
            "week_start": self.week_start,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GeneralSettings":
        return cls(
            timezone=data.get("timezone", "UTC"),
            language=data.get("language", "en"),
            date_format=data.get("date_format", "YYYY-MM-DD"),
            time_format=data.get("time_format", "HH:mm"),
            week_start=data.get("week_start", "monday"),
        )


@dataclass
class SecuritySettings:
    """Security-related organization settings."""

    require_2fa: bool = False
    allowed_domains: List[str] = field(default_factory=list)
    session_timeout_minutes: int = 60
    password_min_length: int = 8
    password_require_uppercase: bool = True
    password_require_numbers: bool = True
    password_require_special: bool = True
    ip_whitelist: List[str] = field(default_factory=list)
    allow_api_keys: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "require_2fa": self.require_2fa,
            "allowed_domains": self.allowed_domains,
            "session_timeout_minutes": self.session_timeout_minutes,
            "password_min_length": self.password_min_length,
            "password_require_uppercase": self.password_require_uppercase,
            "password_require_numbers": self.password_require_numbers,
            "password_require_special": self.password_require_special,
            "ip_whitelist": self.ip_whitelist,
            "allow_api_keys": self.allow_api_keys,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SecuritySettings":
        return cls(
            require_2fa=data.get("require_2fa", False),
            allowed_domains=data.get("allowed_domains", []),
            session_timeout_minutes=data.get("session_timeout_minutes", 60),
            password_min_length=data.get("password_min_length", 8),
            password_require_uppercase=data.get("password_require_uppercase", True),
            password_require_numbers=data.get("password_require_numbers", True),
            password_require_special=data.get("password_require_special", True),
            ip_whitelist=data.get("ip_whitelist", []),
            allow_api_keys=data.get("allow_api_keys", True),
        )


@dataclass
class NotificationSettings:
    """Notification-related organization settings."""

    email_enabled: bool = True
    in_app_enabled: bool = True
    slack_enabled: bool = False
    slack_webhook_url: Optional[str] = None
    digest_frequency: str = "daily"  # none, daily, weekly
    notify_on_document_upload: bool = True
    notify_on_member_join: bool = True
    notify_on_invitation_accepted: bool = True
    notify_on_quota_warning: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "email_enabled": self.email_enabled,
            "in_app_enabled": self.in_app_enabled,
            "slack_enabled": self.slack_enabled,
            "slack_webhook_url": self.slack_webhook_url,
            "digest_frequency": self.digest_frequency,
            "notify_on_document_upload": self.notify_on_document_upload,
            "notify_on_member_join": self.notify_on_member_join,
            "notify_on_invitation_accepted": self.notify_on_invitation_accepted,
            "notify_on_quota_warning": self.notify_on_quota_warning,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NotificationSettings":
        return cls(
            email_enabled=data.get("email_enabled", True),
            in_app_enabled=data.get("in_app_enabled", True),
            slack_enabled=data.get("slack_enabled", False),
            slack_webhook_url=data.get("slack_webhook_url"),
            digest_frequency=data.get("digest_frequency", "daily"),
            notify_on_document_upload=data.get("notify_on_document_upload", True),
            notify_on_member_join=data.get("notify_on_member_join", True),
            notify_on_invitation_accepted=data.get("notify_on_invitation_accepted", True),
            notify_on_quota_warning=data.get("notify_on_quota_warning", True),
        )


@dataclass
class FeatureSettings:
    """Feature flag settings for the organization."""

    enable_chat: bool = True
    enable_document_upload: bool = True
    enable_team_management: bool = True
    enable_api_access: bool = True
    enable_export: bool = True
    enable_analytics: bool = True
    enable_custom_branding: bool = False
    enable_sso: bool = False
    enable_audit_logs: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enable_chat": self.enable_chat,
            "enable_document_upload": self.enable_document_upload,
            "enable_team_management": self.enable_team_management,
            "enable_api_access": self.enable_api_access,
            "enable_export": self.enable_export,
            "enable_analytics": self.enable_analytics,
            "enable_custom_branding": self.enable_custom_branding,
            "enable_sso": self.enable_sso,
            "enable_audit_logs": self.enable_audit_logs,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeatureSettings":
        return cls(
            enable_chat=data.get("enable_chat", True),
            enable_document_upload=data.get("enable_document_upload", True),
            enable_team_management=data.get("enable_team_management", True),
            enable_api_access=data.get("enable_api_access", True),
            enable_export=data.get("enable_export", True),
            enable_analytics=data.get("enable_analytics", True),
            enable_custom_branding=data.get("enable_custom_branding", False),
            enable_sso=data.get("enable_sso", False),
            enable_audit_logs=data.get("enable_audit_logs", True),
        )


@dataclass
class DocumentSettings:
    """Document-related organization settings."""

    max_file_size_mb: int = 50
    allowed_file_types: List[str] = field(
        default_factory=lambda: ["pdf", "docx", "txt", "md", "xlsx", "pptx", "csv"]
    )
    auto_process_uploads: bool = True
    default_chunk_size: int = 512
    default_chunk_overlap: int = 50
    enable_ocr: bool = True
    default_collection_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_file_size_mb": self.max_file_size_mb,
            "allowed_file_types": self.allowed_file_types,
            "auto_process_uploads": self.auto_process_uploads,
            "default_chunk_size": self.default_chunk_size,
            "default_chunk_overlap": self.default_chunk_overlap,
            "enable_ocr": self.enable_ocr,
            "default_collection_id": self.default_collection_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DocumentSettings":
        return cls(
            max_file_size_mb=data.get("max_file_size_mb", 50),
            allowed_file_types=data.get(
                "allowed_file_types",
                ["pdf", "docx", "txt", "md", "xlsx", "pptx", "csv"],
            ),
            auto_process_uploads=data.get("auto_process_uploads", True),
            default_chunk_size=data.get("default_chunk_size", 512),
            default_chunk_overlap=data.get("default_chunk_overlap", 50),
            enable_ocr=data.get("enable_ocr", True),
            default_collection_id=data.get("default_collection_id"),
        )


def _get_default_chat_model() -> str:
    """Resolve the default chat model from application settings."""
    from app.platform.config import get_settings
    s = get_settings()
    return {"groq": s.groq_model, "openai": s.openai_model, "anthropic": s.anthropic_model}.get(
        s.llm_provider, s.groq_model
    )


@dataclass
class ChatSettings:
    """Chat-related organization settings."""

    default_model: str = field(default_factory=_get_default_chat_model)
    max_tokens_per_response: int = 2048
    temperature: float = 0.7
    enable_citations: bool = True
    enable_streaming: bool = True
    enable_follow_up_suggestions: bool = True
    system_prompt: Optional[str] = None
    max_context_documents: int = 5

    def to_dict(self) -> Dict[str, Any]:
        return {
            "default_model": self.default_model,
            "max_tokens_per_response": self.max_tokens_per_response,
            "temperature": self.temperature,
            "enable_citations": self.enable_citations,
            "enable_streaming": self.enable_streaming,
            "enable_follow_up_suggestions": self.enable_follow_up_suggestions,
            "system_prompt": self.system_prompt,
            "max_context_documents": self.max_context_documents,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChatSettings":
        return cls(
            default_model=data.get("default_model", _get_default_chat_model()),
            max_tokens_per_response=data.get("max_tokens_per_response", 2048),
            temperature=data.get("temperature", 0.7),
            enable_citations=data.get("enable_citations", True),
            enable_streaming=data.get("enable_streaming", True),
            enable_follow_up_suggestions=data.get("enable_follow_up_suggestions", True),
            system_prompt=data.get("system_prompt"),
            max_context_documents=data.get("max_context_documents", 5),
        )


class SettingsManager:
    """
    Manager for organization settings.

    Handles validation, storage, and retrieval of all organization settings.
    """

    # Valid timezones (subset for validation)
    VALID_TIMEZONES = frozenset(
        {
            "UTC",
            "America/New_York",
            "America/Los_Angeles",
            "America/Chicago",
            "Europe/London",
            "Europe/Paris",
            "Europe/Berlin",
            "Asia/Tokyo",
            "Asia/Shanghai",
            "Asia/Singapore",
            "Australia/Sydney",
        }
    )

    # Valid languages
    VALID_LANGUAGES = frozenset({"en", "es", "fr", "de", "it", "pt", "ja", "zh", "ko"})

    def __init__(self):
        """Initialize the settings manager."""
        pass

    def get_all_settings(self, org_settings: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get all organization settings organized by category.

        Args:
            org_settings: Raw organization settings

        Returns:
            Organized settings dictionary
        """
        return {
            "general": GeneralSettings.from_dict(
                org_settings.get("general", {})
            ).to_dict(),
            "security": SecuritySettings.from_dict(
                org_settings.get("security", {})
            ).to_dict(),
            "notifications": NotificationSettings.from_dict(
                org_settings.get("notifications", {})
            ).to_dict(),
            "features": FeatureSettings.from_dict(
                org_settings.get("features", {})
            ).to_dict(),
            "documents": DocumentSettings.from_dict(
                org_settings.get("documents", {})
            ).to_dict(),
            "chat": ChatSettings.from_dict(org_settings.get("chat", {})).to_dict(),
        }

    def get_settings_by_category(
        self, org_settings: Dict[str, Any], category: SettingCategory
    ) -> Dict[str, Any]:
        """
        Get settings for a specific category.

        Args:
            org_settings: Raw organization settings
            category: Settings category

        Returns:
            Settings for the category
        """
        category_data = org_settings.get(category.value, {})

        if category == SettingCategory.GENERAL:
            return GeneralSettings.from_dict(category_data).to_dict()
        elif category == SettingCategory.SECURITY:
            return SecuritySettings.from_dict(category_data).to_dict()
        elif category == SettingCategory.NOTIFICATIONS:
            return NotificationSettings.from_dict(category_data).to_dict()
        elif category == SettingCategory.FEATURES:
            return FeatureSettings.from_dict(category_data).to_dict()
        elif category == SettingCategory.DOCUMENTS:
            return DocumentSettings.from_dict(category_data).to_dict()
        elif category == SettingCategory.CHAT:
            return ChatSettings.from_dict(category_data).to_dict()
        else:
            return category_data

    def update_settings(
        self,
        org_settings: Dict[str, Any],
        category: SettingCategory,
        updates: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Update settings for a specific category.

        Args:
            org_settings: Current organization settings
            category: Settings category to update
            updates: Updates to apply

        Returns:
            Updated organization settings

        Raises:
            ValueError: If validation fails
        """
        new_settings = dict(org_settings)
        category_settings = new_settings.get(category.value, {})

        # Validate and apply updates
        validated_updates = self._validate_category_updates(category, updates)
        category_settings.update(validated_updates)
        new_settings[category.value] = category_settings

        return new_settings

    def _validate_category_updates(
        self, category: SettingCategory, updates: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Validate updates for a category.

        Args:
            category: Settings category
            updates: Updates to validate

        Returns:
            Validated updates

        Raises:
            ValueError: If validation fails
        """
        validated = {}

        for key, value in updates.items():
            if category == SettingCategory.GENERAL:
                validated[key] = self._validate_general_setting(key, value)
            elif category == SettingCategory.SECURITY:
                validated[key] = self._validate_security_setting(key, value)
            elif category == SettingCategory.DOCUMENTS:
                validated[key] = self._validate_document_setting(key, value)
            elif category == SettingCategory.CHAT:
                validated[key] = self._validate_chat_setting(key, value)
            else:
                validated[key] = value

        return validated

    def _validate_general_setting(self, key: str, value: Any) -> Any:
        """Validate a general setting."""
        if key == "timezone":
            if value not in self.VALID_TIMEZONES:
                raise ValueError(f"Invalid timezone: {value}")
        elif key == "language":
            if value not in self.VALID_LANGUAGES:
                raise ValueError(f"Invalid language: {value}")
        elif key == "week_start":
            if value not in ("sunday", "monday"):
                raise ValueError("week_start must be 'sunday' or 'monday'")
        return value

    def _validate_security_setting(self, key: str, value: Any) -> Any:
        """Validate a security setting."""
        if key == "session_timeout_minutes":
            if not isinstance(value, int) or value < 5 or value > 1440:
                raise ValueError("session_timeout_minutes must be between 5 and 1440")
        elif key == "password_min_length":
            if not isinstance(value, int) or value < 6 or value > 128:
                raise ValueError("password_min_length must be between 6 and 128")
        elif key == "allowed_domains":
            if not isinstance(value, list):
                raise ValueError("allowed_domains must be a list")
        elif key == "ip_whitelist":
            if not isinstance(value, list):
                raise ValueError("ip_whitelist must be a list")
        return value

    def _validate_document_setting(self, key: str, value: Any) -> Any:
        """Validate a document setting."""
        if key == "max_file_size_mb":
            if not isinstance(value, int) or value < 1 or value > 500:
                raise ValueError("max_file_size_mb must be between 1 and 500")
        elif key == "default_chunk_size":
            if not isinstance(value, int) or value < 100 or value > 2000:
                raise ValueError("default_chunk_size must be between 100 and 2000")
        elif key == "default_chunk_overlap":
            if not isinstance(value, int) or value < 0 or value > 500:
                raise ValueError("default_chunk_overlap must be between 0 and 500")
        elif key == "allowed_file_types":
            if not isinstance(value, list):
                raise ValueError("allowed_file_types must be a list")
        return value

    def _validate_chat_setting(self, key: str, value: Any) -> Any:
        """Validate a chat setting."""
        if key == "max_tokens_per_response":
            if not isinstance(value, int) or value < 100 or value > 8192:
                raise ValueError("max_tokens_per_response must be between 100 and 8192")
        elif key == "temperature":
            if not isinstance(value, (int, float)) or value < 0 or value > 2:
                raise ValueError("temperature must be between 0 and 2")
        elif key == "max_context_documents":
            if not isinstance(value, int) or value < 1 or value > 20:
                raise ValueError("max_context_documents must be between 1 and 20")
        return value

    def reset_category(
        self, org_settings: Dict[str, Any], category: SettingCategory
    ) -> Dict[str, Any]:
        """
        Reset a category to default settings.

        Args:
            org_settings: Current organization settings
            category: Category to reset

        Returns:
            Updated settings
        """
        new_settings = dict(org_settings)

        if category == SettingCategory.GENERAL:
            new_settings["general"] = GeneralSettings().to_dict()
        elif category == SettingCategory.SECURITY:
            new_settings["security"] = SecuritySettings().to_dict()
        elif category == SettingCategory.NOTIFICATIONS:
            new_settings["notifications"] = NotificationSettings().to_dict()
        elif category == SettingCategory.FEATURES:
            new_settings["features"] = FeatureSettings().to_dict()
        elif category == SettingCategory.DOCUMENTS:
            new_settings["documents"] = DocumentSettings().to_dict()
        elif category == SettingCategory.CHAT:
            new_settings["chat"] = ChatSettings().to_dict()

        return new_settings

    def get_default_settings(self) -> Dict[str, Any]:
        """
        Get default settings for all categories.

        Returns:
            Default settings dictionary
        """
        return {
            "general": GeneralSettings().to_dict(),
            "security": SecuritySettings().to_dict(),
            "notifications": NotificationSettings().to_dict(),
            "features": FeatureSettings().to_dict(),
            "documents": DocumentSettings().to_dict(),
            "chat": ChatSettings().to_dict(),
        }
