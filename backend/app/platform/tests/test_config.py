"""
Tests for configuration module.
"""

import os
import pytest
from unittest.mock import patch


class TestSettings:
    """Tests for Settings class."""

    def test_default_settings(self):
        """Test default settings values."""
        from app.platform.config.settings import Settings

        # Override storage_backend which .env may set to "s3"
        settings = Settings(storage_backend="local")

        assert settings.app_name == "Leepi.ai"
        assert settings.environment == "development"
        assert settings.debug is False
        assert settings.llm_provider == "groq"
        assert settings.vector_provider == "qdrant"
        assert settings.storage_backend == "local"

    def test_is_production(self):
        """Test is_production property."""
        from app.platform.config.settings import Settings

        dev_settings = Settings(environment="development")
        assert dev_settings.is_production is False
        assert dev_settings.is_development is True

        prod_settings = Settings(environment="production")
        assert prod_settings.is_production is True
        assert prod_settings.is_development is False

    def test_environment_validation(self):
        """Test environment field validation."""
        from app.platform.config.settings import Settings
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            Settings(environment="invalid")

    def test_llm_provider_validation(self):
        """Test LLM provider field validation."""
        from app.platform.config.settings import Settings
        from pydantic import ValidationError

        # Valid providers
        Settings(llm_provider="groq")
        Settings(llm_provider="openai")
        Settings(llm_provider="anthropic")

        # Invalid provider
        with pytest.raises(ValidationError):
            Settings(llm_provider="invalid")

    def test_vector_provider_validation(self):
        """Test vector provider field validation."""
        from app.platform.config.settings import Settings
        from pydantic import ValidationError

        # Valid providers
        Settings(vector_provider="qdrant")
        Settings(vector_provider="pinecone")

        # Invalid provider
        with pytest.raises(ValidationError):
            Settings(vector_provider="invalid")

    def test_get_settings_cached(self):
        """Test that get_settings returns cached instance."""
        from app.platform.config.settings import get_settings

        # Clear cache first
        get_settings.cache_clear()

        settings1 = get_settings()
        settings2 = get_settings()

        assert settings1 is settings2


class TestFeatureFlags:
    """Tests for FeatureFlags class."""

    def test_default_feature_flags(self):
        """Test default feature flag values."""
        from app.platform.config.feature_config import FeatureFlags

        flags = FeatureFlags()

        assert flags.rate_limiting is False
        assert flags.hybrid_search is True
        assert flags.reranking is True
        assert flags.usage_tracking is True

    def test_is_enabled(self):
        """Test is_enabled method."""
        from app.platform.config.feature_config import FeatureFlags

        flags = FeatureFlags()

        assert flags.is_enabled("hybrid_search") is True
        assert flags.is_enabled("rate_limiting") is False
        assert flags.is_enabled("nonexistent") is False

    def test_get_all(self):
        """Test get_all method."""
        from app.platform.config.feature_config import FeatureFlags

        flags = FeatureFlags()
        all_flags = flags.get_all()

        assert isinstance(all_flags, dict)
        assert "hybrid_search" in all_flags
        assert "rate_limiting" in all_flags

    def test_get_enabled(self):
        """Test get_enabled method."""
        from app.platform.config.feature_config import FeatureFlags

        flags = FeatureFlags()
        enabled = flags.get_enabled()

        assert isinstance(enabled, dict)
        # All values should be True
        for value in enabled.values():
            assert value is True
