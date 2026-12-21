"""Tests for reference pack ingestion settings.

Verifies ref_global_collection setting exists in platform config
with correct default value and is overridable via environment variable.
"""

import os
import pytest


class TestRefGlobalCollectionSetting:
    """ref_global_collection setting in platform config."""

    def test_ref_global_collection_default_value(self):
        """Setting defaults to 'ref_global'."""
        from app.platform.config.settings import Settings

        settings = Settings(
            secret_key="test",
            qdrant_url="http://localhost:6333",
            database_url="postgresql+asyncpg://test:test@localhost/test",
            _env_file=None,
        )
        assert settings.ref_global_collection == "ref_global"

    def test_ref_global_collection_overridable_via_env(self, monkeypatch):
        """Setting can be overridden via REF_GLOBAL_COLLECTION env var."""
        monkeypatch.setenv("REF_GLOBAL_COLLECTION", "my_custom_ref")
        from app.platform.config.settings import Settings

        settings = Settings(
            secret_key="test",
            qdrant_url="http://localhost:6333",
            database_url="postgresql+asyncpg://test:test@localhost/test",
            _env_file=None,
        )
        assert settings.ref_global_collection == "my_custom_ref"

    def test_ref_global_collection_is_string_type(self):
        """Setting is a string type."""
        from app.platform.config.settings import Settings

        settings = Settings(
            secret_key="test",
            qdrant_url="http://localhost:6333",
            database_url="postgresql+asyncpg://test:test@localhost/test",
            _env_file=None,
        )
        assert isinstance(settings.ref_global_collection, str)
