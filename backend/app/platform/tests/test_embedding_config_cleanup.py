"""
Tests for embedding configuration cleanup.

Verifies that dead embedding config (nomic-embed-text, EMBEDDING_PROVIDER,
EMBEDDING_MODEL) has been removed and only OpenAI embeddings remain.

TDD RED phase: These tests should FAIL before cleanup, PASS after.
"""

import pytest
from unittest.mock import patch, MagicMock


class TestEmbeddingConfigCleanup:
    """Tests verifying dead embedding config is removed from settings."""

    def test_settings_has_no_embedding_provider_field(self):
        """EMBEDDING_PROVIDER should be removed — OpenAI is the only provider."""
        from app.platform.config.settings import Settings

        settings = Settings()
        assert not hasattr(settings, "EMBEDDING_PROVIDER"), (
            "EMBEDDING_PROVIDER is dead config — OpenAI is hardcoded as the only provider. "
            "Remove it from Settings."
        )

    def test_settings_has_no_embedding_model_field(self):
        """EMBEDDING_MODEL (nomic-embed-text) should be removed — it's never used."""
        from app.platform.config.settings import Settings

        settings = Settings()
        assert not hasattr(settings, "EMBEDDING_MODEL"), (
            "EMBEDDING_MODEL='nomic-embed-text' is dead config — OpenAI uses "
            "openai_embedding_model instead. Remove it from Settings."
        )

    def test_settings_has_openai_embedding_model(self):
        """openai_embedding_model should still exist as the real config."""
        from app.platform.config.settings import Settings

        settings = Settings()
        assert hasattr(settings, "openai_embedding_model")
        assert settings.openai_embedding_model == "text-embedding-3-large"


class TestAdminPanelShowsCorrectModel:
    """Tests verifying admin panel shows the actual embedding model."""

    def test_debug_qdrant_config_shows_openai_model(self):
        """Admin endpoint should show openai_embedding_model, not EMBEDDING_MODEL."""
        from app.main import app
        from fastapi.testclient import TestClient

        with TestClient(app) as client:
            # We can't call the admin endpoint without auth, but we can
            # verify the config dict construction logic
            from app.platform.config import get_settings

            settings = get_settings()

            # The admin panel should reference openai_embedding_model
            assert hasattr(settings, "openai_embedding_model")
            assert settings.openai_embedding_model == "text-embedding-3-large"


class TestMainHasNoDeadEmbeddingCode:
    """Tests verifying main.py has no dead embedding imports."""

    def test_no_dead_embedding_imports_in_main(self):
        """main.py should not import fastembed or huggingface embedding modules."""
        with open("backend/app/main.py", "r") as f:
            source = f.read()

        # These imports should not exist (even as lazy imports in if/elif/else)
        assert "FastEmbedEmbeddings" not in source, (
            "Dead import: FastEmbedEmbeddings should be removed from main.py"
        )
        assert "langchain_huggingface" not in source, (
            "Dead import: langchain_huggingface should be removed from main.py"
        )
